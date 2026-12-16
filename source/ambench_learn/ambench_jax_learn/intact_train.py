# SPDX-License-Identifier: Apache-2.0
"""Train one time-shared Gaussian actor with physical and goal intents."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .intact import FORMAT, Intact, IntactConfig, deployment
from .jepa import FRAMES, TASK, demonstrations
from .jepa_losses import effective_rank, sigreg


def nll(mean: jax.Array, log_std: jax.Array, actions: jax.Array) -> jax.Array:
    """Diagonal Gaussian negative log likelihood up to an additive constant."""
    return (0.5 * ((mean - actions) * jnp.exp(-log_std)) ** 2 + log_std).mean()


def train(args: argparse.Namespace) -> None:
    cfg = IntactConfig(args.latent, args.hidden, args.horizon, args.replan, args.depth)
    n = args.train_episodes
    if min(args.batch_size, args.steps, n, args.save_every) < 1 or not 0 <= args.terminal_frames < FRAMES:
        raise ValueError("Invalid training length, batch, split or endpoint window")
    data, fingerprint = demonstrations(args.dataset)
    total = len(data["seed"])
    if n >= total:
        raise ValueError("Need disjoint training and validation episodes")
    args.out.mkdir(parents=True, exist_ok=False)
    state, motion = data["state"][:n], data["motion"][:n]
    center, std = state.mean((0, 1)), state.std((0, 1)).clip(min=0.01)
    low, high = motion.min((0, 1)), motion.max((0, 1))
    mean, scale = (low + high) / 2, ((high - low) / 2).clip(min=0.001)
    goal = np.column_stack((data["goal"], np.zeros(total, np.float32)))
    dataset = jax.device_put(
        dict(
            state=(data["state"] - center) / std,
            goal=(goal - center) / std,
            motion=(data["motion"] - mean) / scale,
            initial=(np.array([0, 0, 0, 1], np.float32) - mean) / scale,
        )
    )
    metadata = dict(
        policy=FORMAT,
        task=TASK,
        config=json.dumps(asdict(cfg)),
        data_sha256=fingerprint,
        seed=args.seed,
        train_episodes=n,
        duration=round(np.median(data["duration"][:n])),
        training_params=cfg.training_params,
        inference_params=cfg.inference_params,
        terminal_frames=args.terminal_frames,
    )
    run = dict(
        **metadata,
        steps=args.steps,
        batch_size=args.batch_size,
        training_seeds=data["seed"][:n].tolist(),
        validation_seeds=data["seed"][n:].tolist(),
    )
    (args.out / "config.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(dict(**metadata, devices=str(jax.devices()))))
    key = jax.random.PRNGKey(args.seed)
    model = Intact(cfg)
    x = jnp.zeros((1, 4))
    params = model.init(key, x, x, x, jnp.zeros(1, jnp.int32), x, jnp.zeros((1, cfg.horizon, 4)), method=model.both)[
        "params"
    ]
    deployment(params, cfg)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.cosine_decay_schedule(0.0015, args.steps, 0.05), weight_decay=0.0001),
    )
    train_state = params, tx.init(params), params

    def objective(weights: dict, batch: dict, ids: jax.Array, t: jax.Array, rng: jax.Array, training: bool) -> tuple:
        s = batch["state"][ids, t]
        later = batch["state"][ids, jnp.minimum(t + cfg.horizon, FRAMES - 1)]
        target = batch["goal"][ids]
        previous = batch["motion"][ids, jnp.maximum(t - 1, 0)]
        previous = jnp.where((t == 0)[:, None], batch["initial"], previous)
        indices = jnp.minimum(t[:, None] + jnp.arange(cfg.horizon), FRAMES - 1)
        actions = batch["motion"][ids[:, None], indices]
        if training:
            k1, k2, k3, rng = jax.random.split(rng, 4)
            s += 0.12 * jax.random.normal(k1, s.shape)
            previous += 0.15 * jax.random.normal(k2, previous.shape)
            target += jnp.array([0.12, 0.08, 0.08, 0]) * jax.random.normal(k3, target.shape)
        local, direct, z, future, predicted = model.apply(
            {"params": weights}, s, target, previous, t, later, actions, method=model.both
        )
        physical_loss = nll(*local, actions)
        goal_loss = nll(*direct, actions)
        dynamics = jnp.mean((predicted - jax.lax.stop_gradient(future)) ** 2)
        spread = sigreg(jnp.concatenate([z, future]), rng, num_proj=16)
        loss = 0.5 * (physical_loss + goal_loss) + 0.05 * dynamics + 0.001 * spread
        metrics = dict(
            physical_nll=physical_loss, goal_nll=goal_loss, forward=dynamics, mae=jnp.abs(direct[0] - actions).mean()
        )
        if not training:
            metrics["effective_rank"] = effective_rank(z)
        return loss, metrics

    @jax.jit
    def update(train_state: tuple, batch: dict, step: jax.Array) -> tuple:
        weights, optimizer, ema = train_state
        k1, k2, k3 = jax.random.split(jax.random.fold_in(key, step), 3)
        ids = jax.random.randint(k1, (args.batch_size,), 0, n)
        t = jax.random.randint(k2, ids.shape, 0, FRAMES - 1)
        (value, _), grads = jax.value_and_grad(objective, has_aux=True)(weights, batch, ids, t, k3, True)
        updates, optimizer = tx.update(grads, optimizer, weights)
        weights = optax.apply_updates(weights, updates)
        rate = jnp.maximum(0.01, step**-0.75)
        ema = jax.tree.map(lambda old, new: old + rate * (new - old), ema, weights)
        return (weights, optimizer, ema), value

    @jax.jit
    def validate(weights: dict, batch: dict) -> dict:
        ids, t = jnp.meshgrid(jnp.arange(n, total), jnp.arange(FRAMES - 1))
        return objective(weights, batch, ids.ravel(), t.ravel(), jax.random.PRNGKey(15), False)[1]

    start = time.monotonic()
    for step in range(1, args.steps + 1):
        train_state, value = update(train_state, dataset, step)
        save = step % args.save_every == 0 or step == args.steps
        if save or step == 1 or step % 1000 == 0:
            scores = {k: float(v) for k, v in validate(train_state[2], dataset).items()}
            if not np.isfinite([float(value), *scores.values()]).all():
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            row = json.dumps(dict(step=step, seconds=time.monotonic() - start, loss=float(value), **scores))
            print(row)
            with (args.out / "metrics.jsonl").open("a") as file:
                file.write(row + "\n")
        if save:
            tensors = deployment(jax.device_get(train_state[2]), cfg)
            temp = args.out / ".writing.npz"
            np.savez(temp, **tensors, **metadata, mean=mean, scale=scale, center=center, std=std, step=step)
            temp.replace(args.out / f"motion-{step}.npz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = IntactConfig()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--latent", type=int, default=defaults.latent)
    parser.add_argument("--hidden", type=int, default=defaults.hidden)
    parser.add_argument("--depth", type=int, default=defaults.depth)
    parser.add_argument("--horizon", type=int, default=defaults.horizon)
    parser.add_argument("--replan", type=int, default=defaults.replan)
    parser.add_argument("--terminal-frames", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-episodes", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=5000)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
