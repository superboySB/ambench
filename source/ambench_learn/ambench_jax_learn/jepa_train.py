# SPDX-License-Identifier: Apache-2.0
"""Pretrain a predictive visual encoder and fit a high-level ACT policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.traverse_util import flatten_dict, unflatten_dict

from .jepa import FORMAT, FRAMES, TASK, JepaACT, JepaConfig, demonstrations
from .jepa_losses import effective_rank, sigreg, tangent_hybrid_loss
from .train import jitter_rgb


def windows(data: dict, ids: jax.Array, t: jax.Array, cfg: JepaConfig) -> tuple:
    """Build within-episode action chunks with terminal command holds."""
    future = jnp.minimum(t + cfg.lookahead, FRAMES - 1)
    previous = data["motion"][ids, jnp.maximum(0, t - 1)]
    previous = jnp.where((t == 0)[:, None], data["initial"], previous)
    indices = jnp.minimum(t[:, None] + jnp.arange(cfg.horizon), FRAMES - 1)
    return (
        data["state"][ids, t],
        data["rgb"][ids, t],
        data["goal"][ids],
        t[:, None] / (FRAMES - 1),
        previous,
        data["motion"][ids[:, None], indices],
        data["state"][ids, future],
        data["rgb"][ids, future],
    )


def initialize_from(path: Path, params: dict, config: JepaConfig, fingerprint: str, split: int) -> dict:
    """Only load shared modules from an encoder trained on the identical split."""
    with np.load(path, allow_pickle=False) as weights:
        if (
            weights["policy"].item() != "jepa-pretrain-v1"
            or weights["task"].item() != TASK
            or json.loads(weights["config"].item()) != asdict(config)
            or weights["data_sha256"].item() != fingerprint
            or int(weights["train_episodes"]) != split
        ):
            raise ValueError("Pretraining checkpoint task, data, split or model mismatch")
        flat = flatten_dict(params, sep="/")
        for key, value in flat.items():
            if key.split("/")[0] in ("encoder", "intent", "predictor"):
                loaded = weights["w/" + key]
                if loaded.shape != value.shape or not np.isfinite(loaded).all():
                    raise ValueError(f"Invalid pretrained tensor {key}")
                flat[key] = loaded
    return jax.device_put(unflatten_dict(flat, sep="/"))


def train(args: argparse.Namespace) -> None:
    cfg = JepaConfig(rgb=not args.no_rgb)
    if min(args.steps, args.save_every, args.batch_size, args.train_episodes) < 1:
        raise ValueError("Steps, batch and number of training episodes must be positive")
    if args.pretrain and (args.init or args.mode == "bc"):
        raise ValueError("Pretrain a predictive model from scratch")
    data, fingerprint = demonstrations(args.dataset)
    n = args.train_episodes
    total = len(data["seed"])
    if n >= total:
        raise ValueError("Need disjoint training and validation episodes")
    args.out.mkdir(parents=True, exist_ok=False)
    state, motion = data["state"][:n], data["motion"][:n]
    center = state.mean((0, 1))
    std = state.std((0, 1)).clip(min=0.01)
    low, high = motion.min((0, 1)), motion.max((0, 1))
    mean = (low + high) / 2
    scale = ((high - low) / 2).clip(min=0.001)
    metadata = dict(
        task=TASK,
        config=json.dumps(asdict(cfg)),
        mode=args.mode,
        data_sha256=fingerprint,
        seed=args.seed,
        train_episodes=n,
        duration=round(np.median(data["duration"][:n])),
        init_sha256=hashlib.sha256(args.init.read_bytes()).hexdigest() if args.init else "",
    )
    run = {
        **metadata,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "pretrain": args.pretrain,
        "episodes": total,
        "training_seeds": data["seed"][:n].tolist(),
        "validation_seeds": data["seed"][n:].tolist(),
    }
    (args.out / "config.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps({**metadata, "devices": str(jax.devices())}), flush=True)
    data["state"] = (data["state"] - center) / std
    data["motion"] = (data["motion"] - mean) / scale
    data["initial"] = (np.array([0, 0, 0, 1], np.float32) - mean) / scale
    dataset = jax.device_put(data)
    model = JepaACT(cfg)
    key = jax.random.PRNGKey(args.seed)
    sample = windows(dataset, jnp.array([0]), jnp.array([0]), cfg)
    params = model.init({"params": key, "sample": key}, *sample[:6], method=model.initialize)["params"]
    if args.init:
        params = initialize_from(args.init, params, cfg, fingerprint, n)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.cosine_decay_schedule(0.0005, args.steps, 0.05), weight_decay=0.0001),
    )
    train_state = params, tx.init(params), params

    def objective(weights: dict, inputs: tuple, rng: jax.Array, training: bool) -> tuple:
        state, image, goal, phase, prev, actions, future, next_image = inputs
        if training:
            jitter, noise, sample_key, reg_key = jax.random.split(rng, 4)
            images = jitter_rgb(jnp.stack((image, next_image), 1), jitter)
            image, next_image = images[:, 0], images[:, 1]
            # Teach tolerance to tracking and localization errors during deployment.
            k1, k2, k3 = jax.random.split(noise, 3)
            state = state + 0.12 * jax.random.normal(k1, state.shape)
            prev = prev + 0.12 * jax.random.normal(k2, prev.shape)
            goal = goal + jnp.array([0.06, 0.012, 0.012]) * jax.random.normal(k3, goal.shape)
        else:
            sample_key = reg_key = rng
        variables = {"params": weights}
        plan, kl, z, intent = model.apply(
            variables,
            state,
            image,
            goal,
            phase,
            prev,
            actions if training and not args.pretrain else None,
            rngs={"sample": sample_key},
        )
        mae = jnp.abs(plan - actions).mean()
        loss = mae + 0.01 * kl.mean() if not args.pretrain else 0.0
        metrics = {} if args.pretrain else {"mae": mae}
        if args.mode != "bc" or not training:
            later = model.apply(variables, future, next_image, method=model.project)
            predicted = model.apply(variables, z, actions, method=model.transition)
            dynamics = jnp.mean((predicted - jax.lax.stop_gradient(later)) ** 2)
            spread = sigreg(jnp.concatenate((z, later)), reg_key, num_proj=64)
            target = later if args.mode == "frame" else later - z
            target = jax.lax.stop_gradient(target)
            aligned = tangent_hybrid_loss(intent, target)
            alignment = jnp.mean((intent - target) ** 2) if args.mode == "delta" else aligned["loss"]
            if args.mode != "bc":
                loss += (1.0 if args.pretrain else 0.05) * (dynamics + 0.02 * spread + 0.25 * alignment)
            metrics.update(forward=dynamics, alignment=alignment, cosine=aligned["cos"], cka=aligned["cka"])
            if not training:
                metrics["effective_rank"] = effective_rank(z)
        return loss, metrics

    @jax.jit
    def update(train_state: tuple, data: dict, step: jax.Array) -> tuple:
        weights, optimizer, ema = train_state
        k1, k2, k3 = jax.random.split(jax.random.fold_in(key, step), 3)
        ids = jax.random.randint(k1, (args.batch_size,), 0, n)
        t = jax.random.randint(k2, ids.shape, 0, FRAMES - 1)
        batch = windows(data, ids, t, cfg)
        (value, _), gradients = jax.value_and_grad(objective, has_aux=True)(weights, batch, k3, True)
        updates, optimizer = tx.update(gradients, optimizer, weights)
        weights = optax.apply_updates(weights, updates)
        rate = jnp.maximum(0.01, step**-0.75)
        ema = jax.tree.map(lambda old, new: old + rate * (new - old), ema, weights)
        return (weights, optimizer, ema), value

    @jax.jit
    def validate(weights: dict, data: dict) -> dict:
        # Deterministic sweep of unseen episodes, no posterior samples.
        ids, t = jnp.meshgrid(jnp.arange(n, total), jnp.arange(0, FRAMES - 1, 4))
        batch = windows(data, ids.ravel(), t.ravel(), cfg)
        _, values = objective(weights, batch, jax.random.PRNGKey(15), False)
        return values

    start = time.monotonic()
    for step in range(1, args.steps + 1):
        train_state, loss = update(train_state, dataset, step)
        if step == 1 or step % 500 == 0 or step == args.steps or step % args.save_every == 0:
            scores = {k: float(v) for k, v in validate(train_state[2], dataset).items()}
            if not np.isfinite([float(loss), *scores.values()]).all():
                raise FloatingPointError(f"Nonfinite metrics at {step}")
            row = json.dumps(dict(step=step, seconds=time.monotonic() - start, loss=float(loss), **scores))
            print(row, flush=True)
            with (args.out / "metrics.jsonl").open("a") as stream:
                stream.write(row + "\n")
        if step % args.save_every == 0 or step == args.steps:
            modules = (
                ("encoder", "intent", "predictor") if args.pretrain else ("encoder", "intent", "previous", "actor")
            )
            snapshot = {k: v for k, v in train_state[2].items() if k in modules}
            tensors = flatten_dict({"w": jax.device_get(snapshot)}, sep="/")
            policy = "jepa-pretrain-v1" if args.pretrain else FORMAT
            filename = "pretrain" if args.pretrain else "motion"
            temp = args.out / ".writing.npz"
            np.savez(
                temp, **tensors, **metadata, mean=mean, scale=scale, center=center, std=std, policy=policy, step=step
            )
            temp.replace(args.out / f"{filename}-{step}.npz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("bc", "frame", "delta", "hybrid"), default="hybrid")
    parser.add_argument("--pretrain", action="store_true")
    parser.add_argument("--init", type=Path, help="Pretrained shared encoder, intent and forward predictor")
    parser.add_argument(
        "--no-rgb", action="store_true", help="Ablate the raw wrist branch, retain calibrated localization"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-episodes", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=5000)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
