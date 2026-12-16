"""Learn goal-conditioned pressing motions from successful demos with ACT or diffusion.

The initial and final commands define a local coordinate system. The network
learns forward progress, lateral deviations from the chord and finger motion.
At inference the estimated visual target replaces the demonstration endpoint.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.traverse_util import flatten_dict, unflatten_dict

from .data import episodes
from .models import ACT, Diffusion, loss, predict


@dataclass(frozen=True)
class MotionConfig:
    policy: str = "dp"
    visual_plan: bool = False
    width: int = 32
    horizon: int = 64
    channels: int = 4
    diffusion_steps: int = 50
    inference_steps: int = 16
    kl_weight: float = 0.01


CONFIG = MotionConfig()


def encode(actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resample one successful forward press, retaining its normalized duration."""
    if actions.ndim != 2 or len(actions) < 2 or actions.shape[1] != 8 or not np.isfinite(actions).all():
        raise ValueError("Expected a finite EE trajectory")
    t = np.linspace(0, len(actions) - 1, CONFIG.horizon)
    command = np.stack([np.interp(t, np.arange(len(actions)), col) for col in actions.T], axis=1)
    path = command[:, :3] - command[0, :3]
    delta = path[-1]
    if delta[0] < 0.3 or np.max(np.abs(actions[:, 4:7])) > 0.01:
        raise ValueError("This model is for forward, fixed-orientation presses")
    progress = path[:, 0] / delta[0]
    offset = path[:, 1:] - progress[:, None] * delta[1:]
    return delta, np.column_stack((progress, offset, command[:, -1]))


class MotionPolicy:
    def __init__(self, path: Path, seed: int) -> None:
        with np.load(path, allow_pickle=False) as f:
            self.config = MotionConfig(policy=f["policy"].item() if "policy" in f else "dp")
            self.mean = f["mean"]
            self.scale = f["scale"]
            self.duration = int(f["duration"])
            self.step = int(f["step"])
            weights = {k[2:]: f[k] for k in f.files if k.startswith("w/")}
        self.weights = jax.device_put(unflatten_dict(weights, sep="/"))
        self.predict = jax.jit(predict, static_argnums=1)
        self.seed = seed

    def sample(self, displacement: np.ndarray) -> np.ndarray:
        obs = jnp.asarray(displacement, dtype=jnp.float32)[None, None, :]
        samples = self.predict(self.weights, self.config, obs, jnp.zeros((1, 0)), jax.random.PRNGKey(self.seed))
        motion = np.asarray(samples[0]) * self.scale + self.mean
        if not np.isfinite(motion).all():
            raise FloatingPointError("Nonfinite motion")
        return motion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--policy", choices=("dp", "act"), default="dp")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--train-episodes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    records, durations = [], []
    for _, actions, _ in episodes(args.dataset, 0):
        records.append(encode(actions))
        durations.append(len(actions))
    n = args.train_episodes
    if not 0 < n < len(records) or args.steps < 1:
        raise ValueError("Need positive training steps and a disjoint validation set")
    delta, path = (np.stack(x).astype(np.float32) for x in zip(*records))
    lower = path[:n].min(axis=(0, 1))
    upper = path[:n].max(axis=(0, 1))
    mean, scale = (lower + upper) / 2, np.maximum((upper - lower) / 2, 1.0e-5)
    observations = jnp.asarray(delta[:, None, :])
    goals = jnp.asarray((path - mean) / scale)
    duration = round(np.median(durations[:n]))
    key = jax.random.PRNGKey(args.seed)
    config = MotionConfig(policy=args.policy)
    if args.policy == "act":
        params = ACT(config).init(
            {"params": key, "sample": jax.random.fold_in(key, 1)},
            observations[:1],
            jnp.empty((1, 0)),
            goals[:1],
            jnp.ones((1, config.horizon), dtype=bool),
        )["params"]
    else:
        params = Diffusion(config).init(key, observations[:1], jnp.empty((1, 0)), goals[:1], jnp.zeros(1))["params"]
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(0.0005, args.steps, 0.02)))
    state = params, tx.init(params), params
    print(jax.devices(), args, len(records), duration)

    def objective(params: dict, ids: jax.Array, key: jax.Array, training: bool = True) -> jax.Array:
        return loss(
            params,
            config,
            observations[ids],
            jnp.empty((len(ids), 0)),
            goals[ids],
            jnp.ones((len(ids), config.horizon), dtype=bool),
            key,
            training=training,
        ).mean()

    @jax.jit
    def update(state, key, step):
        weights, optimizer, ema = state
        noise, subset = jax.random.split(key)
        ids = jax.random.randint(subset, (32,), 0, n)
        value, grads = jax.value_and_grad(objective)(weights, ids, noise)
        updates, optimizer = tx.update(grads, optimizer, weights)
        weights = optax.apply_updates(weights, updates)
        rate = jnp.maximum(0.005, step**-0.75)
        ema = jax.tree.map(lambda old, new: old + rate * (new - old), ema, weights)
        return (weights, optimizer, ema), value

    valid = jax.jit(lambda w: objective(w, jnp.arange(n, len(records)), jax.random.PRNGKey(15), training=False))
    for step in range(1, args.steps + 1):
        state, value = update(state, jax.random.fold_in(key, step), step)
        if step == 1 or step % 1000 == 0 or step == args.steps:
            score = float(valid(state[2]))
            if not np.isfinite([value, score]).all():
                raise FloatingPointError(step)
            row = json.dumps(dict(step=step, loss=float(value), validation_loss=score))
            print(row)
            with (args.out / "metrics.jsonl").open("a") as file:
                file.write(row + "\n")
            weights = flatten_dict({"w": jax.device_get(state[2])}, sep="/")
            np.savez(
                args.out / f"motion-{step}.npz",
                **weights,
                mean=mean,
                scale=scale,
                duration=duration,
                step=step,
                policy=args.policy,
                seed=args.seed,
                train_episodes=n,
            )


if __name__ == "__main__":
    main()
