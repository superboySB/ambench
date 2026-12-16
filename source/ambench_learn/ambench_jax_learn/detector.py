"""Learn the wrist image foreground from the endpoint of successful pressing demos."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.spatial.transform import Rotation

from .data import episodes


def project(
    states: np.ndarray, endpoint: np.ndarray, mount: np.ndarray, rotation: np.ndarray, focal: float, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Project the final command into earlier camera frames, in pixel-center coordinates."""
    directions = Rotation.from_quat(states[:, 3:7], scalar_first=True).inv().apply(endpoint - states[:, :3])
    camera = (directions - mount) @ rotation
    depth = -camera[:, 2]
    centers = (size - 1) * 0.5 + camera[:, :2] * [focal, -focal] / np.maximum(depth[:, None], 0.01)
    return centers, depth


def samples(dataset: Path, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Use only images, tool poses and final commands. Ignore the ambiguous annulus around the endpoint."""
    from ambench_jax.__main__ import DEFAULT
    from ambench_jax.env import Environment
    from ambench_jax.policy import WristTracker

    size = 64
    camera = WristTracker()
    with Environment(DEFAULT) as env:
        camera.reset(env, env.observe())
    focal = camera.focal * size / camera.size
    rng = np.random.default_rng(seed)
    records = []
    for states, actions, rgb in episodes(dataset, size):
        if states.shape[1] != 8 or actions[-1, 0] - actions[0, 0] < 0.3:
            raise ValueError("Expected forward UAQuad presses in the tool frame")
        centers, depth = project(states[::12], actions[-1, :3], camera.mount, camera.rotation, focal, size)
        valid = (depth > 0.55) & np.all((centers > 1) & (centers < size - 2), axis=1)
        centers, depth, frames = centers[valid], depth[valid], rgb[::12][valid]
        if len(centers) < 2:
            raise ValueError("Insufficient visible approach in demonstration")
        cols, rows = np.rint(centers).astype(int).T
        positives = frames[np.arange(len(frames)), rows, cols]
        background = rng.integers(0, size, (len(frames), 24, 2))
        distance = np.linalg.norm(background - centers[:, None, :], axis=-1) * depth[:, None] / focal
        idx, choice = np.where(distance > 0.09)
        cols, rows = background[idx, choice].T
        negatives = frames[idx, rows, cols]
        records.append(
            (np.concatenate((positives, negatives)), np.arange(len(positives) + len(negatives)) < len(positives))
        )
    return records


def logits(params: dict, rgb: jax.Array) -> jax.Array:
    x = rgb.astype(jnp.float32) / 127.5 - 1
    hidden = jnp.tanh(x @ params["kernel"] + params["bias"])
    return hidden @ params["head"] + params["offset"]


def load_mask(path: Path) -> Callable[[jax.Array], jax.Array]:
    with np.load(path, allow_pickle=False) as file:
        params = {k: jnp.asarray(file[k]) for k in ("kernel", "bias", "head", "offset")}
    return jax.jit(lambda image: logits(params, image) > 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--train-episodes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = samples(args.dataset, args.seed)
    if not 0 < args.train_episodes < len(records) or args.steps < 1:
        parser.error("Need independent training and validation episodes and positive steps")
    train, labels = (jnp.asarray(np.concatenate(x)) for x in zip(*records[: args.train_episodes]))
    valid, truth = (jnp.asarray(np.concatenate(x)) for x in zip(*records[args.train_episodes :]))
    key = jax.random.key(args.seed)
    params = dict(
        kernel=jax.random.normal(key, (3, 16)) * 0.5, bias=jnp.zeros(16), head=jnp.zeros(16), offset=jnp.zeros(())
    )
    optimizer = optax.adam(0.01)
    state = optimizer.init(params)

    @jax.jit
    def update(params: dict, state: tuple, key: jax.Array) -> tuple:
        idx = jax.random.randint(key, (1024,), 0, len(train))

        def objective(weights: dict) -> jax.Array:
            return optax.sigmoid_binary_cross_entropy(
                logits(weights, train[idx]), labels[idx].astype(jnp.float32)
            ).mean()

        loss, grads = jax.value_and_grad(objective)(params)
        changes, state = optimizer.update(grads, state)
        return optax.apply_updates(params, changes), state, loss

    for step in range(1, args.steps + 1):
        params, state, loss = update(params, state, jax.random.fold_in(key, step))
    pred = logits(params, valid) > 0
    correct = int(jnp.sum(pred & truth))
    report = dict(
        steps=args.steps,
        train_episodes=args.train_episodes,
        val_episodes=len(records) - args.train_episodes,
        precision=correct / max(1, int(pred.sum())),
        recall=correct / max(1, int(truth.sum())),
        loss=float(loss),
    )
    print(json.dumps(report, allow_nan=False))
    args.out.mkdir(exist_ok=False, parents=True)
    np.savez(args.out / "detector.npz", **jax.device_get(params), seed=args.seed, **report)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
