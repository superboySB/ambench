# SPDX-License-Identifier: Apache-2.0
"""Fit a scene-conditioned high-level policy to each native demonstration directory."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .intact import ACT_LIMIT
from .scene import FORMAT, RANK, SAMPLES, SceneJEPA, export, objective, plan
from .scene_data import digest, load_demo


def _continuous(actions: np.ndarray) -> np.ndarray:
    """Avoid interpolating between antipodal quaternions."""
    actions = actions.astype(np.float64)
    q = actions[:, 3:7]
    flips = np.sum(q[:-1] * q[1:], axis=1) < 0
    q[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
    return actions


def _complete(actions: list[np.ndarray], scene: np.ndarray) -> np.ndarray:
    """Impute missing training suffixes from demonstrations still active at each tick."""
    lengths = np.array(list(map(len, actions)))
    horizon = int(np.sort(lengths)[-max(2, len(lengths) // 5)])
    data = np.zeros((len(actions), horizon, actions[0].shape[1]))
    for row, episode in zip(data, actions, strict=True):
        row[: len(episode)] = _continuous(episode[:horizon])
    x = np.column_stack([np.ones(len(scene)), scene])
    edges = np.unique(np.r_[lengths[lengths < horizon], horizon])
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        live = lengths > start
        fit = x[~live] @ np.linalg.pinv(x[live], rcond=0.01)
        data[~live, start:stop] = np.einsum("ij,jtd->itd", fit, data[live, start:stop])
    return data


def _compress(basis: np.ndarray, limit: int = 192) -> tuple[np.ndarray, np.ndarray]:
    """Choose common time knots greedily where linear interpolation has largest error."""
    frames = basis.shape[1]
    curves = basis.transpose(1, 0, 2).reshape(frames, -1)
    errors = np.zeros(frames)
    times = [0, frames - 1]

    def update(i: int, j: int) -> None:
        line = np.linspace(curves[i], curves[j], j - i + 1)
        errors[i : j + 1] = np.max(np.abs(curves[i : j + 1] - line), axis=-1)

    update(*times)
    while len(times) < limit and errors.max() > 1e-5:
        pivot = int(errors.argmax())
        index = np.searchsorted(times, pivot)
        update(times[index - 1], pivot)
        update(pivot, times[index])
        times.insert(index, pivot)
    return np.int32(times), np.float32(basis[:, times])


def action_basis(actions: list[np.ndarray], scene: np.ndarray) -> tuple[dict, np.ndarray]:
    """Obtain unit-variance coordinates from an episode-sized Gram matrix."""
    data = _complete(actions, scene)
    mean = data.mean(axis=0, keepdims=True)
    centered = (data - mean).reshape(len(scene), -1)
    values, vectors = np.linalg.eigh(centered @ centered.T)
    retain = min(RANK, np.count_nonzero(values > 1e-8))
    scores = np.zeros((len(scene), RANK))
    scores[:, :retain] = vectors[:, ::-1][:, :retain] * np.sqrt(len(scene))
    directions = (scores.T @ centered / len(scene)).reshape(RANK, *data.shape[1:])
    times, basis = _compress(np.concatenate([mean, directions]))
    return dict(times=times, basis=basis), np.float32(scores)


@partial(jax.jit, static_argnames=("steps",))
def optimize(batch: tuple, seed: int, steps: int) -> tuple[dict, jax.Array]:
    key, init = jax.random.split(jax.random.key(seed))
    params = SceneJEPA().init(init, *batch)["params"]
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(0.006, steps, alpha=0.03))
    )

    def step(carry: tuple, index: jax.Array) -> tuple:
        params, state = carry
        loss, grads = jax.value_and_grad(objective)(params, batch, jax.random.fold_in(key, index))
        updates, state = optimizer.update(grads, state, params)
        return (optax.apply_updates(params, updates), state), loss

    (params, _), losses = jax.lax.scan(step, (params, optimizer.init(params)), jnp.arange(steps))
    return params, losses


def train(directory: Path, args: argparse.Namespace) -> None:
    paths = sorted(directory.glob("*.npz"))
    n = args.train_episodes
    if not RANK < n < len(paths):
        raise ValueError("Need more training episodes than components and at least one held-out demonstration")
    records = [load_demo(path) for path in paths]
    task, seeds, states, actions = zip(*records, strict=True)
    with np.load(args.features / (directory.name + ".npz"), allow_pickle=False) as cache:
        fingerprint = digest(paths)
        if (
            len(set(seeds)) != len(seeds)
            or set(task) != {cache["task_id"].item()}
            or not np.array_equal(cache["seeds"], seeds)
            or cache["digest"].item() != fingerprint
        ):
            raise ValueError(f"Stale features or incompatible demonstrations for {directory}")
        features = cache["features"]
    center = features[:n].mean(0)
    scale = np.maximum(features[:n].std(0), 0.005)
    scene = (features[:n] - center) / scale
    weights, scores = action_basis(actions[:n], scene)
    initial = np.stack([s[0, :3] for s in states[:n]])
    sample = np.linspace(0, weights["times"][-1], SAMPLES + 1, dtype=int)[1:]
    future = np.stack([s[np.minimum(sample, len(s) - 1), :3] for s in states[:n]])
    origin = initial.mean(0)
    radius = np.maximum(future.std((0, 1)), 0.1)
    current = np.tile((initial - origin) / radius, (1, SAMPLES))
    later = ((future - origin) / radius).reshape(n, -1)
    batch = (scene, current, later, scores)
    params, loss = optimize(batch, args.seed, args.steps)
    weights.update(center=center, scale=scale, origin=origin, radius=radius)
    fixed = sum(v.size for v in weights.values())
    training = fixed + sum(v.size for v in jax.tree.leaves(params))
    weights.update(export(params))
    deployed = sum(v.size for v in weights.values())
    if training > ACT_LIMIT or not np.isfinite(loss).all():
        raise ValueError("Invalid fit or parameter budget exceeded")
    errors = []
    for state, feature, target in zip(states[n:], features[n:], actions[n:], strict=True):
        prediction = plan(weights, feature, state[0])
        end = min(len(target), len(prediction))
        errors.append(np.mean(np.sum((prediction[:end, :3] - target[:end, :3]) ** 2, axis=1)))
    metadata = dict(
        format=FORMAT,
        task_id=task[0],
        seed=args.seed,
        steps=args.steps,
        train_episodes=n,
        validation_episodes=len(errors),
        data_sha256=fingerprint,
        loss=float(loss[-1]),
        fixed=fixed,
        training=training,
        deployed=deployed,
        validation_rmse_m=float(np.sqrt(np.mean(errors))),
    )
    with (args.out / (directory.name + ".npz")).open("xb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata), **weights)
    print(json.dumps(metadata), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-episodes", type=int, default=80)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Use a positive update budget")
    args.out.mkdir(parents=True, exist_ok=True)
    print(jax.devices())
    for directory in args.dataset:
        train(directory, args)


if __name__ == "__main__":
    main()
