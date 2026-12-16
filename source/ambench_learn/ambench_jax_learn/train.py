# SPDX-License-Identifier: Apache-2.0
"""Train ACT, Diffusion Policy or wrist JEPA from canonical demonstrations using JAX."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import flax.serialization as serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.traverse_util import flatten_dict

from .data import Windows
from .models import ACT, Config, Diffusion, WristJEPA, loss


def normalize(data: Windows, end: int, policy: str) -> dict[str, np.ndarray]:
    """Fit statistics only to real observations and unpadded targets of training episodes."""
    obs = data.obs[:end].reshape(-1, data.obs.shape[-1])
    target = data.target[:end][data.mask[:end]]
    stats = {
        "obs_mean": obs.mean(axis=0, dtype=np.float64).astype(np.float32),
        "obs_scale": obs.std(axis=0).clip(min=1e-4),
    }
    if policy in ("dp", "jepa"):
        lo, hi = target.min(0), target.max(0)
        stats.update(target_mean=(hi + lo) / 2, target_scale=((hi - lo) / 2).clip(min=1e-6))
    else:
        stats.update(
            target_mean=target.mean(0, dtype=np.float64).astype(np.float32), target_scale=target.std(0).clip(min=1e-5)
        )
    return stats


def save(out: Path, step: int, model: dict, weights: dict, stats: dict, state: tuple, fingerprint: str) -> None:
    """Replace complete snapshots atomically so a running evaluator can follow latest."""
    params = flatten_dict({"params": jax.device_get(weights)}, sep="/")
    payload = {
        **params,
        **stats,
        "config": json.dumps(model),
        "step": step,
        "fingerprint": fingerprint,
        "train_state": np.frombuffer(serialization.to_bytes(jax.device_get(state)), np.uint8),
    }
    temp = out / ".writing.npz"
    np.savez(temp, **payload)
    path = out / f"step-{step:07d}.npz"
    temp.replace(path)
    temp.symlink_to(path.name)
    temp.replace(out / "latest.npz")


def jitter_rgb(rgb: jax.Array, key: jax.Array) -> jax.Array:
    """Share lighting and colour changes across the frames of each observation."""
    draws = jax.random.uniform(key, (len(rgb), 1, 1, 1, 7), minval=-1, maxval=1)
    pixels = rgb.astype(jnp.float32)
    gray = pixels.mean(axis=-1, keepdims=True)
    saturated = pixels + 0.25 * draws[..., :1] * (pixels - gray)
    gain = (1 + 0.28 * draws[..., 1:2]) * (1 + 0.12 * draws[..., 2:5])
    changed = jnp.clip(saturated * gain + 15 * draws[..., 5:6], 0, 255)
    return jnp.where(draws[..., 6:] < -0.6, pixels, changed)


def train(args: argparse.Namespace) -> None:
    if args.color_jitter and not args.image_size:
        raise ValueError("Color jitter requires RGB observations")
    if not np.isfinite(args.state_noise) or args.state_noise < 0:
        raise ValueError("State noise must be finite and nonnegative")
    if args.stride < 1 or args.sample_stride < 1 or args.stride % args.sample_stride:
        raise ValueError("Native control stride must be a multiple of the stored frame stride")
    if min(args.batch_size, args.save_every, args.log_every, args.horizon) < 1 or args.lr <= 0:
        raise ValueError("Training parameters must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out / "latest.npz").exists() and not args.resume:
        raise FileExistsError("Existing training run, use --resume or a new output directory")
    data = Windows.read(
        args.dataset,
        args.policy,
        args.image_size,
        args.stride // args.sample_stride,
        args.horizon,
        command_history=args.command_history,
        sample_stride=args.sample_stride,
        world_actions=args.world_actions,
    )
    cfg = Config(
        policy=args.policy,
        dim=data.target.shape[-1] - (2 if args.policy == "dp" else 0),
        width=args.width,
        horizon=args.horizon,
        execute=args.execute,
        image_size=args.image_size,
        stride=args.stride,
        inference_steps=args.inference_steps,
        kl_weight=args.kl_weight,
        visual_plan=args.visual_plan or args.policy == "jepa",
        command_history=args.command_history,
        wrist_contrast=args.wrist_contrast,
        world_actions=args.world_actions,
    )
    n_episodes = len(data.episode_ends)
    train_count = args.train_episodes if args.train_episodes is not None else max(1, int(0.8 * n_episodes))
    if not 1 <= train_count <= n_episodes:
        raise ValueError(f"Expected 1..{n_episodes} training episodes")
    end = int(data.episode_ends[train_count - 1])
    total = len(data.obs)
    epoch_steps = (end + args.batch_size - 1) // args.batch_size
    steps = args.epochs * epoch_steps if args.epochs is not None else args.steps
    if steps < 1:
        raise ValueError("Specify at least one training step")
    stats = normalize(data, end, cfg.policy)
    if cfg.wrist_contrast:
        # A nearly fixed aperture in one dataset can differ by centimetres
        # between hands. Avoid making this a dominant feature after transfer.
        stats["obs_scale"][cfg.dim - 1] = max(stats["obs_scale"][cfg.dim - 1], 0.02)
    if cfg.command_history:
        # Suppress amplification of nearly constant quaternion components.
        for start in (0, cfg.dim):
            scale = stats["obs_scale"][start + 3 : start + 7]
            np.maximum(scale, 0.01, out=scale)
    obs = (data.obs - stats["obs_mean"]) / stats["obs_scale"]
    target = (data.target - stats["target_mean"]) / stats["target_scale"]
    digest = hashlib.sha256()
    endpoint = None
    if cfg.visual_plan:
        delta = np.repeat(data.endpoints, np.diff(np.r_[0, data.episode_ends]), axis=0) - data.obs[:, -1, :3]
        endpoint = delta / delta[:end].std(0).clip(min=0.01)
        digest.update(data.endpoints.tobytes())
    if cfg.policy == "jepa":
        # Future states are labels only. Use the current-observation training statistics.
        future = (data.future - stats["obs_mean"][:3]) / stats["obs_scale"][:3]
        endpoint = np.column_stack([endpoint, future])
        digest.update(data.future.tobytes())
    for array in (data.rgb, data.obs, data.frames, data.target, data.mask, data.episode_ends):
        digest.update(array.tobytes() if array.size == 0 else memoryview(np.ascontiguousarray(array)))
    run = {
        "model": asdict(cfg),
        "lr": args.lr,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "steps": steps,
        "train_episodes": train_count,
        "episodes": n_episodes,
        "train_windows": end,
        "validation_windows": total - end,
        "sample_stride": args.sample_stride,
        "data_sha256": digest.hexdigest(),
        "epoch_steps": epoch_steps,
    }
    # Preserve fingerprints for runs started before the optional image model.
    if not cfg.visual_plan:
        run["model"].pop("visual_plan")
    if not cfg.command_history:
        run["model"].pop("command_history")
    if not cfg.wrist_contrast:
        run["model"].pop("wrist_contrast")
    if not cfg.world_actions:
        run["model"].pop("world_actions")
    if args.color_jitter:
        run["color_jitter"] = True
    if args.state_noise:
        run["state_noise"] = args.state_noise
    fingerprint = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
    print(json.dumps({**run, "devices": str(jax.devices())}), flush=True)

    def batch(index: np.ndarray) -> tuple:
        auxiliary = None if endpoint is None else endpoint[index]
        return obs[index], data.rgb[data.frames[index]], target[index], data.mask[index], auxiliary

    key, init = jax.random.split(jax.random.PRNGKey(args.seed))
    state0, rgb0, target0, mask0, auxiliary0 = batch(np.array([0]))
    if cfg.policy == "act":
        weights = ACT(cfg).init({"params": init, "sample": key}, state0, rgb0, target0, mask0)
    elif cfg.policy == "jepa":
        weights = WristJEPA(cfg).init(init, state0, rgb0, auxiliary0[:, 3:], target0)
    else:
        weights = Diffusion(cfg).init(init, state0, rgb0, target0, jnp.zeros((1,)))
    warmup = min(2000, steps // 10)
    schedule = (
        optax.warmup_cosine_decay_schedule(args.lr / 10, args.lr, warmup, steps, end_value=args.lr / 20)
        if warmup
        else optax.constant_schedule(args.lr)
    )
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=1e-4))
    params = weights["params"]
    state = (params, optimizer.init(params), params, key)
    start = 0
    if args.resume:
        with np.load(args.out / "latest.npz", allow_pickle=False) as file:
            if fingerprint != file["fingerprint"].item():
                raise ValueError("Resume requires the original data, split, configuration and training budget")
            state = jax.device_put(serialization.from_bytes(state, file["train_state"].tobytes()))
            start = int(file["step"])
    else:
        (args.out / "config.json").write_text(json.dumps(run, indent=2) + "\n")

    @jax.jit
    def update(state: tuple, inputs: tuple, valid: jax.Array, step: jax.Array) -> tuple[tuple, jax.Array]:
        params, opt_state, ema, key = state
        key, subkey = jax.random.split(key)
        if args.color_jitter:
            subkey, image_key = jax.random.split(subkey)
            inputs = (inputs[0], jitter_rgb(inputs[1], image_key), *inputs[2:])
        if args.state_noise:
            # Preserve elapsed time. World-space plans also learn to recover
            # from a drifted previous position command.
            subkey, state_key = jax.random.split(subkey)
            count = cfg.dim + 3 if cfg.world_actions else cfg.dim
            measured = inputs[0][..., :count]
            noise = args.state_noise * jax.random.normal(state_key, measured.shape)
            inputs = (inputs[0].at[..., :count].add(noise), *inputs[1:])

        def objective(weights: dict) -> jax.Array:
            values = loss(weights, cfg, *inputs[:4], subkey, training=True, endpoint=inputs[4])
            return (values * valid).sum() / valid.sum()

        value, grad = jax.value_and_grad(objective)(params)
        changes, opt_state = optimizer.update(grad, opt_state, params)
        params = optax.apply_updates(params, changes)
        if cfg.policy in ("dp", "jepa"):
            decay = jnp.minimum(0.9999, 1 - (step + 1.0) ** -0.75)
            ema = jax.tree.map(lambda old, new: old * decay + new * (1 - decay), ema, params)
        else:
            ema = params
        return (params, opt_state, ema, key), value

    @jax.jit
    def validate(params: dict, inputs: tuple, key: jax.Array) -> jax.Array:
        return loss(params, cfg, *inputs[:4], key, training=False, endpoint=inputs[4])

    recent = []
    started = time.monotonic()
    for index in range(start, steps):
        epoch, within = divmod(index, epoch_steps)
        if index == start or within == 0:
            order = np.random.default_rng([args.seed, epoch]).permutation(end)
        ids = order[within * args.batch_size : (within + 1) * args.batch_size]
        valid = np.arange(args.batch_size) < len(ids)
        state, value = update(state, batch(np.resize(ids, args.batch_size)), valid, index)
        recent.append(value)
        step = index + 1
        checkpoint = step % args.save_every == 0 or step == steps
        if not checkpoint and step % args.log_every and step != start + 1:
            continue
        report = {
            "step": step,
            "epoch": epoch + (within + 1) / epoch_steps,
            "train_loss": float(np.mean(recent)),
            "seconds": time.monotonic() - started,
        }
        recent.clear()
        if checkpoint:
            if total > end:
                losses = []
                for i in range(end, total, args.batch_size):
                    ids = np.arange(i, min(total, i + args.batch_size))
                    val_key = jax.random.fold_in(jax.random.PRNGKey(args.seed), i)
                    scores = validate(state[2], batch(np.resize(ids, args.batch_size)), val_key)
                    losses.append(np.asarray(scores)[: len(ids)])
                report["validation_loss"] = float(np.concatenate(losses).mean())
        if not np.isfinite(list(report.values())).all():
            raise FloatingPointError(str(report))
        if checkpoint:
            save(args.out, step, run["model"], state[2], stats, state, fingerprint)
        print(json.dumps(report), flush=True)
        with (args.out / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(report) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", choices=("dp", "act", "jepa"), required=True)
    parser.add_argument("--visual-plan", action="store_true", help="Image DP with auxiliary endpoint supervision")
    parser.add_argument("--wrist-contrast", action="store_true", help="Use red contrast moments for wrist JEPA")
    parser.add_argument("--world-actions", action="store_true", help="JEPA with absolute commands and clock features")
    parser.add_argument("--color-jitter", action="store_true", help="Vary lighting and saturation during RGB training")
    parser.add_argument(
        "--command-history", action="store_true", help="Include elapsed time and the last command for DP or JEPA"
    )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, default=100)
    budget.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-episodes", type=int)
    parser.add_argument("--image-size", type=int, default=64, help="0 for proprioception only")
    parser.add_argument("--stride", type=int, default=6, help="Native simulation steps per policy step")
    parser.add_argument("--sample-stride", type=int, default=1, help="Native simulation steps per stored frame")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--execute", type=int, default=8)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--inference-steps", type=int, default=16)
    parser.add_argument("--kl-weight", type=float, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--state-noise", type=float, default=0, help="Training noise in normalized measured-state units"
    )
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--resume", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
