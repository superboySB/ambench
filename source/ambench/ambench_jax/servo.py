"""Differentiable closed-loop visual servo training for UAQuad PressButton.

A 10 Hz high-level policy emits a velocity for the 120 Hz pose interface and a
bounded acceleration correction for the low-level controller. The training
plant approximates the controlled tool response. Evaluation uses only wrist RGB
and proprioception, with native MuJoCo dynamics, articulation and contact.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

Params = dict[str, jax.Array]


def initialize(key: jax.Array) -> Params:
    params = {}
    for i, (n, m) in enumerate(((9, 48), (48, 48), (48, 6))):
        key, sub = jax.random.split(key)
        params[f"w{i}"] = jax.random.normal(sub, (n, m)) * (0.12 if i == 2 else 1.0) / n**0.5
        params[f"b{i}"] = jnp.zeros(m)
    return params


def control(params: Params, relative: jax.Array, tracking: jax.Array, speed: jax.Array) -> tuple[jax.Array, jax.Array]:
    features = jnp.concatenate((relative * jnp.array([1.0, 4.0, 4.0]), 5 * tracking, 2 * speed), axis=-1)
    for i in range(3):
        features = jnp.tanh(features @ params[f"w{i}"] + params[f"b{i}"])
    return features[..., :3] * jnp.array([0.38, 0.24, 0.24]), features[..., 3:] * 0.25


def rollout(params: Params, key: jax.Array, batch: int) -> tuple[jax.Array, jax.Array]:
    """Backpropagate through sampled tool dynamics, observation error and both controls."""
    key, noise_key = jax.random.split(key)
    scene = jax.random.uniform(key, (batch, 8), minval=-1, maxval=1)
    noise = jax.random.normal(noise_key, (80, batch, 3))
    target = jnp.array([1.935, 0.0, 1.0]) + scene[:, :3] * jnp.array([0.25, 0.5, 0.30])
    start = jnp.array([0.3516, 0, 0.7425]) + scene[:, 3:6] * 0.04
    gain = 1.0 + 0.20 * scene[:, 6:7]
    depth_error = scene[:, 7:8] * 0.18
    zero = jnp.zeros_like(start)

    def advance(state: tuple, observation_noise: jax.Array) -> tuple:
        pos, vel, cmd, previous = state
        dx = jnp.maximum(target[:, :1] - pos[:, :1], 0.0)
        # Perspective error falls as the camera approaches the fixture.
        scale = 1.0 + depth_error * jnp.minimum(1.0, dx)
        detected = pos + (target - pos) * scale + observation_noise * (0.0015 + 0.002 * dx)
        velocity, residual = control(params, detected - cmd, pos - cmd, previous)
        for _ in range(4):
            cmd = cmd + 0.025 * velocity
            acceleration = gain * (34 * (cmd - pos) + 11 * (velocity - vel)) + residual
            vel = vel + 0.025 * acceleration
            pos = pos + 0.025 * vel
        error = pos - target
        lateral = jnp.sum(error[:, 1:] ** 2, -1)
        loss = (
            (error[:, 0] - 0.028) ** 2
            + 22 * lateral
            + 0.08 * jnp.sum(velocity**2, -1)
            + 1.8 * jnp.sum((velocity - previous) ** 2, -1)
            + 0.025 * jnp.sum(residual**2, -1)
        )
        return (pos, vel, cmd, velocity), loss.mean()

    (pos, _, _, _), losses = jax.lax.scan(advance, (start, zero, start, zero), noise)
    error = pos - target
    terminal = (error[:, 0] - 0.028) ** 2 + 10 * jnp.sum(error[:, 1:] ** 2, -1)
    return losses.mean() + terminal.mean(), jnp.sqrt(jnp.mean(error[:, 1:] ** 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batch, args.steps) < 1:
        parser.error("Positive steps and batch required")
    args.out.mkdir(exist_ok=False, parents=True)
    params = initialize(jax.random.PRNGKey(args.seed))
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(0.002, args.steps, 0.05)))
    state = tx.init(params)

    @jax.jit
    def update(params: Params, state: tuple, key: jax.Array) -> tuple:
        (loss, _), grads = jax.value_and_grad(rollout, has_aux=True)(params, key, args.batch)
        updates, state = tx.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss

    validate = jax.jit(lambda p: rollout(p, jax.random.PRNGKey(98127), 1024))
    print(jax.devices(), args)
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        key = jax.random.fold_in(jax.random.PRNGKey(args.seed + 1), step)
        params, state, loss = update(params, state, key)
        if step == 1 or step % 500 == 0 or step == args.steps:
            val, rmse = validate(params)
            if not np.isfinite([loss, val, rmse]).all():
                raise FloatingPointError(step)
            report = dict(
                step=step,
                loss=float(loss),
                validation=float(val),
                lateral_rmse_mm=float(rmse) * 1000,
                seconds=time.monotonic() - start,
            )
            print(json.dumps(report), flush=True)
            with (args.out / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(report) + "\n")
            np.savez(
                args.out / f"servo-{step}.npz", **jax.device_get(params), step=step, seed=args.seed, batch=args.batch
            )


if __name__ == "__main__":
    main()
