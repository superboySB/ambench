# SPDX-License-Identifier: Apache-2.0
"""Scene-conditioned JEPA for actions represented in a learned temporal basis."""

from __future__ import annotations

import json
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from ambench_jax import PROFILES
from flax.traverse_util import flatten_dict

from .intact import ACT_LIMIT
from .jepa_losses import sigreg

RANK = 12
SAMPLES = 12
LATENT = 16
FORMAT = "scene-jepa-v1"


class SceneJEPA(nn.Module):
    """Use the same action decoder for visual intent and observed physical motion."""

    @nn.compact
    def __call__(
        self, scene: jax.Array, initial: jax.Array, future: jax.Array, action: jax.Array
    ) -> tuple[jax.Array, ...]:
        encoder = nn.Dense(LATENT, name="encoder")
        z = encoder(initial)
        later = encoder(future)
        visual = nn.Dense(LATENT, name="visual")(scene)
        actor = nn.Dense(RANK, name="actor")

        def decode(intent: jax.Array) -> jax.Array:
            return actor(jnp.concatenate([z, intent, z * intent], axis=-1))

        physical = decode(later - z)
        direct = decode(visual - z)
        predicted = z + nn.Dense(LATENT, name="predictor")(jnp.concatenate([z, action], -1))
        return direct, physical, predicted, visual, later


def objective(params: dict, batch: tuple, key: jax.Array) -> jax.Array:
    """Fit action coordinates and predict the teacher's future state embedding."""
    direct, physical, predicted, visual, later = SceneJEPA().apply({"params": params}, *batch)
    target = batch[-1]
    detached = jax.lax.stop_gradient(later)
    reconstruction = jnp.mean((direct - target) ** 2) + 0.1 * jnp.mean((physical - target) ** 2)
    prediction = jnp.mean((predicted - detached) ** 2) + jnp.mean((visual - detached) ** 2)
    return reconstruction + 0.03 * prediction + 0.001 * sigreg(later, key, num_proj=8, knots=9)


def export(params: dict) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in flatten_dict(params, sep="/").items() if not k.startswith("predictor/")}


def coefficients(weights: dict, features: np.ndarray, initial: np.ndarray) -> np.ndarray:
    """The direct branch needs neither a JAX compilation nor any future observations."""

    def linear(name: str, x: np.ndarray) -> np.ndarray:
        return x @ weights[name + "/kernel"] + weights[name + "/bias"]

    x = (features - weights["center"]) / weights["scale"]
    pose = np.tile((initial[:3] - weights["origin"]) / weights["radius"], SAMPLES)
    z = linear("encoder", pose)
    intent = linear("visual", x) - z
    return linear("actor", np.concatenate([z, intent, z * intent], axis=-1))


def plan(weights: dict, features: np.ndarray, initial: np.ndarray) -> np.ndarray:
    """Reconstruct 120 Hz absolute commands and hold the last one after the plan ends."""
    scores = coefficients(weights, features, initial)
    knots = np.tensordot(np.r_[1.0, scores], weights["basis"], axes=1)
    times = weights["times"]
    ticks = np.arange(int(times[-1]) + 1)
    actions = np.column_stack([np.interp(ticks, times, col) for col in knots.T])
    norm = np.linalg.norm(actions[:, 3:7], axis=1, keepdims=True)
    if not np.isfinite(actions).all() or np.min(norm) < 1e-6:
        raise ValueError("Invalid action plan")
    actions[:, 3:7] /= norm
    actions[:, -1] = np.clip(actions[:, -1], -1, 1)
    return actions


def calibrate(actions: np.ndarray, speed: float, depth: float, extra: int) -> np.ndarray:
    """Apply global timing, world X offset in metres and terminal travel in ticks."""
    if not 0.9 <= speed <= 1.1 or not -0.05 <= depth <= 0.05 or type(extra) is not int or not 0 <= extra <= 60:
        raise ValueError("Invalid trajectory calibration")
    if speed == 1 and not depth and not extra:
        return actions
    ticks = np.arange(len(actions))
    query = np.arange(0, len(actions), speed)
    result = np.column_stack([np.interp(query, ticks, col) for col in actions.T])
    result[:, 0] += depth * np.minimum(query / 300, 1.0)
    if extra:
        width = min(18, len(result) - 1)
        velocity = (result[-1] - result[-1 - width]) / width
        delta = velocity * np.arange(1, extra + 1)[:, None]
        delta *= np.minimum(1.0, 0.07 / np.maximum(1e-12, np.linalg.norm(delta[:, :3], axis=1, keepdims=True)))
        result = np.vstack((result, result[-1] + delta))
    norm = np.linalg.norm(result[:, 3:7], axis=1, keepdims=True)
    if np.min(norm) < 1e-6 or not np.isfinite(result).all():
        raise ValueError("Invalid calibrated trajectory")
    result[:, 3:7] /= norm
    result[:, -1] = np.clip(result[:, -1], -1, 1)
    return result


class ScenePolicy:
    """A single visual plan per reset. Feedback is provided by the low-level controller."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as record:
            self.metadata = json.loads(record["metadata"].item())
            self.weights = {k: record[k] for k in record.files if k != "metadata"}
        if self.metadata["format"] != FORMAT:
            raise ValueError("Expected a scene JEPA checkpoint")
        profile = PROFILES.get(self.metadata["task_id"])
        w = self.weights
        if profile is None or not {"times", "center"} <= w.keys():
            raise ValueError("Unknown task or incomplete scene JEPA checkpoint")
        dim = 12 if profile.base_joint else 8
        points = w["center"].size
        size = w["times"].size
        fixed = dict(
            center=(points,), scale=(points,), origin=(3,), radius=(3,), times=(size,), basis=(RANK + 1, size, dim)
        )
        shapes = fixed | {
            "encoder/kernel": (3 * SAMPLES, LATENT),
            "encoder/bias": (LATENT,),
            "visual/kernel": (points, LATENT),
            "visual/bias": (LATENT,),
            "actor/kernel": (3 * LATENT, RANK),
            "actor/bias": (RANK,),
        }
        if {k: v.shape for k, v in w.items()} != shapes or not all(np.isfinite(v).all() for v in w.values()):
            raise ValueError("Invalid scene JEPA weights")
        count = sum(v.size for v in w.values())
        training = count + (LATENT + RANK + 1) * LATENT
        if (
            count != self.metadata["deployed"]
            or training != self.metadata["training"]
            or training > ACT_LIMIT
            or self.metadata["fixed"] != sum(w[k].size for k in fixed)
        ):
            raise ValueError("Invalid scene JEPA parameter count")
        if points == 0 or np.any(w["scale"] <= 0) or np.any(w["radius"] <= 0):
            raise ValueError("Invalid scene JEPA normalization")
        times = w["times"]
        if (
            times.dtype.kind not in "iu"
            or times.ndim != 1
            or len(times) < 2
            or times[0] != 0
            or times[-1] >= 7200
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError("Invalid knot times")

    def start(self, task_id: str, features: np.ndarray, initial: np.ndarray) -> None:
        if task_id != self.metadata["task_id"] or features.shape != self.weights["center"].shape:
            raise ValueError("Scene checkpoint and environment do not match")
        if initial.shape != (self.weights["basis"].shape[-1],) or not np.isfinite(initial).all():
            raise ValueError("Incompatible initial state")
        if not features.any():
            # No valid measurement. Hold the starting pose instead of extrapolating from zeros.
            self.actions = initial[None].copy()
            self.actions[0, -1] = 1.0
        else:
            base = plan(self.weights, features, initial)
            self.actions = calibrate(base, **self.metadata["calibration"]) if "calibration" in self.metadata else base

    def command(self, tick: int) -> np.ndarray:
        return self.actions[min(tick, len(self.actions) - 1)].copy()
