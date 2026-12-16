# SPDX-License-Identifier: Apache-2.0
"""A small INTACT-style direct policy on tracked positions and proprioception."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict

from .jepa import FRAMES, TASK, finish_chunk

FORMAT = "intact-v1"
ACT_LIMIT = 39_108


@dataclass(frozen=True)
class IntactConfig:
    latent: int = 4
    hidden: int = 12
    horizon: int = 4
    replan: int = 2
    depth: int = 3

    def __post_init__(self) -> None:
        if not all(type(v) is int for v in (self.latent, self.hidden, self.horizon, self.replan, self.depth)):
            raise ValueError("Dimensions must be integers")
        if (
            self.latent < 1
            or self.hidden < 3
            or self.depth < 1
            or not 1 <= self.replan <= self.horizon - 2 <= FRAMES - 2
        ):
            raise ValueError("Invalid INTACT dimensions or overlap")
        if self.training_params > ACT_LIMIT:
            raise ValueError("Model exceeds the deployed ACT parameter budget")

    @property
    def inference_params(self) -> int:
        d, h = self.latent, self.hidden
        # State and history projections, normalized layers, mean.
        return 5 * d + 7 * d + (4 * d + 3) * h + (self.depth - 1) * (h + 3) * h + (h + 1) * 4

    @property
    def training_params(self) -> int:
        # Also count the log standard deviation and action-conditioned predictor.
        return self.inference_params + (self.hidden + 1) * 4 + (self.latent + 4 * self.horizon + 1) * self.latent


class Actor(nn.Module):
    cfg: IntactConfig

    @nn.compact
    def __call__(
        self, z: jax.Array, intent: jax.Array, history: jax.Array, *, training: bool
    ) -> tuple[jax.Array, jax.Array | None]:
        # Query each time in a chunk with one shared network.
        slots = jnp.concatenate([z, intent, z * intent], axis=-1)[:, None]
        slots = jnp.broadcast_to(slots, (*history.shape[:2], slots.shape[-1]))
        x = jnp.concatenate([slots, history], axis=-1)
        for _ in range(self.cfg.depth):
            x = nn.gelu(nn.LayerNorm()(nn.Dense(self.cfg.hidden)(x)))
        mean = nn.Dense(4, name="mean")(x)
        if training:
            return mean, nn.Dense(4, name="log_std")(x).clip(-5, 2)
        return mean, None


def intent_pair(z: jax.Array, future: jax.Array, goal: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Only the goal endpoint is detached. Both branches update the current encoder."""
    return future - z, jax.lax.stop_gradient(goal) - z


class Intact(nn.Module):
    cfg: IntactConfig

    def setup(self) -> None:
        self.encoder = nn.Dense(self.cfg.latent)
        self.history = nn.Dense(self.cfg.latent)
        self.actor = Actor(self.cfg)
        self.predictor = nn.Dense(self.cfg.latent)

    def context(self, previous: jax.Array, t: jax.Array) -> jax.Array:
        offsets = jnp.arange(self.cfg.horizon)
        clock = 2 * jnp.minimum((t[:, None] + offsets) / (FRAMES - 1), 1) - 1
        lead = jnp.broadcast_to(offsets / (self.cfg.horizon - 1), clock.shape)
        prev = jnp.broadcast_to(previous[:, None], (*clock.shape, 4))
        return self.history(jnp.concatenate([prev, clock[..., None], lead[..., None]], -1))

    def __call__(self, state: jax.Array, goal: jax.Array, previous: jax.Array, t: jax.Array) -> jax.Array:
        z = self.encoder(state)
        intent = self.encoder(goal) - z
        return self.actor(z, intent, self.context(previous, t), training=False)[0]

    def both(
        self,
        state: jax.Array,
        goal: jax.Array,
        previous: jax.Array,
        t: jax.Array,
        future: jax.Array,
        actions: jax.Array,
    ) -> tuple:
        z, later, target = self.encoder(state), self.encoder(future), self.encoder(goal)
        physical, desired = intent_pair(z, later, target)
        history = self.context(previous, t)
        local = self.actor(z, physical, history, training=True)
        direct = self.actor(z, desired, history, training=True)
        predicted = z + self.predictor(jnp.concatenate([z, actions.reshape(len(z), -1)], -1))
        return local, direct, z, later, predicted


def deployment(params: dict, cfg: IntactConfig) -> dict:
    """Drop the two training-only outputs and check the actual tensor counts."""
    flat = flatten_dict(params, sep="/")
    exported = {"w/" + k: v for k, v in flat.items() if not k.startswith(("predictor/", "actor/log_std/"))}
    if (
        sum(v.size for v in flat.values()) != cfg.training_params
        or sum(v.size for v in exported.values()) != cfg.inference_params
    ):
        raise ValueError("Unexpected INTACT parameter count")
    return exported


class IntactMotion:
    """Direct action means using the calibrated wrist goal and live measurements."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            if len(set(data.files)) != len(data.files):
                raise ValueError("Duplicate INTACT arrays")
            for key in ("duration", "step", "terminal_frames", "training_params", "inference_params"):
                if key not in data or data[key].ndim or data[key].dtype.kind not in "iu":
                    raise ValueError(f"Invalid integer field {key}")
            if data["policy"].item() != FORMAT or data["task"].item() != TASK:
                raise ValueError("Unsupported INTACT checkpoint")
            self.config = IntactConfig(**json.loads(data["config"].item()))
            self.duration, self.step = int(data["duration"]), int(data["step"])
            self.terminal_frames = int(data["terminal_frames"])
            if not 0 <= self.terminal_frames < FRAMES or min(self.step, self.duration) < 1:
                raise ValueError("Invalid endpoint window, duration or step")
            self.mean, self.scale = data["mean"], data["scale"]
            self.center, self.std = data["center"], data["std"]
            if (
                data["training_params"].item() != self.config.training_params
                or data["inference_params"].item() != self.config.inference_params
            ):
                raise ValueError("Incorrect parameter counts")
            weights = {k[2:]: data[k] for k in data.files if k.startswith("w/")}
        for values in (self.mean, self.scale, self.center, self.std):
            if values.shape != (4,) or not np.isfinite(values).all():
                raise ValueError("Invalid INTACT statistics")
        if np.any(self.scale <= 0) or np.any(self.std <= 0):
            raise ValueError("Invalid normalization")
        model = Intact(self.config)
        x = jax.ShapeDtypeStruct((1, 4), jnp.float32)
        template = jax.eval_shape(model.init, jax.random.PRNGKey(0), x, x, x, jnp.zeros(1, jnp.int32))
        expected = flatten_dict(template["params"], sep="/")
        if weights.keys() != expected.keys() or any(
            v.shape != expected[k].shape or v.dtype != np.float32 or not np.isfinite(v).all()
            for k, v in weights.items()
        ):
            raise ValueError("Invalid INTACT weights")
        self.weights = jax.device_put(unflatten_dict(weights, sep="/"))
        self.predict = jax.jit(lambda p, *xs: model.apply({"params": p}, *xs))

    def chunk(
        self, index: int, state: np.ndarray, image: np.ndarray, goal: np.ndarray, previous: np.ndarray
    ) -> np.ndarray:
        del image  # The wrist tracker has already converted the frame to a spatial goal.
        inputs = (
            (state - self.center) / self.std,
            (np.r_[goal, 0.0] - self.center) / self.std,
            (previous - self.mean) / self.scale,
        )
        batch = [x[None].astype(np.float32) for x in inputs]
        result = np.asarray(self.predict(self.weights, *batch, np.array([index], np.int32))[0]) * self.scale + self.mean
        return finish_chunk(result, index, self.terminal_frames)
