# SPDX-License-Identifier: Apache-2.0
"""Visual, displacement-conditioned JEPA and action chunks for UAQuad PressButton."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import unflatten_dict

from .models import ACT
from .trajectory import CONFIG, encode

TASK = "PressButton-Am-UAQuad-Abs-PID-Direct-v0"
FORMAT = "jepa-act-v1"
FRAMES = CONFIG.horizon
SIZE = 32


@dataclass(frozen=True)
class JepaConfig:
    width: int = 48
    horizon: int = 16
    channels: int = 4
    lookahead: int = 8
    replan: int = 4
    rgb: bool = True

    def __post_init__(self) -> None:
        if self.width < 16 or self.width % 8 or self.channels != 4:
            raise ValueError("Invalid transformer width or command dimension")
        if not 1 <= self.replan <= self.horizon - 2 or not 1 <= self.lookahead <= self.horizon:
            raise ValueError("Invalid chunk overlap or prediction horizon")


def wrist(rgb: np.ndarray) -> np.ndarray:
    """Area reduction for both 64 px recorded and 192 px live frames."""
    side = rgb.shape[-2]
    if rgb.dtype != np.uint8 or rgb.shape[-3:] != (side, side, 3) or not side or side % SIZE:
        raise ValueError("Expected uint8 square RGB with side divisible by 32")
    ratio = side // SIZE
    tiles = rgb.reshape(*rgb.shape[:-3], SIZE, ratio, SIZE, ratio, 3)
    return tiles.mean(axis=(-4, -2), dtype=np.float32).round().astype(np.uint8)


def demonstrations(root: Path) -> tuple[dict[str, np.ndarray], str]:
    """Read native episodes without crossing resets or loading all raw frames at once."""
    examples = []
    seeds = set()
    for path in sorted(root.glob("*.npz")):
        with np.load(path, allow_pickle=False) as record:
            success, sample_seed = record["success"], record["seed"]
            if (
                record["task_id"].item() != TASK
                or success.shape
                or success.dtype.kind != "b"
                or not success.item()
                or record["fps"].item() != 120
            ):
                raise ValueError(f"Need successful 120 Hz {TASK} episodes: {path}")
            if sample_seed.shape or sample_seed.dtype.kind not in "iu" or sample_seed.item() < 0:
                raise ValueError(f"Invalid episode seed in {path}")
            seed = int(sample_seed)
            if seed in seeds:
                raise ValueError(f"Duplicate episode seed {seed}")
            seeds.add(seed)
            action, obs, rgb = record["action"], record["state"], record["rgb"]
            if obs.shape != action.shape or not np.isfinite(obs).all() or len(action) != len(rgb):
                raise ValueError(f"Inconsistent episode: {path}")
            displacement, motion = encode(action)
            idx = np.linspace(0, len(obs) - 1, FRAMES).round().astype(int)
            state = np.column_stack([obs[idx, :3] - obs[0, :3], obs[idx, -1]])
            examples.append((state, wrist(rgb[idx]), displacement, motion, len(obs), seed))
    if not examples:
        raise ValueError(f"No native demonstrations in {root}")
    names = ("state", "rgb", "goal", "motion", "duration", "seed")
    arrays = {name: np.stack(values) for name, values in zip(names, zip(*examples))}
    digest = hashlib.sha256()
    for key, value in arrays.items():
        if value.dtype.kind == "f":
            arrays[key] = value.astype(np.float32)
        digest.update(arrays[key].tobytes())
    return arrays, digest.hexdigest()


class Encoder(nn.Module):
    cfg: JepaConfig

    @nn.compact
    def __call__(self, state: jax.Array, image: jax.Array) -> jax.Array:
        features = [state]
        if self.cfg.rgb:
            # Preserve tiny targets with full-resolution spatial attention.
            x = nn.silu(nn.Dense(12)(image.reshape(len(state), -1, 3).astype(jnp.float32) / 127.5 - 1))
            weights = nn.softmax(8 * nn.Dense(6)(x), axis=1)
            grid = jnp.linspace(-1, 1, SIZE)
            y, x = jnp.meshgrid(grid, grid, indexing="ij")
            coords = jnp.stack((x, y, x**2, y**2), axis=-1).reshape(-1, 4)
            moments = jnp.einsum("bnc,nd->bcd", weights, coords)
            area = -jnp.log(jnp.sum(weights**2, axis=1) * SIZE**2)
            features.extend((moments.reshape(len(state), -1) * 3, area))
        h = nn.gelu(nn.Dense(2 * self.cfg.width)(jnp.concatenate(features, -1)))
        return nn.LayerNorm()(nn.Dense(self.cfg.width)(h))


class Intent(nn.Module):
    """Use the tracked spatial displacement as a signed, three-axis command."""

    width: int

    @nn.compact
    def __call__(self, z: jax.Array, goal: jax.Array, phase: jax.Array) -> jax.Array:
        # Keep goal polarity out of the matrix so reversing the command
        # reverses its tangent. Phase is known from the local controller clock.
        features = jnp.concatenate([jax.lax.stop_gradient(z), jnp.abs(goal), phase], -1)
        hidden = nn.gelu(nn.Dense(2 * self.width)(features))
        basis = nn.Dense(3 * self.width)(hidden).reshape(len(z), self.width, 3)
        return jnp.einsum("bkd,bd->bk", basis, goal)


class JepaACT(nn.Module):
    cfg: JepaConfig

    def setup(self) -> None:
        self.encoder = Encoder(self.cfg)
        self.intent = Intent(self.cfg.width)
        self.previous = nn.Dense(self.cfg.width)
        self.actor = ACT(self.cfg)
        self.predictor = nn.Sequential([nn.Dense(2 * self.cfg.width), nn.gelu, nn.Dense(self.cfg.width)])

    def __call__(
        self,
        state: jax.Array,
        image: jax.Array,
        goal: jax.Array,
        phase: jax.Array,
        previous: jax.Array,
        actions: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        z = self.encoder(state, image)
        m = self.intent(z, goal, phase)
        history = self.previous(jnp.concatenate([previous, phase], -1))
        slots = jnp.stack([z, m, z * m, history], axis=1)
        keep = None if actions is None else jnp.ones(actions.shape[:2], dtype=bool)
        plan, kl = self.actor(slots, jnp.empty((len(z), 0)), actions, keep)
        return plan, kl, z, m

    def transition(self, z: jax.Array, actions: jax.Array) -> jax.Array:
        prefix = actions[:, : self.cfg.lookahead].reshape(len(z), -1)
        return z + self.predictor(jnp.concatenate([z, prefix], -1))

    def project(self, state: jax.Array, image: jax.Array) -> jax.Array:
        return self.encoder(state, image)

    def initialize(self, *inputs: jax.Array) -> None:
        _, _, z, _ = self(*inputs)
        self.transition(z, inputs[-1])


def finish_chunk(result: np.ndarray, index: int, terminal_frames: int) -> np.ndarray:
    """Constrain the end of a 64-frame path relative to the live visual estimate."""
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite motion plan")
    if terminal_frames:
        remaining = FRAMES - 1 - index - np.arange(len(result))
        u = np.clip(1 - remaining / terminal_frames, 0, 1)
        weight = (u**2 * (3 - 2 * u))[:, None]
        result[:, :3] += weight * (np.array([1, 0, 0]) - result[:, :3])
    result[:, -1] = result[:, -1].clip(-1, 1)
    return result


class JepaMotion:
    """Causal high-level policy. No target states, future frames or teacher actions."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            if data["policy"].item() != FORMAT or data["task"].item() != TASK:
                raise ValueError("Unsupported JEPA checkpoint")
            self.config = JepaConfig(**json.loads(data["config"].item()))
            self.duration = int(data["duration"])
            self.step = int(data["step"])
            self.terminal_frames = int(data["terminal_frames"]) if "terminal_frames" in data else 0
            if not 0 <= self.terminal_frames <= self.config.horizon:
                raise ValueError("Invalid endpoint blending length")
            self.mean, self.scale = data["mean"], data["scale"]
            self.center, self.std = data["center"], data["std"]
            weights = {k[2:]: data[k] for k in data.files if k.startswith("w/")}
        for values in (self.mean, self.scale, self.center, self.std):
            if values.shape != (4,) or not np.isfinite(values).all():
                raise ValueError("Invalid JEPA statistics")
        if self.duration <= 0 or np.any(self.scale <= 0) or np.any(self.std <= 0):
            raise ValueError("Invalid JEPA normalization or duration")
        self.weights = jax.device_put(unflatten_dict(weights, sep="/"))
        model = JepaACT(self.config)
        self.predict = jax.jit(lambda p, *xs: model.apply({"params": p}, *xs)[0])

    def chunk(
        self, index: int, state: np.ndarray, image: np.ndarray, goal: np.ndarray, previous: np.ndarray
    ) -> np.ndarray:
        inputs = (
            (state - self.center) / self.std,
            wrist(image),
            goal,
            np.array([index / (FRAMES - 1)]),
            (previous - self.mean) / self.scale,
        )
        batch = [x[None].astype(np.float32) for x in inputs]
        result = np.asarray(self.predict(self.weights, *batch)[0]) * self.scale + self.mean
        return finish_chunk(result, index, self.terminal_frames)
