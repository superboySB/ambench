# SPDX-License-Identifier: Apache-2.0
"""Flax policies conditioned on proprioception and optional wrist-camera RGB."""

from __future__ import annotations

from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from .jepa_losses import sigreg

Array = jax.Array


@dataclass(frozen=True)
class Config:
    policy: str
    dim: int
    width: int = 64
    horizon: int = 16
    execute: int = 8
    stride: int = 6
    image_size: int = 64
    diffusion_steps: int = 50
    inference_steps: int = 16
    kl_weight: float = 10.0
    visual_plan: bool = False
    command_history: bool = False
    wrist_contrast: bool = False
    world_actions: bool = False

    def __post_init__(self) -> None:
        if self.policy not in ("act", "dp", "jepa") or self.dim not in (8, 12):
            raise ValueError("Expected act, dp or jepa with 8D EE or 12D BaseJoint trajectories")
        if self.stride < 1 or not 0 < self.execute <= self.horizon or self.width < 16 or self.width % 8:
            raise ValueError("Invalid stride, execution length, horizon or width (multiple of 8 required)")
        if self.policy == "dp" and (self.horizon % 4 or not 0 < self.inference_steps <= self.diffusion_steps):
            raise ValueError("DP requires horizon divisible by 4 and valid DDIM steps")
        if self.image_size and self.image_size < 16:
            raise ValueError("Set image size to 0 for state only, or at least 16 for RGB")
        if (self.visual_plan or self.policy == "jepa") and (self.policy == "act" or not self.image_size):
            raise ValueError("Visual planning requires DP or JEPA with wrist images")
        if self.command_history and self.policy == "act":
            raise ValueError("Command history requires DP or JEPA")
        if self.wrist_contrast and self.policy != "jepa":
            raise ValueError("Red contrast moments require wrist JEPA")
        if self.world_actions and (self.policy != "jepa" or not self.command_history):
            raise ValueError("World action chunks require JEPA with command history")

    @property
    def channels(self) -> int:
        return self.dim + 2 if self.policy == "dp" else self.dim


class Condition(nn.Module):
    width: int

    @nn.compact
    def __call__(self, state: Array, rgb: Array) -> Array:
        batch, history = state.shape[:2]
        features = [state.reshape(batch, -1)]
        if rgb.ndim == 5:
            x = rgb.reshape(batch * history, *rgb.shape[2:]).astype(jnp.float32) / 127.5 - 1
            for filters in (16, 32, self.width):
                x = nn.silu(nn.Conv(filters, (3, 3), strides=(2, 2))(x))
            # Keep spatial information when a target moves relative to the camera.
            ygrid, xgrid = jnp.meshgrid(jnp.linspace(-1, 1, x.shape[1]), jnp.linspace(-1, 1, x.shape[2]), indexing="ij")
            grid = jnp.stack((xgrid, ygrid), axis=-1).reshape(-1, 2)
            logits = x.reshape(batch * history, -1, self.width)
            coords = jnp.einsum("bnc,nd->bcd", nn.softmax(logits, axis=1), grid)
            features.extend((coords.reshape(batch, -1), logits.mean(1).reshape(batch, -1)))
        return nn.silu(nn.Dense(self.width * 2)(jnp.concatenate(features, axis=-1)))


class VisualPlan(nn.Module):
    """Learn image moments and an auxiliary endpoint from RGB and pose alone."""

    width: int
    contrast: bool = False

    @nn.compact
    def __call__(self, state: Array, rgb: Array) -> Array:
        batch, history, height, width, _ = rgb.shape
        pixels = rgb.reshape(batch * history, -1, 3).astype(jnp.float32)
        if self.contrast:
            # Red markers can be only a few pixels wide. Reject orange tool
            # surfaces by penalizing unequal green and blue channels.
            red, green, blue = jnp.split(pixels, 3, -1)
            excess = red - jnp.maximum(green, blue) - 2 * jnp.abs(green - blue)
            saliency = ((excess - 6) / 40).clip(0, 1) * ((red - 120) / 60).clip(0, 1)
            attention = saliency / jnp.maximum(1.0, saliency.sum(1, keepdims=True))
        else:
            # Keep tiny objects visible. Soft attention at input resolution avoids
            # aliasing from strided convolutions and needs no camera calibration.
            features = nn.silu(nn.Dense(16)(pixels / 127.5 - 1))
            attention = nn.softmax(8 * nn.Dense(8)(features), axis=1)
        y, x = jnp.meshgrid(jnp.linspace(-1, 1, height), jnp.linspace(-1, 1, width), indexing="ij")
        grid = jnp.stack([x, y, x**2, y**2], axis=-1).reshape(-1, 4)
        moments = jnp.einsum("bnc,nd->bcd", attention, grid)
        area = jnp.log1p(saliency.sum(1)) if self.contrast else -jnp.log(jnp.sum(attention**2, axis=1))
        image = jnp.concatenate([moments.reshape(batch, -1) * 5, area.reshape(batch, -1)], axis=-1)
        inputs = jnp.concatenate([state.clip(-4, 4).reshape(batch, -1), image], axis=-1)
        hidden = nn.silu(nn.Dense(2 * self.width)(inputs))
        hidden = nn.silu(nn.Dense(2 * self.width)(hidden))
        displacement = nn.Dense(3)(hidden)
        return jnp.concatenate([displacement, hidden], axis=-1)


class WristJEPA(nn.Module):
    """Use paired wrist images to predict the intent of a shared chunk actor."""

    cfg: Config

    def setup(self) -> None:
        width = self.cfg.width
        latent = width // 8
        self.visual = VisualPlan(width // 2, contrast=self.cfg.wrist_contrast)
        self.encoder = nn.Dense(latent)
        self.history = nn.Dense(latent)
        self.goal = nn.Dense(3)
        self.actor = nn.Sequential(
            [layer for _ in range(3) for layer in (nn.Dense(width), nn.LayerNorm(), nn.gelu)]
            + [nn.Dense(self.cfg.horizon * self.cfg.channels)]
        )
        self.predictor = nn.Dense(latent)

    def plan(self, z: Array, intent: Array, history: Array) -> Array:
        slots = jnp.concatenate([z, intent, z * intent, history], -1)
        return self.actor(slots).reshape(len(z), self.cfg.horizon, self.cfg.channels)

    def __call__(
        self, obs: Array, rgb: Array, future: Array | None = None, actions: Array | None = None
    ) -> tuple[Array, ...]:
        if (future is None) != (actions is None):
            raise ValueError("Training requires both future positions and action chunks")
        context = self.visual(obs, rgb)
        xyz = obs[:, -1, :3]
        z = self.encoder(xyz)
        features = [obs.reshape(len(obs), -1).clip(-4, 4), context]
        if self.cfg.world_actions:
            phase = obs[:, -1, -1:] * jnp.array([1.0, 2.0, 4.0, 8.0]) * jnp.pi
            features.extend([jnp.sin(phase), jnp.cos(phase)])
        history = self.history(jnp.concatenate(features, -1))
        goal = xyz + self.goal(context)
        intent = jax.lax.stop_gradient(self.encoder(goal)) - z
        direct = self.plan(z, intent, history)
        if future is None:
            return (direct,)
        later = self.encoder(future)
        physical = self.plan(z, later - z, history)
        predicted = z + self.predictor(jnp.concatenate([z, actions.reshape(len(z), -1)], -1))
        return direct, physical, context[:, :3], goal, z, later, predicted


class AttentionBlock(nn.Module):
    width: int

    @nn.compact
    def __call__(self, x: Array, memory: Array | None = None, mask: Array | None = None) -> Array:
        x = x + nn.MultiHeadDotProductAttention(num_heads=4)(nn.LayerNorm()(x), mask=mask)
        if memory is not None:
            x = x + nn.MultiHeadDotProductAttention(num_heads=4)(nn.LayerNorm()(x), memory)
        return x + nn.Dense(self.width)(nn.gelu(nn.Dense(self.width * 4)(nn.LayerNorm()(x))))


class ACT(nn.Module):
    """Conditional VAE with a transformer encoder and learned action queries."""

    cfg: Config

    @nn.compact
    def __call__(
        self, obs: Array, rgb: Array, action: Array | None = None, mask: Array | None = None
    ) -> tuple[Array, Array]:
        cfg = self.cfg
        batch, width = len(obs), cfg.width
        cond = Condition(width)(obs, rgb)
        latent = jnp.zeros((batch, width // 2))
        kl = jnp.zeros((batch,))
        if action is not None:
            tokens = jnp.concatenate((nn.Dense(width)(cond)[:, None], nn.Dense(width)(action)), axis=1)
            tokens += self.param("position", nn.initializers.normal(0.02), (1, cfg.horizon + 1, width))
            keep = jnp.concatenate((jnp.ones((batch, 1), dtype=bool), mask), axis=1)
            encoded = AttentionBlock(width)(tokens, mask=keep[:, None, None, :])
            mean, logvar = jnp.split(nn.Dense(width)(encoded[:, 0]), 2, axis=-1)
            logvar = logvar.clip(-10, 10)
            latent = mean + jnp.exp(logvar / 2) * jax.random.normal(self.make_rng("sample"), mean.shape)
            kl = 0.5 * (mean**2 + jnp.exp(logvar) - 1 - logvar).sum(-1)
        # Names stay fixed when the posterior encoder is absent at inference.
        memory = jnp.stack((nn.Dense(width, name="context")(cond), nn.Dense(width, name="latent")(latent)), axis=1)
        queries = self.param("queries", nn.initializers.normal(0.02), (1, cfg.horizon, width))
        x = jnp.broadcast_to(queries, (batch, cfg.horizon, width))
        for i in range(2):
            x = AttentionBlock(width, name=f"decoder_{i}")(x, memory)
        return nn.Dense(cfg.channels, name="actions")(nn.LayerNorm()(x)), kl


class Residual(nn.Module):
    """Temporal residual block with feature-wise linear modulation."""

    width: int

    @nn.compact
    def __call__(self, x: Array, context: Array) -> Array:
        shortcut = x if x.shape[-1] == self.width else nn.Dense(self.width)(x)
        x = nn.GroupNorm(num_groups=8)(nn.Conv(self.width, (3,))(x))
        scale, bias = jnp.split(nn.Dense(self.width * 2)(nn.silu(context)), 2, axis=-1)
        x = nn.silu(x * (1 + scale[:, None]) + bias[:, None])
        x = nn.GroupNorm(num_groups=8)(nn.Conv(self.width, (3,))(x))
        return nn.silu(x) + shortcut


class Diffusion(nn.Module):
    """Conditional 1-D U-Net predicting noise or clean actions for each timestep."""

    cfg: Config

    def setup(self) -> None:
        self.encoder = VisualPlan(self.cfg.width) if self.cfg.visual_plan else Condition(self.cfg.width)

    def encode(self, obs: Array, rgb: Array) -> Array:
        return self.encoder(obs, rgb)

    @nn.compact
    def denoise(self, context: Array, x: Array, time: Array) -> Array:
        width = self.cfg.width
        t = time[:, None] * jnp.exp(jnp.linspace(0, -jnp.log(10000.0), width // 2))
        emb = nn.Dense(width)(jnp.concatenate((jnp.sin(t), jnp.cos(t)), axis=-1))
        cond = jnp.concatenate((context, emb), axis=-1)
        skips = []
        for size in (width, width * 2):
            x = Residual(size)(x, cond)
            skips.append(x)
            x = nn.Conv(size, (4,), strides=(2,))(x)
        x = Residual(width * 4)(x, cond)
        for skip in reversed(skips):
            x = nn.ConvTranspose(skip.shape[-1], (4,), strides=(2,))(x)
            x = Residual(skip.shape[-1])(jnp.concatenate((x, skip), axis=-1), cond)
        return nn.Conv(self.cfg.channels, (1,))(x)

    def __call__(self, obs: Array, rgb: Array, noisy: Array, time: Array) -> Array:
        return self.denoise(self.encode(obs, rgb), noisy, time)


def alpha_bar(steps: int) -> Array:
    t = np.arange(steps + 1, dtype=np.float64) / steps
    cosine = np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
    return jnp.asarray(np.cumprod(np.maximum(cosine[1:] / cosine[:-1], 1e-3)), dtype=jnp.float32)


def loss(
    params: dict,
    cfg: Config,
    obs: Array,
    rgb: Array,
    target: Array,
    mask: Array,
    key: Array,
    *,
    training: bool,
    endpoint: Array | None = None,
) -> Array:
    """Return per-window losses. Validate action actors with deployment inputs only."""
    weights = {"params": params}
    if cfg.policy == "jepa":
        model = WristJEPA(cfg)
        if not training:
            direct = model.apply(weights, obs, rgb)[0]
            return jnp.mean((direct - target) ** 2, axis=(1, 2))
        if endpoint is None or endpoint.shape != (len(obs), 6):
            raise ValueError("JEPA training needs the endpoint displacement and future XYZ for each window")
        future = endpoint[:, 3:]
        direct, physical, displacement, goal, z, later, predicted = model.apply(weights, obs, rgb, future, target)
        imitation = jnp.mean((direct - target) ** 2 + (physical - target) ** 2, axis=(1, 2))
        spatial = jnp.mean((goal - future) ** 2 + (displacement - endpoint[:, :3]) ** 2, axis=1)
        dynamics = jnp.mean((predicted - jax.lax.stop_gradient(later)) ** 2, axis=1)
        spread = sigreg(jnp.concatenate([z, later]), key, num_proj=16)
        return 0.5 * imitation + 0.1 * spatial + 0.02 * dynamics + 0.0001 * spread
    if cfg.policy == "act":
        if training:
            pred, kl = ACT(cfg).apply(weights, obs, rgb, target, mask, rngs={"sample": key})
        else:
            pred, kl = ACT(cfg).apply(weights, obs, rgb)
        error = jnp.abs(pred - target).mean(-1)
        return (error * mask).sum(-1) / mask.sum(-1) + cfg.kl_weight * kl
    t_key, noise_key = jax.random.split(key)
    t = jax.random.randint(t_key, (len(obs),), 0, cfg.diffusion_steps)
    if cfg.visual_plan != (endpoint is not None):
        raise ValueError("Only visual planning requires endpoint supervision")
    if cfg.visual_plan:
        # Include near-pure noise so the network must resolve the action
        # direction from the observations, including at the first DDIM step.
        t = jnp.where(jnp.arange(len(obs)) % 4 == 0, cfg.diffusion_steps - 1, t)
    alpha = alpha_bar(cfg.diffusion_steps)[t, None, None]
    noise = jax.random.normal(noise_key, target.shape)
    noisy = jnp.sqrt(alpha) * target + jnp.sqrt(1 - alpha) * noise
    if endpoint is not None:
        model = Diffusion(cfg)
        context = model.apply(weights, obs, rgb, method=model.encode)
        clean = model.apply(weights, context, noisy, t, method=model.denoise)
        return jnp.mean((clean - target) ** 2, axis=(-2, -1)) + 0.1 * jnp.mean(
            (context[:, :3] - endpoint) ** 2, axis=-1
        )
    pred = Diffusion(cfg).apply(weights, obs, rgb, noisy, t)
    return jnp.mean((pred - noise) ** 2, axis=(-2, -1))


def predict(params: dict, cfg: Config, obs: Array, rgb: Array, key: Array) -> Array:
    weights = {"params": params}
    if cfg.policy == "act":
        return ACT(cfg).apply(weights, obs, rgb)[0]
    if cfg.policy == "jepa":
        return WristJEPA(cfg).apply(weights, obs, rgb)[0]
    model = Diffusion(cfg)
    context = model.apply(weights, obs, rgb, method=model.encode)
    alphas = alpha_bar(cfg.diffusion_steps)
    times = jnp.arange(cfg.inference_steps - 1, -1, -1) * (cfg.diffusion_steps // cfg.inference_steps)
    if cfg.visual_plan:
        times = jnp.linspace(cfg.diffusion_steps - 1, 0, cfg.inference_steps).round().astype(jnp.int32)
    previous = jnp.concatenate((alphas[times[1:]], jnp.ones((1,))))

    def step(x: Array, inputs: tuple[Array, Array]) -> tuple[Array, None]:
        t, prev = inputs
        model_output = model.apply(weights, context, x, jnp.full((len(x),), t), method=model.denoise)
        if cfg.visual_plan:
            clean = model_output.clip(-1, 1)
            eps = (x - jnp.sqrt(alphas[t]) * clean) / jnp.sqrt(1 - alphas[t])
        else:
            eps = model_output
            clean = ((x - jnp.sqrt(1 - alphas[t]) * eps) / jnp.sqrt(alphas[t])).clip(-1, 1)
        return jnp.sqrt(prev) * clean + jnp.sqrt(1 - prev) * eps, None

    initial = jax.random.normal(key, (len(obs), cfg.horizon, cfg.channels))
    return jax.lax.scan(step, initial, (times, previous))[0]
