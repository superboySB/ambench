# SPDX-License-Identifier: Apache-2.0
"""JAX losses for motion alignment and representation diversity."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array, lax


def _center(z: Array) -> Array:
    z = jnp.asarray(z, dtype=jnp.float32)
    if z.ndim != 2 or min(z.shape) == 0:
        raise ValueError("Expected a nonempty batch of feature vectors")
    return z - z.mean(axis=0)


def linear_cka(x: Array, y: Array, eps: float = 1e-6) -> Array:
    """Centered kernel alignment between two feature matrices with paired rows."""
    a, b = _center(x), _center(y)
    if a.shape[0] != b.shape[0]:
        raise ValueError("CKA requires equal batch sizes")

    def energy(left: Array, right: Array) -> Array:
        cross = jnp.matmul(left.T, right, precision=lax.Precision.HIGHEST)
        return jnp.sum(jnp.square(cross))

    scale_a = jnp.sqrt(jnp.maximum(energy(a, a), eps))
    scale_b = jnp.sqrt(jnp.maximum(energy(b, b), eps))
    return jnp.clip(energy(a, b) / (scale_a * scale_b + eps), 0.0, 1.0)


def _length(vectors: Array) -> Array:
    # Guard the square root itself so reverse mode never encounters 0 / 0.
    squared = jnp.sum(jnp.square(vectors), axis=-1)
    positive = squared > 0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, squared, 1.0)), 0.0)


def _direction(pred: Array, target: Array, eps: float) -> tuple[Array, Array]:
    length = _length(target)
    valid = length > 1e-4
    unit_pred = pred / jnp.maximum(_length(pred), eps)[:, None]
    unit_target = target / jnp.maximum(length, eps)[:, None]
    cosine = jnp.sum(unit_pred * unit_target, axis=-1)
    count = jnp.maximum(jnp.sum(valid), 1)
    return jnp.sum(jnp.where(valid, 1.0 - cosine, 0.0)) / count, jnp.sum(jnp.where(valid, cosine, 0.0)) / count


def _smooth_l1(delta: Array) -> Array:
    distance = jnp.abs(delta)
    return jnp.mean(jnp.where(distance < 0.05, 10.0 * delta**2, distance - 0.025))


def tangent_hybrid_loss(
    pred_m: Array,
    target_dz: Array,
    sem_fiber: Array | None = None,
    w_cos: float = 1.0,
    w_l1: float = 1.0,
    w_norm: float = 0.5,
    w_cka: float = 0.5,
    w_pair: float = 0.5,
    eps: float = 1e-6,
) -> dict[str, Array]:
    """Match direction, magnitude, centered geometry and differences between adjacent rows."""
    pred = jnp.asarray(pred_m, jnp.float32)
    target = jnp.asarray(target_dz, jnp.float32)
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError("Expected paired tangent matrices of the same shape")
    direction, cosine = _direction(pred, target, eps)
    displacement = _smooth_l1(pred - target)
    magnitude = _smooth_l1(_length(pred) - _length(target))
    similarity = linear_cka(pred, target, eps)
    semantic = similarity if sem_fiber is None else linear_cka(sem_fiber, target, eps)
    geometry = ((1.0 - similarity) + (1.0 - semantic)) * 0.5
    pair, _ = _direction(pred - jnp.roll(pred, 1, axis=0), target - jnp.roll(target, 1, axis=0), eps)
    objective = w_cos * direction + w_l1 * displacement + w_norm * magnitude + w_cka * geometry + w_pair * pair
    metrics = dict(
        cos=cosine,
        cka=similarity,
        cka_sem=semantic,
        loss_cos=direction,
        loss_l1=displacement,
        loss_norm=magnitude,
        loss_pair=pair,
    )
    return {"loss": objective, **jax.tree.map(lax.stop_gradient, metrics)}


def sigreg(z: Array, key: Array, *, num_proj: int = 1024, knots: int = 17) -> Array:
    """Integrate projected characteristic-function error against the standard Gaussian."""
    features = jnp.asarray(z, jnp.float32)
    if features.ndim != 2 or min(features.shape) == 0 or num_proj < 1 or knots < 2:
        raise ValueError("SIGReg requires a nonempty matrix, projections and at least two knots")
    batch, dim = features.shape
    rays = jax.random.normal(key, (dim, num_proj), dtype=jnp.float32)
    rays /= jnp.maximum(jnp.linalg.norm(rays, axis=0), 1e-12)
    samples = features @ rays
    frequency = jnp.linspace(0.0, 3.0, knots)
    gaussian = jnp.exp(-0.5 * frequency**2)
    phase = samples[..., None] * frequency
    real = jnp.cos(phase).mean(axis=0) - gaussian
    imag = jnp.sin(phase).mean(axis=0)
    # Symmetry supplies the integral over negative frequencies.
    discrepancy = (real**2 + imag**2).mean(axis=0)
    return 2.0 * batch * jnp.trapezoid(discrepancy * gaussian, x=frequency)


def effective_rank(z: Array, eps: float = 1e-8) -> Array:
    """Return the exponential entropy of centered spectral energy as a detached metric."""
    singular = jnp.linalg.svd(lax.stop_gradient(_center(z)), compute_uv=False)
    energy = singular**2
    fractions = energy / jnp.maximum(energy.sum(), eps)
    return jnp.exp(-jnp.sum(fractions * jnp.log(fractions + eps)))
