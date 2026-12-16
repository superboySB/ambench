# SPDX-License-Identifier: Apache-2.0
"""JIT and numerical checks for the JAX representation objectives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ambench_jax_learn.jepa_losses import effective_rank, linear_cka, sigreg, tangent_hybrid_loss


@pytest.mark.parametrize("use_semantics", [False, True])
def test_tangent_reference(use_semantics: bool) -> None:
    # Float32 values measured with the independent CPU reference implementation.
    rng = np.random.default_rng(11)
    pred, target, semantic = (rng.normal(size=(6, width)).astype(np.float32) for width in (4, 4, 3))
    target[0] = 0
    target[2] = target[1]
    pred[3] = pred[2]
    inputs = (pred, target, semantic) if use_semantics else (pred, target)
    actual = jax.jit(tangent_hybrid_loss)(*inputs)
    expected = {
        "loss": 3.3252992630004883 if use_semantics else 3.2884984016418457,
        "cos": 0.014960956759750843,
        "cka": 0.2958665192127228,
        "cka_sem": 0.14866438508033752 if use_semantics else 0.2958665192127228,
        "loss_cos": 0.9850391149520874,
        "loss_l1": 0.9694437980651855,
        "loss_norm": 0.8856649994850159,
        "loss_pair": 1.0782325267791748,
    }
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert actual[name].shape == ()
        assert actual[name].dtype == jnp.float32
        np.testing.assert_allclose(actual[name], value, rtol=1e-6, atol=2e-7)
    np.testing.assert_allclose(jax.jit(effective_rank)(pred), 2.670534372329712, rtol=1e-6)


def test_cka_unpaired_feature_widths_and_invariances() -> None:
    x = np.random.default_rng(7).normal(size=(17, 8)).astype(np.float32)
    y = np.column_stack((2 * x[:, ::-1] + 4, np.ones((len(x), 3), dtype=np.float32)))
    np.testing.assert_allclose(jax.jit(linear_cka)(x, y), 1.0, atol=1e-6)
    assert linear_cka(x, y[::-1]) < 0.8
    with pytest.raises(ValueError):
        linear_cka(x, y[1:])


@pytest.mark.parametrize("mode", ["zeros", "stationary", "zero_prediction", "tiny", "singleton"])
def test_finite_differentiation(mode: str) -> None:
    n = 1 if mode == "singleton" else 6
    pred = jnp.zeros((n, 5), dtype=jnp.float32)
    target = jnp.arange(n * 5, dtype=jnp.float32).reshape(n, 5)
    if mode == "zeros":
        target = pred
    if mode == "stationary":
        target = jnp.ones_like(target)
    if mode == "tiny":
        target *= 1e-7

    def objective(x, y, sem):
        report = tangent_hybrid_loss(x, y, sem)
        return report["loss"], report

    (_, metrics), gradients = jax.jit(jax.value_and_grad(objective, argnums=(0, 1, 2), has_aux=True))(
        pred, target, jnp.zeros((n, 2))
    )
    for value in [*metrics.values(), *gradients]:
        assert np.isfinite(value).all()
    if mode in ("zeros", "tiny"):
        assert metrics["cos"] == metrics["loss_cos"] == metrics["loss_pair"] == 0.0
    if mode == "zeros":
        assert metrics["loss"] == 0.5
    if mode in ("stationary", "singleton"):
        assert metrics["loss_pair"] == 0.0


def test_weighted_smooth_l1_and_detached_statistics() -> None:
    x = jnp.array([[0.025, 0.1], [0.0, 0.0]])
    y = jnp.zeros_like(x)
    report = tangent_hybrid_loss(x, y, w_cos=0, w_l1=2, w_norm=0, w_cka=0, w_pair=0)
    np.testing.assert_allclose(report["loss"], 2 * (0.025**2 * 10 + 0.075) / 4)

    def diagnostics(a):
        out = tangent_hybrid_loss(a, x)
        return sum(v for k, v in out.items() if k != "loss")

    np.testing.assert_array_equal(jax.grad(diagnostics)(x), np.zeros_like(x))


def test_spectral_rank() -> None:
    assert effective_rank(jnp.zeros((4, 3))) == 1.0
    z = jnp.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    np.testing.assert_allclose(effective_rank(z + 9.0), 2.0, atol=1e-6)


def test_sigreg_characteristic_integral_and_gradients() -> None:
    features = jnp.asarray(np.random.default_rng(19).normal(size=(128, 8)), dtype=jnp.float32)
    key = jax.random.key(13)
    compute = jax.jit(jax.value_and_grad(lambda z: sigreg(z, key, num_proj=32)))
    actual, grad = compute(features)
    collapsed, zero_grad = compute(jnp.zeros_like(features))
    assert actual < collapsed
    assert np.isfinite(grad).all() and np.isfinite(zero_grad).all()
    assert np.linalg.norm(grad) > 0

    # Integrate both halves of the complex characteristic function in float64.
    rays = np.asarray(jax.random.normal(key, (8, 32)), dtype=np.float64)
    samples = np.asarray(features) @ (rays / np.linalg.norm(rays, axis=0))
    frequencies = np.linspace(-3, 3, 33)
    empirical = np.exp(1j * samples[..., None] * frequencies).mean(axis=0)
    normal = np.exp(-0.5 * frequencies**2)
    integrand = np.abs(empirical - normal) ** 2 * normal
    expected = len(features) * np.trapezoid(integrand, x=frequencies, axis=-1).mean()
    np.testing.assert_allclose(actual, expected, rtol=1e-5)
