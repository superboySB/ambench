# SPDX-License-Identifier: Apache-2.0
"""Gradient, deployment and one-run integration checks for the compact direct actor."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ambench_jax_learn import intact_train
from ambench_jax_learn.intact import Intact, IntactConfig, IntactMotion, deployment, intent_pair
from ambench_jax_learn.jepa import FRAMES, demonstrations
from flax.traverse_util import flatten_dict
from test_jepa_training import recording


@pytest.fixture(scope="module")
def initialized() -> tuple:
    model = Intact(IntactConfig())
    x = jnp.array([[0.1, -0.2, 0.12, 0.3]])
    inputs = (x, x * 2, x * 3, jnp.array([2]), x * 4, jnp.ones((1, model.cfg.horizon, 4)))
    variables = model.init(jax.random.key(3), *inputs, method=model.both)
    return model, variables, inputs


def test_signed_latent_gradients() -> None:
    z = jnp.array([0.3, 0.5])
    physical, direct = jax.jacrev(intent_pair, argnums=(0, 1, 2))(z, 2 * z, 4 * z)
    eye = np.eye(2)
    np.testing.assert_array_equal(physical, [-eye, eye, 0 * eye])
    np.testing.assert_array_equal(direct, [-eye, 0 * eye, 0 * eye])


def test_actor_gradients_through_both_training_calls(initialized: tuple) -> None:
    model, variables, inputs = initialized

    def outputs(params, state, goal, previous, t, future, actions):
        local, direct, _, _, predicted = model.apply(
            params, state, goal, previous, t, future, actions, method=model.both
        )
        # Ignore label gradients when checking for leakage from predictor inputs.
        labels = jax.lax.stop_gradient(actions)
        return jnp.stack([intact_train.nll(*local, labels), intact_train.nll(*direct, labels), predicted.sum()])

    derivatives = jax.jit(jax.jacrev(outputs, argnums=(0, 1, 2, 3, 5, 6)))(variables, *inputs)
    weights, state, goal, previous, future, actions = derivatives
    for value in jax.tree.leaves(derivatives):
        assert np.isfinite(value).all()
    actor = weights["params"]["actor"]
    for value in (
        state,
        previous,
        weights["params"]["encoder"]["kernel"],
        actor["mean"]["kernel"],
        actor["log_std"]["kernel"],
    ):
        assert np.linalg.norm(value[0]) > 0 and np.linalg.norm(value[1]) > 0
    assert np.linalg.norm(future[0]) > 0 and np.linalg.norm(actions[2]) > 0
    np.testing.assert_array_equal(future[1:], 0)
    np.testing.assert_array_equal(actions[:2], 0)
    np.testing.assert_array_equal(goal, 0)
    # Detaching the input goal alone would still update the shared encoder through its goal call.
    encoder = weights["params"]["encoder"]
    np.testing.assert_allclose(encoder["kernel"][1], np.outer(inputs[0][0], encoder["bias"][1]), atol=1e-6)

    # The goal affects the direct value even though backpropagation stops at its embedding.
    result = outputs(variables, *inputs)
    changed = outputs(variables, inputs[0], -inputs[1], *inputs[2:])
    assert result[0] == changed[0] and not np.isclose(result[1], changed[1])


def test_gaussian_nll_and_log_std_limits(initialized: tuple) -> None:
    model, variables, inputs = initialized
    params = jax.tree.map(jnp.zeros_like, variables)
    params["params"]["actor"]["log_std"]["bias"] = jnp.array([-9.0, -1.0, 0.0, 8.0])
    for mean, log_std in model.apply(params, *inputs, method=model.both)[:2]:
        expected = np.broadcast_to([-5.0, -1.0, 0.0, 2.0], inputs[-1].shape)
        np.testing.assert_array_equal(log_std, expected)
        np.testing.assert_allclose(
            intact_train.nll(mean, log_std, inputs[-1]), (0.5 * np.exp(-2 * expected) + expected).mean(), rtol=1e-6
        )


def test_real_tensor_budget_and_direct_cost(initialized: tuple) -> None:
    model, variables, inputs = initialized
    weights = deployment(variables["params"], model.cfg)
    assert model.cfg == IntactConfig(latent=4, hidden=12, depth=3, horizon=4, replan=2)
    assert sum(v.size for v in jax.tree.leaves(variables)) == model.cfg.training_params == 824
    assert sum(v.size for v in weights.values()) == model.cfg.inference_params == 688
    direct = jax.eval_shape(model.init, jax.random.key(3), *inputs[:4])
    assert weights.keys() == flatten_dict({"w": direct["params"]}, sep="/").keys()
    direct_mean = model.apply(variables, *inputs, method=model.both)[1][0]
    np.testing.assert_allclose(model.apply(variables, *inputs[:4]), direct_mean, atol=1e-6)
    with pytest.raises(ValueError):
        deployment(direct["params"], model.cfg)

    predict = jax.jit(model.apply).lower(direct, *inputs[:4])
    both = jax.jit(lambda p, *xs: model.apply(p, *xs, method=model.both)).lower(variables, *inputs)
    # Compare like-for-like forward graphs on the same backend, excluding losses and optimizer.
    assert 0 < predict.cost_analysis()["flops"] < both.cost_analysis()["flops"]


@pytest.mark.parametrize(
    ("cfg", "training", "inference"),
    [
        (IntactConfig(latent=1, hidden=3, depth=1, horizon=3, replan=1), 79, 49),
        (IntactConfig(latent=1, hidden=4, depth=1, horizon=3, replan=1), 94, 60),
        (IntactConfig(latent=2, hidden=6), 292, 226),
        (IntactConfig(latent=5, hidden=130, horizon=20), 39_108, 38_154),
    ],
)
def test_compact_and_maximum_budgets(cfg: IntactConfig, training: int, inference: int) -> None:
    model = Intact(cfg)
    x = jnp.zeros((1, 4))
    inputs = x, x, x, jnp.zeros(1, jnp.int32), x, jnp.zeros((1, cfg.horizon, 4))
    variables = jax.eval_shape(lambda *xs: model.init(jax.random.key(0), *xs, method=model.both), *inputs)
    weights = deployment(variables["params"], cfg)
    assert sum(v.size for v in jax.tree.leaves(variables)) == cfg.training_params == training
    assert sum(v.size for v in weights.values()) == cfg.inference_params == inference


def test_budget_includes_training_heads() -> None:
    # The deployed actor fits at 38,199, but training would need 39,109.
    with pytest.raises(ValueError, match="budget"):
        IntactConfig(latent=2, hidden=133, horizon=46)
    for bad in (dict(latent=True), dict(hidden=6.5), dict(depth=0), dict(replan=3), dict(horizon=FRAMES + 1)):
        with pytest.raises(ValueError):
            IntactConfig(**bad)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("intact")
    recording(root / "a.npz", seed=50, length=80)
    recording(root / "b.npz", seed=51, length=90, distance=1.7)
    out = root / "run"
    argv = [
        "intact_train",
        "--dataset",
        str(root),
        "--out",
        str(out),
        "--steps",
        "2",
        "--train-episodes",
        "1",
        "--batch-size",
        "4",
        "--save-every",
        "1",
    ]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", argv)
        intact_train.main()
    return out / "motion-2.npz"


def test_one_training_run(trained: Path) -> None:
    run = trained.parent
    config = json.loads((run / "config.json").read_text())
    data, digest = demonstrations(run.parent)
    assert config["training_seeds"] == [50] and config["validation_seeds"] == [51]
    assert config["data_sha256"] == digest
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in metrics] == [1, 2]
    for row in metrics:
        assert np.isfinite(
            [row[k] for k in ("loss", "physical_nll", "goal_nll", "forward", "mae", "effective_rank")]
        ).all()
    with np.load(run / "motion-1.npz") as first, np.load(trained) as last:
        assert last["duration"] == 80 and last["step"] == 2
        np.testing.assert_allclose(last["center"], data["state"][0].mean(0))
        np.testing.assert_allclose(last["std"], data["state"][0].std(0).clip(min=0.01))
        assert IntactConfig(**json.loads(last["config"].item())) == IntactConfig()
        assert last["training_params"] == 824
        assert sum(last[k].size for k in last.files if k.startswith("w/")) == last["inference_params"] == 688
        for key in ("w/encoder/kernel", "w/actor/mean/kernel"):
            assert not np.array_equal(first[key], last[key])


def test_legacy_checkpoint_without_depth(trained: Path, tmp_path: Path) -> None:
    with np.load(trained) as snapshot:
        fields = dict(snapshot)
    config = json.loads(fields["config"].item())
    assert config.pop("depth") == 3
    path = tmp_path / "legacy.npz"
    np.savez(path, **(fields | {"config": json.dumps(config)}))
    assert IntactMotion(path).config == IntactConfig()


@pytest.mark.parametrize("index", [7, FRAMES - 3])
def test_deployed_mean_against_numpy(trained: Path, index: int) -> None:
    policy = IntactMotion(trained)
    with np.load(trained) as snapshot:
        values = dict(snapshot)

    def dense(x: np.ndarray, name: str) -> np.ndarray:
        return x @ values[f"w/{name}/kernel"] + values[f"w/{name}/bias"]

    state = np.array([0.35, 0.14, 0.06, 0.024])
    goal = np.array([0.91, 0.21, 0.1])
    previous = np.array([0.43, 0.001, -0.018, 0.36])
    h = policy.config.horizon
    frames = np.minimum(index + np.arange(h), FRAMES - 1)
    normalized = (np.stack([state, np.r_[goal, 0]]) - values["center"]) / values["std"]
    z, target = dense(normalized, "encoder")
    intent = target - z
    clock = 2 * frames / (FRAMES - 1) - 1
    prev = np.broadcast_to((previous - values["mean"]) / values["scale"], (h, 4))
    history = dense(np.column_stack([prev, clock, np.linspace(0, 1, h)]), "history")
    x = np.column_stack([np.tile(np.r_[z, intent, z * intent], (h, 1)), history])
    for i in range(policy.config.depth):
        x = dense(x, f"actor/Dense_{i}")
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6)
        x = x * values[f"w/actor/LayerNorm_{i}/scale"] + values[f"w/actor/LayerNorm_{i}/bias"]
        x = 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
    expected = dense(x, "actor/mean") * values["scale"] + values["mean"]
    u = np.maximum(0, 1 - (FRAMES - 1 - frames) / values["terminal_frames"])
    expected[:, :3] += (u**2 * (3 - 2 * u))[:, None] * ([1, 0, 0] - expected[:, :3])
    expected[:, 3] = expected[:, 3].clip(-1, 1)
    actual = policy.chunk(index, state, np.empty(0), goal, previous)
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "extra",
        "nan",
        "shape",
        "dtype",
        "duplicate",
        "fractional",
        "array",
        "training_params",
        "inference_params",
        "duration",
        "scale",
        "terminal_frames",
    ],
)
def test_corrupt_checkpoint(trained: Path, tmp_path: Path, damage: str) -> None:
    with np.load(trained) as snapshot:
        fields = dict(snapshot)
    key = "w/encoder/kernel"
    if damage == "missing":
        del fields[key]
    elif damage == "extra":
        fields["w/predictor/bias"] = np.zeros(2, np.float32)
    elif damage == "nan":
        fields[key][0, 0] = np.nan
    elif damage == "shape":
        fields[key] = fields[key].reshape(-1)
    elif damage == "dtype":
        fields[key] = fields[key].astype(np.float64)
    elif damage == "fractional":
        fields["step"] = 2.5
    elif damage == "array":
        fields["duration"] = np.array([80])
    elif damage == "terminal_frames":
        fields[damage] = FRAMES
    elif damage != "duplicate":
        fields[damage] = np.zeros_like(fields[damage])
    path = tmp_path / "invalid.npz"
    np.savez(path, **fields)
    if damage == "duplicate":
        with ZipFile(path, "a") as archive, pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr(key + ".npy", archive.read(key + ".npy"))
    with pytest.raises(ValueError):
        IntactMotion(path)
