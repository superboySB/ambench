# SPDX-License-Identifier: Apache-2.0
"""Check native data pairing, scene JEPA training and deployment on the CPU."""

from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from ambench_jax import PROFILES, scene_features
from ambench_jax import __main__ as cli
from ambench_jax_learn import scene, scene_data, scene_train
from ambench_jax_learn.intact import ACT_LIMIT

TASK = cli.DEFAULT
OTHER = TASK.replace("UAQuad", "FAHexa")
BASE_JOINT = OTHER.replace("-Abs-", "-BaseJoint-Abs-")
TRAIN = scene.RANK + 2


def _example(seed: int, shift: float = 0.0) -> dict:
    t = np.linspace(0.0, 1.0, 24 + seed % 4, dtype=np.float32)
    action = np.zeros((len(t), 8), np.float32)
    action[:, 0] = 0.4 + (1 + 0.01 * seed + shift) * t
    action[:, 1] = np.sin(seed) * 0.1 * t
    action[:, 2] = 1.0 + 0.03 * t**2
    action[:, 3] = 1.0
    action[:, -1] = -1.0
    state = action.copy()
    state[:, 0] += 0.01 * seed + shift
    state[:, -1] = 0.02
    return dict(task_id=TASK, seed=seed, fps=120, success=True, state=state, action=action)


def _dataset(root: Path, shift: float = 0.0) -> tuple[Path, Path]:
    dataset, cache = root / "press", root / "views"
    dataset.mkdir(parents=True)
    for seed in range(TRAIN + 2):
        np.savez(dataset / f"{seed:03d}.npz", **_example(seed, shift if seed >= TRAIN else 0.0))

    def snapshot(item: tuple[str, int]) -> np.ndarray:
        task, seed = item
        assert task == TASK
        x = 1.5 + 0.01 * seed + (shift if seed >= TRAIN else 0.0)
        return np.array([x, 0.1 * np.sin(seed), 1.0, 0.0], np.float32)

    with pytest.MonkeyPatch.context() as patch:
        # Exercise feature pairing without forking a previously initialized JAX backend.
        patch.setattr(scene_data, "ProcessPoolExecutor", ThreadPoolExecutor)
        patch.setattr(scene_data, "_snapshot", snapshot)
        patch.setattr(sys, "argv", ["scene_data", "--dataset", str(dataset), "--out", str(cache)])
        scene_data.main()
    return dataset, cache


def _fit(dataset: Path, cache: Path) -> Path:
    out = dataset.parent / "run"
    args = ["scene_train", "--dataset", str(dataset), "--features", str(cache), "--out", str(out)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", [*args, "--train-episodes", str(TRAIN), "--steps", "2"])
        scene_train.main()
    return out / "press.npz"


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _fit(*_dataset(tmp_path_factory.mktemp("scene")))


def test_holdout_changes_metrics_but_no_weights(trained: Path, tmp_path: Path) -> None:
    first = scene.ScenePolicy(trained)
    changed = scene.ScenePolicy(_fit(*_dataset(tmp_path, shift=1.0)))
    metadata = first.metadata
    assert metadata["steps"] == 2 and metadata["task_id"] == TASK
    assert metadata["train_episodes"] == TRAIN and metadata["validation_episodes"] == 2
    assert metadata["data_sha256"] != changed.metadata["data_sha256"]
    assert metadata["validation_rmse_m"] != pytest.approx(changed.metadata["validation_rmse_m"])
    assert np.isfinite(metadata["loss"]) and metadata["loss"] == changed.metadata["loss"]
    assert first.weights.keys() == changed.weights.keys()
    for key in first.weights:
        np.testing.assert_array_equal(first.weights[key], changed.weights[key], err_msg=key)


def test_parameter_accounting_and_exported_direct_branch(trained: Path) -> None:
    policy = scene.ScenePolicy(trained)
    w = policy.weights
    assert not any("predictor" in k for k in w)
    assert sum(v.size for v in w.values()) == policy.metadata["deployed"]
    assert sum(w[k].size for k in ("center", "scale", "origin", "radius", "basis", "times")) == policy.metadata["fixed"]
    features = w["center"] + 0.3 * w["scale"]
    initial = np.r_[w["origin"] + 0.2 * w["radius"], 1, 0, 0, 0, 0]
    x = ((features - w["center"]) / w["scale"])[None]
    pose = np.tile((initial[:3] - w["origin"]) / w["radius"], (1, scene.SAMPLES))
    batch = (x, pose, -pose, np.ones((1, scene.RANK), np.float32))
    model = scene.SceneJEPA()
    params = model.init(jax.random.key(1), *batch)["params"]
    total = sum(v.size for v in jax.tree.leaves(params)) + policy.metadata["fixed"]
    assert policy.metadata["deployed"] < total == policy.metadata["training"] <= ACT_LIMIT
    direct = model.apply({"params": params}, *batch)[0]
    exported = w | scene.export(params)
    np.testing.assert_allclose(scene.coefficients(exported, features, initial), direct[0], atol=1e-6)


@pytest.mark.parametrize("bad", ["fps", "success", "quaternion", "orientation", "state", "length"])
def test_invalid_native_episode(tmp_path: Path, bad: str) -> None:
    record = _example(42)
    if bad == "fps":
        record["fps"] = 30
    elif bad == "success":
        record["success"] = False
    elif bad == "quaternion":
        record["action"][1, 3:7] = 0
    elif bad == "orientation":
        record["state"][1, 3:7] = 0
    elif bad == "state":
        record["state"][0, 0] = np.nan
    else:
        record["state"] = record["state"][:-1]
    path = tmp_path / "demo.npz"
    np.savez(path, **record)
    with pytest.raises(ValueError):
        scene_data.load_demo(path)


@pytest.mark.parametrize(
    "change",
    [
        {"task_id": "unregistered"},
        {"task_id": [TASK]},
        {"task_id": BASE_JOINT},
        {"success": 1},
        {"success": "false"},
        {"success": [True]},
        {"seed": -1},
        {"seed": 1.5},
        {"seed": True},
        {"seed": [5]},
        {"fps": 120.0},
        {"fps": [120]},
    ],
)
def test_demo_metadata_must_identify_one_replayable_reset(tmp_path: Path, change: dict) -> None:
    path = tmp_path / "demo.npz"
    np.savez(path, **(_example(1) | change))
    with pytest.raises(ValueError):
        scene_data.load_demo(path)


def test_base_joint_episode_requires_matching_profile(tmp_path: Path) -> None:
    payload = _example(0)
    path = tmp_path / "base.npz"
    for key in ("state", "action"):
        payload[key] = np.insert(payload[key], [7] * 4, 0.0, axis=1)
    np.savez(path, **payload)
    with pytest.raises(ValueError):
        scene_data.load_demo(path)
    np.savez(path, **(payload | {"task_id": BASE_JOINT}))
    task, seed, state, action = scene_data.load_demo(path)
    assert task == BASE_JOINT and seed == 0
    assert state.shape == action.shape == (24, 12)


@pytest.mark.parametrize("bad", ["profile", "order", "duplicate", "stale"])
def test_cache_and_recordings_cannot_be_mixed(tmp_path: Path, bad: str) -> None:
    dataset, cache = _dataset(tmp_path)
    path = cache / "press.npz"
    with np.load(path) as archive:
        fields = dict(archive)
    if bad == "profile":
        fields["task_id"] = OTHER
    elif bad == "order":
        fields["seeds"] = fields["seeds"][::-1]
    elif bad == "duplicate":
        np.savez(dataset / "001.npz", **_example(0))
        fields["seeds"][1] = 0
        fields["digest"] = scene_data.digest(sorted(dataset.glob("*.npz")))
    else:
        np.savez(dataset / "001.npz", **_example(1, shift=0.1))
    np.savez(path, **fields)
    with pytest.raises(ValueError):
        _fit(dataset, cache)


@pytest.mark.parametrize("count", [scene.RANK, TRAIN + 2])
def test_fit_requires_enough_training_episodes_and_a_holdout(tmp_path: Path, count: int) -> None:
    dataset, cache = _dataset(tmp_path)
    args = SimpleNamespace(features=cache, train_episodes=count, out=tmp_path, steps=2, seed=42)
    with pytest.raises(ValueError):
        scene_train.train(dataset, args)


@pytest.mark.parametrize("size", [8, 12])
def test_interpolation_normalizes_quaternions_and_clips_grip(trained: Path, size: int) -> None:
    w = scene.ScenePolicy(trained).weights
    basis = np.zeros((scene.RANK + 1, 3, size), np.float32)
    basis[0, :, 0] = [0, 4, 1]
    basis[0, :, 3:5] = [[1, 0], [0, 1], [0, 1]]
    basis[0, :, -1] = [-2, 0, 3]
    if size == 12:
        basis[0, :, 7:11] = np.array([0, 2, 5])[:, None]
    w.update(times=np.array([0, 2, 5]), basis=basis)
    actions = scene.plan(w, w["center"], np.zeros(size))
    assert actions.shape == (6, size)
    np.testing.assert_allclose(actions[:, 0], [0, 2, 4, 3, 2, 1])
    np.testing.assert_allclose(actions[:, -1], [-1, -1, 0, 1, 1, 1])
    np.testing.assert_allclose(np.linalg.norm(actions[:, 3:7], axis=1), 1)
    np.testing.assert_allclose(actions[1, 3:5], np.full(2, np.sqrt(0.5)))
    if size == 12:
        np.testing.assert_allclose(actions[:, 7:11], np.broadcast_to(np.arange(6)[:, None], (6, 4)))
    basis[0, 1, 3:5] = [-1, 0]
    with pytest.raises(ValueError):
        scene.plan(w, w["center"], np.zeros(size))


def test_basis_preserves_orientation_across_quaternion_sign_flips() -> None:
    actions = [_example(i)["action"] for i in range(TRAIN)]
    for row in actions:
        row[1::2, 3:7] *= -1
    basis, scores = scene_train.action_basis(actions, np.ones((TRAIN, 4)))
    rebuilt = np.einsum("nr,rtd->ntd", np.column_stack([np.ones(TRAIN), scores]), basis["basis"])
    np.testing.assert_allclose(rebuilt[:, :, 3], 1, atol=1e-6)
    assert basis["times"][0] == 0 and (np.diff(basis["times"]) > 0).all()


def test_policy_rejects_wrong_environment_or_dimensions(trained: Path) -> None:
    policy = scene.ScenePolicy(trained)
    features = policy.weights["center"]
    for task, obs, dim in ((OTHER, features, 8), (TASK, features[:2], 8), (TASK, features, 12)):
        with pytest.raises(ValueError):
            policy.start(task, obs, np.zeros(dim))
    with pytest.raises(ValueError):
        policy.start(TASK, np.zeros_like(features), np.zeros(12))


def test_missing_detection_holds_initial_pose_with_open_grip(trained: Path) -> None:
    policy = scene.ScenePolicy(trained)
    initial = _example(0)["state"][0]
    pose = initial.copy()
    policy.start(TASK, np.zeros_like(policy.weights["center"]), initial)
    np.testing.assert_array_equal(policy.command(0), np.r_[pose[:-1], 1])
    np.testing.assert_array_equal(policy.command(3000), policy.command(0))
    np.testing.assert_array_equal(initial, pose)


def test_oversize_basis_rejected_even_with_consistent_counts(trained: Path, tmp_path: Path) -> None:
    policy = scene.ScenePolicy(trained)
    w = policy.weights
    times = np.arange(400, dtype=np.int32)
    basis = np.repeat(w["basis"][:, :1], len(times), axis=1)
    extra = times.size + basis.size - w["times"].size - w["basis"].size
    w.update(times=times, basis=basis)
    for key in ("fixed", "training", "deployed"):
        policy.metadata[key] += extra
    assert policy.metadata["training"] > ACT_LIMIT
    path = tmp_path / "large.npz"
    np.savez(path, metadata=json.dumps(policy.metadata), **w)
    with pytest.raises(ValueError):
        scene.ScenePolicy(path)


@pytest.mark.parametrize(
    "bad", ["times", "deployed", "training", "fixed", "nan", "format", "profile", "shape", "scale", "radius"]
)
def test_checkpoint_integrity(trained: Path, tmp_path: Path, bad: str) -> None:
    policy = scene.ScenePolicy(trained)
    if bad == "times":
        policy.weights["times"][1] = 0
    elif bad in ("deployed", "fixed", "training"):
        policy.metadata[bad] -= 1
    elif bad == "nan":
        policy.weights["basis"][0, 0, 0] = np.nan
    elif bad == "profile":
        policy.metadata["task_id"] = BASE_JOINT
    elif bad == "shape":
        policy.weights["actor/kernel"] = policy.weights["actor/kernel"].T
    elif bad in ("scale", "radius"):
        policy.weights[bad][0] = 0
    else:
        policy.metadata["format"] = "unknown"
    path = tmp_path / "bad.npz"
    np.savez(path, **policy.weights, metadata=json.dumps(policy.metadata))
    with pytest.raises(ValueError):
        scene.ScenePolicy(path)


def test_player_only_uses_reset_snapshot_proprioception_and_tick(
    trained: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    player = cli.make_player(SimpleNamespace(scene_jepa=trained))
    # Expose no simulator state, expert, task object, random seed or future observations.
    env = SimpleNamespace(profile=PROFILES[TASK], steps=0, state=lambda obs: obs["state"])
    calls = []

    def snapshot(view: object) -> np.ndarray:
        assert view is env
        calls.append(env.steps)
        return player.policy.weights["center"]

    monkeypatch.setattr(scene_features, "scene_features", snapshot)
    player.reset(env, {"state": _example(0)["state"][0]})
    command, residual = player.act(env, {})
    assert command.shape == (8,) and residual is None
    command[:] = np.nan
    assert np.isfinite(player.act(env, {})[0]).all()
    env.steps = len(player.policy.actions) + 10
    player.reset(env, {})  # GUI resume must not capture another image.
    np.testing.assert_array_equal(player.act(env, {})[0], player.policy.actions[-1])
    assert calls == [0]


def test_cli_eval_uses_checkpoint_and_records_digest(
    trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = ["ambench", "eval", "--scene-jepa", str(trained), "--steps", "2", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["summary"]["sha256"] == hashlib.sha256(trained.read_bytes()).hexdigest()
    assert report["config"]["scene_jepa"] == str(trained)
    assert report["results"][0]["steps"] == 2


@pytest.mark.parametrize(
    "args",
    [
        ["matrix"],
        ["eval", "--hold"],
        ["eval", "--visual-randomization"],
        ["eval", "--research-state"],
        ["eval", "--research-visuals"],
        ["eval", "--robot-meshes", "meshes"],
    ],
)
def test_cli_rejects_conflicting_modes(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["ambench", *args, "--scene-jepa", "missing.npz"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_scene_calibration_respects_limits() -> None:
    actions = _example(4)["action"]
    assert scene.calibrate(actions, 1.0, 0.0, 0) is actions
    extra = scene.calibrate(actions, 1.0, 0.0, 24)
    assert len(extra) == len(actions) + 24
    np.testing.assert_array_equal(extra[: len(actions)], actions)
    assert np.linalg.norm(extra[-1, :3] - actions[-1, :3]) == pytest.approx(0.07)
    assert len(scene.calibrate(actions, 0.965, 0.0, 0)) > len(actions)
    for args in [(1.5, 0, 0), (1, 0.1, 0), (1, 0, 61)]:
        with pytest.raises(ValueError, match="calibration"):
            scene.calibrate(actions, *args)


def test_mean_landmark_ablation_matches_the_center(trained: Path) -> None:
    policy = scene.ScenePolicy(trained)
    initial = _example(0)["state"][0]
    expected = scene.plan(policy.weights, policy.weights["center"], initial)
    policy.weights["visual/kernel"].fill(0)
    policy.start(TASK, policy.weights["center"] + 1, initial)
    np.testing.assert_array_equal(policy.actions, expected)
