# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Validate static RGB-D estimates against held-out pose labels in MuJoCo."""

from types import SimpleNamespace

import numpy as np
import pytest
from ambench_jax.env import Environment
from ambench_jax.scene_features import scene_features
from ambench_jax.tasks import TASKS


def labels(env: Environment) -> np.ndarray:
    """Ground truth used exclusively to measure error after perception."""
    task = env.task
    match env.profile.task:
        case "CabinetPickPlace":
            return task.can[:2]
        case "FrameAssembly":
            return np.r_[task.frame[:2], task.center[:2]]
        case "LemonHarvesting":
            return task.lemon[1:]
        case "TossBall":
            return task.target[:2]
        case "NDT":
            return np.array([1.955, 0, 7])
        case "WipeWindow":
            stains = task.stains
            order = np.lexsort((stains[:, 1], stains[:, 2]))
            return np.r_[stains[0, 0], stains[order, 1:].ravel()]
        case "OpenDoor":
            return np.r_[task.origin[:2], task.yaw]
        case "PushSlider":
            return env.data.body("slider").xpos
        case "RotateValve":
            return task.origin
        case "PressButton" | "PegInHole" | "PullLever":
            center = env.data.body("plunger").xpos if env.profile.task == "PressButton" else task.origin
            return np.r_[center, 2 * np.arcsin(task.wall_quat[2])]
        case _:
            raise AssertionError(env.profile.task)


@pytest.mark.parametrize("task", sorted(TASKS))
def test_geometry_from_pixels(task: str) -> None:
    samples = []
    with Environment(f"{task}-Am-UAQuad-Abs-PID-Direct-v0") as env:
        for seed in (42, 43):
            env.reset(seed=seed)
            qpos = env.data.qpos.copy()
            # Expose only the rendering inputs and family, with no observations,
            # random seed, scene descriptors, script or robot controller.
            view = SimpleNamespace(model=env.model, data=env.data, profile=SimpleNamespace(task=task))
            estimate = scene_features(view)
            assert estimate.ndim == 1 and estimate.dtype == np.float32
            np.testing.assert_allclose(estimate, labels(env), atol=0.003 if task == "OpenDoor" else 0.0015, rtol=0)
            np.testing.assert_array_equal(env.data.qpos, qpos)
            samples.append(estimate)
    assert np.array_equal(*samples) == (task == "NDT")


@pytest.mark.parametrize("robot", ["UAQuad", "FAHexa", "OmniHexa"])
def test_repeatable_static_calibration(robot: str) -> None:
    with Environment(f"PegInHole-Am-{robot}-Abs-PID-Direct-v0") as env:
        env.reset(seed=42)
        reference = scene_features(env)
        env.reset(seed=42)
        np.testing.assert_array_equal(reference, scene_features(env))
        np.testing.assert_allclose(reference, labels(env), atol=0.0015, rtol=0)


@pytest.mark.parametrize("robot", ["UAHexa", "EE"])
@pytest.mark.parametrize("task", ["PegInHole", "TossBall", "FrameAssembly"])
def test_visible_landmarks_across_morphologies(robot: str, task: str) -> None:
    with Environment(f"{task}-Am-{robot}-Abs-PID-Direct-v0") as env:
        env.reset(seed=42)
        np.testing.assert_allclose(scene_features(env), labels(env), atol=0.0015, rtol=0)


@pytest.mark.parametrize("task", ["LemonHarvesting", "WipeWindow"])
def test_depth_only_fallback(task: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from ambench_jax.scene_features import _snapshot

    with Environment(f"{task}-Am-UAQuad-Abs-PID-Direct-v0") as env:
        env.reset(seed=42)
        x, y, z, rgb = _snapshot(env, task)
        monkeypatch.setattr("ambench_jax.scene_features._snapshot", lambda *_: (x, y, z, np.zeros_like(rgb)))
        np.testing.assert_allclose(scene_features(env), labels(env), atol=0.0015, rtol=0)


def test_missing_depth_is_explicit_and_does_not_abort_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    from ambench_jax.scene_features import _DIM

    empty = np.zeros((32, 32))
    monkeypatch.setattr("ambench_jax.scene_features._snapshot", lambda *_: (empty, empty, empty, None))
    for task in TASKS:
        with pytest.warns(RuntimeWarning, match="No usable RGB-D landmarks"):
            estimate = scene_features(SimpleNamespace(profile=SimpleNamespace(task=task)))
        np.testing.assert_array_equal(estimate, np.zeros(_DIM[task]))
