"""Public registry, rendering, control and policy invariants."""

import hashlib
from pathlib import Path

import gymnasium as gym
import jax
import numpy as np
import pytest
from ambench import PROFILES, Environment
from ambench_jax.__main__ import DEFAULT
from ambench_jax.env import HZ
from ambench_jax.policy import VisualServo, WristTracker
from ambench_jax.recording import Recorder
from ambench_jax.servo import initialize, rollout
from ambench_jax_learn.detector import project
from ambench_jax_learn.trajectory import CONFIG, encode


def test_research_registry_and_seeded_reset() -> None:
    # SHA-256 of the sorted unique task_id strings plus newlines at ca6fdc2.
    ids = "".join(name + "\n" for name in sorted(PROFILES)).encode()
    assert hashlib.sha256(ids).hexdigest() == "20373b8e773abd2290c361f92328592e404a5641a91855e94b93f532e05d1cf8"
    with gym.make(DEFAULT, observation_noise=0.002, action_noise=0.0001) as env:
        a, _ = env.reset(seed=51)
        assert env.observation_space.contains(a)
        first = env.step(env.unwrapped.expert())[0]
        b, _ = env.reset(seed=51)
        second = env.step(env.unwrapped.expert())[0]
        for key in a["policy"]:
            np.testing.assert_array_equal(a["policy"][key], b["policy"][key])
            np.testing.assert_array_equal(first["policy"][key], second["policy"][key])


def test_invalid_actions_and_terminal_snapshot(tmp_path: Path) -> None:
    with Environment(DEFAULT) as env:
        obs, _ = env.reset(seed=41)
        with pytest.raises(ValueError):
            env.step(np.zeros(8))
        with pytest.raises(ValueError):
            env.step(np.full(8, np.nan))
        assert env.steps == 0
        env.task.duration = 1 / HZ
        recorder = Recorder(env, tmp_path, size=0)
        command = env.expert()
        recorder.append(obs, command, None)
        _, _, success, timeout, _ = env.step(command)
        assert timeout and not success and env.data.time == pytest.approx(1 / HZ)
        with pytest.raises(RuntimeError):
            env.step(command)
        with pytest.raises(ValueError):
            recorder.save_success()
        assert not recorder.path.exists()


def test_three_cameras_and_wrist_only_detector() -> None:
    with Environment(DEFAULT) as env:
        obs, _ = env.reset(seed=42)
        for camera in ("scene", "base", "ee"):
            depth = env.render(camera, 64, depth=True)
            rgb = env.render(camera, 64)
            assert depth.shape == (64, 64) and np.isfinite(depth).all()
            assert rgb.shape == (64, 64, 3) and rgb.std() > 1
        tracker = WristTracker()
        proprioception = {k: obs[k] for k in ("ee_pos", "ee_quat")}
        tracker.reset(env, proprioception)
        tracker.update(np.zeros((192, 192, 3), np.uint8), proprioception)
        assert tracker.goal is None
        pos = tracker.locate(env, proprioception)
        assert np.linalg.norm(pos - obs["goal_pos"]) < 0.25


def test_servo_gradients_and_manual_restart(tmp_path: Path) -> None:
    params = initialize(jax.random.key(41))
    (loss, _), grads = jax.value_and_grad(rollout, has_aux=True)(params, jax.random.key(42), 8)
    assert np.isfinite(loss)
    assert all(np.isfinite(g).all() for g in jax.tree.leaves(grads))
    assert np.linalg.norm(grads["w2"][:, 3:]) > 0
    path = tmp_path / "servo.npz"
    np.savez(path, **params, step=0)
    player = VisualServo(path)
    with Environment(DEFAULT) as env:
        env.reset(seed=43)
        obs = env.step(env.expert())[0]
        player.reset(env, obs)
        cmd, residual = player.act(env, obs)
        assert cmd.shape == (8,) and residual.shape == (3,)


def test_goal_frame_encoding() -> None:
    actions = np.zeros((11, 8))
    actions[:, 3] = 1.0
    actions[:, :3] = np.linspace([0.5, 0.8, 1.0], [1.9, -0.1, 1.2], 11)
    displacement, motion = encode(actions)
    np.testing.assert_allclose(displacement, [1.4, -0.9, 0.2])
    np.testing.assert_allclose(motion[:, 0], np.linspace(0, 1, CONFIG.horizon))
    np.testing.assert_allclose(motion[:, 1:3], 0.0, atol=1e-12)
    with pytest.raises(ValueError):
        encode(actions[::-1])


def test_projected_endpoint_uses_optical_center_and_correct_image_axes() -> None:
    states = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [-0.5, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0]])
    pixels, depth = project(states, np.array([0.0, 0.0, -2.0]), np.zeros(3), np.eye(3), 60.0, 64)
    np.testing.assert_allclose(pixels, [[31.5, 31.5], [46.5, 39.0]])
    np.testing.assert_allclose(depth, 2.0)
