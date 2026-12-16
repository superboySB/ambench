"""Public registry, rendering, control and policy invariants."""

import hashlib
from pathlib import Path

import gymnasium as gym
import jax
import numpy as np
import pytest
from ambench import PROFILES, Environment
from ambench_jax.__main__ import DEFAULT, main
from ambench_jax.env import HZ
from ambench_jax.policy import PressMotion, VisualServo, WristTracker
from ambench_jax.recording import Recorder
from ambench_jax.servo import initialize, rollout
from ambench_jax_learn.detector import project
from ambench_jax_learn.trajectory import CONFIG, MotionPolicy, encode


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


def test_classifier_depth_with_a_one_pixel_contour_bias() -> None:
    """A one-pixel foreground erosion at long range should not dominate the final fit."""
    with Environment(DEFAULT) as env:
        tracker = WristTracker()
        tracker.reset(env, env.observe())
        tracker.mask = lambda rgb: rgb[..., 0] > 0
        y, x = np.indices((192, 192)) - 95.5
        for depth in (1.65, 1.55, 1.4, 1.05, 0.85, 0.7, 0.6, 0.5, 0.45, 0.4, 0.36):
            radius = 0.05 * tracker.focal / depth
            if radius < 8:
                radius -= 1
            image = np.zeros((192, 192, 3), np.uint8)
            image[x * x + y * y < radius**2, 0] = 255
            position = np.array([2 - depth, 0, 1]) - tracker.mount
            tracker.update(image, dict(ee_pos=position, ee_quat=[1.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(tracker.goal, [2.0, 0.0, 1.0], atol=0.025)


def test_motion_low_level_tracks_waypoints_at_ten_hz(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep one active path from the forward waypoint error to both servo heads.
    # The first waypoint is stationary, so following the final goal immediately
    # would produce the wrong first command and residual.
    params = {name: np.zeros_like(value) for name, value in initialize(jax.random.key(42)).items()}
    params["w0"][0, 0] = params["w1"][0, 0] = 1.0
    params["w2"][0, [0, 3]] = 1.0
    params["b2"][[0, 3]] = [0.2, 0.1]
    servo = tmp_path / "servo.npz"
    np.savez(servo, **params, step=10)
    motion = tmp_path / "motion.npz"
    np.savez(motion, duration=12, mean=np.zeros(4), scale=np.ones(4), step=20)

    def sample(self: MotionPolicy, displacement: np.ndarray) -> np.ndarray:
        assert displacement.shape == (3,) and displacement[0] > 1.0
        return np.array([[0.0, 0.0, 0.0, 1.6], [1.0, 0.0, 0.0, -1.8]])

    monkeypatch.setattr(MotionPolicy, "sample", sample)
    player = PressMotion(motion, seed=42, low_level=servo)
    with Environment(DEFAULT) as env:
        obs, _ = env.reset(seed=42)
        monkeypatch.setattr(env, "expert", lambda: pytest.fail("Policy queried the script"))
        # Simulate resuming after manual control, with wrist camera and pose only.
        obs = env.step(np.r_[obs["ee_pos"], obs["ee_quat"], 1.0])[0]
        pose = {key: obs[key] for key in ("ee_pos", "ee_quat")}
        player.reset(env, pose)
        position = pose["ee_pos"].astype(float)
        speed = 0.0
        for tick in range(14):
            command, residual = player.act(env, pose)
            if tick in (0, 12):
                dx = 0.0 if tick == 0 else player.destination[0] - position[0]
                activation = np.tanh(np.tanh(dx))
                speed = 0.65 * speed + 0.35 * 0.38 * np.tanh(activation + 0.2)
                acceleration = 0.25 * np.tanh(activation + 0.1)
            position[0] += speed / HZ
            np.testing.assert_allclose(command[:3], position, atol=1e-8)
            np.testing.assert_allclose(residual, [acceleration, 0.0, 0.0], atol=1e-7)
            np.testing.assert_array_equal(command[3:7], [1.0, 0.0, 0.0, 0.0])
            assert command[-1] == pytest.approx(max(-1.0, 1.0 - tick / 6))
            obs = env.step(command, residual=residual)[0]
            pose = {key: obs[key] for key in ("ee_pos", "ee_quat")}


def test_low_level_requires_motion(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setattr("sys.argv", ["am", "eval", "--low-level", "servo.npz"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "--low-level requires a --motion" in capsys.readouterr().err


def test_action_horizon_override_requires_checkpoint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr("sys.argv", ["am", "eval", "--execute", "12"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "--execute requires" in capsys.readouterr().err
