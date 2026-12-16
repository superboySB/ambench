# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Causal JEPA replanning, wrist camera cadence and low-level integration."""

import json
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np
import pytest
from ambench_jax.env import Environment
from ambench_jax.policy import PressMotion
from ambench_jax.servo import initialize
from ambench_jax_learn.jepa import FORMAT, FRAMES, SIZE, TASK, JepaACT, JepaConfig, JepaMotion
from flax.traverse_util import flatten_dict


def checkpoint(path: Path, config: JepaConfig, **weights: np.ndarray) -> None:
    np.savez(
        path,
        policy=FORMAT,
        task=TASK,
        config=json.dumps(asdict(config)),
        duration=5 * (FRAMES - 1),
        step=1,
        mean=np.zeros(4),
        scale=np.ones(4),
        center=np.zeros(4),
        std=np.ones(4),
        **weights,
    )


def test_causal_chunks_and_restarts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "jepa.npz"
    checkpoint(path, JepaConfig())
    policy = PressMotion(path, seed=42)
    assert isinstance(policy.model, JepaMotion)
    calls, renders = [], []

    def chunk(index, state, image, goal, previous):
        assert image is renders[-1]
        calls.append((index, state.copy(), goal.copy(), previous.copy()))
        # Each new plan differs from the old one at the same phase. This makes
        # both the continuity of progress and the exact blending window visible.
        phase = (index + np.arange(policy.model.config.horizon)) / (FRAMES - 1)
        return np.column_stack((phase, np.full_like(phase, 0.003 * index), phase**2, 1 - 2 * phase))

    monkeypatch.setattr(policy.model, "chunk", chunk)
    with Environment(TASK) as env:
        obs, _ = env.reset(seed=42)
        inputs = {k: obs[k].copy() for k in ("ee_pos", "ee_quat", "gripper_width")}
        camera = env.render("ee", 192)

        def render(name, size):
            assert (name, size) == ("ee", 192)
            renders.append(camera.copy())
            return renders[-1]

        monkeypatch.setattr(env, "render", render)
        monkeypatch.setattr(env, "expert", lambda: pytest.fail("Unexpected scripted policy call"))
        env.steps = 7
        policy.reset(env, inputs)
        assert policy.motion.shape == (FRAMES, 4)
        np.testing.assert_array_equal(calls[0][3], [0, 0, 0, 1])
        destination = policy.destination.copy()
        for tick in range(policy.model.duration + 17):
            env.steps = 7 + tick
            inputs["ee_pos"] = obs["ee_pos"] + np.array([tick / 10000, 0, 0])
            inputs["gripper_width"] = np.array([0.025])
            previous = policy.previous.copy()
            command, residual = policy.act(env, inputs)
            assert residual is None
            assert len(renders) == 1 + tick // 12
            destination += 0.035 * (policy.goal - destination)
            np.testing.assert_allclose(policy.destination, destination)
            if tick == 20:
                assert calls[-1][0] == 4
                np.testing.assert_allclose(calls[-1][1], [0.002, 0, 0, 0.025])
                np.testing.assert_allclose(calls[-1][2], destination - policy.start)
                np.testing.assert_array_equal(calls[-1][3], previous)
                np.testing.assert_allclose(policy.motion[4:8, 1], [0.0, 0.004, 0.008, 0.012])
            fraction = min(tick / policy.model.duration, 1.0)
            assert command[-1] == pytest.approx(1 - 2 * fraction)
            assert policy.previous[0] == pytest.approx(fraction)
        assert [c[0] for c in calls] == list(range(0, FRAMES, 4))
        np.testing.assert_allclose(policy.previous, policy.motion[-1])
        table = policy.motion
        policy.reset(env, inputs)
        assert policy.motion is not table and policy.start_tick == env.steps
        assert calls[-1][0] == 0 and policy.planned_until == 16
        np.testing.assert_array_equal(calls[-1][3], [0, 0, 0, 1])


def test_jepa_forward_with_servo(tmp_path: Path) -> None:
    config = JepaConfig(width=16)
    shapes = ((1, 4), (1, SIZE, SIZE, 3), (1, 3), (1, 1), (1, 4))
    inputs = [np.zeros(shape, np.float32) for shape in shapes]
    params = JepaACT(config).init(jax.random.key(3), *inputs)["params"]
    path = tmp_path / "real.npz"
    checkpoint(path, config, **{f"w/{k}": v for k, v in flatten_dict(params, sep="/").items()})
    servo = tmp_path / "servo.npz"
    np.savez(servo, **initialize(jax.random.key(10)), step=5)
    policy = PressMotion(path, seed=9, low_level=servo)
    with Environment(TASK) as env:
        obs, _ = env.reset(seed=42)
        policy.reset(env, obs)
        for tick in range(22):
            command, residual = policy.act(env, obs)
            assert command.shape == (8,) and np.isfinite(command).all() and abs(command[-1]) <= 1
            assert residual.shape == (3,) and np.isfinite(residual).all()
            if tick % 12 == 0:
                held = residual.copy()
            np.testing.assert_array_equal(residual, held)
            obs = env.step(command, residual=residual)[0]
        assert policy.planned_until == config.replan + config.horizon
