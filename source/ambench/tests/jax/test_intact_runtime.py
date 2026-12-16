# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Short INTACT action chunks share the wrist image already used for tracking."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ambench_jax.env import Environment
from ambench_jax.policy import PressMotion
from ambench_jax_learn.jepa import FRAMES, TASK


@pytest.mark.parametrize("replan", [1, 2])
def test_short_intact_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replan: int) -> None:
    path = tmp_path / "intact.npz"
    np.savez(path, policy="intact-v1")
    calls, renders = [], []

    class ShortMotion:
        def __init__(self, source):
            assert source == path
            self.config = SimpleNamespace(horizon=3, replan=replan)
            self.duration = (FRAMES - 1) * 5

        def chunk(self, index, state, image, goal, previous):
            assert image is renders[-1]
            assert state.shape == (4,) and goal.shape == (3,)
            calls.append((index, previous.copy()))
            phase = (index + np.arange(self.config.horizon)) / (FRAMES - 1)
            lateral = np.full_like(phase, index * 0.001)
            return np.column_stack([phase, lateral, -phase * 0.02, 1 - 2 * phase])

    monkeypatch.setattr("ambench_jax_learn.intact.IntactMotion", ShortMotion)
    player = PressMotion(path, seed=0)
    assert isinstance(player.model, ShortMotion)
    with Environment(TASK) as env:
        obs, _ = env.reset(seed=42)
        pose = {key: obs[key] for key in ("ee_pos", "ee_quat", "gripper_width")}
        wrist = env.render("ee", 192)

        def capture(name, size):
            assert (name, size) == ("ee", 192)
            renders.append(wrist.copy())
            return renders[-1]

        monkeypatch.setattr(env, "render", capture)
        player.reset(env, pose)
        np.testing.assert_array_equal(calls[0][1], [0, 0, 0, 1])
        for tick in range(player.model.duration + 14):
            env.steps = tick
            old = player.previous.copy()
            count = len(calls)
            command, residual = player.act(env, pose)
            if len(calls) != count:
                np.testing.assert_array_equal(calls[-1][1], old)
            if tick == 5 * replan:
                # At most two old frames overlap. Keep the current waypoint
                # and mix only the one remaining common frame, if present.
                expected = [0, 0.0005, 0.001] if replan == 1 else [0, 0.002, 0.002]
                np.testing.assert_allclose(player.motion[replan : replan + 3, 1], expected)
            assert len(renders) == tick // 12 + 1
            progress = min(1.0, tick / player.model.duration)
            assert player.previous[0] == pytest.approx(progress)
            assert command[-1] == pytest.approx(1 - 2 * progress)
            assert residual is None
        assert [index for index, _ in calls] == list(range(0, FRAMES, replan))
        assert player.planned_until == FRAMES
        np.testing.assert_array_equal(player.previous, player.motion[-1])
