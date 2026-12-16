# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct wrist observations and targets on opposite sides of a control interval."""

from pathlib import Path

import numpy as np
import pytest
from ambench_jax.env import Environment
from ambench_jax.recording import Recorder
from ambench_jax.scene_wrist import replay
from ambench_jax_learn.data import Windows

TASK = "PressButton-Am-EE-Abs-PID-Direct-Fast-v0"


def test_wrist_targets_and_full_resolution_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "rgb20"
    out.mkdir()
    frames = []
    with Environment(TASK) as env:
        obs, _ = env.reset(seed=42)
        recorder = Recorder(env, tmp_path, size=0)
        while not env.ended:
            if env.steps in (0, 6):
                frames.append(env.render("ee", 64))
            command = env.expert()
            recorder.append(obs, command, None)
            obs = env.step(command)[0]
        recorder.save_success()
    with np.load(recorder.path, allow_pickle=False) as archive:
        source = dict(archive)
    count = replay(recorder.path, out)
    steps = len(source["state"])
    assert count == steps // 6
    with np.load(out / recorder.path.name, allow_pickle=False) as episode:
        assert episode["fps"] == 20 and episode["sample_stride"] == 6
        assert episode["task_id"] == TASK and episode["native_steps"] == steps
        np.testing.assert_array_equal(episode["state"], source["state"][: count * 6 : 6])
        np.testing.assert_array_equal(episode["action"], source["action"][5::6])
        np.testing.assert_array_equal(episode["rgb"][:2], np.stack(frames))
        assert episode["rgb"].shape == (count, 64, 64, 3)
    with pytest.raises(FileExistsError):
        replay(recorder.path, out)
    windows = Windows.read(out, "jepa", 64, 1, 4, command_history=True, sample_stride=6)
    assert windows.obs[1, -1, -1] == pytest.approx(0.05)
    np.testing.assert_allclose(windows.obs[1, -1, 8:16], source["action"][5], atol=1e-6)

    monkeypatch.setattr(Environment, "render", lambda *args: np.zeros((64, 64, 3), dtype=np.uint8))
    for field in ("state", "action"):
        changed = tmp_path / f"{field}.npz"
        values = source[field].copy()
        values[-1, 0] = np.nextafter(values[-1, 0], np.float32(np.inf))
        np.savez(changed, **{**source, field: values})
        with pytest.raises(ValueError, match=f"{field.capitalize()} mismatch.*tick {steps - 1}"):
            replay(changed, out)
        assert not (out / changed.name).exists()
