# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Historical EE cache conversion, including the distinct observation and command frames."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from ambench_jax.demos import link_to_tool, main
from ambench_jax.env import Environment
from ambench_jax_learn.data import CAMERA
from PIL import Image
from scipy.spatial.transform import Rotation


@pytest.mark.parametrize("robot", ["UAQuad", "FAHexa", "UAHexa", "OmniHexa", "EE"])
def test_link_to_tool_matches_mujoco(robot: str) -> None:
    with Environment(f"PressButton-Am-{robot}-Abs-PID-Direct-v0") as env:
        obs, _ = env.reset(seed=42)
        legacy = np.concatenate([obs["link_pos"], obs["link_quat"], obs["link_gripper_width"]])
        native = env.state(obs)
        native[3:7] = Rotation.from_quat(native[3:7], scalar_first=True).as_quat(canonical=True, scalar_first=True)
        state = np.stack([legacy, legacy])
        state[1, 3:7] *= -1
        actions = np.array([[0.1, -0.2, 0.6, 1, 0, 0, 0, 1], [0.8, 0.4, 0.2, 0.6, 0, -0.8, 0, -1]])
        expected = env.robot.link_action_to_tool(actions)
        actions[1, 3:7] *= -2
        measured, commands = link_to_tool(state, actions, robot)
        np.testing.assert_allclose(measured, np.stack([native, native]), atol=2e-7)
        np.testing.assert_allclose(commands, expected, atol=2e-7)
        assert state[1, 3] == -legacy[3] and actions[1, 3] == -1.2


def test_serial_and_parallel_conversion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = {
        "fps": 120,
        "total_episodes": 2,
        "total_frames": 2,
        "features": {"action": {"shape": [8]}, CAMERA: {"dtype": "image"}},
        "ambench": {"state_keys": ["ee_pos", "ee_quat", "gripper_width"]},
    }
    (tmp_path / "meta").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    image = io.BytesIO()
    Image.new("RGB", (8, 8), (43, 55, 82)).save(image, format="PNG")
    rows = [
        {
            "episode_index": i,
            "frame_index": 0,
            "observation.state": [i, 0, 0, 0.5, -0.5, -0.5, 0.5, 0.07],
            "action": [i, 0, 0, 1, 0, 0, 0, -1],
            CAMERA: {"bytes": image.getvalue()},
        }
        for i in (0, 1)
    ]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data/episodes.parquet")
    for workers in ("1", "2"):
        out = tmp_path / f"workers-{workers}"
        args = ["demos", "--dataset", str(tmp_path), "--out", str(out), "--size", "8", "--workers", workers]
        monkeypatch.setattr(sys, "argv", [*args, "--link-to-tool", "UAQuad"])
        main()
        assert json.loads((out / "lengths.json").read_text()) == [1, 1]
        for i in (0, 1):
            with np.load(out / f"episode-{i:06}.npz") as episode:
                pose = [i + 0.075, 0.011, 0.032, 1, 0, 0, 0]
                np.testing.assert_allclose(episode["state"][0], [*pose, 0.07], atol=1e-7)
                np.testing.assert_allclose(episode["action"][0], [*pose, -1], atol=1e-7)
                np.testing.assert_array_equal(episode["rgb"][0, 0, 0], [43, 55, 82])


def test_reject_base_joint_commands() -> None:
    with pytest.raises(ValueError, match="8D"):
        link_to_tool(np.zeros((1, 12)), np.zeros((1, 12)), "UAQuad")
