# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Small self-contained tests for optional visual-only robot geometry."""

import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
from ambench_jax.env import Environment
from ambench_jax.mesh_export import _attachment, _msh
from ambench_jax.recording import Recorder


def write_visual(directory: Path, robot: str, body: str, **fields: object) -> Path:
    vertices = 0.02 * np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    binary = _msh(vertices, faces)
    digest = hashlib.sha256(binary).hexdigest()
    part = dict(body=body, sha256=digest, faces=len(faces), rgba=[0.7, 0.7, 0.7, 1.0], **fields)
    (directory / f"{robot}.json").write_text(json.dumps([part]), encoding="utf-8")
    file = directory / f"{digest}.msh"
    file.write_bytes(binary)
    return file


@pytest.mark.parametrize("robot", ["EE", "UAQuad", "FAHexa", "UAHexa"])
def test_slide_mesh_mapping(robot: str) -> None:
    left = _attachment(robot, "manipulation_lfinger_link")
    right = _attachment(robot, "manipulation_rfinger_link")
    assert {left, right} == {"arm_lfinger_link", "arm_rfinger_link"}
    assert (left == "arm_rfinger_link") == (robot in ("FAHexa", "UAHexa"))


def test_visuals_leave_mass_contacts_and_recorded_motion_unchanged(tmp_path: Path) -> None:
    asset = write_visual(tmp_path, "EE", "base_link")
    task = "PressButton-Am-EE-Abs-PID-Direct-Fast-v0"
    with Environment(task) as plain, Environment(task, robot_meshes=tmp_path) as detailed:
        plain.reset(seed=42)
        obs, _ = detailed.reset(seed=42)
        recorder = Recorder(detailed, tmp_path, size=0)
        np.testing.assert_array_equal(plain.model.body_mass, detailed.model.body_mass)
        np.testing.assert_array_equal(plain.model.body_inertia, detailed.model.body_inertia)
        mesh = detailed.model.geom("scorpion_0")
        assert mesh.contype[0] == mesh.conaffinity[0] == 0
        assert detailed.model.nmeshface == 4
        assert not np.array_equal(plain.render("ee", 96), detailed.render("ee", 96))
        while not plain.ended:
            command = plain.expert()
            recorder.append(obs, command, None)
            plain.step(command)
            obs = detailed.step(command)[0]
        assert detailed.success and plain.success
        np.testing.assert_array_equal(plain.data.qpos, detailed.data.qpos)
        recorder.save_success()
        with np.load(recorder.path, allow_pickle=False) as data:
            assert json.loads(data["options"].item())["robot_meshes"] == str(tmp_path)
    asset.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupted robot mesh"):
        Environment(task, robot_meshes=tmp_path)


def test_omni_display_turns_only_once_and_keeps_sponge(tmp_path: Path) -> None:
    write_visual(tmp_path, "OmniHexa", "end_effector", pivot=[0.0, 0.0, 0.073425])
    with Environment("WipeWindow-Am-OmniHexa-Abs-PID-Direct-v0", robot_meshes=tmp_path) as env:
        obs, _ = env.reset(seed=42)
        assert env.model.geom("sponge").rgba[3] == 1.0
        assert env.model.geom("arm_lfinger_pad").rgba[3] == 0.0
        state = env.data.qpos.copy()
        env.prepare_display(env.data)
        mesh = env.data.geom("servo4_mesh")
        first = mesh.xmat.copy()
        env.prepare_display(env.data)
        np.testing.assert_array_equal(mesh.xmat, first)
        np.testing.assert_array_equal(env.data.qpos, state)
        env.data.qpos[env.robot.fingers] = 0.0
        mj.mj_forward(env.model, env.data)
        env.prepare_display(env.data)
        assert not np.allclose(first, mesh.xmat)
        recorder = Recorder(env, tmp_path, size=0)
        command = np.r_[obs["ee_pos"], obs["ee_quat"], 1.0]
        recorder.append(obs, command, None)
        assert command[-1] == 1.0 and recorder.actions[-1][-1] == -0.6
