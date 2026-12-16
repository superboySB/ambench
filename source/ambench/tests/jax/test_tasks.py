# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo task regressions independent of the learned policies."""

import mujoco as mj
import numpy as np
import pytest
from ambench_jax import TASKS
from ambench_jax.env import Environment


@pytest.mark.parametrize("family", TASKS)
def test_expert_episode(family: str) -> None:
    """Run to physical success, including grasp, transport and contact tasks."""
    env = Environment(f"{family}-Am-EE-Abs-PID-Direct-v0")
    initial, _ = env.reset(seed=42)
    assert not env.task.success(env.model, env.data)[0]
    assert env.observation_space.contains(initial)
    qpos = env.data.qpos.copy()
    action = env.expert()
    np.testing.assert_array_equal(qpos, env.data.qpos)
    assert action.shape == (8,)
    for _ in range(round(env.task.duration * 120)):
        obs, _, success, timeout, info = env.step(env.expert())
        if success or timeout:
            break
    assert success, info
    assert not timeout
    assert env.observation_space.contains(obs)
    assert all(info["subtasks"].values()), info["subtasks"]
    if family == "WipeWindow":
        assert env.task.force > 1.25
        assert not obs["stain_visible"].any()
    if family == "LemonHarvesting":
        assert not env.data.eq_active[env.task.stem]
    repeated, _ = env.reset(seed=42)
    for key, value in initial.items():
        np.testing.assert_array_equal(repeated[key], value)
    env.close()


@pytest.mark.parametrize("profile", ["UAHexa-Abs-PID", "FAHexa-Abs-MPC"])
def test_hexa_throw_reaches_bin(profile: str) -> None:
    with Environment(f"TossBall-Am-{profile}-Direct-v0") as env:
        env.reset(seed=44)
        while not env.ended:
            _, _, success, timeout, info = env.step(env.expert())
        assert success and not timeout
        assert info["subtasks"] == {"ball_released": True, "ball_delivered": True}


@pytest.mark.parametrize("seed", [43, 44])
def test_uahexa_lifts_lever_with_limited_arm_torque(seed: int) -> None:
    with Environment("PullLever-Am-UAHexa-Abs-PID-Direct-v0") as env:
        env.reset(seed=seed)
        arm = env.robot.rates[: len(env.robot.arm)]
        lever = env.data.joint("lever_joint")
        assert lever.qpos[0] == 0.0
        while not env.ended:
            _, _, success, timeout, info = env.step(env.expert())
            assert np.max(np.abs(env.data.qfrc_applied[arm])) <= 20.0
            assert lever.qfrc_applied[0] == 0.0
        assert success and not timeout
        assert lever.qpos[0] > np.deg2rad(40)
        assert info["subtasks"] == {"lever_engaged": True, "lever_pulled": True}


def test_button_requires_four_mm_travel() -> None:
    env = Environment("PressButton-Am-UAQuad-Abs-PID-Direct-v0")
    env.reset(seed=31)
    joint = env.data.joint("PlungerSlideJoint")
    assert env.model.body("plunger").mass[0] == pytest.approx(0.02)
    for depth, pressed in ((0.00399, False), (0.004, True)):
        joint.qpos[0] = depth
        mj.mj_forward(env.model, env.data)
        assert env.task.success(env.model, env.data) == (pressed, {})
        assert env.observe()["button_pressed"][0] == float(pressed)
    env.close()


@pytest.mark.parametrize(
    ("family", "joint", "start", "threshold", "inclusive", "engaged", "completed"),
    (
        ("OpenDoor", "Hinge", 0.0, np.deg2rad(20), False, "door_engaged", "door_opened"),
        ("PullLever", "lever_joint", 0.0, np.deg2rad(40), False, "lever_engaged", "lever_pulled"),
        ("PushSlider", "SliderJoint", -0.5, 0.45, True, "slider_engaged", "slider_pushed"),
        ("RotateValve", "base_to_shaft", 0.0, np.deg2rad(170), True, "valve_engaged", "valve_rotated"),
    ),
)
def test_joint_progress(family, joint, start, threshold, inclusive, engaged, completed) -> None:
    env = Environment(f"{family}-Am-EE-Abs-PID-Direct-v0")
    qpos = env.data.joint(joint).qpos
    assert qpos[0] == start
    onset = start + 0.05 * (threshold - start)
    for pos, active, done in (
        (onset - 1e-6, False, False),
        (onset + 1e-6, True, False),
        (threshold - 1e-6, True, False),
        (threshold, True, inclusive),
        (threshold + 1e-6, True, True),
    ):
        qpos[0] = pos
        mj.mj_forward(env.model, env.data)
        assert env.task.success(env.model, env.data) == (done, {engaged: active, completed: done})
    env.close()


@pytest.mark.parametrize("robot", ["EE", "FAHexa", "UAHexa", "OmniHexa", "UAQuad"])
def test_pull_lever_reset_and_first_command(robot: str) -> None:
    with Environment(f"PullLever-Am-{robot}-Abs-PID-Direct-v0") as env:
        obs, _ = env.reset(seed=21)
        identity = [1.0, 0.0, 0.0, 0.0]
        roll = np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2)
        np.testing.assert_allclose(obs["base_quat"], roll if robot == "EE" else identity, atol=1e-6)
        if robot in {"FAHexa", "UAHexa"}:
            assert env.data.joint("arm_link4_roll_joint").qpos[0] == pytest.approx(np.pi / 2)
        expected = roll if robot in {"EE", "FAHexa", "UAHexa"} else identity
        np.testing.assert_allclose(obs["ee_quat"], expected, atol=1e-5)
        np.testing.assert_allclose(env.expert()[3:7], obs["ee_quat"], atol=1e-6)
        assert env.data.joint("lever_joint").qpos[0] == 0.0


@pytest.mark.parametrize("outside", ([0.031, 0.0, 0.0], [0.0, 0.06, 0.06]))
def test_inspection_hold_counts_distinct_frames(outside) -> None:
    env = Environment("NDT-Am-EE-Abs-PID-Direct-v0")
    target = env.task.goal
    pos = target + env.data.body("base_link").xpos - env.robot.link.xpos
    env.robot.reset(base_pos=pos)
    for frame in range(1, 100):
        env.data.time = frame / 120
        for _ in range(2):
            assert not env.task.success(env.model, env.data)[0]
    env.data.time = 100 / 120
    assert env.task.success(env.model, env.data)[0]
    env.data.time = 101 / 120
    env.robot.reset(base_pos=pos + outside)
    assert env.task.success(env.model, env.data) == (False, {"inspection_target_held": False})
    env.robot.reset(base_pos=pos)
    env.data.time = 102 / 120
    assert env.task.success(env.model, env.data) == (False, {"inspection_target_held": False})
    assert env.task.count == 1
    env.close()


@pytest.mark.parametrize(
    ("robot", "mount"),
    (
        ("EE", [0.18, 0.0, 0.0]),
        ("UAHexa", [0.18, 0.0, 0.0]),
        ("FAHexa", [0.18, 0.0, 0.0]),
        ("UAQuad", [0.011, -0.032, -0.135]),
        ("OmniHexa", [0.0, 0.0, 0.320925]),
    ),
)
def test_wipe_attachment_and_gripper_override(robot: str, mount: list[float]) -> None:
    with Environment(f"WipeWindow-Am-{robot}-Abs-PID-Direct-v0") as env:
        command = env.expert()
        assert command[-1] == pytest.approx(-0.6)
        command[-1] = 1.0
        env.step(command)
        assert command[-1] == 1.0
        assert env.executed_action[-1] == pytest.approx(-0.6)
        ee = env.robot.link
        offset = ee.xmat.reshape(3, 3).T @ (env.data.geom("sponge").xpos - ee.xpos)
        np.testing.assert_allclose(offset, mount, atol=1e-9)
        assert env.model.body("sponge_mount").mass[0] == pytest.approx(0.05)


def test_wipe_requires_force_and_proximity_after_grace_period() -> None:
    env = Environment("WipeWindow-Am-EE-Abs-PID-Direct-v0")
    task, model, data = env.task, env.model, env.data
    base_offset = data.body("base_link").xpos - data.site("ee").xpos
    untouched = {f"stain_{i}_removed": False for i in range(4)}
    # The sponge extends 60 mm forward. At 61 mm there is a 1 mm air gap.
    for frame, gap, lateral, contact in (
        (9, 0.055, 0.0, True),
        (10, 0.061, 0.0, False),
        (11, 0.055, 0.35, True),
    ):
        env.robot.reset(base_pos=base_offset + task.stains[0] + [-gap, lateral, 0.0])
        data.time = frame / 120
        assert task.success(model, data) == (False, untouched)
        assert (task.force > 1.25) == contact
    for i, point in enumerate(task.stains):
        env.robot.reset(base_pos=base_offset + point - [0.055, 0.0, 0.0])
        data.time = (12 + i) / 120
        done, subtasks = task.success(model, data)
        assert task.force > 1.25
        assert subtasks[f"stain_{i}_removed"]
        assert task.success(model, data) == (done, subtasks)
        np.testing.assert_array_equal(env.observe()["stain_visible"], model.geom_rgba[task.dots, 3])
    assert done and all(subtasks.values())
    env.reset(seed=0)
    assert env.observe()["stain_visible"].all()
    env.close()


def test_peg_uses_tip_in_tilted_hole_frame() -> None:
    env = Environment("PegInHole-Am-EE-Abs-PID-Direct-v0")
    task, model, data = env.task, env.model, env.data
    pose = data.joint("peg_pose").qpos
    pose[3:] = task.wall_quat
    half = task.half_side
    for depth, side, up, expected in (
        (-0.001, 0.0, 0.0, False),
        (0.001, half + 0.001, 0.0, False),
        (0.001, 0.0, -half - 0.001, False),
        (0.001, 0.95 * half, -0.95 * half, True),
    ):
        pose[:3] = task.origin + (depth - 0.075) * task.normal + side * task.side + up * task.up
        mj.mj_forward(model, data)
        assert task.success(model, data) == (expected, {})
    env.close()


def test_toss_requires_release_and_base_clearance() -> None:
    env = Environment("TossBall-Am-EE-Abs-PID-Direct-v0")
    task, model, data = env.task, env.model, env.data
    assert task.success(model, data) == (False, {"ball_released": False, "ball_delivered": False})
    data.joint("ball_pose").qpos[:3] = task.target + [0.0, 0.0, 0.08]
    for clearance, expected in ((0.69, False), (0.7, True)):
        env.robot.reset(base_pos=task.target + [-clearance, 0.0, 1.0])
        assert task.success(model, data) == (expected, {"ball_released": True, "ball_delivered": expected})
    env.close()


def test_cabinet_checks_height_and_speed_independently_of_door() -> None:
    env = Environment("CabinetPickPlace-Am-EE-Abs-PID-Direct-v0")
    task, model, data = env.task, env.model, env.data
    can = data.joint("can_pose")
    data.joint("pull_door_slide").qpos[0] = -0.20
    for height, speed, expected in (
        (1.669, 0.0, False),
        (1.69, 0.1, False),
        (1.721, 0.0, False),
        (1.69, 0.099, True),
    ):
        can.qpos[2] = height
        can.qvel[1] = speed
        mj.mj_forward(model, data)
        assert task.success(model, data) == (
            expected,
            {"pulling_door_opened": True, "can_lifted": True, "can_placed_on_drawer": expected},
        )
    env.close()


def test_frame_placement_checks_axial_and_radial_error() -> None:
    env = Environment("FrameAssembly-Am-EE-Abs-PID-Direct-v0")
    task, model, data = env.task, env.model, env.data
    for offset, expected in (
        ([0.101, 0.0, 0.0], False),
        ([0.0, 0.04, 0.04], False),
        ([0.099, 0.03, 0.03], True),
    ):
        data.joint("frame_pose").qpos[:3] = task.center + offset
        mj.mj_forward(model, data)
        assert task.success(model, data) == (
            expected,
            {"frame_lifted": True, "frame_placed_on_pegs": expected},
        )
    env.close()


def test_lemon_delivery_requires_open_gripper_and_containment() -> None:
    env = Environment("LemonHarvesting-Am-EE-Abs-PID-Direct-v0")
    task, model, data = env.task, env.model, env.data
    data.eq_active[task.stem] = False
    for height, opening, expected in ((0.171, 0.09, False), (0.1, 0.0898, False), (0.1, 0.09, True)):
        data.joint("lemon_pose").qpos[:3] = task.target + [0.0, 0.0, height]
        data.qpos[env.robot.fingers] = opening / 2
        mj.mj_forward(model, data)
        assert task.success(model, data) == (
            expected,
            {"lemon_grasped_and_detached": False, "lemon_delivered_released": expected},
        )
    env.close()
