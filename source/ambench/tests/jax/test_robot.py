# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Numerical regressions for the aircraft, frames and force pipeline."""

from __future__ import annotations

import mujoco as mj
import numpy as np
import pytest
from ambench_jax.env import Environment
from ambench_jax.robot import Robot, robot_xml

# Research asset masses (kg), nominal tool centers (m) and open jaw gaps (m).
AIRFRAMES = {
    "EE": (6.02, (0.18, 0.0, 1.0), 0.09),
    "UAQuad": (4.4069261, (0.35160177, -0.00009763, 0.74249878), 0.10),
    "UAHexa": (6.635, (0.407, 0.0, 1.12375), 0.09),
    "FAHexa": (6.635, (0.407, 0.0, 1.12375), 0.09),
    "OmniHexa": (3.345, (0.08037763, 0.0, 1.20662237), 0.09),
}


def aircraft(name: str, **options: object) -> Robot:
    xml = f"""
    <mujoco>
      <compiler angle="radian"/>
      <option timestep="{1 / 240}" integrator="implicitfast"/>
      <worldbody>
        <geom type="plane" size="4 4 .1"/>
        <geom type="box" pos=".52 0 1" size=".01 1 1"/>
        {robot_xml(name)}
      </worldbody>
    </mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    robot = Robot(model, mj.MjData(model), name, **options)
    robot.reset()
    return robot


@pytest.mark.parametrize("name", AIRFRAMES)
def test_asset_alignment_and_legacy_pose(name: str) -> None:
    robot = aircraft(name)
    mass, center, _ = AIRFRAMES[name]
    obs = robot.observe()
    assert robot.model.body("base_link").subtreemass[0] == pytest.approx(mass, abs=1.0e-6)
    np.testing.assert_allclose(obs["ee_pos"], center, atol=1.0e-6)
    np.testing.assert_allclose(obs["ee_quat"], [1.0, 0.0, 0.0, 0.0], atol=1.0e-5)
    np.testing.assert_allclose(robot.data.camera("ee").xmat.reshape(3, 3)[:, 2], [-1.0, 0.0, 0.0], atol=2.0e-5)
    old = np.r_[obs["link_pos"], obs["ee_quat"], -1.0]
    new = np.r_[obs["ee_pos"], obs["ee_quat"], -1.0]
    np.testing.assert_allclose(robot.link_action_to_tool([old, old]), [new, new], atol=1.0e-8)
    if name == "OmniHexa":
        np.testing.assert_allclose(obs["link_gripper_width"], [-0.5])
    else:
        np.testing.assert_allclose(obs["link_gripper_width"], obs["gripper_width"])


@pytest.mark.parametrize("name", AIRFRAMES)
def test_power_off_and_controlled_hover(name: str) -> None:
    robot = aircraft(name)
    obs = robot.observe()
    # With motors off the robot is a free body, it must fall under gravity.
    mj.mj_step(robot.model, robot.data, nstep=24)
    assert robot.base.xpos[2] < 0.96
    robot.reset()
    command = np.r_[obs["ee_pos"], 1.0, 0.0, 0.0, 0.0, 1.0]
    for _ in range(240):
        robot.apply(command)
        mj.mj_step(robot.model, robot.data)
    actual = robot.observe()
    np.testing.assert_allclose(actual["ee_pos"], obs["ee_pos"], atol=0.002)
    np.testing.assert_allclose(actual["gripper_width"], [AIRFRAMES[name][2]], atol=0.0005)
    if robot.rotors:
        assert (robot.thrust >= 0.0).all() and (robot.thrust <= 23.0).all()
        wrench = robot.data.qfrc_applied[robot.twist]
        assert wrench[2] == pytest.approx(AIRFRAMES[name][0] * 9.81, rel=0.002)


def test_omni_measured_tilt_and_reset() -> None:
    robot = aircraft("OmniHexa")
    command = np.r_[robot.tool.xpos, 1.0, 0.0, 0.0, 0.0, 1.0]
    command[1] += 0.025
    robot.apply(command)
    assert np.max(abs(robot.rotors.tilt)) > 0.05
    # At trim the physical thrust axes are still vertical.
    assert abs(robot.data.qfrc_applied[robot.twist][1]) < 1.0e-6
    for _ in range(20):
        mj.mj_step(robot.model, robot.data)
        robot.apply(command)
    assert np.max(abs(robot.observe()["motor_arm_joint_pos"])) > 0.01
    assert robot.data.qfrc_applied[robot.twist][1] > 0.01
    robot.reset()
    np.testing.assert_array_equal(robot.observe()["motor_arm_joint_pos"], np.zeros(6))
    np.testing.assert_array_equal(robot.thrust, np.zeros(6))


def test_rotor_response_and_speed_slew() -> None:
    robot = aircraft("UAQuad", response_time=0.05, acceleration_limit=1.0)
    command = np.r_[robot.tool.xpos, 1.0, 0.0, 0.0, 0.0, -1.0]
    robot.apply(command)
    np.testing.assert_allclose(robot.thrust, 23.0 * robot.dt**2)
    robot.apply(command)
    np.testing.assert_allclose(robot.thrust, 23.0 * (2.0 * robot.dt) ** 2)
    with pytest.raises(ValueError, match="saturation"):
        aircraft("UAQuad", response_time=0.02, saturation=False)


def test_proximity_effects_and_drag() -> None:
    robot = aircraft("UAQuad", wall_effect=True, ground_effect=True, drag=True)
    robot.reset(base_pos=[0.0, 0.0, 0.45])
    force = np.array([0.0, 0.0, 40.0, 0.0, 0.0, 0.0])
    wrench = robot.rotors.allocate(robot.data, force, np.eye(3))
    assert wrench[0] > 0.0
    assert wrench[2] > force[2]
    robot.data.qvel[0] = 0.3
    mj.mj_forward(robot.model, robot.data)
    command = np.r_[robot.tool.xpos, 1.0, 0.0, 0.0, 0.0, -1.0]
    robot.apply(command)
    baseline = robot.data.qfrc_applied.copy()
    robot.drag = False
    robot.integral.fill(0.0)
    robot.apply(command)
    assert robot.data.qfrc_applied[0] - baseline[0] == pytest.approx(0.03)


@pytest.mark.parametrize("name", AIRFRAMES)
def test_physical_press(name: str) -> None:
    env = Environment(f"PressButton-Am-{name}-Abs-PID-Direct-v0", saturation=True)
    try:
        env.reset(seed=42)
        contact = False
        plunger = env.model.geom("button").id
        while not env.ended:
            _, _, success, _, _ = env.step(env.expert())
            contact |= any(plunger in (c.geom1, c.geom2) for c in env.data.contact)
        assert contact and success
        assert env.data.joint("PlungerSlideJoint").qpos[0] >= 0.004
    finally:
        env.close()


def test_tool_jacobian_at_rotated_base() -> None:
    robot = aircraft("FAHexa", ik="bounded")
    chain = robot.solver.chain
    xyz = np.array([0.15, -0.3, 1.0])
    quat = np.array([0.5, 0.5, 0.5, 0.5])
    joints = np.array([0.5, 0.2, -0.3, 0.4])
    goal = np.r_[xyz, quat, 0.0]
    chain.linearize(xyz, quat, joints, goal)
    goal[:3] = chain.tool.xpos
    goal[3:7] = chain.tool.xquat
    error, jacobian = chain.linearize(xyz, quat, joints, goal)
    np.testing.assert_allclose(error, 0.0, atol=1.0e-10)
    for direction in np.eye(10):
        epsilon = 1.0e-7
        rotated = quat.copy()
        mj.mju_quatIntegrate(rotated, direction[3:6], epsilon)
        moved, _ = chain.linearize(xyz + epsilon * direction[:3], rotated, joints + epsilon * direction[6:], goal)
        np.testing.assert_allclose(-moved / epsilon, jacobian @ direction, atol=1.0e-6)


def test_bounded_ik_joint_and_wall_constraints() -> None:
    env = Environment("PressButton-Am-FAHexa-Abs-PID-Direct-v0", ik="bounded")
    try:
        env.reset(seed=42)
        robot = env.robot
        solver = robot.solver
        qpos = env.data.qpos.copy()
        assert solver.max_x == pytest.approx(env.data.body("wall").xpos[0] - 0.05 - 0.85)
        for x in (0.8, 1.65, 1.925, 2.01, 3.5):
            target = robot.to_base_joint(np.array([x, 0.1, 0.95, 1.0, 0.0, 0.0, 0.0, -1.0]))
            assert target[0] <= solver.max_x and target[2] >= 0.0
            np.testing.assert_array_equal(target[3:7], [1.0, 0.0, 0.0, 0.0])
            assert np.all(target[7:-1] >= solver.lower) and np.all(target[7:-1] <= solver.upper)
            if x < 3:
                assert np.linalg.norm(solver.error) < 1.0e-5
            else:
                assert solver.error[0] > 1.0
                assert target[7] == pytest.approx(2.268928)
        # Kinematic predictions must leave the physical state untouched.
        np.testing.assert_array_equal(env.data.qpos, qpos)
    finally:
        env.close()


def test_whole_body_mpc_replans_from_measurements() -> None:
    robot = aircraft("FAHexa", controller="MPC", saturation=False)
    mpc = robot.mpc
    goal = np.r_[robot.tool.xpos + [0.09, 0.06, 0.035], 1.0, 0.0, 0.0, 0.0, -1.0]
    nominal = robot.to_base_joint(goal)
    robot.apply(goal)
    first_plan = mpc.plan.copy()
    assert mpc.stages * mpc.dt == pytest.approx(0.8)
    assert 0.0 < mpc.cost[1] < mpc.cost[0]
    assert np.all(np.abs(first_plan) <= mpc.bounds)
    assert np.linalg.norm(first_plan[0, :6]) > 0.01
    assert np.linalg.norm(first_plan[0, 6:]) > 0.01
    assert np.linalg.norm(first_plan[-1] - first_plan[0]) > 0.01
    np.testing.assert_allclose(robot.last_target[:3], nominal[:3] + first_plan[0, :3])
    for _ in range(mpc.interval - 1):
        mj.mj_step(robot.model, robot.data)
        robot.apply(goal)
        np.testing.assert_array_equal(mpc.plan, first_plan)
    mj.mj_step(robot.model, robot.data)
    robot.apply(goal)
    assert np.linalg.norm(mpc.plan - first_plan) > 0.005
    robot.reset()
    np.testing.assert_array_equal(mpc.plan, 0.0)
