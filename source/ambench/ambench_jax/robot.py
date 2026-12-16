# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Task-space inverse kinematics and force control for native MuJoCo evaluation."""

from __future__ import annotations

import math

import mujoco as mj
import numpy as np

from .kinematics import BoundedIK, ToolKinematics
from .morphology import arm_bounds, robot_xml
from .rotors import Rotors

__all__ = ["Robot", "robot_xml"]

_ARMS = {
    "EE": (),
    "UAQuad": ("arm_link1_yaw_joint", "arm_link2_pitch_joint", "arm_link3_pitch_joint", "arm_link4_pitch_joint"),
    "OmniHexa": ("servo1", "servo2", "servo3"),
}
_HEXA_ARM = ("arm_link1_pitch_joint", "arm_link2_pitch_joint", "arm_link3_pitch_joint", "arm_link4_roll_joint")
_GRIPPER = ("arm_lfinger_joint", "arm_rfinger_joint")
_TILT = tuple(f"base_motor_arm{i + 1}" for i in range(6))


class Robot:
    """Apply motor and joint forces, leaving integration and contacts to mj_step.

    Inputs are absolute world xyz, wxyz, optional arm angles, and a gripper
    command from -1 (closed) to +1 (open). A pose without arm angles denotes
    the grasp center, with arm angles it denotes the free-base origin.
    """

    def __init__(
        self,
        model: mj.MjModel,
        data: mj.MjData,
        robot: str,
        controller: str = "PID",
        *,
        ik: str = "analytic",
        drag: bool = False,
        ground_effect: bool = False,
        wall_effect: bool = False,
        saturation: bool = True,
        wind: tuple[float, float, float] = (0.0, 0.0, 0.0),
        response_time: float = 0.0,
        acceleration_limit: float | None = None,
    ) -> None:
        if controller not in ("PID", "L1", "MPC"):
            raise ValueError(f"Unknown controller {controller!r}")
        if ik not in ("analytic", "bounded"):
            raise ValueError(f"Unknown inverse kinematics solver {ik!r}")
        self.model, self.data = model, data
        self.name, self.controller = robot, controller
        self.dt = model.opt.timestep
        self.drag, self.wind = drag, np.array(wind, dtype=float)
        self.underactuated = robot in ("UAQuad", "UAHexa")
        self.rotors = (
            None
            if robot == "EE"
            else Rotors(model, robot, saturation, ground_effect, wall_effect, response_time, acceleration_limit)
        )
        self.thrust = np.empty(0) if self.rotors is None else self.rotors.thrust
        self.arm_names = _ARMS.get(robot, _HEXA_ARM)
        self.tilt_names = _TILT if robot == "OmniHexa" else ()
        names = self.arm_names + _GRIPPER + self.tilt_names
        indices = np.array([model.joint(name).id for name in names])
        self.joints = model.jnt_qposadr[indices]
        self.rates = model.jnt_dofadr[indices]
        self.limits = model.jnt_range[indices]
        self.arm = self.joints[: len(self.arm_names)]
        # Research actuator effort caps in arm, jaw, motor-hinge order.
        arm_limit = 20.0 if robot == "UAHexa" else 1000.0
        jaw_limit = 1000.0 if robot in ("FAHexa", "OmniHexa") else 20.0
        self.effort_limits = np.array(
            [arm_limit] * len(self.arm_names) + [jaw_limit] * 2 + [100.0] * len(self.tilt_names)
        )
        self.fingers = self.joints[len(self.arm_names) : len(self.arm_names) + 2]
        self.gripper_limits = self.limits[len(self.arm_names)]
        self.base = data.body("base_link")
        self.tool = data.body("tool")
        self.link = data.body(model.body_parentid[self.tool.id])
        self.tool_offset = np.empty(3)
        orientation = np.empty(4)
        mj.mju_negQuat(orientation, model.body_quat[self.tool.id])
        mj.mju_rotVecQuat(self.tool_offset, model.body_pos[self.tool.id], orientation)
        joint = model.joint("airframe")
        q = int(joint.qposadr[0])
        u = int(joint.dofadr[0])
        self.pose = slice(q, q + 7)
        self.twist = slice(u, u + 6)
        self.ik = mj.MjData(model)
        self.ik.qpos[self.pose] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        self.ik_tool = self.ik.body("tool")
        self.solver = None
        self.acceleration = np.zeros(model.nv)
        self.effort = np.zeros(model.nv)
        self.integral = np.zeros(6)
        self.adaptation = np.zeros(6)
        self.prediction = np.zeros(6)
        self.previous = np.zeros(7)
        self.last_target = np.zeros(8 + len(self.arm))
        self.velocity = np.zeros(3)
        self.step_count = 0
        self.joint_gain = np.array([4200.0, 120.0])
        self.pos_gain = np.array([190.0, 26.0])
        self.rot_gain = np.array([900.0, 55.0])
        if self.underactuated:
            self.pos_gain = np.array([28.0, 9.0])
            self.rot_gain = np.array([1000.0, 55.0])
        self.mpc = None
        if controller == "MPC" and robot != "FAHexa":
            raise ValueError("The whole-body MPC profile requires FAHexa")
        if (ik == "bounded" and self.arm_names) or controller == "MPC":
            chain = ToolKinematics(model, self.arm, self.rates[: len(self.arm)], self.pose, self.twist)
            arm_limits = self.limits[: len(self.arm)]
            if ik == "bounded":
                arm_limits = arm_bounds(robot, self.arm_names, arm_limits)
                self.solver = BoundedIK(chain, robot, arm_limits)
            if controller == "MPC":
                from .mpc import WholeBodyMPC

                gains = np.repeat([self.pos_gain, self.rot_gain, self.joint_gain], [3, 3, len(self.arm)], axis=0)
                self.mpc = WholeBodyMPC(chain, arm_limits, gains)
                if self.solver is not None:
                    self.mpc.bounds[3:6] = 0.0

    def reset(self, base_pos: np.ndarray | None = None, base_quat: np.ndarray | None = None) -> None:
        """Restore the nominal robot pose and clear history, without resetting the scene."""
        data = self.data
        pose = data.qpos[self.pose]
        pose[:] = self.model.qpos0[self.pose]
        if base_pos is not None:
            pose[:3] = base_pos
        if base_quat is not None:
            pose[3:] = base_quat
            mj.mju_normalize4(pose[3:])
        data.qvel[self.twist] = 0.0
        data.qpos[self.joints] = 0.0
        data.qvel[self.rates] = 0.0
        data.qfrc_applied[self.twist] = 0.0
        data.qfrc_applied[self.rates] = 0.0
        data.qpos[self.fingers] = 0.001
        if self.name == "OmniHexa":
            data.qpos[self.arm] = [-np.pi / 4, 3 * np.pi / 4, 0.0]
            data.qpos[self.fingers] = 0.045
        self.step_count = 0
        self.velocity.fill(0.0)
        self.integral.fill(0.0)
        self.adaptation.fill(0.0)
        self.prediction.fill(0.0)
        self.last_target[:] = np.r_[pose, data.qpos[self.arm], 1.0 if self.name == "OmniHexa" else -1.0]
        if self.solver is not None:
            self.solver.previous = None
            self.solver.error.fill(0.0)
        if self.mpc is not None:
            self.mpc.reset()
        if self.rotors:
            self.rotors.reset()
        mj.mj_forward(self.model, data)

    def observe(self) -> dict[str, np.ndarray]:
        """Return detached poses and velocities at the link origins in world coordinates."""
        width = np.array([self.data.qpos[self.fingers].sum()])
        # The original Omni observation summed its single servo4 angle.
        legacy_width = -0.5 * np.clip(width / 0.09, 0.0, 1.0) if self.name == "OmniHexa" else width.copy()
        obs = {
            "gripper_width": width,
            "link_gripper_width": legacy_width,
            "link_pos": self.link.xpos.copy(),
            "link_quat": self.link.xquat.copy(),
        }
        for prefix, body in (("ee", self.tool), ("base", self.base)):
            twist = np.empty(6)
            mj.mj_objectVelocity(self.model, self.data, mj.mjtObj.mjOBJ_XBODY, body.id, twist, 0)
            obs[f"{prefix}_pos"] = body.xpos.copy()
            obs[f"{prefix}_quat"] = body.xquat.copy()
            obs[f"{prefix}_lin_vel"] = twist[3:]
            obs[f"{prefix}_ang_vel"] = twist[:3]
        if self.arm_names:
            obs["arm_joint_pos"] = self.data.qpos[self.arm]
            obs["arm_joint_vel"] = self.data.qvel[self.rates[: len(self.arm_names)]]
        if self.tilt_names:
            obs["motor_arm_joint_pos"] = self.data.qpos[self.joints[-6:]]
        return obs

    def link_action_to_tool(self, action: np.ndarray) -> np.ndarray:
        """Convert legacy (...,8) absolute actions to grasp-center positions.

        The recorded XYZ targets the link origin but the action quaternion
        already describes the command frame. Observations use the raw link
        quaternion, accessible via link_quat, and must not be used here.
        """
        result = np.array(action, dtype=float, copy=True, order="C")
        if result.shape[-1:] != (8,):
            raise ValueError("Expected 8D absolute EE actions")
        offset = np.empty(3)
        for row in result.reshape(-1, 8):
            mj.mju_normalize4(row[3:7])
            mj.mju_rotVecQuat(offset, self.tool_offset, row[3:7])
            row[:3] += offset
        return result

    def to_base_joint(self, action: np.ndarray) -> np.ndarray:
        """Solve the redundant arm posture, then the exact free-base transform by FK.

        Extend the folded arm smoothly as forward reach increases. Roll is
        assigned to a wrist where available. Underactuated platforms track yaw
        with the base and rely on their joints for the other orientation axes.
        """
        action = np.asarray(action, dtype=float)
        if action.shape != (8,):
            raise ValueError("Expected an 8D end-effector command")
        quat = action[3:7].copy()
        mj.mju_normalize4(quat)
        w, x, y, z = quat
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        reach = max(0.0, min(1.0, (action[0] - 0.45) / 1.0))
        reach *= reach * (3.0 - 2.0 * reach)
        if self.name == "EE":
            angles = ()
        elif self.name == "UAQuad":
            elbow = -0.85 * reach
            angles = (0.0, elbow, elbow, pitch)
        elif self.name == "OmniHexa":
            shoulder = -np.pi / 4 + 1.8 * reach
            angles = (shoulder, np.pi / 2 - shoulder, pitch)
        else:
            shoulder = 1.55 * reach
            angles = (shoulder, 0.65 * shoulder, pitch - 0.35 * shoulder, roll)
        arm = np.clip(angles, *self.limits[: len(self.arm)].T)
        self.ik.qpos[self.arm] = arm
        mj.mj_kinematics(self.model, self.ik)
        base = np.empty(8 + len(self.arm))
        if self.underactuated:
            base[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        else:
            inverse = np.empty(4)
            mj.mju_negQuat(inverse, self.ik_tool.xquat)
            mj.mju_mulQuat(base[3:7], quat, inverse)
        offset = np.empty(3)
        mj.mju_rotVecQuat(offset, self.ik_tool.xpos, base[3:7])
        base[:3] = action[:3] - offset
        base[7:-1] = arm
        base[-1] = action[-1]
        if self.solver is not None:
            return self.solver.solve(action, base)
        return base

    def apply(self, action: np.ndarray, residual: np.ndarray | None = None) -> None:
        """Apply one physics tick. Residuals are world m/s² then optional body rad/s²."""
        action = np.asarray(action, dtype=float)
        if action.shape not in {(8,), (8 + len(self.arm),)} or not np.isfinite(action).all():
            raise ValueError("Invalid or non-finite absolute robot action")
        target = self.to_base_joint(action) if action.size == 8 else action
        data = self.data
        rates = data.qvel[self.twist]
        rotation = self.base.xmat.reshape(3, 3)
        dt = self.dt
        if self.step_count:
            change = np.clip((target[:3] - self.previous[:3]) / dt, -2.0, 2.0)
            self.velocity += (1.0 - math.exp(-dt / 0.045)) * (change - self.velocity)
        self.previous[:] = target[:7]
        if self.mpc is not None:
            if action.size != 8:
                raise ValueError("The whole-body MPC profile expects an absolute tool pose")
            target[2] = max(0.0, target[2])
            if self.step_count % self.mpc.interval == 0:
                position = np.concatenate((data.qpos[self.pose], data.qpos[self.arm]))
                velocity = np.concatenate((rates, data.qvel[self.rates[: len(self.arm)]]))
                velocity[:3] -= self.velocity
                max_x = np.inf if self.solver is None else self.solver.max_x
                self.mpc.solve(action, target, position, velocity, max_x)
            target = self.mpc.command(target)
            if self.solver is not None:
                target[0] = min(target[0], self.solver.max_x)
        self.last_target[:] = target
        error = target[:3] - self.base.xpos
        self.integral[:3] = np.clip(self.integral[:3] + dt * error, -0.15, 0.15)
        acc = self.acceleration[self.twist]
        velocity = rates[:3]
        if self.underactuated:
            # Regulate translation at the center of mass to decouple the
            # response to body angular acceleration from the outer loop.
            velocity = velocity + np.cross(rotation @ rates[3:], self.base.subtree_com - self.base.xpos)
        acc[:3] = self.pos_gain[0] * error + self.pos_gain[1] * (self.velocity - velocity)
        if self.controller == "PID":
            acc[:3] += 15.0 * self.integral[:3]
        if residual is not None:
            residual = np.asarray(residual, dtype=float)
            if residual.shape not in {(3,), (6,)} or not np.isfinite(residual).all():
                raise ValueError("Expected three or six finite acceleration residuals")
            acc[:3] += residual[:3]
        goal = target[3:7].copy()
        mj.mju_normalize4(goal)
        if self.underactuated:
            # Geometric 4-DoF control. The collective can accelerate only
            # along body +Z, so align that axis with the requested force.
            force = acc[:3] - self.model.opt.gravity
            force[2] = max(3.0, force[2])
            force[:2] = np.clip(force[:2], -5.0, 5.0)
            desired = np.empty((3, 3))
            desired[:, 2] = force / np.linalg.norm(force)
            desired[:, 0] = [1.0 - 2.0 * goal[3] ** 2, 2.0 * goal[0] * goal[3], 0.0]
            desired[:, 1] = np.cross(desired[:, 2], desired[:, 0])
            desired[:, 1] /= np.linalg.norm(desired[:, 1])
            desired[:, 0] = np.cross(desired[:, 1], desired[:, 2])
            mj.mju_mat2Quat(goal, desired.ravel())
            acc[:3] = rotation[:, 2] * (force @ rotation[:, 2]) + self.model.opt.gravity
        angle_error = np.empty(3)
        mj.mju_subQuat(angle_error, goal, self.base.xquat)
        self.integral[3:] = np.clip(self.integral[3:] + dt * angle_error, -0.15, 0.15)
        acc[3:] = self.rot_gain[0] * angle_error - self.rot_gain[1] * rates[3:]
        if self.controller == "PID":
            acc[3:] += 80.0 * self.integral[3:]
        elif self.controller == "L1":
            # One-step velocity prediction, piecewise constant disturbance
            # estimate and the 0.3 Hz low-pass adaptive channel.
            if self.step_count:
                estimate = np.clip((rates - self.prediction) / dt, -2.0, 2.0)
                self.adaptation += (1.0 - math.exp(-2.0 * np.pi * 0.3 * dt)) * (estimate - self.adaptation)
            acc -= self.adaptation
            self.prediction[:] = rates + dt * acc
        if residual is not None and len(residual) == 6:
            acc[3:] += residual[3:]
        if self.rotors:
            acc[:] = np.clip(acc, -100.0, 100.0)
        # Inverse dynamics accounts for off-axis arm loads and joint reactions.
        # Only the force achievable through the allocated motors reaches the base.
        lower, upper = self.gripper_limits
        opening = lower + 0.5 * (upper - lower) * (1.0 + np.clip(target[-1], -1.0, 1.0))
        tilt = self.rotors.tilt if self.rotors else ()
        joints = np.concatenate((target[7:-1], [opening, opening], tilt))
        delta = np.clip(joints, *self.limits.T) - data.qpos[self.joints]
        velocity = data.qvel[self.rates]
        joint_acc = self.joint_gain[0] * delta - self.joint_gain[1] * velocity
        # Bound the requested joint velocity at 5 rad/s before applying the
        # servo gain. This preserves damping on impact and avoids an impulsive
        # base reaction when receiving a discontinuous posture target.
        if self.arm_names:
            arm = slice(0, len(self.arm))
            kp, kd = self.joint_gain
            joint_acc[arm] = np.clip(kp * delta[arm], -5.0 * kd, 5.0 * kd) - kd * velocity[arm]
            if self.underactuated:
                # No direct lateral wrench is available to counter a rapid
                # arm sweep. Bound its feed-forward reaction on the airframe.
                joint_acc[arm] = np.clip(joint_acc[arm], -100.0, 100.0)
        jaw = slice(len(self.arm), len(self.arm) + 2)
        joint_acc[jaw] = 14500.0 * delta[jaw] - 180.0 * velocity[jaw]
        if self.tilt_names:
            joint_acc[-6:] = np.clip(11500.0 * delta[-6:] - 155.0 * velocity[-6:], -1000.0, 1000.0)
        self.acceleration[self.rates] = joint_acc
        mj.mj_mulM(self.model, data, self.effort, self.acceleration)
        self.effort += data.qfrc_bias
        data.qfrc_applied[self.rates] = np.clip(self.effort[self.rates], -self.effort_limits, self.effort_limits)
        wrench = self.effort[self.twist]
        if self.rotors:
            wrench[:3] = rotation.T @ wrench[:3]
            wrench[:] = self.rotors.allocate(data, wrench, rotation)
            wrench[:3] = rotation @ wrench[:3]
        if self.drag:
            wrench[:3] -= 0.1 * rates[:3]
        wrench[:3] += self.wind
        data.qfrc_applied[self.twist] = wrench
        self.step_count += 1
