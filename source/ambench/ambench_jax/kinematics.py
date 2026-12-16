# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo floating-base pose derivatives and constrained inverse kinematics."""

from __future__ import annotations

import mujoco as mj
import numpy as np


class ToolKinematics:
    """Evaluate the endpoint and its spatial Jacobian without touching a rollout."""

    def __init__(self, model: mj.MjModel, arm: np.ndarray, arm_rates: np.ndarray, pose: slice, twist: slice) -> None:
        self.model = model
        self.data = mj.MjData(model)
        self.arm = arm
        self.pose = pose
        self.tool = self.data.body("tool")
        self.columns = np.concatenate((np.arange(twist.start, twist.stop), arm_rates))
        self.jacobian = np.empty((6, model.nv))
        self.error = np.empty(6)

    def linearize(
        self, xyz: np.ndarray, quat: np.ndarray, joints: np.ndarray, goal: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return goal error and endpoint geometric Jacobian in world coordinates."""
        pose = self.data.qpos[self.pose]
        pose[:3] = xyz
        pose[3:] = quat
        self.data.qpos[self.arm] = joints
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)
        mj.mj_jacBody(self.model, self.data, self.jacobian[:3], self.jacobian[3:], self.tool.id)
        self.error[:3] = goal[:3] - self.tool.xpos
        mj.mju_subQuat(self.error[3:], goal[3:7], self.tool.xquat)
        self.error[3:] = self.tool.xmat.reshape(3, 3) @ self.error[3:]
        return self.error.copy(), self.jacobian[:, self.columns]


class BoundedIK:
    """Jointly optimize base and arm with projected, damped least squares.

    Warm-start from the previous feasible posture. Keep the base above ground
    and clear of frontal obstacles, and respect the joint and attitude masks
    of the robot profile. The scene remains under physical contact control.
    """

    def __init__(self, chain: ToolKinematics, name: str, limits: np.ndarray) -> None:
        self.chain = chain
        self.lower, self.upper = limits.T
        self.previous: np.ndarray | None = None
        self.max_x = np.inf
        clearance = {"UAQuad": 0.15, "FAHexa": 0.85, "UAHexa": 0.8, "OmniHexa": 0.3}[name]
        # Door hinges and cabinet slides have a fixed world X origin even
        # though they are defined in the moving object's parent coordinates.
        offsets = {"wall": 0.05, "inspection_wall": 0.05, "window": 0.005, "door": 0.025, "pulling_door": 0.15}
        mj.mj_kinematics(chain.model, chain.data)
        for index in range(1, chain.model.nbody):
            body = chain.data.body(index)
            if body.name in offsets:
                self.max_x = min(self.max_x, body.xpos[0] - offsets[body.name] - clearance)
        self.free = np.ones(len(limits) + 6, dtype=bool)
        if name == "FAHexa":
            self.free[3:6] = False
        elif name in ("UAHexa", "UAQuad"):
            self.free[3:5] = False
        self.error = np.zeros(6)

    def solve(self, goal: np.ndarray, initial: np.ndarray) -> np.ndarray:
        """Return a feasible base/joint target, exposing residuals on unreachable poses."""
        target = initial.copy() if self.previous is None else self.previous.copy()
        target[-1] = goal[-1]
        if not self.free[5]:
            target[3:7] = [1.0, 0.0, 0.0, 0.0]
        target[0] = min(target[0], self.max_x)
        target[2] = max(target[2], 0.0)
        target[7:-1] = np.clip(target[7:-1], self.lower, self.upper)
        dimension = len(self.free)
        regularization = np.full(dimension, 0.003)
        regularization[:3] = 0.006
        update = np.zeros(dimension)
        for _ in range(10):
            error, jacobian = self.chain.linearize(target[:3], target[3:7], target[7:-1], goal)
            self.error[:] = error
            if np.linalg.norm(error) < 1.0e-6:
                break
            error[:3] *= 5.0
            jacobian[:3] *= 5.0
            # Stop a degree of freedom from absorbing commands that cannot be
            # executed at its active bound. Re-solve on the remaining columns.
            free = self.free.copy()
            gradient = jacobian.T @ error
            free[0] &= target[0] < self.max_x or gradient[0] < 0.0
            free[2] &= target[2] > 0.0 or gradient[2] > 0.0
            free[6:] &= ((target[7:-1] > self.lower) | (gradient[6:] > 0.0)) & (
                (target[7:-1] < self.upper) | (gradient[6:] < 0.0)
            )
            reduced = jacobian[:, free]
            update.fill(0.0)
            update[free] = np.linalg.solve(reduced.T @ reduced + np.diag(regularization[free]), gradient[free])
            if np.linalg.norm(update) < 1.0e-8:
                break
            update *= min(1.0, 0.3 / np.max(abs(update)))
            target[:3] += update[:3]
            target[0] = min(target[0], self.max_x)
            target[2] = max(target[2], 0.0)
            mj.mju_quatIntegrate(target[3:7], update[3:6], 1.0)
            target[7:-1] = np.clip(target[7:-1] + update[6:], self.lower, self.upper)
        else:
            self.error[:], _ = self.chain.linearize(target[:3], target[3:7], target[7:-1], goal)
        self.previous = target.copy()
        return target
