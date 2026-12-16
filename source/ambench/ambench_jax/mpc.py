# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Nonlinear whole-body model predictive control for the fully actuated hexacopter."""

from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.linalg import expm

from .kinematics import ToolKinematics


class WholeBodyMPC:
    """Optimize a bounded sequence of base and arm targets over 0.8 seconds.

    The inner loop cancels bias forces with inverse dynamics. Predict its
    closed-loop servo response in a frame translating with the target. Each
    stage evaluates the nonlinear tool pose and spatial Jacobian in MuJoCo.
    The predictor omits contacts, rotor saturation and environmental loads.
    Replan from measurements every 25 ms and apply only the first move.
    """

    dt = 0.025
    stages = 32
    # Use shorter moves near the current instant for finer control.
    blocks = (3, 5, 8, 16)

    def __init__(self, chain: ToolKinematics, limits: np.ndarray, gains: np.ndarray) -> None:
        self.chain = chain
        self.lower, self.upper = limits.T
        self.interval = max(1, round(self.dt / chain.model.opt.timestep))
        self.weights = np.sqrt([6000.0] * 3 + [200.0] * 3)
        self.bounds = np.array([0.04] * 3 + [0.04] * 3 + [0.08] * 4)
        n, m = len(self.bounds), len(self.blocks)
        self.plan = np.zeros((m, n))
        self.cost = np.zeros(2)
        self.prediction = np.empty((self.stages, n, 2))
        self.sensitivity = np.empty((self.stages, n, m))
        # Each servo follows x'' + kd x' + kp x = kp u. Integrate exactly
        # for a held reference u, including the stiff arm servos.
        for index, (kp, kd) in enumerate(gains):
            transition = expm(self.dt * np.array([[0.0, 1.0], [-kp, -kd]]))
            control = np.array([1.0, 0.0]) - transition[:, 0]
            state = np.eye(2)
            jacobian = np.zeros((2, m))
            for i, block in enumerate(np.repeat(np.arange(m), self.blocks)):
                state = transition @ state
                jacobian = transition @ jacobian
                jacobian[:, block] += control
                self.prediction[i, index] = state[0]
                self.sensitivity[i, index] = jacobian[0]
        # Regularize posture and penalize large changes within the plan.
        posture = np.array([800.0] * 3 + [180.0] * 3 + [100.0] * 4)
        slew = np.array([600.0] * 3 + [200.0] * 3 + [200.0] * 4)
        changes = np.diff(np.eye(m), axis=0)
        self.penalty = np.diag(np.outer(self.blocks, posture).ravel()) + np.kron(changes.T @ changes, np.diag(slew))

    def reset(self) -> None:
        self.plan.fill(0.0)
        self.cost.fill(0.0)

    def _rollout(
        self, goal: np.ndarray, nominal: np.ndarray, baseline: np.ndarray, moves: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Roll out and linearize on the tangent space of each predicted pose."""
        errors = np.empty((self.stages, 6))
        derivatives = np.empty((self.stages, 6, len(self.bounds)))
        trajectory = baseline + np.einsum("sim,mi->si", self.sensitivity, moves)
        for i, x in enumerate(trajectory):
            quat = nominal[3:7].copy()
            mj.mju_quatIntegrate(quat, x[3:6], 1.0)
            errors[i], derivatives[i] = self.chain.linearize(nominal[:3] + x[:3], quat, nominal[7:-1] + x[6:], goal)
        residual = (self.weights * errors).ravel()
        jacobian = np.einsum("sei,sim,e->semi", derivatives, self.sensitivity, self.weights)
        cost = residual @ residual + moves.ravel() @ self.penalty @ moves.ravel()
        return cost, residual, jacobian.reshape(len(residual), moves.size)

    def solve(
        self, goal: np.ndarray, nominal: np.ndarray, position: np.ndarray, velocity: np.ndarray, max_x: float = np.inf
    ) -> None:
        """Take a projected Gauss-Newton step from the nominal IK trajectory."""
        pose_error = np.empty_like(velocity)
        pose_error[:3] = position[:3] - nominal[:3]
        mj.mju_subQuat(pose_error[3:6], position[3:7], nominal[3:7])
        pose_error[6:] = position[7:] - nominal[7:-1]
        baseline = self.prediction[:, :, 0] * pose_error + self.prediction[:, :, 1] * velocity
        lower, upper = -self.bounds, self.bounds.copy()
        upper[0] = min(upper[0], max_x - nominal[0])
        lower[2] = max(lower[2], -nominal[2])
        lower[6:] = np.maximum(lower[6:], self.lower - nominal[7:-1])
        upper[6:] = np.minimum(upper[6:], self.upper - nominal[7:-1])
        self.plan.fill(0.0)
        start, residual, jacobian = self._rollout(goal, nominal, baseline, self.plan)
        self.cost[:] = start
        step = np.linalg.solve(jacobian.T @ jacobian + self.penalty, jacobian.T @ residual)
        candidate = np.clip(step.reshape(self.plan.shape), lower, upper)
        # Re-evaluate nonlinear kinematics before accepting the projected step.
        for _ in range(3):
            cost, _, _ = self._rollout(goal, nominal, baseline, candidate)
            if cost <= start:
                self.plan[:] = candidate
                self.cost[1] = cost
                break
            candidate *= 0.5

    def command(self, nominal: np.ndarray) -> np.ndarray:
        result = nominal.copy()
        result[:3] += self.plan[0, :3]
        result[2] = max(0.0, result[2])
        mj.mju_quatIntegrate(result[3:7], self.plan[0, 3:6], 1.0)
        result[7:-1] = np.clip(result[7:-1] + self.plan[0, 6:], self.lower, self.upper)
        return result
