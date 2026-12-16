# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo task interface and geometry shared by wall-mounted fixtures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import mujoco as mj
import numpy as np

from .experts import Trajectory


def vector(values: Iterable[float]) -> str:
    """Format a numeric MJCF vector without rounding the reset pose."""
    return " ".join(str(float(v)) for v in values)


def rotation(axis: int, angle: float) -> np.ndarray:
    """Return a wxyz quaternion for a rotation about a coordinate axis."""
    quat = np.zeros(4)
    quat[0] = np.cos(angle / 2)
    quat[1 + axis] = np.sin(angle / 2)
    return quat


class Task(ABC):
    """One sampled scene. Construct a new task and model to change the seed."""

    duration = 20.0
    fixed_gripper: float | None = None
    tool_xml = ""
    equality_xml = ""
    xml: str

    def __init__(self, robot: str, seed: int, fast: bool = False) -> None:
        self.robot = robot
        self.underactuated = robot in {"UAQuad", "UAHexa"}
        self.name = type(self).__name__
        self.seed = seed
        self.fast = fast
        self.rng = np.random.default_rng(seed)
        self.build()

    @abstractmethod
    def build(self) -> None:
        """Sample the geometry before MuJoCo compilation."""

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        """Cache the initial pose after robot reset and forward kinematics."""
        self.trajectory = Trajectory(data.site("ee").xpos.copy())

    @abstractmethod
    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        """Return task observations in the local world frame."""

    @abstractmethod
    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        """Read the physical state before any terminal reset."""

    def expert(self, model: mj.MjModel, data: mj.MjData) -> np.ndarray:
        """Return an absolute xyz, wxyz, gripper action."""
        return self.trajectory.at(data.time)


class WallTask(Task):
    """The wall normal points away from the robot along wall-local positive X."""

    def wall(self, pitch: float, spread: float = 0.3, offset: float = 0.05) -> str:
        self.wall_pos = np.array([2.0, 0.0, 1.0])
        self.wall_pos[:2] += self.rng.uniform(-0.2, 0.2, 2)
        self.wall_quat = rotation(1, self.rng.uniform(-pitch, pitch))
        matrix = np.empty(9)
        mj.mju_quat2Mat(matrix, self.wall_quat)
        self.normal, self.side, self.up = matrix.reshape(3, 3).T
        y, z = self.rng.uniform(-spread, spread, 2)
        self.origin = self.wall_pos - offset * self.normal + y * self.side + z * self.up
        return f"""
          <body name="wall" pos="{vector(self.wall_pos)}" quat="{vector(self.wall_quat)}">
            <geom type="box" size=".05 1 1" rgba=".56 .58 .59 1" conaffinity="2"/>
          </body>
          <body name="mount" pos="{vector(self.origin)}" quat="{vector(self.wall_quat)}">"""


def pregrasp(model: mj.MjModel, data: mj.MjData, joint: str, radius: float, offset: float = 0.0) -> None:
    """Initialize an unwelded payload between the pads. Subsequent motion is contact-only."""
    tool = data.body("tool")
    data.joint(joint).qpos[:3] = tool.xpos + offset * tool.xmat.reshape(3, 3)[:, 0]
    data.joint(joint).qpos[3:] = tool.xquat
    data.joint("arm_lfinger_joint").qpos[:] = radius
    data.joint("arm_rfinger_joint").qpos[:] = radius
    mj.mj_forward(model, data)
