# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Rotor force allocation and optional aerodynamic disturbances."""

from __future__ import annotations

import mujoco as mj
import numpy as np

_RAY_GROUPS = np.array([1, 1, 0, 1, 1, 1], dtype=np.uint8)
_WALL_ANGLES = np.linspace(-np.pi / 4, np.pi / 4, 10)


class Rotors:
    """Allocate body-frame wrenches using the actual MJCF rotor mounts."""

    def __init__(
        self,
        model: mj.MjModel,
        robot: str,
        saturation: bool,
        ground_effect: bool,
        wall_effect: bool,
        response_time: float,
        acceleration_limit: float | None,
    ) -> None:
        self.model = model
        self.saturation = saturation
        self.ground_effect = ground_effect
        self.wall_effect = wall_effect
        self.response_time = response_time
        self.acceleration_limit = acceleration_limit
        if not saturation and (response_time or acceleration_limit is not None):
            raise ValueError("Rotor speed dynamics require thrust saturation")
        if response_time < 0 or (acceleration_limit is not None and acceleration_limit <= 0):
            raise ValueError("Expected nonnegative response time and a positive normalized speed slew rate")
        self.radius = 0.19 if robot == "UAQuad" else 0.152
        count = 4 if robot == "UAQuad" else 6
        self.sites = np.array([model.site(f"rotor{i}").id for i in range(count)])
        self.spin = np.tile([-1.0, 1.0] if robot == "UAQuad" else [1.0, -1.0], count // 2)
        self.thrust = np.zeros(count)
        self.speed = np.zeros(count)
        self.variable = robot == "OmniHexa"
        self.underactuated = robot in ("UAQuad", "UAHexa")
        self.tilt = np.zeros(6 if self.variable else 0)
        # Compute a fixed trim basis once. Runtime tilt dynamics are measured
        # from the articulated sites when reconstructing the actual wrench.
        trim = mj.MjData(model)
        mj.mj_forward(model, trim)
        base = trim.body("base_link")
        self.positions = trim.site_xpos[self.sites] - base.xpos
        self.axes = trim.site_xmat[self.sites, 2::3]
        moment = np.cross(self.positions, self.axes) + 0.02 * self.spin[:, None] * self.axes
        self.matrix = np.vstack((self.axes.T, moment.T))
        if self.variable:
            hinge = np.array([trim.xaxis[model.joint(f"base_motor_arm{i + 1}").id] for i in range(count)])
            self.tilt_positions = np.array([model.joint(f"base_motor_arm{i + 1}").qposadr[0] for i in range(count)])
            tangent = np.cross(hinge, self.axes)
            self.tangent = tangent
            lateral = np.cross(self.positions, tangent) + 0.02 * self.spin[:, None] * tangent
            self.matrix = np.hstack((self.matrix, np.vstack((tangent.T, lateral.T))))
        self.inverse = np.linalg.pinv(self.matrix)
        if self.underactuated:
            self.collective = self.inverse[:, 2]
            self.yaw = self.inverse[:, 5]

    def reset(self) -> None:
        self.thrust.fill(0.0)
        self.speed.fill(0.0)
        self.tilt.fill(0.0)

    def allocate(self, data: mj.MjData, demand: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """Return achieved body wrench after magnitude, slew, tilt and proximity effects."""
        forces = self.inverse @ demand
        if self.variable:
            axial, tangential = np.split(forces, 2)
            angle = np.arctan2(tangential, axial)
            measured = data.qpos[self.tilt_positions]
            nearest = angle + 2.0 * np.pi * np.round((measured - angle) / (2.0 * np.pi))
            self.tilt[:] = np.where(np.abs(nearest) <= 2.0 * np.pi, nearest, angle)
            forces = np.hypot(axial, tangential)
        elif self.underactuated and self.saturation:
            # Preserve collective, then roll/pitch before yaw. Simply clipping
            # negative yaw allocations would turn yaw demand into extra lift.
            limit = 23.0
            trim = np.clip(self.collective * demand[2], 0.0, limit)
            yaw = self.yaw * demand[5]
            moment = forces - trim - yaw
            for change in (moment, yaw):
                if np.any(trim + change < 0.0) or np.any(trim + change > limit):
                    room = np.where(change < 0.0, trim, limit - trim)
                    scale = min(1.0, np.min(room / np.maximum(np.abs(change), 1.0e-10)))
                    change *= scale
                trim += change
            forces = trim
        # As in the research controller, disabling saturation is an ideal
        # wrench ablation. Fixed rotors can receive signed thrust in that mode.
        self.thrust[:] = np.clip(forces, 0.0, 23.0) if self.saturation else forces
        if self.response_time or self.acceleration_limit is not None:
            dt = self.model.opt.timestep
            delta = np.sqrt(self.thrust / 23.0) - self.speed
            if self.response_time:
                delta *= -np.expm1(-dt / self.response_time)
            if self.acceleration_limit is not None:
                limit = self.acceleration_limit * dt
                delta = np.clip(delta, -limit, limit)
            self.speed += delta
            self.thrust[:] = 23.0 * np.square(self.speed)
        if not (self.ground_effect or self.wall_effect):
            if self.variable and not self.saturation:
                return self.matrix @ np.concatenate((axial, tangential))
        if not (self.variable or self.ground_effect or self.wall_effect):
            return self.matrix @ self.thrust
        origin = data.body("base_link").xpos
        positions = data.site_xpos[self.sites]
        axes = data.site_xmat[self.sites, 2::3]
        force = self.thrust[:, None] * axes
        if self.variable and not self.saturation:
            # The original ideal tilt model applies commanded components
            # immediately at the trim application points.
            positions = origin + self.positions @ rotation.T
            force = (self.axes * axial[:, None] + self.tangent * tangential[:, None]) @ rotation.T
        if self.ground_effect or self.wall_effect:
            self._disturb(data, origin, positions, axes, force)
        force = force @ rotation
        moment = np.cross((positions - origin) @ rotation, force) + 0.02 * self.spin[:, None] * force
        return np.concatenate((force.sum(axis=0), moment.sum(axis=0)))

    def _disturb(
        self, data: mj.MjData, origin: np.ndarray, positions: np.ndarray, axes: np.ndarray, force: np.ndarray
    ) -> None:
        hit = np.empty(1, dtype=np.int32)
        for i, position in enumerate(positions):
            if self.ground_effect:
                distance = mj.mj_ray(self.model, data, position, -axes[i], _RAY_GROUPS, 1, -1, hit)
                if 0 <= distance < 5.0:
                    height = max(distance, self.radius / 4.0)
                    force[i] /= 1.0 - 0.171 * (self.radius / (4.0 * height)) ** 2
            if self.wall_effect:
                radial = position - origin
                angles = np.arctan2(radial[1], radial[0]) + _WALL_ANGLES
                nearest = 5.0
                direction = None
                for angle in angles:
                    ray = np.array([np.cos(angle), np.sin(angle), 0.0])
                    distance = mj.mj_ray(self.model, data, position, ray, _RAY_GROUPS, 1, -1, hit)
                    if 0 <= distance < nearest:
                        nearest = distance
                        direction = ray
                if direction is not None:
                    gap = max(0.0, nearest / self.radius - 1.0)
                    force[i] += 0.05 * 0.34**gap * abs(force[i, 2]) * direction
                    force[i, 2] *= 1.0 + 0.02 * 0.25**gap
