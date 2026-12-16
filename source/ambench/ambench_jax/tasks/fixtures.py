# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Contact-driven mechanisms. Joint coordinates are in meters and radians."""

from __future__ import annotations

import mujoco as mj
import numpy as np

from .base import Task, WallTask, rotation, vector


class PressButton(WallTask):
    threshold = 0.004

    def build(self) -> None:
        wall = self.wall(pitch=0.2)
        self.radius = self.rng.uniform(0.5, 1.0) * 0.06
        self.approach_distance = self.rng.uniform(0.3, 0.5)
        self.fraction = self.rng.uniform(0.2, 0.5)
        # Housing and plunger overlap in the authored assembly. Collision masks
        # allow the fingers to touch both but suppress fixture self-collisions.
        self.xml = (
            wall
            + f"""
          <geom name="housing" type="cylinder" pos="-.006 0 0" zaxis="1 0 0"
                size="{1.2 * self.radius} .006" rgba=".1 .1 .1 1" conaffinity="2"/>
          <body name="plunger" pos="-.015 0 0">
            <joint name="PlungerSlideJoint" type="slide" axis="1 0 0" range="0 .01"
                   stiffness="1000" damping="80" solreflimit=".004 1"/>
            <geom name="button" type="cylinder" zaxis="1 0 0" size="{self.radius} .005"
                  mass=".02" rgba=".9 .1 .1 1" conaffinity="2" solref=".004 1" priority="1"/>
          </body>
        </body>"""
        )

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        super().reset(model, data)
        goal = data.body("plunger").xpos.copy()
        approach = goal - self.approach_distance * self.normal
        t1, t2, t3 = (120, 420, 620) if self.fast else (200, 800, 1200)
        plan = self.trajectory
        plan.add(t1, plan.initial + self.fraction * (approach - plan.initial), 1)
        plan.add(t2, approach, -1)
        plan.add(t3, goal - [0.0, 0.0, 0.01], -1)

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        pressed, _ = self.success(model, data)
        return {"button_pressed": np.array([float(pressed)]), "goal_pos": data.body("plunger").xpos.copy()}

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        return bool(data.joint("PlungerSlideJoint").qpos[0] >= self.threshold), {}


class OpenDoor(Task):
    duration = 15.0

    def build(self) -> None:
        self.origin = np.array([1.0, 0.0, 0.0])
        self.origin[:2] += self.rng.uniform(-0.3, 0.3, 2)
        self.yaw = self.rng.uniform(-np.pi / 12, np.pi / 12)
        self.xml = f"""
          <body name="door_frame" pos="{vector(self.origin)}" quat="{vector(rotation(2, self.yaw))}">
            <geom type="box" size=".04 .02 1" pos="0 .7 1" conaffinity="2"/>
            <geom type="box" size=".04 .02 1" pos="0 -.7 1" conaffinity="2"/>
            <geom type="box" size=".04 .72 .02" pos="0 0 2.02" conaffinity="2"/>
            <body name="door" pos="0 .7 1">
              <joint name="Hinge" axis="0 0 1" range="0 {np.pi / 2}"
                     damping="{5 * self.rng.uniform(0.5, 2)}" frictionloss=".2"/>
              <geom type="box" pos=".04 -.7 0" size=".04 .68 .995" rgba=".55 .29 .13 1"
                    mass=".95" conaffinity="2"/>
              <geom type="capsule" fromto="-.06 -1.22 -.05 -.06 -1.02 -.05"
                    size=".017" rgba=".7 .64 .34 1" mass=".045" conaffinity="2"/>
              <geom type="cylinder" pos="-.03 -1.21 -.05" zaxis="1 0 0" size=".025 .03"
                    mass=".005" conaffinity="2"/>
            </body>
          </body>"""

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        super().reset(model, data)
        self.trajectory.actions[0][-1] = -1
        axes = data.body("door_frame").xmat.reshape(3, 3)
        for frame, x, y in (
            (300, -0.15, -0.25),
            (500, 0.4, 0.15),
            (700, 0.6, 0.15),
            (850, 0.6, -0.15),
            (1000, 0.9, -0.15),
            (1200, 1.7, -0.95),
            (1250, 3.0, -0.95),
        ):
            self.trajectory.add(frame, self.origin + axes @ [x, y, 1.2], -1)

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        return {"door_joint_pos": data.joint("Hinge").qpos.copy(), "door_pos": self.origin.copy()}

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        angle = data.joint("Hinge").qpos[0]
        opened = bool(angle > np.deg2rad(20))
        return opened, {"door_engaged": bool(angle >= np.deg2rad(1)), "door_opened": opened}


class PushSlider(WallTask):
    duration = 26.0

    def build(self) -> None:
        self.xml = (
            self.wall(pitch=0.0)
            + """
          <geom type="box" size=".01 .51 .03" rgba=".17 .23 .30 1" conaffinity="2"/>
          <geom type="box" pos="-.02 0 .025" size=".01 .51 .005" conaffinity="2"/>
          <geom type="box" pos="-.02 0 -.025" size=".01 .51 .005" conaffinity="2"/>
          <body name="slider" pos="-.052 .5 0">
            <joint name="SliderJoint" type="slide" axis="0 -1 0" range="-.5 .5" ref="-.5"
                   damping="5" frictionloss="4"/>
            <geom type="box" size=".02 .02 .03" mass=".048" conaffinity="2" rgba=".84 .32 .11 1"/>
            <geom type="box" pos=".025 0 0" size=".01 .005 .005" mass=".002" conaffinity="2"/>
          </body>
        </body>"""
        )
        self.approach_distance = self.rng.uniform(0.3, 0.5)
        self.fraction = self.rng.uniform(0.2, 0.5)

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        super().reset(model, data)
        if self.robot == "UAHexa":
            # Push the knob sideways with closed jaws. The long arm pitches
            # out of the rail when the pads close around the knob in flight.
            start = data.body("slider").xpos.copy() - 0.007 * self.normal + 0.07 * self.side
            self.trajectory.add(700, start - 0.35 * self.normal, -1)
            self.trajectory.add(1200, start, -1)
            self.trajectory.add(1430, start, -1)
            self.trajectory.add(2430, start - 1.3 * self.side, -1)
            return
        t1, t2, t3, t4, t5, t6 = (80, 200, 240, 250, 260, 620) if self.fast else (300, 600, 800, 820, 840, 1440)
        if self.underactuated:
            t3, t4, t5, t6 = 930, 1010, 1050, 2130
        start = data.body("slider").xpos.copy() - 0.01 * self.normal
        approach = start - self.approach_distance * self.normal
        plan = self.trajectory
        plan.add(t1, plan.initial + self.fraction * (approach - plan.initial), 1)
        plan.add(t2, approach, 1)
        plan.add(t3, start, 1)
        plan.add(t4, start, 1)
        plan.add(t5, start, -1)
        if self.underactuated:
            plan.add(1080, start, -1)
        plan.add(t6, start - (1.2 if self.underactuated else 1.0) * self.side, -1)

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        pos = data.joint("SliderJoint").qpos.copy()
        return {"slider_pos": pos, "slider_pushed": (pos >= 0.45).astype(float)}

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        pos = data.joint("SliderJoint").qpos[0]
        pushed = bool(pos >= 0.45)
        return pushed, {"slider_engaged": bool(pos + 0.5 >= 0.05 * 0.95), "slider_pushed": pushed}


class PullLever(WallTask):
    def build(self) -> None:
        wall = self.wall(pitch=np.pi / 36, offset=0.08)
        arm, tip = self.rng.uniform(0.05, 0.95, (2, 3))
        self.xml = (
            wall
            + f"""
          <geom type="box" size=".03 .03 .075" conaffinity="2"/>
          <body name="lever" gravcomp="1">
            <joint name="lever_joint" axis="0 1 0" range="{-np.pi / 4} {np.pi / 4}" stiffness="20" damping="100"/>
            <geom type="box" pos="-.15 0 0" size=".15 .015 .03" conaffinity="2" rgba="{vector(arm)} 1"/>
            <geom type="cylinder" pos="-.30 0 0" zaxis="0 1 0" size=".02143 .075"
                  conaffinity="2" rgba="{vector(tip)} 1"/>
          </body>
        </body>"""
        )

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        # The lever profiles roll the standalone EE or hexa wrist by 90°.
        # Start the commanded path at the actual reset orientation.
        if self.robot == "EE":
            data.joint("airframe").qpos[3:] = rotation(0, np.pi / 2)
        elif self.robot in {"FAHexa", "UAHexa"}:
            data.joint("arm_link4_roll_joint").qpos[0] = np.pi / 2
        mj.mj_forward(model, data)
        super().reset(model, data)
        self.trajectory.actions[0][3:7] = data.body("tool").xquat
        # Approach the underside of the crossbar. The palm, 88 mm behind
        # the grasp center, can transmit more torque than the finger pads.
        self.radius = 0.19 if self.underactuated else 0.212
        self.drop = 0.065
        self.lateral = 0.045
        self.wall_pitch = 2 * np.arcsin(self.wall_quat[2])
        t1, self.contact_frame = 450, 700
        if self.robot == "UAHexa":
            # Leave room for the long arm to swing as the base brakes.
            # Center the wrist under the bar to limit lateral slip.
            self.radius = 0.10 + 0.25 * self.wall_pitch
            self.drop, self.lateral = 0.15, 0.0
            t1, self.contact_frame = 215, 325
        start = self.origin - self.radius * self.normal + self.lateral * self.side - self.drop * self.up
        plan = self.trajectory
        plan.add(t1, start - 0.3 * self.normal, -1, self.wall_quat)
        plan.add(self.contact_frame, start, -1, self.wall_quat)

    def expert(self, model: mj.MjModel, data: mj.MjData) -> np.ndarray:
        action = self.trajectory.at(data.time)
        elapsed = data.time * 120 - self.contact_frame
        if elapsed > 0:
            theta = data.joint("lever_joint").qpos[0]
            c, s = np.cos(theta), np.sin(theta)
            radial = -c * self.normal + s * self.up
            tangent = s * self.normal + c * self.up
            # Tilt-driven vehicles need a larger setpoint offset for a given
            # contact force because their translation loop has lower gains.
            if self.robot == "UAHexa":
                # Transfer the load to the wrist over one second. With a
                # 20 Nm shoulder limit, the moment arm matters. Compensate
                # for wall tilt and follow the measured arc as the bar rises.
                drive = min(1.0, elapsed / 120)
                radius = self.radius - 0.015 * drive + 0.06 * theta
                travel = (0.33 + 0.30 * self.wall_pitch) * drive - self.drop + 0.20 * theta
            else:
                reach, ramp = (0.35, 250) if self.underactuated else (0.12, 180)
                radius = self.radius
                travel = reach * min(1.0, elapsed / ramp) - self.drop
            action[:3] = self.origin + radius * radial + self.lateral * self.side + travel * tangent
            action[3:7] = rotation(1, theta + self.wall_pitch)
        return action

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        return {"lever_pos": self.origin.copy()}

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        angle = data.joint("lever_joint").qpos[0]
        pulled = bool(angle > np.deg2rad(40))
        return pulled, {"lever_engaged": bool(angle >= np.deg2rad(2)), "lever_pulled": pulled}


class RotateValve(WallTask):
    def build(self) -> None:
        self.xml = (
            self.wall(pitch=0.0, spread=0.2, offset=0.06)
            + """
          <geom type="cylinder" zaxis="1 0 0" size=".234 .0075" conaffinity="2"/>
          <body name="valve">
            <joint name="base_to_shaft" axis="1 0 0" damping="15" frictionloss=".2"/>
            <geom type="cylinder" pos="-.0275 0 0" zaxis="1 0 0" size=".108 .02" mass=".015" conaffinity="2"/>
            <geom type="cylinder" pos="-.053 0 0" zaxis="1 0 0" size=".234 .005" mass=".03"
                  rgba=".72 .13 .08 1" conaffinity="2"/>
            <body name="handle" pos="-.135 0 -.144">
              <joint name="disk_to_handle" axis="1 0 0" damping="10" frictionloss=".1"/>
              <geom type="box" size=".08 .0175 .019" mass=".005" conaffinity="2" rgba=".2 .25 .32 1"/>
            </body>
          </body>
        </body>"""
        )
        self.approach_distance = self.rng.uniform(0.3, 0.5)

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        super().reset(model, data)
        t1, self.contact_frame = (250, 330) if self.fast else (450, 700)
        self.depth = 0.12
        start = self.origin - self.depth * self.normal - 0.09 * self.side - 0.144 * self.up
        if self.underactuated:
            t1, self.contact_frame = 240, 500
            self.radius, self.rate, self.depth, self.lift = (
                (0.19, 0.50, 0.04, 0.11) if self.robot == "UAQuad" else (0.16, 0.45, 0.0, 0.26)
            )
            start = (
                self.origin - 0.125 * self.normal + self.radius * (np.sin(-1.2) * self.side - np.cos(-1.2) * self.up)
            )
        elif self.robot == "FAHexa":
            t1 = 490
        elif self.robot == "OmniHexa":
            t1, self.contact_frame = 300, 500
            self.depth = 0.105
            start += 0.015 * self.normal
        plan = self.trajectory
        plan.add(t1, start - self.approach_distance * self.normal, -1)
        plan.add(self.contact_frame, start, -1)

    def expert(self, model: mj.MjModel, data: mj.MjData) -> np.ndarray:
        action = self.trajectory.at(data.time)
        elapsed = data.time * 120 - self.contact_frame
        if elapsed > 0:
            theta = data.joint("base_to_shaft").qpos[0]
            if self.underactuated:
                # Apply tangential force at the larger radius of the disk.
                # The upward bias compensates pitch under normal loading.
                ramp = min(1.0, elapsed / 120)
                phase = -1.2 + self.rate * max(0.0, elapsed / 120 - 0.8)
                radial = np.sin(phase) * self.side - np.cos(phase) * self.up
                action[:3] = (
                    self.origin
                    + (0.125 * (ramp - 1) + self.depth * ramp) * self.normal
                    + self.lift * ramp * self.up
                    + self.radius * radial
                )
            else:
                # Track the measured crank angle against shaft friction.
                c, s = np.cos(theta), np.sin(theta)
                radial = s * self.side - c * self.up
                tangent = c * self.side + s * self.up
                reach, ramp = (0.08, 90 if self.fast else 150)
                if self.robot == "FAHexa":
                    reach, ramp = 0.053, 130
                elif self.robot == "OmniHexa":
                    reach, ramp = 0.05, 120
                drive = min(1.0, elapsed / ramp)
                action[:3] = self.origin - self.depth * self.normal + 0.144 * radial + (reach * drive - 0.09) * tangent
            action[3:7] = rotation(0, theta)
        return action

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        return {"goal_pos": data.body("handle").xpos.copy()}

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        angle = data.joint("base_to_shaft").qpos[0]
        rotated = bool(angle >= np.deg2rad(170))
        return rotated, {"valve_engaged": bool(angle >= 0.05 * np.deg2rad(170)), "valve_rotated": rotated}
