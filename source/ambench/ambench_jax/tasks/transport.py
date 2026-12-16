# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Transport tasks. Payloads move through contact, gravity and breakable constraints."""

from __future__ import annotations

import mujoco as mj
import numpy as np

from .base import Task, pregrasp, rotation, vector


def bin_xml(origin: np.ndarray) -> str:
    """Open 40 by 30 by 17 cm bin, with its origin at the base."""
    return f"""
      <body name="container" pos="{vector(origin)}">
        <geom type="box" size=".2 .15 .005" pos="0 0 .005" rgba=".12 .33 .56 1"/>
        <geom type="box" size=".005 .15 .085" pos=".195 0 .085" rgba=".12 .33 .56 1"/>
        <geom type="box" size=".005 .15 .085" pos="-.195 0 .085" rgba=".12 .33 .56 1"/>
        <geom type="box" size=".19 .005 .085" pos="0 .145 .085" rgba=".12 .33 .56 1"/>
        <geom type="box" size=".19 .005 .085" pos="0 -.145 .085" rgba=".12 .33 .56 1"/>
      </body>"""


def in_bin(position: np.ndarray, origin: np.ndarray) -> bool:
    x, y, z = position - origin
    return bool(abs(x) <= 0.2 and abs(y) <= 0.15 and 0 <= z <= 0.17)


class TossBall(Task):
    duration = 10.0

    def build(self) -> None:
        self.target = np.array([2.3, 0.0, 0.0])
        self.target[:2] += self.rng.uniform(-0.5, 0.5, 2)
        self.xml = (
            bin_xml(self.target)
            + """
          <body name="ball" pos="0 0 1">
            <freejoint name="ball_pose"/>
            <geom type="sphere" size=".04" mass=".01" rgba=".95 .05 .05 1"
                  friction="1.4 .01 .001" condim="6"/>
          </body>"""
        )

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        super().reset(model, data)
        pregrasp(model, data, "ball_pose", 0.04)
        plan = self.trajectory
        plan.actions[0][-1] = -1
        if self.robot != "EE":
            # Hold before accelerating to let the pitch settle. Release
            # while the base still carries forward momentum.
            start = self.target + [-1.30, 0.0, 1.30]
            # Compensate for shorter throws on the hexa arms. UAHexa needs
            # less flight distance throughout the workspace. On FAHexa the
            # arm starts more folded at near bins, reducing release speed.
            if self.robot == "UAHexa":
                start[0] += 0.17
            elif self.robot == "FAHexa":
                start[0] += 0.42 * max(0.0, 2.45 - self.target[0])
            end = start + [0.70, 0.0, 0.12]
            plan.add(450, start, -1)
            plan.add(590, start, -1)
            release_frame = 690 if self.underactuated else 625
            if self.robot == "FAHexa":
                release_frame = 620
            plan.add(release_frame, end, -1)
            plan.add(release_frame + 8, end, 1)
            return
        pitch = rotation(1, 0.2)
        aligned = plan.initial.copy()
        aligned[1] = self.target[1]
        # The 70 cm separation criterion is measured at the base, not the gripper.
        release = self.target + [-1.70, 0.0, 1.2]
        load = release - [0.74, 0.0, 0.22]
        plan.add(120, plan.initial, -1, pitch)
        plan.add(260, aligned, -1, pitch)
        plan.add(400, load - [0.08, 0.0, -0.12], -1, pitch)
        plan.add(430, load, -1, pitch)
        plan.add(530, load, -1, pitch)
        plan.add(540, load + 0.42 * (release - load), -1)
        plan.add(550, release, 1)
        plan.add(800, release - [0.0, 0.0, 0.2], 1, pitch)

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        return {
            "ball_pos": data.body("ball").xpos.copy(),
            "ball_lin_vel": data.joint("ball_pose").qvel[:3].copy(),
            "target_pos": self.target.copy(),
        }

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        pos = data.body("ball").xpos
        released = bool(np.linalg.norm(pos - data.site("ee").xpos) >= 0.12)
        behind = data.body("base_link").xpos[0] <= self.target[0] - 0.7
        delivered = bool(released and behind and in_bin(pos, self.target))
        return delivered, {"ball_released": released, "ball_delivered": delivered}


class LemonHarvesting(Task):
    duration = 30.0
    equality_xml = '<weld name="stem" body1="wall" body2="lemon" solref=".004 1"/>'

    def build(self) -> None:
        self.target = np.array([1.72, 0.5, 0.65])
        fruits: list[np.ndarray] = []
        for _ in range(1000):
            point = np.array([1.92, self.rng.uniform(-0.5, 0.5), self.rng.uniform(1.1, 1.5)])
            if all(np.linalg.norm(point - other) >= 0.15 for other in fruits):
                fruits.append(point)
            if len(fruits) == 7:
                break
        if len(fruits) < 7:
            raise RuntimeError("Could not place seven non-overlapping fruit")
        self.lemon = fruits[0]
        self.xml = (
            bin_xml(self.target)
            + f"""
          <geom type="box" pos="1.72 .5 .325" size=".22 .18 .325" rgba=".46 .29 .19 1"/>
          <body name="wall" pos="2 0 1">
            <geom type="box" size=".05 1 1" rgba=".56 .58 .59 1"/>
          </body>
          <body name="lemon" pos="{vector(self.lemon)}">
            <freejoint name="lemon_pose"/>
            <geom type="ellipsoid" size=".024 .024 .036" mass=".05" rgba=".99 .82 .04 1"
                  friction="2 .025 .01" condim="6" priority="1" solref=".008 1" solimp=".98 .995 .001"/>
          </body>"""
        )
        for i, lime in enumerate(fruits[1:]):
            self.xml += f"""
              <geom name="lime{i}" type="ellipsoid" pos="{vector(lime)}" size=".024 .024 .03" rgba=".3 .65 .12 1"/>"""

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        super().reset(model, data)
        self.detached = False
        self.anchor = None
        self.stem = model.equality("stem").id
        data.eq_active[self.stem] = True
        plan = self.trajectory
        if self.fast:
            times = (200, 230, 240, 400, 420, 470, 560, 590, 600)
        elif self.underactuated:
            times = (800, 1250, 1370, 1900, 2060, 2400, 2700, 2800, 2850)
            plan.add(550, self.lemon - [0.3, 0.0, 0.0], 1)
        elif self.robot == "OmniHexa":
            times = (550, 700, 750, 1300, 1350, 1570, 1670, 1720, 1760)
            plan.add(400, self.lemon - [0.3, 0.0, 0.0], 1)
        else:
            times = (550, 600, 650, 1200, 1250, 1470, 1570, 1620, 1660)
            plan.add(400, self.lemon - [0.3, 0.0, 0.0], 1)
        grip = self.lemon.copy()
        if self.robot == "OmniHexa":
            # Leave clearance to the wrist housing behind the short jaws.
            grip[0] -= 0.01
        pull = grip - [0.44 if self.underactuated else 0.6, 0.0, 0.0]
        tilt = rotation(1, 0.5 if self.fast else 0.3)
        drop = self.target + [0.0, 0.0, 0.38 if self.fast else 0.32]
        plan.add(times[0], grip - [0.12, 0.0, 0.0], 1)
        plan.add(times[1], grip, 1)
        plan.add(times[2], grip, -1)
        plan.add(times[3], pull, -1)
        plan.add(times[4], pull, -1, tilt)
        plan.add(times[5], drop - [0.24 if self.underactuated else 0.3, 0.0, 0.0], -1, tilt)
        plan.add(times[6], drop, -1, tilt)
        plan.add(times[7], drop, 1, tilt)
        plan.add(times[8], drop, 1, tilt)

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        return {"lemon_pos": data.body("lemon").xpos.copy(), "container_pos": self.target.copy()}

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        # MuJoCo exposes the six reaction components of the wall weld. Once
        # broken, no constraint or scripted command moves the fruit.
        if data.eq_active[self.stem]:
            mask = (data.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY) & (data.efc_id == self.stem)
            reaction = data.efc_force[mask]
            if np.linalg.norm(reaction[:3]) >= 10.0 or np.linalg.norm(reaction[3:]) >= 10.0:
                data.eq_active[self.stem] = False

        pos = data.body("lemon").xpos
        tool = data.site("ee").xpos
        width = data.joint("arm_lfinger_joint").qpos[0] + data.joint("arm_rfinger_joint").qpos[0]
        if not self.detached:
            if width < 0.05 and np.linalg.norm(pos - tool) < 0.12:
                if self.anchor is None:
                    self.anchor = (pos.copy(), tool.copy())
                dp, dt = pos - self.anchor[0], tool - self.anchor[1]
                lp, lt = np.linalg.norm(dp), np.linalg.norm(dt)
                self.detached = bool(min(lp, lt) >= 0.02 and dp @ dt >= 0.75 * lp * lt)
            else:
                self.anchor = None
        delivered = bool(in_bin(pos, self.target) and width > 0.0898)
        return delivered, {"lemon_grasped_and_detached": self.detached, "lemon_delivered_released": delivered}


class CabinetPickPlace(Task):
    duration = 60.0

    def build(self) -> None:
        self.can = np.array([2.26 + self.rng.uniform(-0.02, 0.02), 0.3 + self.rng.uniform(-0.05, 0.05), 1.17])
        self.origin = np.array([2.4, 0.0, 1.08])
        self.xml = f"""
          <body name="cabinet" pos="{vector(self.origin)}">
            <geom type="box" size=".3 .59 .54" pos="0 0 -.54" rgba=".42 .3 .23 1"/>
            <geom type="box" size=".3 .59 .015" pos="0 0 .033" rgba=".64 .44 .27 1"/>
            <geom type="box" size=".3 .59 .15" pos="0 0 .44" rgba=".54 .37 .24 1"/>
            <geom type="box" size=".01 .59 .145" pos=".29 0 .145" rgba=".53 .4 .32 1"/>
            <geom type="box" size=".3 .01 .145" pos="0 .58 .145" rgba=".53 .4 .32 1"/>
            <geom type="box" size=".3 .01 .145" pos="0 -.58 .145" rgba=".53 .4 .32 1"/>
            <body name="pulling_door" pos="-.32 .29 .16">
              <joint name="pull_door_slide" type="slide" axis="0 1 0" range="-.6 0" damping="10" frictionloss="2"/>
              <geom type="box" size=".01 .28 .13" mass=".4" rgba=".68 .5 .34 1"/>
              <geom type="cylinder" pos="-.1 .2 -.01" size=".017 .09" mass=".02" rgba=".36 .4 .45 1"/>
              <geom type="box" pos="-.05 .2 .08" size=".05 .014 .014" mass=".01"/>
              <geom type="box" pos="-.05 .2 -.1" size=".05 .014 .014" mass=".01"/>
            </body>
          </body>
          <body name="can" pos="{vector(self.can)}">
            <freejoint name="can_pose"/>
            <geom type="cylinder" size=".02 .032" mass=".005" rgba=".96 .28 .12 1"
                  friction="2 .025 .01" condim="6" priority="1" solref=".008 1" solimp=".98 .995 .001"/>
          </body>"""

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        super().reset(model, data)
        handle = self.origin + [-0.40, 0.49, 0.15]
        pulled = handle - [0.0, 0.62, 0.0]
        pick = self.can + [0.01, 0.0, -0.01]
        place = np.array([pick[0], pick[1], 1.72])
        plan = self.trajectory
        if self.underactuated:
            # Enter above the can, then descend vertically after the body
            # has leveled off to keep the pads from snagging the shelf.
            plan.add(520, handle, 1)
            plan.add(650, handle, -1)
            plan.add(1600, pulled, -1)
            plan.add(1660, pulled, 1)
            plan.add(2000, pulled - [0.15, 0.0, 0.0], 1)
            plan.add(2400, np.array([1.85, pick[1], handle[2]]), 1)
            plan.add(3200, pick + [0.0, 0.0, 0.08], 1)
            plan.add(3500, pick, 1)
            plan.add(3640, pick, -1)
            plan.add(3940, pick + [0.0, 0.0, 0.06], -1)
            plan.add(4700, np.array([1.85, pick[1], pick[2] + 0.06]), -1)
            plan.add(5200, np.array([1.85, pick[1], 1.78]), -1)
            plan.add(5950, place + [0.0, 0.0, 0.06], -1)
            plan.add(6300, place, -1)
            plan.add(6500, place, 1)
            return
        plan.add(400, handle, 1)
        plan.add(500, handle, -1)
        plan.add(1150, pulled, -1)
        plan.add(1200, pulled, 1)
        plan.add(1300, pulled - [0.15, 0.0, 0.0], 1)
        plan.add(1450, np.array([1.85, pick[1], handle[2]]), 1)
        plan.add(1600, pick - [0.15, 0.0, 0.0], 1)
        plan.add(1850, pick, 1)
        plan.add(1900, pick, -1)
        plan.add(2000, pick + [0.0, 0.0, 0.05], -1)
        plan.add(2200, np.array([1.85, pick[1], pick[2] + 0.05]), -1)
        plan.add(2400, np.array([1.85, pick[1], 1.78]), -1)
        plan.add(2600, place + [0.0, 0.0, 0.06], -1)
        plan.add(2700, place, -1)
        plan.add(2800, place, 1)
        plan.add(3000, place, 1)

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        return {"pulling_door_pos": self.origin.copy(), "can_pos": data.body("can").xpos.copy()}

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        z = data.body("can").xpos[2]
        speed = np.linalg.norm(data.joint("can_pose").qvel[:3])
        opened = abs(data.joint("pull_door_slide").qpos[0]) >= 0.2
        placed = bool(0 <= z - 1.67 < 0.05 and speed < 0.1)
        return placed, {
            "pulling_door_opened": bool(opened),
            "can_lifted": bool(z > self.can[2] + 0.05),
            "can_placed_on_drawer": placed,
        }


class FrameAssembly(Task):
    duration = 30.0

    def build(self) -> None:
        wall = np.array([2.0 + self.rng.uniform(-0.1, 0.1), self.rng.uniform(-0.2, 0.2), 1.0])
        self.center = wall - [0.125, 0.0, 0.0]
        self.frame = np.array([1.7 + self.rng.uniform(-0.08, 0.08), self.rng.uniform(-0.12, 0.12), 0.26])
        self.xml = f"""
          <body name="wall" pos="{vector(wall)}">
            <geom type="box" size=".05 1 1" rgba=".56 .58 .59 1"/>"""
        # Each 80 mm opening consists of two inner bars and two outer rails.
        bars = ""
        for sign in (-1, 1):
            bars += f"""
              <geom type="box" size=".01 .01 .25" pos="0 {0.25 * sign} 0"/>
              <geom type="box" size=".01 .26 .01" pos="0 0 {0.25 * sign}"/>"""
            for vertical in (-1, 1):
                self.xml += f"""
                  <geom type="cylinder" zaxis="1 0 0" size=".02 .075"
                        pos="-.125 {0.2 * sign} {0.2 * vertical}" rgba=".9 .5 .08 1"/>"""
                bars += f"""
                  <geom type="box" size=".01 .01 .05" pos="0 {0.15 * sign} {0.2 * vertical}"/>
                  <geom type="box" size=".01 .06 .01" pos="0 {0.2 * sign} {0.15 * vertical}"/>"""
        self.xml += f"""
          </body>
          <body name="frame" pos="{vector(self.frame)}">
            <freejoint name="frame_pose"/>
            <inertial mass=".01" pos="0 0 0" diaginertia=".0008 .0004 .0004"/>
            {bars}
            <geom type="box" size=".01 .01 .03" pos="0 0 .23" rgba=".28 .31 .46 1"
                  friction="1.4 .01 .001" condim="6"/>
          </body>"""

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        super().reset(model, data)
        offset = [0.01, 0.0, 0.21]
        grip = self.frame + offset
        target = self.center + offset
        plan = self.trajectory
        plan.add(400, grip - [0.6, 0.0, 0.0], 1)
        plan.add(700, grip - [0.25, 0.0, 0.0], 1)
        plan.add(1050, grip, 1)
        plan.add(1170, grip, -1)
        plan.add(1210, grip, -1)
        plan.add(1510, grip + [-0.15, 0.0, 0.2], -1)
        plan.add(2100, target - [0.6, 0.0, 0.0], -1)
        plan.add(2400, target - [0.3, 0.0, 0.0], -1)
        plan.add(2700, target - [0.15, 0.0, 0.0], -1)
        plan.add(2750, target - [0.15, 0.0, 0.0], -1)
        plan.add(3100, target, -1)
        plan.add(3200, target, 1)
        plan.add(3400, target - [0.3, 0.0, 0.0], 1)

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        return {"frame_pos": data.body("frame").xpos.copy(), "peg_center_pos": self.center.copy()}

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        pos = data.body("frame").xpos
        delta = pos - self.center
        placed = bool(abs(delta[0]) < 0.1 and np.linalg.norm(delta[1:]) < 0.05)
        return placed, {"frame_lifted": bool(pos[2] > self.frame[2] + 0.05), "frame_placed_on_pegs": placed}
