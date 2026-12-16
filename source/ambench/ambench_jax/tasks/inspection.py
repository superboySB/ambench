# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tasks with position, insertion and force-sensitive success criteria."""

from __future__ import annotations

import mujoco as mj
import numpy as np

from .base import Task, WallTask, pregrasp, vector


class NDT(Task):
    def build(self) -> None:
        self.goal = np.array([1.77, 0.0, 7.0])
        self.approach = self.goal - [self.rng.uniform(0.3, 0.5), 0.0, 0.0]
        self.fraction = self.rng.uniform(0.2, 0.5)
        self.xml = """
          <body name="inspection_wall" pos="2.02 0 4">
            <geom type="box" size=".05 5 4" rgba=".46 .52 .58 1"/>
            <geom type="cylinder" pos="-.058 0 3" zaxis="1 0 0" size=".085 .003" rgba=".96 .67 .04 1"/>
            <geom type="cylinder" pos="-.062 0 3" zaxis="1 0 0" size=".045 .003" rgba=".15 .16 .18 1"/>
          </body>"""

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        super().reset(model, data)
        self.count = 0
        self.frame = 0
        # NDT scores the end-effector link origin. The action targets the
        # grasp center with identity orientation, leaving room for the pads.
        tool = data.body("tool")
        self.link = model.body_parentid[tool.id]
        offset = tool.xmat.reshape(3, 3).T @ (tool.xpos - data.xpos[self.link])
        plan = self.trajectory
        plan.add(200, plan.initial + self.fraction * (self.approach - plan.initial), 1)
        plan.add(800, self.approach + offset, -1)
        plan.add(1200, self.goal + offset - [0.02, 0.0, 0.01], -1)

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        return {"goal_pos": self.goal.copy()}

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        frame = round(data.time * 120)
        if frame != self.frame:
            delta = data.xpos[self.link] - self.goal
            inside = abs(delta[0]) < 0.03 and np.linalg.norm(delta[1:]) < 0.08
            self.count = self.count + 1 if inside else 0
            self.frame = frame
        held = self.count >= 100
        return held, {"inspection_target_held": held}


class PegInHole(WallTask):
    def build(self) -> None:
        wall = self.wall(pitch=np.pi / 6, offset=0.07)
        scale = self.rng.uniform(0.75, 1.5)
        self.half_side = 0.03 * scale
        self.approach = self.origin - self.rng.uniform(0.3, 0.5) * self.normal
        self.fraction = self.rng.uniform(0.2, 0.5)
        self.xml = wall
        for sign in (-1, 1):
            y = sign * 0.04 * scale
            self.xml += f"""
              <geom type="box" size=".02 {0.01 * scale} {0.05 * scale}" pos="0 {y} 0" rgba=".19 .37 .54 1"/>
              <geom type="box" size=".02 {0.03 * scale} {0.01 * scale}" pos="0 0 {y}" rgba=".19 .37 .54 1"/>"""
        self.xml += """
          </body>
          <body name="peg" pos="0 0 1">
            <freejoint name="peg_pose"/>
            <geom type="cylinder" zaxis="1 0 0" size=".02 .075" mass=".01"
                  friction="2 .025 .01" rgba=".94 .58 .14 1" condim="6" priority="1"
                  solref=".008 1" solimp=".98 .995 .001"/>
            <site name="peg_tip" pos=".075 0 0" size=".002" rgba="0 0 0 0"/>
          </body>"""

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        super().reset(model, data)
        offset = 0.06 if self.robot == "OmniHexa" else 0.015
        pregrasp(model, data, "peg_pose", 0.02, offset=offset)
        self.reach = 0.075 + offset
        plan = self.trajectory
        plan.actions[0][-1] = -1
        plan.add(200, plan.initial + self.fraction * (self.approach - plan.initial), -1)
        plan.add(800, self.approach, -1, self.wall_quat)
        plan.add(1100, self.origin - (self.reach - 0.01) * self.normal, -1, self.wall_quat)

    def expert(self, model: mj.MjModel, data: mj.MjData) -> np.ndarray:
        action = self.trajectory.at(data.time)
        # Correct drift of the unwelded peg on bases whose pose can be
        # commanded independently of their translational acceleration.
        if not self.underactuated:
            delta = self.reach * self.normal - (data.site("peg_tip").xpos - data.site("ee").xpos)
            gain = np.clip((data.time * 120 - 500) / 300, 0.0, 1.0)
            action[:3] += gain * np.clip(delta, -0.08, 0.08)
        return action

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        return {"goal_pos": self.origin.copy()}

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        delta = data.site("peg_tip").xpos - self.origin
        depth = self.normal @ delta
        lateral = max(abs(self.side @ delta), abs(self.up @ delta))
        return bool(depth > 0.0 and lateral < self.half_side), {}


class WipeWindow(Task):
    fixed_gripper = -0.6

    def build(self) -> None:
        self.origin = np.array([2.0, 0.0, 1.0])
        self.origin[:2] += self.rng.uniform(-0.2, 0.2, 2)
        self.stains = np.tile(self.origin + [0.015, 0.0, 0.0], (4, 1))
        self.stains[:, 1:] += self.rng.uniform(-0.09, 0.09, (4, 2))
        self.xml = f"""
          <body name="window" pos="{vector(self.origin)}">
            <geom name="glass" type="box" size=".005 .5 .5" pos=".02 0 0"
                  rgba=".54 .76 .88 .52" friction="{self.rng.uniform(0.2, 0.4)} .005 .0001" priority="1"/>"""
        for sign in (-1, 1):
            self.xml += f"""
              <geom type="box" size=".025 .005 .51" pos="0 {0.505 * sign} 0" rgba=".25 .3 .37 1"/>
              <geom type="box" size=".025 .51 .005" pos="0 0 {0.51 * sign}" rgba=".25 .3 .37 1"/>"""
        for i, point in enumerate(self.stains):
            self.xml += f"""
              <geom name="dot{i}" type="cylinder" pos="{vector(point - self.origin)}" zaxis="1 0 0"
                    size=".02 .00025" rgba=".8 .2 .2 1" contype="0" conaffinity="0"/>"""
        self.xml += "</body>"
        # Link-local -Z on the quad and +Z on Omni both map to tool +X.
        # In the authored Omni end_effector the whole attachment point,
        # including the 44.5 mm tip offset, is scaled by 1.65 on this axis.
        self.extension = 0.0
        if self.robot == "UAQuad":
            self.extension = 0.06
        elif self.robot == "OmniHexa":
            self.extension = (0.0445 + 0.15) * 1.65 - 0.0445
        self.tool_xml = f"""
          <body name="sponge_mount" pos="{self.extension} 0 0" gravcomp="1">
            <geom name="sponge" type="box" size=".06 .02 .04" mass=".05" rgba=".95 .75 .3 1"
                  contype="2" conaffinity="1" group="2"/>
          </body>"""

    def reset(self, model: mj.MjModel, data: mj.MjData) -> None:
        super().reset(model, data)
        self.visible = np.ones(4, dtype=bool)
        self.force = 0.0
        self.sponge = model.geom("sponge").id
        self.glass = model.geom("glass").id
        self.dots = np.array([model.geom(f"dot{i}").id for i in range(4)])
        model.geom_rgba[self.dots, 3] = 1.0
        for side in ("l", "r"):
            data.joint(f"arm_{side}finger_joint").qpos[:] = 0.02
        mj.mj_forward(model, data)
        plan = self.trajectory
        plan.actions[0][-1] = self.fixed_gripper
        frame = 100
        plan.add(frame, np.array([0.0, 0.0, 0.7]), self.fixed_gripper)
        for i, dot in enumerate(sorted(self.stains, key=lambda p: (p[2], p[1]))):
            target = dot - [self.extension, 0.0, 0.0]
            far = target - [0.22, 0.0, 0.10]
            close = target + [-0.10, 0.01, 0.0]
            contact = target + [-0.055, 0.01, 0.0]
            sweep = contact - [0.0, 0.04, 0.0]
            for dt, xyz in (
                (300 if i == 0 else 50, far),
                (300 if i == 0 else 140, close),
                (100, contact),
                (20, contact),
                (100, sweep),
                (20, sweep),
                (60, far),
            ):
                frame += dt
                plan.add(frame, xyz, self.fixed_gripper)

    def observe(self, model: mj.MjModel, data: mj.MjData) -> dict[str, np.ndarray]:
        return {"stain_pos": self.stains.copy(), "stain_visible": self.visible.astype(float)}

    def success(self, model: mj.MjModel, data: mj.MjData) -> tuple[bool, dict[str, bool]]:
        # Sum forces in world coordinates, selecting only sponge-glass contacts.
        net = np.zeros(3)
        wrench = np.empty(6)
        for i, contact in enumerate(data.contact):
            if {contact.geom1, contact.geom2} == {self.sponge, self.glass}:
                mj.mj_contactForce(model, data, i, wrench)
                force = contact.frame.reshape(3, 3).T @ wrench[:3]
                net += force if contact.geom2 == self.sponge else -force
        self.force = float(np.linalg.norm(net))
        if self.force > 1.25 and round(data.time * 120) >= 10:
            distance = np.linalg.norm(self.stains - data.geom_xpos[self.sponge], axis=1)
            self.visible[distance <= 0.08] = False
            model.geom_rgba[self.dots[~self.visible], 3] = 0.0
        return not self.visible.any(), {f"stain_{i}_removed": not v for i, v in enumerate(self.visible)}
