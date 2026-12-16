# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Build free-base articulated MJCF from the research Scorpion URDFs.

Use explicit inertias independent of the contact proxies. All rotations in the
compiled scene are wxyz, with +X through the fingers and Y along their slides.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_ASSETS = Path(__file__).parent / "assets"
_URDF = {"EE": "hexa", "UAQuad": "quad", "UAHexa": "hexa", "FAHexa": "hexa", "OmniHexa": "omni"}
_IDENTITY = (1.0, 0.0, 0.0, 0.0)
_FINGER = ("arm_lfinger_joint", "arm_rfinger_joint")
_MOUNTS = {
    "UAQuad": ((0.011, -0.032, -0.075), (0.5, -0.5, -0.5, 0.5)),
    "OmniHexa": ((0.0, 0.0, 0.0445), (2**-0.5, 0.0, 2**-0.5, 0.0)),
}
_CAMERAS = {
    "UAQuad": ((0.011, -0.08, 0.0), (0.0, 0.0, 1.0, 0.0)),
    "OmniHexa": ((-0.04, 0.0, -0.03), (2**-0.5, 0.0, 0.0, -(2**-0.5))),
}
_CARBON = ".12 .15 .19 1"
_SILVER = ".64 .68 .72 1"
_BLUE = ".16 .45 .71 1"
_ORANGE = ".92 .40 .12 1"


def arm_bounds(robot: str, names: tuple[str, ...], physical: np.ndarray) -> np.ndarray:
    """Intersect the kinematic limits in the URDF with the physics joint stops."""
    source = ET.parse(_ASSETS / f"{_URDF[robot]}_scorpion.urdf")
    bounds = physical.copy()
    for i, name in enumerate(names):
        limit = source.find(f"./joint[@name='{name}']/limit")
        bounds[i, 0] = max(bounds[i, 0], float(limit.get("lower")))
        bounds[i, 1] = min(bounds[i, 1], float(limit.get("upper")))
    return bounds


def _vec(values: Iterable[float]) -> str:
    return " ".join(format(float(v), ".15g") for v in values)


def _geom(parent: ET.Element, kind: str, size: str, rgba: str, **kwargs: str) -> None:
    # Group 2 lets rotor rays ignore the vehicle. Robot geometry interacts
    # with the scene, but overlapping visual and adjacent link proxies do not fight.
    attrs = {"contype": "2", "conaffinity": "1", "group": "2", "mass": "0"}
    attrs.update(kwargs)
    ET.SubElement(parent, "geom", type=kind, size=size, rgba=rgba, **attrs)


def _rotor(body: ET.Element, index: int, radius: float) -> None:
    ET.SubElement(body, "site", name=f"rotor{index}", size=".002", rgba="0 0 0 0")
    _geom(body, "cylinder", ".021 .017", _CARBON, pos="0 0 -.018")
    _geom(body, "cylinder", ".013 .008", _ORANGE if index % 2 else _BLUE)
    _geom(body, "cylinder", f"{radius} .0015", ".21 .28 .33 .22", pos="0 0 .008", contype="0", conaffinity="0")


def _fixed_rotors(base: ET.Element, robot: str) -> None:
    # Research rotor layout providers are authoritative for thrust application.
    if robot == "UAQuad":
        x = 0.3 / np.sqrt(2.0)
        mounts = [(x, x, 0.05), (-x, x, 0.05), (-x, -x, 0.05), (x, -x, 0.05)]
    elif robot == "UAHexa":
        mounts = [
            (0.32495, 0.1875, -0.065),
            (0, 0.375, -0.065),
            (-0.32505, 0.1875, -0.065),
            (-0.32505, -0.1875, -0.065),
            (0, -0.375, -0.065),
            (0.32495, -0.1875, -0.065),
        ]
    else:
        mounts = [
            (0.34175, 0.1585, -0.058),
            (-0.0335, 0.375, -0.058),
            (-0.30825, 0.2165, -0.058),
            (-0.30825, -0.2165, -0.058),
            (-0.0335, -0.375, -0.058),
            (0.34175, -0.1585, -0.058),
        ]
    angles = [(-0.464, -0.252, 0.060), (0, 0.524, 0), (0.464, -0.252, -0.060)] * 2
    for i, position in enumerate(mounts):
        quat = Rotation.from_euler("xyz", angles[i]).as_quat(scalar_first=True) if robot == "FAHexa" else _IDENTITY
        mount = ET.SubElement(base, "body", pos=_vec(position), quat=_vec(quat))
        _geom(base, "capsule", ".011", _CARBON, fromto=f"0 0 0 {_vec(position)}")
        _rotor(mount, i, 0.190 if robot == "UAQuad" else 0.152)


def _inertial(body: ET.Element, source: ET.Element) -> None:
    origin = source.find("inertial/origin").attrib
    inertia = source.find("inertial/inertia").attrib
    principal = [float(inertia[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
    # The hexa URDF's 0.460 yaw inertia exceeds Ixx + Iyy = 0.396.
    # Keep both tilt axes and project yaw onto the realizable boundary.
    principal[2] = min(principal[2], principal[0] + principal[1])
    ET.SubElement(
        body, "inertial", pos=origin["xyz"], mass=source.find("inertial/mass").get("value"), fullinertia=_vec(principal)
    )


@lru_cache(maxsize=8)
def _airframe(robot: str) -> str:
    if robot not in _URDF:
        raise ValueError(f"Unknown AM-Bench platform {robot!r}")
    source = ET.parse(_ASSETS / f"{_URDF[robot]}_scorpion.urdf")
    links = {link.get("name"): link for link in source.iter("link")}
    joints = list(source.iter("joint"))
    root_name = "ee_link" if robot == "EE" else "base_link"
    base = ET.Element("body", name="base_link", pos="0 0 1")
    ET.SubElement(base, "freejoint", name="airframe")
    bodies = {root_name: base}
    if robot == "EE":
        # The standalone end_effector.usd is a 6 kg platform with the
        # Scorpion jaws, not the 200 g terminal link on the hexa airframes.
        ET.SubElement(base, "inertial", mass="6", pos="0 0 0", diaginertia=".5 .5 .7")
    else:
        _inertial(base, links[root_name])
    if robot != "EE":
        _geom(base, "box", ".094 .066 .035", _CARBON)
        _geom(base, "box", ".078 .050 .014", _BLUE, pos="0 0 .044")
        _geom(base, "box", ".006 .052 .014", _ORANGE, pos=".079 0 .044")
        if robot != "OmniHexa":
            _fixed_rotors(base, robot)

    # The URDF joint list is not necessarily in parent-before-child order.
    children = [root_name]
    for name in children:
        for joint in joints:
            if joint.find("parent").get("link") != name:
                continue
            joint_name = joint.get("name")
            if joint_name in _FINGER or joint_name == "servo4":
                continue
            child = joint.find("child").get("link")
            origin = joint.find("origin").attrib
            rpy = np.fromstring(origin["rpy"], sep=" ")
            quat = Rotation.from_euler("xyz", rpy).as_quat(scalar_first=True)
            position = origin["xyz"]
            body = ET.SubElement(bodies[name], "body", name=child, pos=position, quat=_vec(quat))
            _inertial(body, links[child])
            if joint.get("type") != "fixed":
                limit = joint.find("limit").attrib
                tilt = joint_name.startswith("base_motor_arm")
                # Physics joint limits in the released assets differ from
                # those in the IK description for the quad and both hexas.
                bounds = f"{limit['lower']} {limit['upper']}"
                if robot == "UAQuad":
                    bounds = _vec((-np.pi / 2, np.pi / 2))
                elif robot in ("UAHexa", "FAHexa"):
                    bounds = "-.4 3" if joint_name == "arm_link1_pitch_joint" else "-10 10"
                ET.SubElement(
                    body,
                    "joint",
                    name=joint_name,
                    type="hinge",
                    axis=joint.find("axis").get("xyz"),
                    range=bounds,
                    limited="true",
                    armature=".003" if tilt else ".06",
                )
                if not tilt:
                    _geom(body, "sphere", ".024", _BLUE)
            if np.linalg.norm(np.fromstring(position, sep=" ")) > 0.025:
                _geom(
                    bodies[name],
                    "capsule",
                    ".012" if child.startswith("prop_") else ".016",
                    _CARBON if child.startswith("prop_") else _SILVER,
                    fromto=f"0 0 0 {position}",
                )
            if child.startswith("prop_"):
                _rotor(body, int(child.split("_")[1]) - 1, 0.152)
            bodies[child] = body
            children.append(child)

    ee = bodies["end_effector" if robot == "OmniHexa" else "ee_link"]
    offset, cmd_to_link = _MOUNTS.get(robot, ((0.18, 0.0, 0.0), _IDENTITY))
    tool = ET.SubElement(
        ee, "body", name="tool", pos=_vec(offset), quat=_vec((cmd_to_link[0], *(-np.array(cmd_to_link[1:]))))
    )
    ET.SubElement(tool, "site", name="ee", size=".003", rgba="0 0 0 0")
    _geom(tool, "box", ".022 .056 .021", _CARBON, pos="-.088 0 0")
    _geom(tool, "box", ".019 .036 .02", _SILVER, pos="-.122 0 0")
    if robot not in _MOUNTS:
        _geom(tool, "capsule", ".015", _CARBON, fromto="-.18 0 0 -.11 0 0")

    # Expose the same parallel-jaw opening to the task. Omni's servo drives a
    # symmetric equivalent linkage, with the original 50 g split between pads.
    for sign, name in zip((1, -1), _FINGER):
        finger = ET.SubElement(tool, "body", name=name.replace("joint", "link"), pos=f"0 {sign * 0.006} 0")
        bounds = "0 .050" if robot == "UAQuad" else "0 .045" if robot == "OmniHexa" else ".001 .045"
        ET.SubElement(
            finger, "joint", name=name, type="slide", axis=f"0 {sign} 0", range=bounds, limited="true", armature=".012"
        )
        mass = (
            0.025
            if robot == "OmniHexa"
            else float(links["manipulation_lfinger_link"].find("inertial/mass").get("value"))
        )
        _geom(
            finger,
            "box",
            ".044 .006 .015",
            _ORANGE,
            name=name.replace("joint", "pad"),
            pos="-.024 0 0",
            friction="2 .005 .0001",
            mass=str(mass),
            condim="4",
            solref=".008 1",
        )

    camera_pos, camera_rot = _CAMERAS.get(robot, ((0.08, 0.0, 0.04), (0.5, -0.5, 0.5, -0.5)))
    # Convert ROS optical +Z forward / +Y down to MuJoCo -Z forward / +Y up.
    w, x, y, z = camera_rot
    fovy = str(np.degrees(2 * np.arctan(20.955 / (2 * 19.6))))
    ET.SubElement(ee, "camera", name="ee", pos=_vec(camera_pos), quat=_vec((-x, w, z, -y)), fovy=fovy)
    ET.SubElement(
        base,
        "camera",
        name="base",
        pos=".15 0 .05" if robot == "UAQuad" else ".1 0 .06",
        quat=".5 .5 -.5 -.5",
        fovy=fovy,
    )
    return ET.tostring(base, encoding="unicode")


def robot_xml(robot: str, tool_xml: str = "", *, show_proxies: bool = True) -> str:
    """Return a worldbody child with the task fixture attached at the grasp center.

    The enclosing MJCF must use compiler angle="radian". All contacts and
    inertias are SI. Task geoms mounted to the tool use contype 2 and conaffinity 1.
    """
    template = _airframe(robot)
    if not tool_xml and show_proxies:
        return template
    body = ET.fromstring(template)
    if not show_proxies:
        # Hide only the robot. The task's attached tool remains visible.
        for geom in body.iter("geom"):
            geom.set("rgba", "0 0 0 0")
    body.find(".//body[@name='tool']").extend(ET.fromstring(f"<fixture>{tool_xml}</fixture>"))
    return ET.tostring(body, encoding="unicode")
