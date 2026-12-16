# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Optional high-detail visual geometry. Physics stays on the contact proxies."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from .morphology import _vec


def compile_model(xml: str, robot: str, directory: Path) -> mj.MjModel:
    """Attach each offline-converted mesh to its native link without adding mass."""
    tree = ET.fromstring(xml)
    asset = tree.find("asset")
    bodies = {b.get("name"): b for b in tree.find("./worldbody/body[@name='base_link']").iter("body")}
    manifest = directory / f"{robot}.json"
    parts = json.loads(manifest.read_text(encoding="utf-8"))
    if not parts:
        raise ValueError(f"Empty robot mesh manifest {manifest}")
    files = {}
    for index, part in enumerate(parts):
        digest = part["sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid mesh digest")
        name = f"scorpion_{index}"
        path = directory / f"{digest}.msh"
        binary = path.read_bytes()
        if hashlib.sha256(binary).hexdigest() != digest:
            raise ValueError(f"Corrupted robot mesh {path}")
        files[f"{name}.msh"] = binary
        ET.SubElement(asset, "mesh", name=name, file=f"{name}.msh", inertia="shell", maxhullvert="32")
        body = bodies[part["body"]]
        if "pivot" in part:
            ET.SubElement(body, "site", name="servo4_pivot", pos=_vec(part["pivot"]), size=".001", rgba="0 0 0 0")
        ET.SubElement(
            body,
            "geom",
            name="servo4_mesh" if "pivot" in part else name,
            type="mesh",
            mesh=name,
            group="2",
            contype="0",
            conaffinity="0",
            mass="0",
            rgba=_vec(part["rgba"]),
        )
    return mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"), assets=files)


def position_omni_jaw(model: mj.MjModel, data: mj.MjData) -> None:
    """Display the original Omni rotary jaw following the two measured slides.

    Only the non-contact mesh's display transform changes. Recompute it from
    the parent frame on every call so repeated renders do not accumulate turn.
    """
    width = data.joint("arm_lfinger_joint").qpos[0] + data.joint("arm_rfinger_joint").qpos[0]
    angle = -0.5 * np.clip(width / 0.09, 0.0, 1.0)
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    mesh = model.geom("servo4_mesh")
    pivot = model.site("servo4_pivot")
    parent = data.body("end_effector")
    rotation = parent.xmat.reshape(3, 3) @ turn
    rest = np.empty(9)
    mj.mju_quat2Mat(rest, mesh.quat)
    data.geom_xpos[mesh.id] = data.site_xpos[pivot.id] + rotation @ (mesh.pos - pivot.pos)
    data.geom_xmat[mesh.id] = (rotation @ rest.reshape(3, 3)).ravel()
