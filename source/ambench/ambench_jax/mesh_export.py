# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""One-time conversion of the five research assets to visual-only MuJoCo meshes.

The native runtime does not import this module. See assets/README.md for the
pinned input revision, isolated OpenUSD installation and conversion commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .meshes import compile_model
from .morphology import robot_xml

_SOURCES = {
    # Face counts at ca6fdc2 catch unresolved external layers and propellers.
    "EE": ("end_effector.usd", 2634),
    "UAQuad": ("quad_scorpion.usd", 306808),
    "UAHexa": ("hexa_scorpion_uac.usd", 692108),
    "FAHexa": ("hexa_scorpion.usd", 692108),
    "OmniHexa": ("omni_scorpion.usd", 401054),
}


def _attachment(robot: str, link: str) -> str:
    """Match alternative slide names and the signs of their physical axes."""
    if robot == "EE" and link == "ee_link":
        return "base_link"
    if link == "gripper":
        return "end_effector"
    if link.startswith("manipulation_"):
        # The two fixed hexas call the negative-Y jaw 'left'. Our slide
        # convention is positive-Y left on every robot.
        left = link == "manipulation_lfinger_link"
        if robot in ("FAHexa", "UAHexa"):
            left = not left
        return "arm_lfinger_link" if left else "arm_rfinger_link"
    return link


def _color(link: str, path: str) -> list[float]:
    # Approximate the authored graphite, silver and cherry paints and white
    # polymer pads. The source's renderer-specific material graphs stay offline.
    if link.startswith("prop_") or link in ("end_effector", "gripper") or link.startswith("manipulation_"):
        return [0.94, 0.94, 0.94, 1.0]
    if link.startswith("arm_link4") or "v2_arm_link3_pitch_rotate" in path:
        return [0.61, 0.06, 0.07, 1.0]
    if "prop_mount" in path:
        return [0.07, 0.07, 0.07, 1.0]
    if "v2_drone_base" in path:
        return [0.322, 0.295, 0.295, 1.0]
    if "/omni_scorpion/" in path:
        return [0.05, 0.05, 0.05, 1.0]
    return [0.16, 0.16, 0.17, 1.0]


def _msh(points: np.ndarray, indices: np.ndarray) -> bytes:
    """MuJoCo MSH with indexed positions and faces. Normals are generated at load."""
    vertices, inverse = np.unique(points.astype("<f4"), axis=0, return_inverse=True)
    faces = inverse.ravel()[indices].astype("<i4")
    header = np.array([len(vertices), 0, 0, len(faces)], dtype="<i4")
    return header.tobytes() + vertices.tobytes() + faces.tobytes()


def export_robot(robot: str, source: Path, output: Path) -> None:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(source))
    transforms = UsdGeom.XformCache()
    units = UsdGeom.GetStageMetersPerUnit(stage)
    xml = f'<mujoco><compiler angle="radian"/><asset/><worldbody>{robot_xml(robot, show_proxies=False)}</worldbody></mujoco>'
    model = mj.MjModel.from_xml_string(xml)
    rest = mj.MjData(model)
    rest.qpos[:3] = 0.0
    mj.mj_kinematics(model, rest)
    parts = []
    bounds = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh) or "/visuals/" not in path:
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == "invisible":
            continue
        if np.any(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) != 3):
            raise ValueError(f"Expected triangulated Scorpion mesh at {path}")
        parent_path = path.split("/visuals/")[0]
        link = parent_path.split("/")[-1]
        body = rest.body(_attachment(robot, link))
        # OpenUSD uses row vectors. Bake every ancestor transform, including
        # nonuniform scales on the UAQuad jaws and OmniHexa wrist, then express
        # the result in the zero-angle MuJoCo body frame.
        transform = np.asarray(transforms.GetLocalToWorldTransform(prim))
        points = np.asarray(mesh.GetPointsAttr().Get())
        world = units * (points @ transform[:3, :3] + transform[3, :3])
        bounds.append((world.min(axis=0), world.max(axis=0)))
        local = (world - body.xpos) @ body.xmat.reshape(3, 3)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        if (mesh.GetOrientationAttr().Get() == "leftHanded") != (np.linalg.det(transform[:3, :3]) < 0.0):
            indices = indices[:, ::-1]
        binary = _msh(local, indices)
        digest = hashlib.sha256(binary).hexdigest()
        (output / f"{digest}.msh").write_bytes(binary)
        part = dict(body=body.name, source=path, sha256=digest, faces=len(indices), rgba=_color(link, path))
        if link == "gripper":
            pivot = transforms.GetLocalToWorldTransform(stage.GetPrimAtPath(parent_path))
            part["pivot"] = ((units * np.asarray(pivot)[3, :3] - body.xpos) @ body.xmat.reshape(3, 3)).tolist()
        parts.append(part)
    faces = sum(p["faces"] for p in parts)
    if faces != _SOURCES[robot][1]:
        raise ValueError(f"Unexpected triangle count {faces} in {source}. Check the revision and external layers.")
    (output / f"{robot}.json").write_text(json.dumps(parts, indent=2) + "\n", encoding="utf-8")
    # MuJoCo recenters each asset in its principal inertia frame. Reconstruct
    # the loaded vertex bounds at rest and verify them against the USD stage.
    loaded = compile_model(xml, robot, output)
    data = mj.MjData(loaded)
    data.qpos[:3] = 0.0
    mj.mj_forward(loaded, data)
    for i, part in enumerate(parts):
        geom = data.geom("servo4_mesh" if "pivot" in part else f"scorpion_{i}")
        mesh = loaded.geom_dataid[geom.id]
        start = loaded.mesh_vertadr[mesh]
        vertices = loaded.mesh_vert[start : start + loaded.mesh_vertnum[mesh]]
        xyz = vertices @ geom.xmat.reshape(3, 3).T + geom.xpos
        np.testing.assert_allclose([xyz.min(0), xyz.max(0)], bounds[i], rtol=0.0, atol=1.0e-6, err_msg=part["source"])
    print(f"{robot}  {len(parts)} meshes  {faces} triangles")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for robot, (file, _) in _SOURCES.items():
        export_robot(robot, args.source / file, args.out)


if __name__ == "__main__":
    main()
