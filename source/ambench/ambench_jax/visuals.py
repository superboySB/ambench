# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Seeded visual domain randomization for AM-Bench MuJoCo scenes."""

from __future__ import annotations

import mujoco as mj
import numpy as np

# Neutral plaster, concrete, muted blue and wood tones. Keep target colors distinct.
_SURFACES = np.array([[0.90, 0.88, 0.81], [0.73, 0.76, 0.75], [0.62, 0.76, 0.85], [0.83, 0.70, 0.54]])


def randomize_visuals(model: mj.MjModel, seed: int) -> None:
    """Vary one newly compiled model in place before creating a renderer.

    Use a separate random stream so enabling this option cannot change task
    placement or policy noise. The camera offsets are relative to the original
    calibration, so call this once on each fresh model at reset.
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    # Reuse the compiled texture slot for a seamless neutral surface pattern.
    # MuJoCo multiplies the texture by the material or per-geometry tint.
    texture = model.texture("tiles").data
    height, width = texture.shape[:2]
    y, x = np.indices((height, width))
    intensity = rng.normal(204.0, rng.uniform(3.0, 11.0), (height, width))
    style = rng.integers(3)
    if style == 1:
        # Tile joints and alternate tiles, with a whole number of cells per repeat.
        rows, columns = rng.choice([2, 4], size=2)
        intensity += 12.0 * ((x * columns // width + y * rows // height) % 2)
        intensity[(x * columns % width < 2 * columns) | (y * rows % height < 2 * rows)] -= 32.0
    elif style == 2:
        grain = y / height * rng.integers(10, 25) + 0.25 * np.sin(2.0 * np.pi * x / width)
        intensity += 13.0 * np.sin(2.0 * np.pi * grain)
    texture[:, :, :3] = np.clip(intensity[:, :, None], 0.0, 255.0).astype(np.uint8)
    floor = model.material("floor")
    floor.rgba[:3] = rng.choice(_SURFACES) * rng.uniform(0.42, 0.82)
    floor.texrepeat[:] = rng.uniform(0.7, 1.8)
    floor.specular[:] = rng.uniform(0.04, 0.32)
    floor.shininess[:] = rng.uniform(0.08, 0.38)
    model.mat_roughness[floor.id] = rng.uniform(0.58, 0.95)
    wall = rng.choice(_SURFACES) * rng.uniform(0.75, 1.05)
    for index in range(model.ngeom):
        # Use broad architectural panels only. Leave markers, buttons, glass,
        # handles, robot parts and collision parameters as authored.
        if model.geom_type[index] != mj.mjtGeom.mjGEOM_BOX:
            continue
        if model.body(model.geom_bodyid[index]).name not in {
            "wall",
            "inspection_wall",
            "cabinet",
            "door",
            "pulling_door",
        }:
            continue
        if np.count_nonzero(model.geom_size[index] > 0.1) >= 2:
            model.geom_rgba[index, :3] = wall
            model.geom_matid[index] = floor.id

    # A small common color-temperature shift keeps the red button distinct.
    warm = rng.uniform(-0.08, 0.08)
    tint = np.array([1.0 + warm, 1.0, 1.0 - warm])
    head = model.vis.headlight
    head.ambient[:] = rng.uniform(0.30, 0.50) * tint
    head.diffuse[:] = rng.uniform(0.37, 0.62) * tint
    head.specular[:] = rng.uniform(0.04, 0.18) * tint
    for i in range(model.nlight):
        model.light_diffuse[i] = rng.uniform(0.36, 0.68) * tint
        direction = np.array([*rng.uniform(-0.46, 0.46, size=2), -1.0])
        model.light_dir[i] = direction / np.linalg.norm(direction)

    for i in range(model.ncam):
        # Draw translation per parent-frame axis and a local optical-frame
        # rotation with bounded angle. Intrinsics remain calibrated.
        radius = {"ee": 0.003, "base": 0.005, "scene": 0.04}[model.camera(i).name]
        model.cam_pos[i] += rng.uniform(-radius, radius, size=3)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        mj.mju_quatIntegrate(model.cam_quat[i], axis, rng.uniform(0.0, np.deg2rad(1.0)))
