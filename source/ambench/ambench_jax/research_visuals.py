# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Appearance approximation for historical PressButton camera policies."""

from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter


def apply_research_visuals(model: mj.MjModel, seed: int) -> None:
    """Apply the reference palette to a fresh PressButton model before rendering."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    # The wall faces local -X. A 2-D texture would project onto XY and
    # collapse to a stripe. Use a cube map with one repeat per box face.
    tiles = model.texture("tiles")
    if tiles.type[0] != mj.mjtTexture.mjTEXTURE_CUBE:
        raise ValueError("Compile PressButton with research_visuals=True to allocate its wall cube map")
    pixels = tiles.data
    width = pixels.shape[1]
    # The cube's -X face maps increasing U upward and V to the right.
    # A 2 m square wall holds ten courses of staggered 40 x 20 cm blocks.
    horizontal, vertical = np.indices((width, width))
    y = (vertical + 0.5) * 10 / width
    x = (horizontal + 0.5) * 5 / width + 0.5 * (y.astype(int) % 2)
    grain = rng.normal(0.0, 1.0, (width, width))
    tone = 4.0 * grain + 9.0 * gaussian_filter(grain, 1.2)
    tone += rng.normal(0.0, 1.5, (10, 5))[y.astype(int), x.astype(int) % 5]
    joint = np.minimum(np.abs(y - np.rint(y)), 2 * np.abs(x - np.rint(x)))
    tone += 12.0 * np.exp(-((joint / 0.035) ** 2))
    concrete = np.clip(tone[:, :, None] + [151, 147, 150], 0, 255).astype(np.uint8)
    pixels.reshape(6, width, width, 3)[:] = concrete

    floor = model.geom("floor")
    floor.matid[0] = -1
    floor.rgba[:3] = 0.51
    material = model.material("floor")
    model.mat_texuniform[material.id] = False
    material.specular[:] = 0.0
    wall = model.body("wall").geomadr[0]
    model.geom_matid[wall] = material.id
    model.geom_rgba[wall, :3] = 1.0

    # Broad ambient fill and a weak directional light approximate the reference
    # dome light. Avoid a hard shadow below the button in the wrist view.
    head = model.vis.headlight
    head.ambient[:] = 0.66
    head.diffuse[:] = 0.26
    head.specular[:] = 0.0
    model.light_diffuse[:] = 0.26
    model.light_specular[:] = 0.0
    model.light_castshadow[:] = False
    model.geom("button").rgba[:3] = (0.855, 0.418, 0.438)
    model.geom("housing").rgba[:3] = (0.37, 0.33, 0.34)
    for name in ("arm_lfinger_link", "arm_rfinger_link"):
        model.geom_rgba[model.geom_bodyid == model.body(name).id, :3] = (1.0, 0.995, 1.0)
