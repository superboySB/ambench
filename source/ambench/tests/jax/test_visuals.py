# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for seeded visual domain randomization."""

from __future__ import annotations

import mujoco as mj
import numpy as np
from ambench_jax.env import Environment
from ambench_jax.visuals import randomize_visuals

TASK = "PressButton-Am-UAQuad-Abs-PID-Direct-v0"


def test_randomized_appearance_replays_and_preserves_red_button() -> None:
    snapshots = []
    with Environment(TASK) as env:
        for seed in (42, 43, 42):
            env.reset(seed=42)
            model = env.model
            original = model.cam_pos.copy()
            red = model.geom("button").rgba.copy()
            randomize_visuals(model, seed)
            mj.mj_forward(model, env.data)
            np.testing.assert_array_equal(model.geom("button").rgba, red)
            np.testing.assert_allclose(np.linalg.norm(model.cam_quat, axis=1), 1.0)
            np.testing.assert_allclose(np.linalg.norm(model.light_dir, axis=1), 1.0)
            for camera, radius in (("scene", 0.04), ("ee", 0.003), ("base", 0.005)):
                idx = model.camera(camera).id
                assert 0.0 < np.max(np.abs(model.cam_pos[idx] - original[idx])) <= radius
            rgb = env.render("ee", 192)
            red_pixels = (rgb[:, :, 0] > 110) & (rgb[:, :, 1] < 55) & (rgb[:, :, 2] < 55)
            assert np.count_nonzero(red_pixels) > 20
            snapshots.append(
                [
                    field.copy()
                    for field in (
                        model.tex_data,
                        model.mat_rgba,
                        model.mat_specular,
                        model.geom_rgba,
                        model.vis.headlight.ambient,
                        model.light_dir,
                        env.data.cam_xpos,
                        env.data.cam_xmat,
                        rgb,
                    )
                ]
            )
    for first, other, repeated in zip(*snapshots):
        np.testing.assert_array_equal(first, repeated)
        assert not np.array_equal(first, other)


def test_visual_randomization_preserves_physical_rollout() -> None:
    with Environment(TASK) as baseline, Environment(TASK, visual_randomization=True) as varied:
        baseline.reset(seed=42)
        varied.reset(seed=42)
        assert not np.array_equal(baseline.model.tex_data, varied.model.tex_data)
        assert not np.array_equal(baseline.data.cam_xpos, varied.data.cam_xpos)
        while not baseline.ended:
            action = baseline.expert()
            baseline.step(action)
            varied.step(action)
        assert varied.ended and varied.data.joint("PlungerSlideJoint").qpos[0] >= 0.004
        np.testing.assert_array_equal(baseline.data.qpos, varied.data.qpos)
        np.testing.assert_array_equal(baseline.data.qvel, varied.data.qvel)
