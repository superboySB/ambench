# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Reference colors, calibration and deterministic PressButton rendering."""

import numpy as np
import pytest
from ambench_jax.env import Environment
from ambench_jax.policy import WristTracker

TASK = "PressButton-Am-UAQuad-Abs-PID-Direct-v0"


def test_reference_palette_wrist_tracking() -> None:
    with Environment(TASK, research_visuals=True) as env:
        obs, _ = env.reset(seed=42)
        tracker = WristTracker()
        tracker.reset(env, obs)
        tracker.update(env.render("ee", tracker.size), obs)
        assert len(tracker.beams) == 1


def test_wrist_palette_and_concrete_texture() -> None:
    with Environment(TASK, research_visuals=True) as env:
        env.reset(seed=42)
        rgb = env.render("ee", 384)
        wall = rgb[24:84, 24:96].astype(float)
        # Compare against the upper-left concrete and the cap in the first
        # wrist frames of research UAQuad videos 51/52. Layout varies by seed.
        np.testing.assert_allclose(np.median(wall, axis=(0, 1)), [149, 145, 147], atol=8)
        for axis in (0, 1):
            assert np.mean(np.abs(np.diff(wall, axis=axis))) > 1.0
        red, green, blue = rgb.astype(float).transpose(2, 0, 1)
        cap = (red > 135) & (red > 1.45 * np.maximum(green, blue))
        assert cap.sum() > 300
        np.testing.assert_allclose(np.median(rgb[cap], axis=0), [218, 108, 111], atol=8)
        assert np.all(rgb[325:, 150:235] > 200, axis=2).sum() > 1000
        texture = env.model.tex_data.copy()
        env.reset(seed=43)
        assert not np.array_equal(texture, env.model.tex_data)
        env.reset(seed=42)
        np.testing.assert_array_equal(env.render("ee", 384), rgb)


def test_research_visuals_preserve_cameras_and_physics() -> None:
    with Environment(TASK) as plain, Environment(TASK, research_visuals=True) as styled:
        plain.reset(seed=42)
        styled.reset(seed=42)
        for name in ("geom_size", "geom_pos", "geom_quat", "cam_fovy", "cam_pos", "cam_quat"):
            np.testing.assert_array_equal(getattr(plain.model, name), getattr(styled.model, name))
        np.testing.assert_array_equal(plain.data.cam_xpos, styled.data.cam_xpos)
        np.testing.assert_array_equal(plain.data.cam_xmat, styled.data.cam_xmat)
        assert not np.array_equal(plain.render("ee", 96), styled.render("ee", 96))
        while not plain.ended:
            action = plain.expert()
            plain.step(action)
            styled.step(action)
        assert plain.success and styled.success
        np.testing.assert_array_equal(plain.data.qpos, styled.data.qpos)
        np.testing.assert_array_equal(plain.data.qvel, styled.data.qvel)


def test_research_visuals_require_pressbutton_and_fixed_appearance() -> None:
    with pytest.raises(ValueError, match="PressButton"):
        Environment("OpenDoor-Am-UAQuad-Abs-PID-Direct-v0", research_visuals=True)
    with pytest.raises(ValueError, match="visual randomization"):
        Environment(TASK, research_visuals=True, visual_randomization=True)
