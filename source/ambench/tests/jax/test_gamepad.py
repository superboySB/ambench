# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Simulated GLFW input. No display server or physical device is required."""

import ctypes
from types import SimpleNamespace

import glfw
import numpy as np
import pytest
from ambench_jax.env import HZ
from ambench_jax.gamepad import gamepad_deltas, read_gamepad


@pytest.mark.parametrize("direction", (-1, 1))
def test_six_axes_match_manual_rates(direction: int) -> None:
    buttons = [0] * 15
    bumper = glfw.GAMEPAD_BUTTON_LEFT_BUMPER if direction > 0 else glfw.GAMEPAD_BUTTON_RIGHT_BUMPER
    buttons[bumper] = glfw.PRESS
    xyz, rpy, toggle, held = gamepad_deltas([-direction] * 5 + [direction], buttons)
    np.testing.assert_allclose(xyz * HZ, [0.4 * direction] * 3)
    np.testing.assert_allclose(rpy * HZ, [direction] * 3)
    assert not toggle and not held


def test_centering_and_independent_axes() -> None:
    axes = [-0.56, 0.11, -0.1, 0.56, -1, -1]
    xyz, rpy, _, _ = gamepad_deltas(axes, [0] * 15)
    np.testing.assert_allclose(xyz * HZ, [0.0, 0.2, 0.0])
    np.testing.assert_allclose(rpy * HZ, [0.0, -0.5, 0.0])
    assert axes == [-0.56, 0.11, -0.1, 0.56, -1, -1]


def test_grip_toggle_once_per_press_and_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    buttons = [0] * 15
    state = SimpleNamespace(axes=[0.0] * 4 + [-1.0, -1.0], buttons=buttons)
    monkeypatch.setattr(glfw, "get_gamepad_state", lambda jid: state if jid == glfw.JOYSTICK_1 else None)
    held = False
    for press, expected in ((0, False), (1, True), (1, False), (0, False), (1, True)):
        buttons[glfw.GAMEPAD_BUTTON_A] = press
        xyz, rpy, toggle, held = read_gamepad(held)
        assert (toggle, held) == (expected, bool(press))
        np.testing.assert_array_equal(np.r_[xyz, rpy], np.zeros(6))
    xyz, rpy, toggle, held = read_gamepad(held, joystick=glfw.JOYSTICK_2)
    np.testing.assert_array_equal(np.r_[xyz, rpy], np.zeros(6))
    assert not toggle and not held


def test_raw_six_axis_joystick_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    axes = (ctypes.c_float * 6)(1, -1, 0, 0, 1, -1)
    buttons = (ctypes.c_ubyte * 1)(1)
    monkeypatch.setattr(glfw, "get_gamepad_state", lambda jid: None)
    monkeypatch.setattr(glfw, "get_joystick_axes", lambda jid: (axes, 6))
    monkeypatch.setattr(glfw, "get_joystick_buttons", lambda jid: (buttons, 1))
    assert read_gamepad()[2:] == (False, False)
    xyz, rpy, toggle, held = read_gamepad(raw=True)
    np.testing.assert_allclose(xyz * HZ, [0.4, -0.4, 0])
    np.testing.assert_allclose(rpy * HZ, [0, 1, -1])
    assert toggle and held
    monkeypatch.setattr(glfw, "get_joystick_axes", lambda jid: (None, 0))
    assert read_gamepad(held, raw=True)[2:] == (False, False)


@pytest.mark.parametrize("axes", ([], [0.0] * 5, [np.nan] * 6, [np.inf] * 6))
def test_invalid_samples_do_not_move_or_toggle(axes: list[float]) -> None:
    xyz, rpy, toggle, held = gamepad_deltas(axes, [1] * 15)
    np.testing.assert_array_equal(np.r_[xyz, rpy], np.zeros(6))
    assert not toggle and not held
