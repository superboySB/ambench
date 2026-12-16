# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""GLFW inputs for absolute manual targets at the simulation control rate."""

from collections.abc import Sequence

import glfw
import numpy as np

from .env import HZ

_DEADZONE = 0.12
_Delta = tuple[np.ndarray, np.ndarray, bool, bool]


def gamepad_deltas(
    axes: Sequence[float], buttons: Sequence[int], grip_held: bool = False, *, raw: bool = False
) -> _Delta:
    """Convert one device sample to world XYZ (m), rotation vector (rad), grip edge and held state.

    A mapped gamepad uses the left stick for forward/left, RT/LT for up/down,
    LB/RB for roll and the right stick for pitch/yaw. A toggles the gripper.
    Raw mode expects six centered XYZ and roll/pitch/yaw axes and button 0.
    """
    if len(axes) < 6 or len(buttons) < (1 if raw else glfw.GAMEPAD_BUTTON_RIGHT_BUMPER + 1):
        return np.zeros(3), np.zeros(3), False, False
    values = np.asarray(axes[:6], dtype=float)
    if not np.isfinite(values).all():
        return np.zeros(3), np.zeros(3), False, False
    if not raw:
        # GLFW sticks point right/down. Triggers range from -1 at rest to +1.
        lx, ly, rx, ry, lt, rt = values
        roll = int(buttons[glfw.GAMEPAD_BUTTON_LEFT_BUMPER]) - int(buttons[glfw.GAMEPAD_BUTTON_RIGHT_BUMPER])
        values = np.array([-ly, -lx, (rt - lt) / 2, roll, -ry, -rx])
    magnitude = np.clip((np.abs(values) - _DEADZONE) / (1 - _DEADZONE), 0, 1)
    velocity = np.sign(values) * magnitude
    pressed = bool(buttons[glfw.GAMEPAD_BUTTON_A])
    return velocity[:3] * (0.4 / HZ), velocity[3:] / HZ, pressed and not grip_held, pressed


def read_gamepad(grip_held: bool = False, *, joystick: int = glfw.JOYSTICK_1, raw: bool = False) -> _Delta:
    """Poll one GLFW joystick. Pass the returned held state into the next tick.

    Call after GLFW initialization and event polling. A disconnected or
    unmapped device contributes no motion and clears the previous button state
    in standard mode. Enable raw mode only for a centered six-axis joystick.
    """
    if raw:
        axes, n_axes = glfw.get_joystick_axes(joystick)
        if axes and n_axes >= 6:
            # A disconnect during the next poll may invalidate GLFW's array.
            sample = axes[:6]
            buttons, n_buttons = glfw.get_joystick_buttons(joystick)
            if buttons and n_buttons:
                return gamepad_deltas(sample, buttons[:1], grip_held, raw=True)
    else:
        state = glfw.get_gamepad_state(joystick)
        if state is not None:
            return gamepad_deltas(state.axes, state.buttons, grip_held)
    return np.zeros(3), np.zeros(3), False, False
