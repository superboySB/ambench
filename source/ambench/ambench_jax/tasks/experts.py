# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Scripted commands in the benchmark's 120 Hz time base and world frame."""

from __future__ import annotations

import numpy as np

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


class Trajectory:
    def __init__(self, initial: np.ndarray) -> None:
        self.initial = initial
        self.frames: list[float] = []
        self.actions: list[np.ndarray] = []
        self.add(0, initial, 1)

    def add(self, frame: float, xyz: np.ndarray, grip: float, quat: np.ndarray = IDENTITY) -> None:
        if self.frames and frame <= self.frames[-1]:
            raise ValueError("Waypoint times must increase")
        self.frames.append(frame)
        self.actions.append(np.array([*xyz, *quat, grip], dtype=float))

    def at(self, time: float) -> np.ndarray:
        """Use smootherstep for position, shortest-path SLERP and linear finger motion."""
        frame = max(0.0, time * 120)
        i = int(np.searchsorted(self.frames, frame, side="right"))
        if i >= len(self.frames):
            return self.actions[-1].copy()
        t = (frame - self.frames[i - 1]) / (self.frames[i] - self.frames[i - 1])
        a, b = self.actions[i - 1], self.actions[i]
        result = a + t * (b - a)
        result[:3] = a[:3] + t**3 * (10 - 15 * t + 6 * t**2) * (b[:3] - a[:3])
        q, r = a[3:7], b[3:7]
        dot = q @ r
        if dot < 0:
            r, dot = -r, -dot
        if dot < 0.9995:
            angle = np.arccos(dot)
            result[3:7] = (np.sin((1 - t) * angle) * q + np.sin(t * angle) * r) / np.sin(angle)
        else:
            result[3:7] = q + t * (r - q)
            result[3:7] /= np.linalg.norm(result[3:7])
        if result[3] < 0:
            result[3:7] *= -1
        return result
