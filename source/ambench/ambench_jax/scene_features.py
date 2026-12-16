# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""One calibrated RGB-D snapshot for static scene conditioning.

Only the task name selects the camera and the geometric estimator. All fitted
coordinates come from rendered pixels. Dimensions of machined parts are known
in advance. No body poses, object identifiers or segmentation channels are read.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import mujoco as mj
import numpy as np
from scipy import ndimage, optimize, signal

if TYPE_CHECKING:
    from .env import Environment

# Fixed camera position, tangent of the vertical half angle, and resolution.
# XY shelf and bin views look down with +X up. Other views look along +X
# with +Z up. Both have -Y right. The shelf camera sits under the upper shelf.
_VIEWS = {
    "CabinetPickPlace": ((2.26, 0.30, 1.32), 0.75, 256),
    "TossBall": ((2.3, 0.0, 2.2), 0.38, 640),
    "OpenDoor": ((-3.0, 0.0, 1.0), 0.30, 768),
    "FrameAssembly": ((-2.0, 0.0, 0.72), 0.17, 640),
    "WipeWindow": ((-2.0, 0.0, 1.0), 0.089, 640),
    "LemonHarvesting": ((0.8, 0.0, 1.3), 0.48, 512),
    "NDT": ((0.8, 0.0, 7.0), 0.15, 256),
    "PushSlider": ((-2.0, 0.5, 1.0), 0.15, 640),
}
_FRONT = ((-2.0, 0.0, 1.0), 0.18, 640)
_DIM = {
    "CabinetPickPlace": 2,
    "FrameAssembly": 4,
    "LemonHarvesting": 2,
    "TossBall": 2,
    "NDT": 3,
    "PegInHole": 4,
    "WipeWindow": 9,
    "OpenDoor": 3,
    "PressButton": 4,
    "PullLever": 4,
    "PushSlider": 3,
    "RotateValve": 3,
}


class _NoDetection(Exception):
    """A frame did not contain enough geometric evidence to fit a landmark."""


def _snapshot(env: Environment, task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    origin, slope, size = _VIEWS.get(task, _FRONT)
    down = task in ("CabinetPickPlace", "TossBall")
    options = mj.MjvOption()
    options.geomgroup[2] = 0  # Capture the workcell before the vehicle enters the view.
    with mj.Renderer(env.model, height=size, width=size) as renderer:
        renderer.update_scene(env.data, camera="scene", scene_option=options)
        scene = renderer.scene
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        for camera in scene.camera:
            camera.pos[:] = origin
            camera.forward[:] = (0, 0, -1) if down else (1, 0, 0)
            camera.up[:] = (1, 0, 0) if down else (0, 0, 1)
            camera.frustum_top = camera.frustum_near * slope
            camera.frustum_bottom = -camera.frustum_top
        rgb = renderer.render() if task in ("LemonHarvesting", "WipeWindow") else None
        renderer.enable_depth_rendering()
        depth = renderer.render().astype(float)

    ray = ((size - 1) / 2 - np.arange(size)) * (2 * slope / size)
    y = origin[1] + depth * ray
    vertical = depth * ray[:, None]
    if down:
        return origin[0] + vertical, y, origin[2] - depth, rgb
    return origin[0] + depth, y, origin[2] + vertical, rgb


def _mid(values: np.ndarray) -> float:
    if not values.size:
        raise _NoDetection
    return 0.5 * (values.min() + values.max())


def _fit_plane(axis: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Robustly fit x = a * axis + b to a planar panel and reject its trim."""
    for tol in (0.025, 0.005, 0.001):
        if len(x) < 3 or np.ptp(axis) < 0.01:
            raise _NoDetection
        d = axis - axis.mean()
        a = np.sum(d * (x - x.mean())) / np.sum(d**2)
        b = x.mean() - a * axis.mean()
        keep = np.abs(x - a * axis - b) < tol
        axis, x = axis[keep], x[keep]
    return a, b


def _fixture(task: str, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    # Rightmost depth in a scanline is the back panel, even for gray or
    # randomly painted handles. The wall is pitched only about world Y.
    valid = (x > 1.25) & (x < 2.9)
    rows = np.flatnonzero(valid.any(1))
    cols = np.argmax(np.where(valid, x, 0), axis=1)[rows]
    a, b = _fit_plane(z[rows, cols], x[rows, cols])
    pitch = np.arctan(a)
    c, s = np.cos(pitch), np.sin(pitch)
    thickness = b * c - (c * x - s * z)
    # Depth of the visible face and desired reference point relative to the panel.
    surface, center = {
        "PressButton": (0.020, 0.015),
        "PegInHole": (0.040, 0.020),
        "PushSlider": (0.072, 0.052),
        "RotateValve": (0.068, 0.010),
        "PullLever": (0.330, 0.030),
    }[task]
    if task == "PullLever":
        mask = thickness > surface + 0.0005
    else:
        mask = np.abs(thickness - surface) < 0.0005
        if not mask.any():
            mask = np.abs(thickness - surface) < 0.003
    u = _mid(s * x[mask] + c * z[mask])
    normal = b * c - center
    point = [c * normal + s * u, _mid(y[mask]), c * u - s * normal]
    if task in ("PressButton", "PegInHole", "PullLever"):
        point.append(pitch)
    return np.array(point)


def _stains(x: np.ndarray, y: np.ndarray, z: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Find four 20 mm disks using circular voting on their visible arcs."""
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    mask = (red > 70) & (red > 1.6 * np.maximum(green, blue))
    if not mask.any():
        # Stains project a quarter millimetre in front of the glass.
        mask = np.abs(x - (np.median(x) - 0.00025)) < 0.00012
        if not mask.any():
            raise _NoDetection
    front = np.median(x[mask])
    mask &= np.abs(x - front) < 0.001
    origin, slope, size = _VIEWS["WipeWindow"]
    step = (front - origin[0]) * 2 * slope / size
    if not mask.any() or step <= 0:
        raise _NoDetection
    radius = 0.02 / step
    n = int(np.ceil(radius)) + 2
    rows, cols = np.nonzero(mask)
    top, left = max(0, rows.min() - n), max(0, cols.min() - n)
    crop = mask[top : rows.max() + n, left : cols.max() + n]
    inside = ndimage.distance_transform_edt(crop) > radius - 2
    # Boundary points half-way between adjacent pixels of opposite polarity.
    edges = []
    for axis in (0, 1):
        pts = np.argwhere(np.diff(crop, axis=axis)).astype(float)
        pts[:, axis] += 0.5
        edges.extend(pts)
    if not edges:
        raise _NoDetection
    edge = np.asarray(edges)
    yy, xx = np.mgrid[-n : n + 1, -n : n + 1]
    ring = np.exp(-((np.hypot(yy, xx) - radius) ** 2))
    remaining = edge
    centers = []
    for _ in range(4):
        pixels = np.zeros_like(crop, dtype=float)
        np.add.at(pixels, tuple(remaining.astype(int).T), 1)
        votes = signal.fftconvolve(pixels, ring, mode="same")
        guess = np.array(np.unravel_index(np.argmax(votes * inside), crop.shape))
        nearby = remaining[np.abs(np.linalg.norm(remaining - guess, axis=1) - radius) < 2]
        if len(nearby) < 6:
            break
        fit = optimize.least_squares(lambda p: np.linalg.norm(nearby - p, axis=1) - radius, guess, loss="soft_l1")
        centers.append(fit.x)
        remaining = remaining[np.abs(np.linalg.norm(remaining - fit.x, axis=1) - radius) > 0.9]
    # Fully occluded stains have no distinct contour. Repeat the strongest
    # estimate to keep the observation shape fixed.
    if not centers:
        raise _NoDetection
    while len(centers) < 4:
        centers.append(centers[0])
    v, u = (np.asarray(centers) + [top, left]).T
    points = np.column_stack([origin[1] + ((size - 1) / 2 - u) * step, origin[2] + ((size - 1) / 2 - v) * step])
    return np.r_[front + 0.00025, points[np.lexsort((points[:, 0], points[:, 1]))].ravel()]


def scene_features(env: Environment) -> np.ndarray:
    """Measure the initial workcell in metres, with any final angle in radians.

    Cabinet and Toss return can or bin XY, Lemon returns fruit YZ and Frame
    returns the frame XY followed by the four-pin center XY. Wipe returns
    the glass surface X followed by four stain YZ pairs in ascending Z order.
    Door returns panel XY and yaw. NDT, Slider and Valve return marker-face,
    knob and shaft XYZ. Button, Peg and Lever append wall pitch to the center
    XYZ of the plunger, socket and pivot, respectively. A warning and an
    all-zero vector denote a missing measurement, never a valid landmark.
    """
    task = env.profile.task
    x, y, z, rgb = _snapshot(env, task)
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            depth_axis = z if task in ("CabinetPickPlace", "TossBall") else x
            if not np.isfinite(depth_axis).all() or np.ptp(depth_axis) == 0:
                raise _NoDetection
            features = _measure(task, x, y, z, rgb)
            if not np.isfinite(features).all():
                raise _NoDetection
            return features
    except (_NoDetection, FloatingPointError, np.linalg.LinAlgError):
        warnings.warn(f"No usable RGB-D landmarks for {task}", RuntimeWarning, stacklevel=2)
        return np.zeros(_DIM[task], dtype=np.float32)


def _measure(task: str, x: np.ndarray, y: np.ndarray, z: np.ndarray, rgb: np.ndarray | None) -> np.ndarray:
    if task in ("CabinetPickPlace", "TossBall"):
        rim = np.abs(z - z.max()) < 0.0005
        point = [_mid(x[rim]), _mid(y[rim])]
    elif task == "OpenDoor":
        panel = (x > 0.4) & (x < 1.6) & (z > 1.15) & (z < 1.8)
        a, b = _fit_plane(y[panel], x[panel])
        face = panel & (np.abs(x - a * y - b) < 0.001)
        center = _mid(y[face] if face.any() else y[panel])
        point = [a * center + b, center, -np.arctan(a)]
    elif task == "FrameAssembly":
        parts = []
        for mask, offset in (((z > 0.1) & (z < 0.45), 0.01), ((z > 0.7) & (z < 1.3), 0.075)):
            if not mask.any():
                raise _NoDetection
            face = x[mask].min()
            parts.extend([face + offset, _mid(y[mask & (np.abs(x - face) < 0.0005)])])
        point = parts
    elif task == "LemonHarvesting":
        red, green, blue = rgb.astype(float).transpose(2, 0, 1)
        fruits = (x > 1.89) & (x < 1.94)
        fruit = fruits & (red > 0.9 * green) & (red > 2 * blue)
        if fruit.sum() < 20:
            # The lemon has a longer vertical axis than the surrounding limes.
            labels, count = ndimage.label(fruits)
            if count == 0:
                raise _NoDetection
            heights = ndimage.maximum(z, labels, np.arange(1, count + 1)) - ndimage.minimum(
                z, labels, np.arange(1, count + 1)
            )
            fruit = labels == 1 + heights.argmax()
        # The visible surface centroid is biased toward the camera. Fit the
        # ellipsoid by mapping its known radii to a unit sphere, then solve
        # ||p-c||² = const for the center after subtracting the sample mean.
        radii = np.array([0.024, 0.024, 0.036])
        cloud = np.column_stack([x[fruit], y[fruit], z[fruit]]) / radii
        center = cloud.mean(0)
        cloud -= center
        offset = np.linalg.lstsq(2 * cloud, np.sum(cloud**2, axis=1), rcond=None)[0]
        point = ((center + offset) * radii)[1:]
    elif task == "NDT":
        face = x.min()
        disk = np.abs(x - face) < 0.0005
        point = [face, _mid(y[disk]), _mid(z[disk])]
    elif task == "WipeWindow":
        point = _stains(x, y, z, rgb)
    else:
        point = _fixture(task, x, y, z)
    return np.asarray(point, dtype=np.float32)
