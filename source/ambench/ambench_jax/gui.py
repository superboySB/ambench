"""Interactive MuJoCo control, camera inspection and frame-accurate replay."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .env import HZ, Environment
from .gamepad import read_gamepad
from .policy import Player
from .recording import Recorder


@dataclass
class Frame:
    position: np.ndarray
    velocity: np.ndarray
    opacity: np.ndarray
    point: np.ndarray

    @classmethod
    def read(cls, env: Environment) -> Frame:
        return cls(
            env.data.qpos.copy(),
            env.data.qvel.copy(),
            env.model.geom_rgba[:, 3].copy(),
            env.data.site("ee").xpos.copy(),
        )


def play(
    task_id: str,
    player: Player,
    seed: int,
    options: dict,
    limit: int | None = None,
    out: Path | None = None,
    size: int = 384,
    raw_axes: bool = False,
    base_rgb: bool = False,
) -> None:
    """Run an interactive episode. Scrubbing uses a separate display state."""
    if not glfw.init():
        raise RuntimeError("GLFW needs X11 or XWayland. Check DISPLAY and XAUTHORITY.")
    window = glfw.create_window(1200, 760, "AM-Bench | MuJoCo", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("GLFW could not create a window")
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    keys = deque()
    cursor = glfw.get_cursor_pos(window)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.distance, cam.azimuth, cam.elevation = 3.1, 115, -18
    follow = True
    trail = True
    paused = False
    speed = 1.0
    manual = False
    reset = True
    cameras = [None, "scene", "ee", "base"]
    view = 0
    render_options = mj.MjvOption()
    context = None
    env = Environment(task_id, **options)

    def on_key(window, key: int, scancode: int, action: int, mods: int) -> None:
        if action == glfw.PRESS or (action == glfw.REPEAT and key in (glfw.KEY_LEFT, glfw.KEY_RIGHT)):
            keys.append(key)

    def mouse(window, x: float, y: float) -> None:
        nonlocal cursor, follow, view
        dx, dy = x - cursor[0], y - cursor[1]
        cursor = x, y
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
            cam.azimuth += dx * 0.25
            cam.elevation = np.clip(cam.elevation + dy * 0.25, -89, 89)
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT):
            az = np.deg2rad(cam.azimuth)
            cam.lookat[:] += np.array([-dx * np.sin(az), dx * np.cos(az), dy]) * cam.distance * 0.0015
        else:
            return
        follow, view = False, 0

    def scroll(window, dx: float, dy: float) -> None:
        nonlocal view
        view = 0
        cam.distance = np.clip(cam.distance * np.exp(-dy * 0.12), 0.2, 12.0)

    glfw.set_key_callback(window, on_key)
    glfw.set_cursor_pos_callback(window, mouse)
    glfw.set_scroll_callback(window, scroll)
    try:
        while not glfw.window_should_close(window):
            if reset:
                if context is not None:
                    context.free()
                obs, _ = env.reset(seed=seed)
                recording = Recorder(env, out, size, base_rgb) if out else None
                player.reset(env, obs)
                glfw.make_context_current(window)
                context = mj.MjrContext(env.model, mj.mjtFontScale.mjFONTSCALE_150)
                scene = mj.MjvScene(env.model, maxgeom=1500)
                display = mj.MjData(env.model)
                history = [Frame.read(env)]
                index = 0
                status = "LIVE"
                reset, paused, manual = False, False, False
                last = time.monotonic()
                credit = 0.0
                print(f"Ready  {task_id}  seed {seed}", flush=True)
            glfw.poll_events()
            single = False
            while keys:
                key = keys.popleft()
                if key == glfw.KEY_ESCAPE:
                    glfw.set_window_should_close(window, True)
                elif key == glfw.KEY_SPACE:
                    paused = not paused
                elif key == glfw.KEY_LEFT:
                    paused = True
                    index = max(0, index - 1)
                elif key == glfw.KEY_RIGHT:
                    paused, single = True, True
                elif key == glfw.KEY_BACKSPACE:
                    index, paused = 0, False
                elif key in (glfw.KEY_R, glfw.KEY_N):
                    seed += 1
                    reset = True
                elif key in (glfw.KEY_EQUAL, glfw.KEY_MINUS):
                    speed = float(np.clip(speed * (2 if key == glfw.KEY_EQUAL else 0.5), 0.125, 4))
                elif key == glfw.KEY_T:
                    trail = not trail
                elif key == glfw.KEY_F:
                    follow, view = True, 0
                elif key == glfw.KEY_C:
                    view = (view + 1) % len(cameras)
                elif key == glfw.KEY_M and not env.ended and index == env.steps:
                    manual = not manual
                    grip_held = False
                    target = np.r_[obs["ee_pos"], obs["ee_quat"], -1.0].astype(float)
                    if not manual:
                        player.reset(env, obs)
                elif key == glfw.KEY_G and manual:
                    target[-1] *= -1
            if reset:
                continue
            now = time.monotonic()
            credit = 0 if paused else min(16.0, credit + HZ * speed * (now - last))
            last = now
            ticks = 1 if single else int(credit)
            credit -= int(credit)
            for _ in range(ticks):
                if index < env.steps:
                    index += 1
                elif not env.ended:
                    if manual:

                        def axis(a: str, b: str) -> float:
                            return (glfw.get_key(window, ord(a)) - glfw.get_key(window, ord(b))) / HZ

                        xyz, rpy, toggle, grip_held = read_gamepad(grip_held, raw=raw_axes)
                        if toggle:
                            target[-1] *= -1
                        target[:3] += xyz + 0.4 * np.array([axis("W", "S"), axis("A", "D"), axis("E", "Q")])
                        turn = Rotation.from_rotvec(rpy + [axis("U", "O"), axis("I", "K"), axis("J", "L")])
                        target[3:7] = (turn * Rotation.from_quat(target[3:7], scalar_first=True)).as_quat(
                            scalar_first=True
                        )
                        action = env.robot.to_base_joint(target) if env.profile.base_joint else target
                        residual = None
                    else:
                        action, residual = player.act(env, obs)
                    if recording:
                        recording.append(obs, action, residual)
                    obs, _, success, timeout, _ = env.step(action, residual=residual)
                    history.append(Frame.read(env))
                    index += 1
                    if success or timeout:
                        status = "SUCCESS" if success else "TIMEOUT"
                        print(status, seed, index, flush=True)
                        if recording and success:
                            recording.save_success()
                            print("Saved", recording.path, flush=True)
                if limit and (env.ended or env.steps >= limit):
                    glfw.set_window_should_close(window, True)
                    break

            glfw.make_context_current(window)
            width, height = glfw.get_framebuffer_size(window)
            if min(width, height) < 1:
                glfw.wait_events_timeout(0.1)
                continue
            frame = history[index]
            display.qpos[:] = frame.position
            display.qvel[:] = frame.velocity
            display.time = index / HZ
            mj.mj_forward(env.model, display)
            env.prepare_display(display)
            if follow:
                cam.lookat[:] = frame.point + [0.25, 0.0, 0.0]
            fixed = cameras[view]
            cam.type = mj.mjtCamera.mjCAMERA_FREE if not fixed else mj.mjtCamera.mjCAMERA_FIXED
            if fixed:
                cam.fixedcamid = env.model.cam(fixed).id
            env.model.geom_rgba[:, 3] = frame.opacity
            mj.mjv_updateScene(env.model, display, render_options, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
            env.model.geom_rgba[:, 3] = history[-1].opacity
            if trail and view < 2:
                for j in range(max(0, index - 720), index, 6):
                    a, b = history[j].point, history[min(j + 6, index)].point
                    if np.linalg.norm(a - b) < 1e-6:
                        continue
                    geom = scene.geoms[scene.ngeom]
                    mj.mjv_initGeom(
                        geom,
                        mj.mjtGeom.mjGEOM_LINE,
                        np.zeros(3),
                        a,
                        np.eye(3).ravel(),
                        np.array([0.12, 0.93, 0.86, 1.0], np.float32),
                    )
                    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_LINE, 3, a, b)
                    scene.ngeom += 1
            rect = mj.MjrRect(0, 0, width, height)
            mj.mjr_render(rect, scene, context)
            mode = "REPLAY" if index < env.steps else ("MANUAL" if manual and not env.ended else status)
            hud = f"{env.profile.task}   /   {env.profile.robot}   /   {env.profile.controller}     Seed {seed}"
            hud += f"\n{mode}   {index / HZ:.2f} s   {speed:g}x   {fixed or ('follow' if follow else 'free')}   "
            hud += "PAUSED" if paused else ""
            if recording:
                hud += "   REC" if not env.ended else ("   SAVED" if env.success else "   DISCARDED")
            mj.mjr_overlay(0, mj.mjtGridPos.mjGRID_TOPLEFT, rect, hud, "", context)
            help_text = "Space pause    Arrows step    Backspace replay    R next    +/- speed    C camera    F follow    T trail"
            help_text += (
                "\nM manual    WASD move    Q/E height    U/O roll    I/K pitch    J/L yaw    G gripper    Esc exit"
            )
            mj.mjr_overlay(0, mj.mjtGridPos.mjGRID_BOTTOMLEFT, rect, help_text, "", context)
            glfw.swap_buffers(window)
            time.sleep(0.002)
    finally:
        glfw.make_context_current(window)
        if context is not None:
            context.free()
        env.close()
        glfw.destroy_window(window)
        glfw.terminate()
