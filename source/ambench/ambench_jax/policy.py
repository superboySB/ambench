"""Adapters between camera observations, checkpoint policies and the robot."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
from scipy.spatial.transform import Rotation

from .env import HZ, Environment
from .servo import control


class WristTracker:
    """Track the red cap using wrist RGB centroids and a calibrated pinhole camera.

    Regress bearing and apparent radius over the camera motion. With insufficient
    parallax, a weak depth prior places the cap near the center of the workspace.
    Discard partial detections as the gripper occludes the cap at contact.
    """

    size = 192
    mask = None

    def reset(self, env: Environment, obs: dict) -> None:
        if env.profile.task != "PressButton" or env.profile.robot != "UAQuad":
            raise ValueError("Visual servo checkpoint requires UAQuad PressButton")
        # Extract constant tool-to-camera extrinsics at reset, independent of the task.
        tool = env.data.body("tool")
        inv = tool.xmat.reshape(3, 3).T
        camera = env.data.cam("ee")
        self.mount = inv @ (camera.xpos - tool.xpos)
        self.rotation = inv @ camera.xmat.reshape(3, 3)
        self.focal = self.size / (2 * np.tan(np.deg2rad(env.model.cam("ee").fovy[0]) / 2))
        self.command = obs["ee_pos"].astype(float)
        self.start_tick = env.steps
        self.velocity = np.zeros(3)
        self.goal = None
        self.beams = []
        # The historical palette has white fingers and a less saturated cap.
        self.red_ratio = 1.45 if env.research_visuals else 3.0

    def update(self, rgb: np.ndarray, obs: dict) -> None:
        if self.mask is None:
            red, green, blue = rgb.astype(float).transpose(2, 0, 1)
            foreground = (red > 85) & (red > self.red_ratio * np.maximum(green, blue))
        else:
            foreground = np.asarray(self.mask(rgb))
        rows, cols = np.nonzero(foreground)
        if len(rows) < 8 or min(rows.min(), cols.min(), self.size - 1 - cols.max(), self.size - 1 - rows.max()) < 2:
            return
        radius = np.sqrt(len(rows) / np.pi)
        if radius > self.size * 0.145:
            return
        orientation = Rotation.from_quat(obs["ee_quat"], scalar_first=True).as_matrix()
        origin = obs["ee_pos"] + orientation @ self.mount
        beam = (
            orientation
            @ self.rotation
            @ np.array([cols.mean() + 0.5 - self.size / 2, self.size / 2 - rows.mean() - 0.5, -self.focal])
        )
        slope = beam[1:] / beam[0]
        # For a small disk, inverse apparent radius is proportional to depth.
        scale = beam[0] / radius
        self.beams.append([*origin, *slope, scale])
        rays = np.array(self.beams)
        x = rays[:, 0]
        if np.ptp(x) > 0.35 and np.ptp(rays[:, 5]) > 0.25:
            design = np.column_stack((np.ones(len(rays)), -rays[:, 5]))
            # With pixel-classifier contours, a one-pixel boundary error gets
            # amplified as 1/radius² in inverse scale. Whiten those residuals
            # so small distant detections cannot dominate the depth intercept.
            if self.mask is not None:
                weights = 1.0 / np.maximum(np.abs(rays[:, 5]), 1.0) ** 2
                design = design * weights[:, None]
                x_fit = x * weights
            else:
                x_fit = x
            depth = float(np.linalg.lstsq(design, x_fit, rcond=None)[0][0])
        else:
            depth = 1.935
        depth = np.clip(depth, 1.65, 2.23)
        lateral = rays[:, 1:3] + (depth - x[:, None]) * rays[:, 3:5]
        self.goal = np.r_[depth, np.median(lateral[-5:], axis=0)]

    def locate(self, env: Environment, obs: dict) -> np.ndarray:
        self.wrist_image = env.render("ee", self.size)
        self.update(self.wrist_image, obs)
        if self.goal is None:
            raise RuntimeError("No red cap in the initial wrist image")
        return self.goal


class VisualServo(WristTracker):
    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as snapshot:
            self.params = {f"{prefix}{i}": snapshot[f"{prefix}{i}"] for prefix in "wb" for i in range(3)}
            self.step = int(snapshot["step"])
        self.control = jax.jit(control)

    def track(
        self, tick: int, target: np.ndarray, obs: dict, grip: float, *, moving: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Track a visual goal or a learned waypoint with the same 10 Hz velocity and residual heads."""
        if tick % 12 == 0:
            v, correction = self.control(
                self.params, target - self.command, obs["ee_pos"] - self.command, self.velocity
            )
            # The servo trained on fixed targets can reverse direction at
            # every waypoint update. Dampen that mode before integrating.
            self.velocity = 0.35 * np.asarray(v) + 0.65 * self.velocity if moving else np.asarray(v)
            self.residual = np.asarray(correction)
        self.command += self.velocity / HZ
        return np.r_[self.command, 1.0, 0.0, 0.0, 0.0, grip], self.residual

    def act(self, env: Environment, obs: dict) -> tuple[np.ndarray, np.ndarray]:
        tick = env.steps - self.start_tick
        if tick % 12 == 0:
            self.locate(env, obs)
        return self.track(tick, self.goal, obs, -1.0)


class PressMotion(WristTracker):
    """Adapt a sampled motion to a continuously re-estimated image target."""

    def __init__(self, path: Path, seed: int, low_level: Path | None = None) -> None:
        from ambench_jax_learn.intact import FORMAT as INTACT
        from ambench_jax_learn.intact import IntactMotion
        from ambench_jax_learn.jepa import FORMAT as JEPA_ACT
        from ambench_jax_learn.jepa import JepaMotion
        from ambench_jax_learn.trajectory import MotionPolicy

        with np.load(path, allow_pickle=False) as snapshot:
            policy = snapshot["policy"].item() if "policy" in snapshot else None
        self.chunked = policy in (JEPA_ACT, INTACT)
        if policy == INTACT:
            self.model = IntactMotion(path)
        elif policy == JEPA_ACT:
            self.model = JepaMotion(path)
        else:
            self.model = MotionPolicy(path, seed)
        self.servo = VisualServo(low_level) if low_level else None

    def reset(self, env: Environment, obs: dict) -> None:
        super().reset(env, obs)
        if self.servo is not None:
            self.servo.reset(env, obs)
        self.start = self.command.copy()
        self.destination = self.locate(env, obs).copy()
        if self.chunked:
            from ambench_jax_learn.jepa import FRAMES

            self.motion = np.zeros((FRAMES, 4))
            self.previous = np.array([0.0, 0.0, 0.0, 1.0])
            self.planned_until = 0
            self._replan(0, obs)
        else:
            self.motion = self.model.sample(self.destination - self.start)
            self.motion[:, -1] = np.clip(self.motion[:, -1], -1.0, 1.0)
        self.times = np.linspace(0, self.model.duration, len(self.motion))

    def _replan(self, index: int, obs: dict) -> None:
        state = np.r_[obs["ee_pos"] - self.start, obs["gripper_width"]]
        chunk = self.model.chunk(index, state, self.wrist_image, self.destination - self.start, self.previous)
        stop = min(index + len(chunk), len(self.motion))
        # Preserve the current waypoint and fade into the new chunk over the
        # next two frames. Keep one episode clock throughout all replans.
        overlap = max(0, min(3, self.planned_until - index, stop - index))
        if overlap:
            old = self.motion[index : index + overlap]
            weight = np.arange(overlap)[:, None] / overlap
            old += weight * (chunk[:overlap] - old)
        self.motion[index + overlap : stop] = chunk[overlap : stop - index]
        self.planned_until = stop
        self.next_plan = index + self.model.config.replan

    def act(self, env: Environment, obs: dict) -> tuple[np.ndarray, np.ndarray | None]:
        tick = env.steps - self.start_tick
        if tick and tick % 12 == 0:
            self.locate(env, obs)
        self.destination += 0.035 * (self.goal - self.destination)
        if self.chunked:
            last = len(self.motion) - 1
            index = min(last, tick * last // self.model.duration)
            if index >= self.next_plan:
                self._replan(index, obs)
        progress, y, z, grip = [np.interp(tick, self.times, col) for col in self.motion.T]
        if self.chunked:
            self.previous = np.array([progress, y, z, grip])
        target = self.start + progress * (self.destination - self.start) + [0.0, y, z]
        if self.servo is not None:
            return self.servo.track(tick, target, obs, grip, moving=True)
        self.command += 0.12 * (target - self.command)
        return np.r_[self.command, 1.0, 0.0, 0.0, 0.0, grip], None


class Player:
    """One episode-local command stream, with explicit dataset frame conversion."""

    def __init__(self, policy=None, research: bool = False, size: int = 384, *, hold: bool = False) -> None:
        self.policy = policy
        self.hold = hold
        self.research = research
        self.size = size

    def reset(self, env: Environment, obs: dict) -> None:
        if self.hold:
            self.standby = env.state(obs)
            self.standby[-1] = 1.0
        if isinstance(self.policy, WristTracker):
            self.policy.reset(env, obs)
        elif self.policy is not None:
            self.policy.reset()

    def act(self, env: Environment, obs: dict) -> tuple[np.ndarray, np.ndarray | None]:
        if self.hold:
            return self.standby.copy(), None
        if self.policy is None:
            return env.expert(), None
        if isinstance(self.policy, WristTracker):
            return self.policy.act(env, obs)
        rgb = env.render("ee", self.size) if self.policy.needs_rgb else None
        link_pose = self.research and not env.profile.base_joint
        state = (
            np.concatenate([obs["link_pos"], obs["link_quat"], obs["link_gripper_width"]])
            if link_pose
            else env.state(obs)
        )
        command = self.policy.act(state, rgb)
        if link_pose:
            command = env.robot.link_action_to_tool(command)
        return command, None


class OpenPIPlayer(Player):
    """Anchor the first macro action to the command frame at reset."""

    def reset(self, env: Environment, obs: dict) -> None:
        command = env.state(obs).copy()
        if self.research and not env.profile.base_joint:
            # The historical command targets the link origin but uses the tool
            # orientation. Its measured link quaternion is only a model input.
            command[:3] = obs["link_pos"]
            command[3:7] = obs["ee_quat"]
        # The archived evaluator initializes its normalized command buffer to
        # zero. Width is measured in metres and cannot be used as a setpoint.
        command[-1] = 0.0 if self.research else env.robot.last_target[-1]
        self.policy.reset(initial_action=command)


class ScenePlayer(Player):
    """Capture a static workcell at reset. No object state enters the learned policy."""

    def __init__(self, path: Path) -> None:
        from ambench_jax_learn.scene import ScenePolicy

        super().__init__(ScenePolicy(path))

    def reset(self, env: Environment, obs: dict) -> None:
        from .scene_features import scene_features

        if env.steps:
            # Returning from manual GUI control resumes the original timeline.
            return
        self.policy.start(env.profile.id, scene_features(env), env.state(obs))

    def act(self, env: Environment, obs: dict) -> tuple[np.ndarray, None]:
        return self.policy.command(env.steps), None
