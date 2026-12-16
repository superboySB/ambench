"""Native MuJoCo evaluation with a 120 Hz absolute command interface."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np

from . import PROFILES
from .robot import Robot, robot_xml
from .tasks import create_task

HZ = 120


class Environment(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": HZ}

    def __init__(
        self,
        task_id: str,
        *,
        render_mode: str | None = None,
        substeps: int = 2,
        drag: bool = False,
        wall_effect: bool = False,
        ground_effect: bool = False,
        saturation: bool = False,
        wind: tuple[float, float, float] = (0.0, 0.0, 0.0),
        response_time: float = 0.0,
        acceleration_limit: float | None = None,
        ik: str = "analytic",
        observation_noise: float = 0,
        action_noise: float = 0,
        visual_randomization: bool = False,
        research_visuals: bool = False,
        robot_meshes: str | Path | None = None,
    ) -> None:
        if substeps < 1 or min(observation_noise, action_noise) < 0:
            raise ValueError("Expect positive substeps and nonnegative noise standard deviations")
        self.profile = PROFILES[task_id]
        if research_visuals and (visual_randomization or self.profile.task != "PressButton"):
            raise ValueError("Research visuals require PressButton without visual randomization")
        self.render_mode = render_mode
        self.substeps = substeps
        self.options = dict(drag=drag, wall_effect=wall_effect, ground_effect=ground_effect, saturation=saturation)
        self.options.update(wind=wind, response_time=response_time, acceleration_limit=acceleration_limit)
        if ik != "analytic":
            self.options["ik"] = ik
        self.observation_noise = observation_noise
        self.action_noise = action_noise
        self.visual_randomization = visual_randomization
        self.research_visuals = research_visuals
        self.robot_meshes = Path(robot_meshes) if robot_meshes is not None else None
        self.renderers: dict[int, mj.Renderer] = {}
        self.action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(12 if self.profile.base_joint else 8,), dtype=np.float32
        )
        initial, _ = self.reset(seed=0)
        self.observation_space = gym.spaces.Dict(
            {
                key: gym.spaces.Box(-np.inf, np.inf, shape=value.shape, dtype=np.float32)
                for key, value in initial.items()
            }
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        super().reset(seed=seed)
        self.close()
        if seed is None:
            seed = int(self.np_random.integers(2**31))
        self.seed_value = seed
        profile = self.profile
        task = self.task = create_task(profile.task, profile.robot, seed, profile.fast)
        xml = f"""
        <mujoco model="{profile.task}">
          <compiler angle="radian"/>
          <option timestep="{1 / (HZ * self.substeps)}" integrator="implicitfast" cone="elliptic" gravity="0 0 -9.81"/>
          <visual>
            <global offwidth="1280" offheight="1280"/>
            <quality offsamples="2"/>
            <map znear=".001"/>
            <headlight ambient=".42 .42 .42" diffuse=".55 .55 .55" specular=".15 .15 .15"/>
          </visual>
          <asset>
            <texture name="tiles" type="{"cube" if self.research_visuals else "2d"}" builtin="checker" width="256" height="256"
                     rgb1=".27 .32 .36" rgb2=".31 .36 .40" mark="edge" markrgb=".45 .49 .52"/>
            <material name="floor" texture="tiles" texrepeat="1 1" texuniform="true"/>
          </asset>
          <worldbody>
            <light pos="0 -1 4" dir=".2 .15 -1" directional="true" diffuse=".55 .52 .48"/>
            <geom name="floor" type="plane" size="8 8 .1" material="floor"/>
            <camera name="scene" pos="-.9 -3.2 2" xyaxes=".86 -.51 0 .13 .22 .97" fovy="47"/>
            {robot_xml(profile.robot, task.tool_xml, show_proxies=self.robot_meshes is None)}
            {task.xml}
          </worldbody>
          <equality>{task.equality_xml}</equality>
        </mujoco>
        """
        if self.robot_meshes is None:
            model = mj.MjModel.from_xml_string(xml)
        else:
            from .meshes import compile_model

            model = compile_model(xml, profile.robot, self.robot_meshes)
        self.model = model
        if self.visual_randomization:
            from .visuals import randomize_visuals

            randomize_visuals(model, seed)
        if self.research_visuals:
            from .research_visuals import apply_research_visuals

            apply_research_visuals(model, seed)
        data = self.data = mj.MjData(model)
        self.robot = Robot(model, data, profile.robot, profile.controller, **self.options)
        self.robot.reset()
        mj.mj_forward(model, data)
        task.reset(model, data)
        mj.mj_forward(model, data)
        self.success = False
        self.achieved = {}
        self.steps = 0
        self.ended = False
        return self.observe(), {"seed": seed}

    def observe(self) -> dict[str, np.ndarray]:
        obs = self.robot.observe() | self.task.observe(self.model, self.data)
        result = {k: np.atleast_1d(v).astype(np.float32) for k, v in obs.items()}
        if self.observation_noise:
            for key in ("ee_pos", "base_pos"):
                result[key] += self.np_random.normal(scale=self.observation_noise, size=3)
        return result

    def state(self, obs: dict) -> np.ndarray:
        keys = ("base_pos", "base_quat", "arm_joint_pos") if self.profile.base_joint else ("ee_pos", "ee_quat")
        return np.concatenate([obs[k] for k in (*keys, "gripper_width")])

    def expert(self) -> np.ndarray:
        command = self.task.expert(self.model, self.data)
        return self.robot.to_base_joint(command) if self.profile.base_joint else command

    def step(self, action: np.ndarray, *, residual: np.ndarray | None = None) -> tuple[dict, float, bool, bool, dict]:
        if self.ended:
            raise RuntimeError("Terminal state retained. Reset before stepping again.")
        action = np.array(action, dtype=float, copy=True)
        if (
            action.shape != self.action_space.shape
            or not np.isfinite(action).all()
            or np.linalg.norm(action[3:7]) < 1e-8
        ):
            raise ValueError(f"Expected finite {self.action_space.shape} command with nonzero quaternion")
        action[3:7] /= np.linalg.norm(action[3:7])
        if self.action_noise:
            action[:3] += self.np_random.normal(scale=self.action_noise, size=3)
        if self.task.fixed_gripper is not None:
            action[-1] = self.task.fixed_gripper
        self.executed_action = action.copy()
        for _ in range(self.substeps):
            self.robot.apply(action, residual=residual)
            mj.mj_step(self.model, self.data)
        self.steps += 1
        if not np.isfinite(self.data.qpos).all() or abs(self.data.time - self.steps / HZ) > 1e-6:
            raise FloatingPointError(f"Unstable dynamics at step {self.steps}")
        mj.mj_forward(self.model, self.data)
        success, subtasks = self.task.success(self.model, self.data)
        self.success = bool(success)
        timeout = not success and self.steps >= round(HZ * self.task.duration)
        self.ended = bool(success or timeout)
        info = {"success": bool(success), "subtasks": {k: bool(v) for k, v in subtasks.items()}}
        if subtasks:
            info["success_criteria"] = info["subtasks"].copy()
            for key, value in info["subtasks"].items():
                self.achieved[key] = self.achieved.get(key, False) or value
            info["ever_achieved"] = self.achieved.copy()
        return self.observe(), 0.0, bool(success), timeout, info

    def prepare_display(self, data: mj.MjData) -> None:
        if self.robot_meshes is not None and self.profile.robot == "OmniHexa":
            from .meshes import position_omni_jaw

            position_omni_jaw(self.model, data)

    def render(self, camera: str = "scene", size: int = 384, *, depth: bool = False) -> np.ndarray:
        if size not in self.renderers:
            self.renderers[size] = mj.Renderer(self.model, height=size, width=size)
        renderer = self.renderers[size]
        if depth:
            renderer.enable_depth_rendering()
        else:
            renderer.disable_depth_rendering()
        self.prepare_display(self.data)
        renderer.update_scene(self.data, camera=camera)
        return renderer.render()

    def close(self) -> None:
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()


class PolicyObservation(gym.ObservationWrapper):
    """Keep the research Gymnasium observation group at the registered boundary."""

    def __init__(self, task_id: str, **options) -> None:
        super().__init__(Environment(task_id, **options))
        self.observation_space = gym.spaces.Dict({"policy": self.env.observation_space})

    def observation(self, observation: dict) -> dict:
        return {"policy": observation}
