"""Record the measured state before each command for headless and interactive play."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .env import HZ, Environment


class Recorder:
    """Keep one episode in memory. Only successful trajectories enter the data directory."""

    def __init__(self, env: Environment, out: Path, size: int, base_rgb: bool = False) -> None:
        self.env = env
        self.size = size
        self.path = out / f"{env.profile.id}-{env.seed_value:08d}.npz"
        if self.path.exists():
            raise FileExistsError(self.path)
        self.states = []
        self.actions = []
        self.corrections = []
        # Preallocate the native episode bound to avoid a second full image copy on save.
        shape = (round(env.task.duration * HZ), size, size, 3)
        self.images = np.empty(shape, dtype=np.uint8) if size else None
        self.base_images = np.empty(shape, dtype=np.uint8) if size and base_rgb else None

    def append(self, obs: dict, action: np.ndarray, residual: np.ndarray | None) -> None:
        self.states.append(self.env.state(obs))
        self.actions.append(action.copy())
        if self.env.task.fixed_gripper is not None:
            self.actions[-1][-1] = self.env.task.fixed_gripper
        self.corrections.append(np.zeros(3) if residual is None else residual.copy())
        if self.images is not None:
            self.images[self.env.steps] = self.env.render("ee", self.size)
            if self.base_images is not None:
                self.base_images[self.env.steps] = self.env.render("base", self.size)

    def save_success(self) -> None:
        env = self.env
        if not env.ended or len(self.actions) != env.steps or not env.success:
            raise ValueError("Expected a complete successful episode")
        options = dict(
            **env.options,
            substeps=env.substeps,
            action_noise=env.action_noise,
            observation_noise=env.observation_noise,
            visual_randomization=env.visual_randomization,
        )
        if env.robot_meshes is not None:
            options["robot_meshes"] = str(env.robot_meshes)
        if env.research_visuals:
            options["research_visuals"] = True
        payload = dict(
            state=np.float32(self.states),
            action=np.float32(self.actions),
            residual=np.float32(self.corrections),
            task_id=env.profile.id,
            seed=env.seed_value,
            success=True,
            fps=HZ,
            options=json.dumps(options),
        )
        if self.images is not None:
            payload["rgb"] = self.images[: env.steps]
        if self.base_images is not None:
            payload["base_rgb"] = self.base_images[: env.steps]
        # Publish a complete episode without overwriting a concurrent writer.
        with NamedTemporaryFile(dir=self.path.parent) as handle:
            np.savez_compressed(handle, **payload)
            handle.flush()
            self.path.hardlink_to(handle.name)
