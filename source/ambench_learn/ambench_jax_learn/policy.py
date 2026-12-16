# SPDX-License-Identifier: Apache-2.0
"""Stateful 120 Hz adapters for local Flax checkpoints and an OpenPI server."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import jax
import msgpack
import numpy as np
from flax.traverse_util import unflatten_dict

from .data import absolute, interpolate, resize, rotations
from .models import Config, predict
from .protocol import RemotePolicyClient


class Policy:
    """Deploy a high-level policy on pre-action state and optional EE RGB."""

    max_target_distance: float | None = None

    def __init__(self, checkpoint: str | Path, seed: int = 42) -> None:
        self.remote = None
        if str(checkpoint).startswith("http://"):
            self.remote = RemotePolicyClient(str(checkpoint))
            info = self.remote.info()
            self.cfg = Config(**info["config"])
            self.step = int(info["step"])
            self.sha256 = info["sha256"]
        else:
            with np.load(checkpoint, allow_pickle=False) as file:
                self.cfg = Config(**json.loads(file["config"].item()))
                self.step = int(file["step"])
                self.stats = {k: file[k] for k in ("obs_mean", "obs_scale", "target_mean", "target_scale")}
                weights = {k.removeprefix("params/"): file[k] for k in file.files if k.startswith("params/")}
            self.params = jax.device_put(unflatten_dict(weights, sep="/"))
            self._predict = jax.jit(predict, static_argnums=(1,))
        self.seed = seed
        self.reset()

    def reset(self, seed: int | None = None, initial_action: np.ndarray | None = None) -> None:
        self.rng = np.random.default_rng(self.seed if seed is None else seed)
        self.history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=1 if self.cfg.policy == "act" else 2)
        self.pending: deque[np.ndarray] = deque()
        self.previous = initial_action
        self.tick = 0

    @property
    def needs_rgb(self) -> bool:
        """Require images only on the current or preceding observation of a query."""
        if not self.cfg.image_size:
            return False
        return not self.pending or (self.history.maxlen == 2 and len(self.pending) == self.cfg.stride)

    def chunk(self, obs: np.ndarray, images: np.ndarray, seed: int) -> np.ndarray:
        """Run a stateless query so multiple remote clients never share episode history."""
        cfg = self.cfg
        history = self.history.maxlen
        image_shape = (cfg.image_size, cfg.image_size, 3) if cfg.image_size else (0,)
        obs_dim = 2 * cfg.dim + 1 if cfg.command_history else cfg.dim
        if obs.shape != (history, obs_dim) or obs.dtype != np.float32 or not np.isfinite(obs).all():
            raise ValueError("Invalid observation history")
        if images.shape != (history, *image_shape) or images.dtype != np.uint8:
            raise ValueError("Invalid RGB history")
        if self.remote:
            response = self.remote.infer(obs=obs, images=images, seed=seed, sha256=self.sha256)
            actions = response["actions"]
            if actions.shape != (cfg.horizon, cfg.dim) or not np.isfinite(actions).all():
                raise ValueError("Invalid remote policy action chunk")
            return actions
        x = (obs - self.stats["obs_mean"]) / self.stats["obs_scale"]
        pred = np.asarray(self._predict(self.params, cfg, x[None], images[None], jax.random.PRNGKey(seed)))[0]
        target = pred * self.stats["target_scale"] + self.stats["target_mean"]
        if not np.isfinite(target).all():
            raise FloatingPointError("Policy returned a nonfinite action")
        anchor = obs[-1, cfg.dim : -1] if cfg.command_history else obs[-1]
        if cfg.world_actions:
            anchor = np.zeros_like(anchor)
            anchor[3] = 1
        return absolute(anchor, target, six_d=cfg.policy == "dp")

    def act(self, state: np.ndarray, rgb: np.ndarray | None = None) -> np.ndarray:
        cfg = self.cfg
        if self.tick % cfg.stride == 0:
            state = np.array(state, dtype=np.float32, copy=True)
            if state.shape != (cfg.dim,) or not np.isfinite(state).all():
                raise ValueError(f"Expected finite state of shape ({cfg.dim},)")
            state[3:7] = rotations(state).as_quat(canonical=True)[0, [3, 0, 1, 2]]
            if cfg.command_history:
                previous = state.copy() if self.previous is None else self.previous.copy()
                if self.previous is None:
                    previous[-1] = 0.0
                    if cfg.policy == "jepa":
                        previous[3:7] = [1, 0, 0, 0]
                previous[3:7] = rotations(previous).as_quat(canonical=True)[0, [3, 0, 1, 2]]
                state = np.concatenate((state, previous, np.float32([self.tick / 120]))).astype(np.float32)
            image = np.empty((0,), np.uint8)
            if self.needs_rgb:
                if rgb is None:
                    raise ValueError("This policy requires wrist RGB at the current observation")
                image = resize(rgb, cfg.image_size).copy()
            self.history.append((state, image))
            if not self.pending:
                if len(self.history) < self.history.maxlen:
                    self.history.append((state, image))
                obs, images = (np.stack(x) for x in zip(*self.history, strict=True))
                actions = self.chunk(obs, images, int(self.rng.integers(2**32)))
                if cfg.command_history:
                    plan = interpolate(actions[: cfg.execute], cfg.stride, state[cfg.dim : -1])
                elif cfg.policy == "act":
                    anchor = actions[0] if self.previous is None else self.previous
                    plan = interpolate(actions[: cfg.execute], cfg.stride, anchor)
                else:
                    plan = interpolate(actions, cfg.stride)[: cfg.execute * cfg.stride]
                self.pending.extend(plan)
        command = self.pending.popleft()
        if self.max_target_distance is not None:
            if not np.isfinite(self.max_target_distance) or self.max_target_distance <= 0:
                raise ValueError("Target distance must be positive and finite")
            # Bound the position setpoint at every native tick. Use the
            # command actually sent as the anchor for the next chunk.
            delta = command[:3] - state[:3]
            distance = np.linalg.norm(delta)
            if distance > self.max_target_distance:
                command = command.copy()
                command[:3] = state[:3] + delta * (self.max_target_distance / distance)
        self.previous = command
        self.tick += 1
        return self.previous.copy()


class PairedPolicy(Policy):
    """Average two compatible plans before interpolation, sharing one executed history."""

    def __init__(self, checkpoint: str | Path, other: str | Path, seed: int = 42) -> None:
        super().__init__(checkpoint, seed)
        self.other = Policy(other, seed)
        if self.cfg != self.other.cfg:
            raise ValueError("Paired policies require identical model and timing configurations")

    def chunk(self, obs: np.ndarray, images: np.ndarray, seed: int) -> np.ndarray:
        first = super().chunk(obs, images, seed)
        second = self.other.chunk(obs, images, seed)
        # Average decoded world commands, never normalized predictions. The
        # midpoint of the short arc is the normalized same-hemisphere sum.
        one, two = first[:, 3:7], second[:, 3:7]
        two = np.where(np.sum(one * two, axis=1, keepdims=True) < 0, -two, two)
        mean = (first + second) * 0.5
        mean[:, 3:7] = (one + two) / np.linalg.norm(one + two, axis=1, keepdims=True)
        return mean


class OpenPIPolicy:
    """Query the existing JAX π₀ or π₀.₅ AM-Bench server over its native WebSocket."""

    def __init__(self, host: str, port: int, prompt: str, stride: int = 6, execute: int = 8, seed: int = 42) -> None:
        from websockets.sync.client import connect

        self.prompt = prompt
        self.stride = stride
        self.execute = execute
        if not prompt or stride < 1 or execute < 1:
            raise ValueError("OpenPI requires a prompt and positive stride and execution length")
        if not 0 <= seed < 2**32:
            raise ValueError("OpenPI requires an unsigned 32-bit seed")
        self.client = connect(f"ws://{host}:{port}", compression=None, proxy=None, ping_timeout=300)
        self.metadata = msgpack.unpackb(self.client.recv(timeout=30))
        self.episode_seed = seed if self.metadata.get("supports_episode_seed") else None
        self.reset()

    def reset(self, initial_action: np.ndarray | None = None) -> None:
        self.pending: deque[np.ndarray] = deque()
        self.previous = initial_action
        self.first_query = True

    @property
    def needs_rgb(self) -> bool:
        return not self.pending

    def act(self, state: np.ndarray, rgb: np.ndarray | None = None) -> np.ndarray:
        if not self.pending:
            state = np.asarray(state, dtype=np.float32)
            if state.shape not in ((8,), (12,)) or rgb is None:
                raise ValueError("OpenPI requires EE or BaseJoint state and EE RGB")
            if not np.isfinite(state).all() or np.linalg.norm(state[3:7]) < 1e-6:
                raise ValueError("Invalid OpenPI state")
            body = "ee" if len(state) == 8 else "base"
            representation = self.metadata.get("action_representation")
            if representation in ("ee_local_relative", "base_joint_relative") and not representation.startswith(body):
                raise ValueError("OpenPI server and environment use different action representations")
            image = np.asarray(rgb)
            if image.ndim != 3 or image.shape[2] < 3:
                raise ValueError("Expected HWC RGB or RGBA image")
            image = image[..., :3]
            if np.issubdtype(image.dtype, np.floating):
                image = np.clip(image, 0, 1) * 255
            request = {
                "prompt": self.prompt,
                "am_bench/ee_image": np.ascontiguousarray(image, dtype=np.uint8),
                "am_bench/gripper_width": state[-1:],
                f"am_bench/{body}_pos": state[:3],
                f"am_bench/{body}_quat": state[3:7],
            }
            if body == "base":
                request["am_bench/arm_joint_pos"] = state[7:11]
            if self.first_query and self.episode_seed is not None:
                request["am_bench/inference_seed"] = self.episode_seed
            # The OpenPI wire protocol carries contiguous numeric buffers in MsgPack
            # maps with binary field names. Only the actions response is needed.
            message = {
                key: {b"__ndarray__": True, b"dtype": value.dtype.str, b"shape": value.shape, b"data": value.tobytes()}
                if isinstance(value, np.ndarray)
                else value
                for key, value in request.items()
            }
            self.client.send(msgpack.packb(message))
            response = self.client.recv(timeout=300)
            if isinstance(response, str):
                raise RuntimeError(response)
            chunk = msgpack.unpackb(response)["actions"]
            dtype = np.dtype(chunk[b"dtype"])
            if chunk.get(b"__ndarray__") is not True or dtype.kind != "f":
                raise ValueError("OpenPI returned a non-floating action array")
            raw = np.frombuffer(chunk[b"data"], dtype=dtype).reshape(chunk[b"shape"])
            actions = raw[: self.execute].astype(np.float32)
            if actions.shape != (self.execute, len(state)) or not np.isfinite(actions).all():
                raise ValueError("Invalid OpenPI action chunk")
            anchor = actions[0] if self.previous is None else self.previous
            self.pending.extend(interpolate(actions, self.stride, anchor))
            self.first_query = False
        self.previous = self.pending.popleft()
        return self.previous.copy()

    def close(self) -> None:
        self.client.close()
