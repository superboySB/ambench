# SPDX-License-Identifier: Apache-2.0
"""Episode-local policy windows with WXYZ quaternions."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

CAMERA = "observation.images.ee_camera"
BASE_CAMERA = "observation.images.base_camera"
Trajectory = tuple[np.ndarray, np.ndarray, np.ndarray]


def resize(rgb: np.ndarray, size: int) -> np.ndarray:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected uint8 HWC RGB")
    if rgb.shape[:2] == (size, size):
        return rgb
    return np.asarray(Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR))


def rotations(poses: np.ndarray) -> Rotation:
    return Rotation.from_quat(poses[..., [4, 5, 6, 3]].reshape(-1, 4))


def relative(state: np.ndarray, actions: np.ndarray, *, six_d: bool) -> np.ndarray:
    """Encode BxTxD absolute targets in the local coordinates of B measured states."""
    batch, horizon = actions.shape[:2]
    ref = rotations(state).as_matrix()[:, None].transpose(0, 1, 3, 2)
    pos = (ref @ (actions[..., :3] - state[:, None, :3])[..., None])[..., 0]
    matrix = ref @ rotations(actions).as_matrix().reshape(batch, horizon, 3, 3)
    if six_d:
        orientation = matrix[..., :2, :].reshape(batch, horizon, 6)
    else:
        quat = Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_quat(canonical=True)
        orientation = quat[:, [3, 0, 1, 2]].reshape(batch, horizon, 4)
    arm = actions[..., 7:-1] - state[:, None, 7:-1]
    # Gripper actions are normalized commands. Gripper observations are widths in metres.
    return np.concatenate((pos, orientation, arm, actions[..., -1:]), axis=-1).astype(np.float32)


def absolute(state: np.ndarray, actions: np.ndarray, *, six_d: bool) -> np.ndarray:
    """Decode TxD local predictions into world-frame EE or base/joint commands."""
    ref = rotations(state)
    pos = ref.apply(actions[:, :3]) + state[:3]
    if six_d:
        a, b = actions[:, 3:6], actions[:, 6:9]
        x = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-8)
        z = np.cross(x, b)
        z /= np.linalg.norm(z, axis=1, keepdims=True).clip(1e-8)
        orient = Rotation.from_matrix(np.stack((x, np.cross(z, x), z), axis=1))
    else:
        orient = rotations(actions)
    quat = (ref * orient).as_quat()[:, [3, 0, 1, 2]]
    arm = actions[:, 9 if six_d else 7 : -1] + state[7:-1]
    return np.column_stack((pos, quat, arm, np.clip(actions[:, -1], -1, 1))).astype(np.float32)


def interpolate(actions: np.ndarray, stride: int, previous: np.ndarray | None = None) -> np.ndarray:
    """Use the research DP full-horizon schedule, or ACT/OpenPI command-anchored SLERP."""
    n = len(actions)
    if previous is None:
        t = np.linspace(0, n - 1, n * stride)
    else:
        actions = np.vstack((previous, actions))
        t = np.arange(1, n * stride + 1) / stride
    if len(actions) == 1:
        return np.repeat(actions, stride, axis=0)
    i = np.minimum(t.astype(int), len(actions) - 2)
    result = actions[i] + (actions[i + 1] - actions[i]) * (t - i)[:, None]
    curve = Slerp(np.arange(len(actions)), rotations(actions))
    quat = curve(t).as_quat()[:, [3, 0, 1, 2]]
    dot = (quat * np.vstack((actions[0, 3:7], quat[:-1]))).sum(axis=-1)
    result[:, 3:7] = quat * np.cumprod(np.where(dot < 0, -1, 1))[:, None]
    return result.astype(np.float32)


def episodes(root: Path, size: int, *, camera: str = CAMERA) -> Iterator[Trajectory]:
    """Read one NPZ per episode, a UMI Zarr store, or the canonical v3 LeRobot session."""
    if (root / ".zgroup").is_file() or (root.is_file() and root.suffix == ".zip"):
        from .zarr_data import read

        yield from read(root, size, camera="camera1_rgb" if camera == BASE_CAMERA else "camera0_rgb")
        return
    if (root / "lerobot/meta/info.json").exists():
        root = root / "lerobot"
    if (root / "meta/info.json").exists():
        yield from _lerobot(root, size, camera=camera)
        return
    paths = sorted(root.glob("*.npz"), key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)])
    if not paths:
        raise FileNotFoundError(f"No episodes or LeRobot metadata under {root}")
    for path in paths:
        with np.load(path, allow_pickle=False) as file:
            state = file["state"].astype(np.float32)
            action = file["action"].astype(np.float32)
            if size:
                frames = file["base_rgb" if camera == BASE_CAMERA else "rgb"]
                rgb = np.stack([resize(frame, size) for frame in frames])
            else:
                rgb = np.empty((len(state), 0), dtype=np.uint8)
            yield state, action, rgb


def _lerobot(root: Path, size: int, *, camera: str = CAMERA) -> Iterator[Trajectory]:
    import pyarrow.parquet as pq

    info = json.loads((root / "meta/info.json").read_text())
    dim = info["features"]["action"]["shape"][0]
    metadata = info.get("ambench", {})
    expected = (
        ["ee_pos", "ee_quat", "gripper_width"]
        if dim == 8
        else ["base_pos", "base_quat", "arm_joint_pos", "gripper_width"]
    )
    if metadata.get("state_keys", expected)[: len(expected)] != expected:
        raise ValueError(f"Unexpected LeRobot state order, expected prefix {expected}")
    if metadata.get("action_semantics", "ee_absolute" if dim == 8 else "base_joint_absolute") != (
        "ee_absolute" if dim == 8 else "base_joint_absolute"
    ):
        raise ValueError("LeRobot action semantics and dimensions disagree")
    video = size and info["features"][camera]["dtype"] == "video"
    columns = ["episode_index", "frame_index", "observation.state", "action"]
    if size and not video:
        columns.append(camera)
    videos = {}
    if video:
        for path in sorted((root / "meta/episodes").rglob("*.parquet")):
            for row in pq.read_table(path).to_pylist():
                videos[int(row["episode_index"])] = row

    def load_frames(rows: list[dict], index: int) -> np.ndarray:
        if not size:
            return np.empty((len(rows), 0), np.uint8)
        if video:
            import av

            key = f"videos/{camera}"
            row = videos[index]
            path = info["video_path"].format(
                video_key=camera, chunk_index=row[f"{key}/chunk_index"], file_index=row[f"{key}/file_index"]
            )
            fps = info["fps"]
            start = float(row[f"{key}/from_timestamp"])
            frames = []
            with av.open(str(root / path)) as handle:
                stream = handle.streams.video[0]
                handle.seek(int(start / stream.time_base), stream=stream)
                for frame in handle.decode(stream):
                    offset = round((frame.time - start) * fps)
                    if offset < 0:
                        continue
                    if offset != len(frames):
                        raise ValueError(f"Video timestamp mismatch in episode {index}")
                    frames.append(resize(frame.to_ndarray(format="rgb24"), size))
                    if len(frames) == len(rows):
                        break
            return np.stack(frames)
        frames = []
        for row in rows:
            item = row[camera]
            image = io.BytesIO(item["bytes"]) if item.get("bytes") is not None else root / item["path"]
            with Image.open(image) as frame:
                frames.append(resize(np.asarray(frame.convert("RGB")), size))
        return np.stack(frames)

    rows = []
    index = 0
    count = 0
    for part in sorted((root / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(part).iter_batches(columns=columns, batch_size=128):
            for row in batch.to_pylist():
                if row["episode_index"] != index:
                    if row["episode_index"] != index + 1 or not rows:
                        raise ValueError("Episodes must be contiguous and ordered from zero")
                    yield _rows(rows, dim, load_frames(rows, index))
                    index += 1
                    rows = []
                if row["frame_index"] != len(rows):
                    raise ValueError(f"Discontinuous frame index in episode {index}")
                rows.append(row)
                count += 1
    if count != info["total_frames"] or index + 1 != info["total_episodes"] or not rows:
        raise ValueError("LeRobot metadata counts do not match data files")
    yield _rows(rows, dim, load_frames(rows, index))


def _rows(rows: list[dict], dim: int, rgb: np.ndarray) -> Trajectory:
    state = np.asarray([row["observation.state"][:dim] for row in rows], dtype=np.float32)
    action = np.asarray([row["action"] for row in rows], dtype=np.float32)
    return state, action, rgb


@dataclass(frozen=True)
class Windows:
    """Frame pairs end at the action anchor. Future positions are training targets only."""

    obs: np.ndarray
    frames: np.ndarray
    rgb: np.ndarray
    target: np.ndarray
    mask: np.ndarray
    episode_ends: np.ndarray
    endpoints: np.ndarray
    future: np.ndarray | None = None

    @classmethod
    def read(
        cls,
        root: Path,
        policy: str,
        size: int,
        stride: int,
        horizon: int,
        *,
        command_history: bool = False,
        sample_stride: int = 1,
        world_actions: bool = False,
    ) -> Windows:
        observations, frames, images, targets, masks, lengths = [], [], [], [], [], []
        endpoints, future = [], []
        paired = policy in ("dp", "jepa")
        offset = 0
        for episode, (state, action, rgb) in enumerate(episodes(root, size)):
            n = len(state)
            if (
                n == 0
                or state.ndim != 2
                or state.shape[1] not in (8, 12)
                or state.shape != action.shape
                or len(rgb) != n
            ):
                raise ValueError(f"Invalid state/action/frame dimensions in episode {episode}")
            for trajectory in (state, action):
                if not np.isfinite(trajectory).all() or np.any(np.linalg.norm(trajectory[:, 3:7], axis=-1) < 1e-6):
                    raise ValueError(f"Invalid pose in episode {episode}")
            if paired:
                # The last action in each interval is the next interpolation
                # knot when anchoring a plan on the previous issued command.
                offset_in_step = stride - 1 if command_history else 0
                t = np.arange(n - stride * (horizon - 1) - offset_in_step)
                if not len(t):
                    raise ValueError(f"Episode {episode} too short for full {policy} horizon")
                history = np.column_stack(((t - stride).clip(min=0), t))
                steps = t[:, None] + np.arange(horizon) * stride + offset_in_step
                if policy == "jepa":
                    future.append(state[(t + horizon * stride).clip(max=n - 1), :3])
            else:
                t = np.arange(n // stride) * stride
                if not len(t):
                    raise ValueError(f"Episode {episode} too short for ACT stride")
                history = t[:, None]
                steps = t[:, None] + np.arange(horizon) * stride
            mask = steps < (n if paired else n // stride * stride)
            obs = state[history]
            obs[..., 3:7] = rotations(obs).as_quat(canonical=True)[:, [3, 0, 1, 2]].reshape(*history.shape, 4)
            anchor = state[t]
            if command_history:
                if not paired:
                    raise ValueError("Command history requires DP or JEPA")
                previous = action[(history - 1).clip(min=0)]
                # No planned command exists before the first observation.
                initial = state[0].copy()
                initial[-1] = 0.0
                if policy == "jepa":
                    # A measured link quaternion need not be in the command frame.
                    initial[3:7] = [1, 0, 0, 0]
                previous[history == 0] = initial
                previous[..., 3:7] = (
                    rotations(previous).as_quat(canonical=True)[:, [3, 0, 1, 2]].reshape(*history.shape, 4)
                )
                seconds = np.float32(history[..., None] * sample_stride / 120)
                obs = np.concatenate((obs, previous, seconds), axis=-1)
                anchor = previous[:, -1]
            if world_actions:
                anchor = np.zeros_like(anchor)
                anchor[:, 3] = 1
            observations.append(obs)
            frames.append(history.astype(np.int32) + offset)
            images.append(rgb)
            masks.append(mask)
            targets.append(relative(anchor, action[steps.clip(max=n - 1)], six_d=policy == "dp"))
            lengths.append(len(t))
            endpoints.append(state[-1, :3].copy())
            offset += n
        return cls(
            np.concatenate(observations),
            np.concatenate(frames),
            np.concatenate(images),
            np.concatenate(targets),
            np.concatenate(masks),
            np.cumsum(lengths),
            np.stack(endpoints),
            np.concatenate(future) if future else None,
        )
