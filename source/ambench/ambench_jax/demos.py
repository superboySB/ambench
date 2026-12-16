"""Cache research LeRobot episodes or recorded trajectories after resizing RGB."""

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from ambench_jax_learn.data import CAMERA, episodes, resize
from PIL import Image
from scipy.spatial.transform import Rotation

from .morphology import _IDENTITY, _MOUNTS, _URDF


def link_to_tool(state: np.ndarray, action: np.ndarray, robot: str) -> tuple[np.ndarray, np.ndarray]:
    """Convert research EE observations and absolute commands to the native tool frame."""
    if state.ndim != 2 or state.shape[1] != 8 or action.shape != state.shape or robot not in _URDF:
        raise ValueError("Expected paired 8D research EE states and actions for a supported robot")
    offset, cmd_to_link = _MOUNTS.get(robot, ((0.18, 0.0, 0.0), _IDENTITY))
    mount = Rotation.from_quat(cmd_to_link, scalar_first=True)
    link = Rotation.from_quat(state[:, 3:7], scalar_first=True)
    command = Rotation.from_quat(action[:, 3:7], scalar_first=True)
    state = state.astype(np.float32, copy=True)
    action = action.astype(np.float32, copy=True)
    state[:, :3] += link.apply(offset)
    state[:, 3:7] = (link * mount.inv()).as_quat(canonical=True, scalar_first=True)
    if robot == "OmniHexa":
        state[:, 7] = 0.09 * np.clip(state[:, 7] / -0.5, 0.0, 1.0)
    # Recorded commands already carry the task-frame rotation and normalized grip.
    action[:, :3] += command.apply(mount.apply(offset))
    action[:, 3:7] = command.as_quat(canonical=True, scalar_first=True)
    return state, action


def write_episode(
    out: Path, index: int, state: np.ndarray, action: np.ndarray, rgb: np.ndarray, robot: str | None = None
) -> int:
    if not (len(state) == len(action) == len(rgb) > 0 and np.isfinite([state, action]).all()):
        raise ValueError(f"Invalid episode {index}")
    if robot is not None:
        state, action = link_to_tool(state, action, robot)
    np.savez(out / f"episode-{index:06}.npz", state=state, action=action, rgb=rgb)
    print(index, len(state), flush=True)
    return len(state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument(
        "--link-to-tool", choices=sorted(_URDF), help="Transform research EE states and absolute actions"
    )
    parser.add_argument("--workers", type=int, default=1, help="Decode inline image episodes concurrently")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.workers == 1:
        lengths = [
            write_episode(args.out, i, *record, robot=args.link_to_tool)
            for i, record in enumerate(episodes(args.dataset, args.size))
        ]
    else:
        import pyarrow.parquet as pq

        info = json.loads((args.dataset / "meta/info.json").read_text())
        parts = sorted((args.dataset / "data").rglob("*.parquet"))
        if info["fps"] != 120 or info["features"][CAMERA]["dtype"] != "image":
            raise ValueError("Parallel decode requires native 120 Hz inline images")
        if info["ambench"]["state_keys"] != ["ee_pos", "ee_quat", "gripper_width"]:
            raise ValueError("Parallel decode requires canonical EE state")

        # A shard may hold more than one episode, and very long episodes can
        # span shards. Read just the integer index before dispatching workers.
        sources = [[] for _ in range(info["total_episodes"])]
        for part in parts:
            indices = pq.ParquetFile(part).read(columns=["episode_index"])["episode_index"].to_numpy()
            for index in np.unique(indices):
                if not 0 <= index < len(sources):
                    raise ValueError(f"Invalid episode index in {part}")
                sources[index].append(part)

        def convert(index: int) -> int:
            state, action, rgb = [], [], []
            columns = ["episode_index", "frame_index", "observation.state", "action", CAMERA]
            for part in sources[index]:
                for batch in pq.ParquetFile(part).iter_batches(batch_size=64, columns=columns):
                    for row in batch.to_pylist():
                        if row["episode_index"] != index:
                            continue
                        if row["frame_index"] != len(state):
                            raise ValueError(f"Noncontiguous data at episode {index}")
                        state.append(row["observation.state"])
                        action.append(row["action"])
                        with Image.open(io.BytesIO(row[CAMERA]["bytes"])) as frame:
                            rgb.append(resize(np.asarray(frame.convert("RGB")), args.size))
            if not state:
                raise ValueError(f"Missing episode {index}")
            return write_episode(
                args.out, index, np.float32(state), np.float32(action), np.stack(rgb), robot=args.link_to_tool
            )

        with ThreadPoolExecutor(args.workers) as pool:
            lengths = list(pool.map(convert, range(len(sources))))
        if sum(lengths) != info["total_frames"]:
            raise ValueError("Decoded frame count does not match dataset")
    (args.out / "lengths.json").write_text(json.dumps(lengths) + "\n")


if __name__ == "__main__":
    main()
