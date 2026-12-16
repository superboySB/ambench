"""Cache research LeRobot episodes or recorded trajectories after resizing RGB."""

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from ambench_jax_learn.data import CAMERA, episodes, resize
from PIL import Image


def write_episode(out: Path, index: int, state: np.ndarray, action: np.ndarray, rgb: np.ndarray) -> int:
    if not (len(state) == len(action) == len(rgb) > 0 and np.isfinite([state, action]).all()):
        raise ValueError(f"Invalid episode {index}")
    np.savez(out / f"episode-{index:06}.npz", state=state, action=action, rgb=rgb)
    print(index, len(state), flush=True)
    return len(state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1, help="For inline images with one parquet per episode")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.workers == 1:
        lengths = [write_episode(args.out, i, *record) for i, record in enumerate(episodes(args.dataset, args.size))]
    else:
        import pyarrow.parquet as pq

        info = json.loads((args.dataset / "meta/info.json").read_text())
        parts = sorted((args.dataset / "data").rglob("*.parquet"))
        if len(parts) != info["total_episodes"] or info["fps"] != 120 or info["features"][CAMERA]["dtype"] != "image":
            raise ValueError("Parallel decode requires one native inline image parquet per episode")
        if info["ambench"]["state_keys"] != ["ee_pos", "ee_quat", "gripper_width"]:
            raise ValueError("Parallel decode requires canonical EE state")

        def convert(index: int) -> int:
            state, action, rgb = [], [], []
            for batch in pq.ParquetFile(parts[index]).iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    if row["episode_index"] != index or row["frame_index"] != len(state):
                        raise ValueError(f"Noncontiguous data at episode {index}")
                    state.append(row["observation.state"])
                    action.append(row["action"])
                    with Image.open(io.BytesIO(row[CAMERA]["bytes"])) as frame:
                        rgb.append(resize(np.asarray(frame.convert("RGB")), args.size))
            return write_episode(args.out, index, np.float32(state), np.float32(action), np.stack(rgb))

        with ThreadPoolExecutor(args.workers) as pool:
            lengths = list(pool.map(convert, range(len(parts))))
        if sum(lengths) != info["total_frames"]:
            raise ValueError("Decoded frame count does not match dataset")
    (args.out / "lengths.json").write_text(json.dumps(lengths) + "\n")


if __name__ == "__main__":
    main()
