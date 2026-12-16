# SPDX-License-Identifier: Apache-2.0
"""Pair native 120 Hz demonstrations with calibrated reset images in MuJoCo."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ambench_jax import PROFILES
from ambench_jax.env import HZ, Environment
from ambench_jax.scene_features import scene_features


def _snapshot(item: tuple[str, int]) -> np.ndarray:
    task_id, seed = item
    with Environment(task_id) as env:
        env.reset(seed=seed)
        features = scene_features(env)
        if not np.isfinite(features).all() or not features.any():
            raise ValueError(f"Missing scene features for {task_id} seed {seed}")
        return features


def load_demo(path: Path) -> tuple[str, int, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as record:
        state, action = record["state"], record["action"]
        if any(record[key].ndim for key in ("task_id", "seed", "fps", "success")):
            raise ValueError("Expected scalar task, seed, fps and success")
        task_id, seed, fps = (record[key].item() for key in ("task_id", "seed", "fps"))
        if (
            task_id not in PROFILES
            or type(seed) is not int
            or seed < 0
            or record["success"].item() is not True
            or type(fps) is not int
            or fps != HZ
            or action.ndim != 2
            or state.shape != action.shape
            or len(action) < 2
            or action.shape[1] != (12 if PROFILES[task_id].base_joint else 8)
            or not np.isfinite([state, action]).all()
            or np.any(np.linalg.norm(state[:, 3:7], axis=1) < 1e-6)
            or np.any(np.linalg.norm(action[:, 3:7], axis=1) < 1e-6)
        ):
            raise ValueError(f"Expected a successful native demonstration in {path}")
        return task_id, seed, state, action


def digest(paths: list[Path]) -> str:
    checksum = hashlib.sha256()
    for path in paths:
        checksum.update(hashlib.sha256(path.read_bytes()).digest())
    return checksum.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", type=Path, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for directory in args.dataset:
            paths = sorted(directory.glob("*.npz"))
            items = [load_demo(path)[:2] for path in paths]
            if len(set(items)) != len(items) or len({item[0] for item in items}) != 1:
                raise ValueError(f"Expected one profile with distinct seeds in {directory}")
            features = np.stack(list(workers.map(_snapshot, items)))
            out = args.out / (directory.name + ".npz")
            with out.open("xb") as stream:
                np.savez(
                    stream,
                    task_id=items[0][0],
                    seeds=[item[1] for item in items],
                    features=features,
                    digest=digest(paths),
                )
            print(out, features.shape)


if __name__ == "__main__":
    main()
