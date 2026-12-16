# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct 20 Hz wrist RGB and command-history targets from native expert demonstrations."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import mujoco as mj
import numpy as np

from . import PROFILES
from .env import HZ, Environment

STRIDE = 6
SIZE = 64


def replay(path: Path, out: Path) -> int:
    """Verify every 120 Hz step, then publish only complete six-tick intervals."""
    dest = out / path.name
    if dest.exists():
        raise FileExistsError(dest)
    with np.load(path, allow_pickle=False) as source:
        task = source["task_id"].item()
        seed = source["seed"].item()
        options = source["options"].item()
        if (
            task not in PROFILES
            or source["fps"].item() != HZ
            or source["success"].item() is not True
            or "rgb" in source
            or "base_rgb" in source
        ):
            raise ValueError(f"Expected a successful image-free native episode in {path}")
        states, commands, residual = source["state"], source["action"], source["residual"]
    steps = len(states)
    width = 12 if PROFILES[task].base_joint else 8
    if (
        steps < STRIDE
        or states.shape != (steps, width)
        or commands.shape != states.shape
        or residual.shape != (steps, 3)
        or residual.any()
    ):
        raise ValueError(f"Invalid expert arrays in {path}")
    rgb = np.empty((steps // STRIDE, SIZE, SIZE, 3), dtype=np.uint8)
    stop = len(rgb) * STRIDE
    with Environment(task, **json.loads(options)) as env:
        obs, _ = env.reset(seed=seed)
        for tick in range(steps):
            if env.ended or not np.array_equal(env.state(obs), states[tick]):
                raise ValueError(f"State mismatch at {path} tick {tick}")
            # Integrate the original full-precision expert output. Native
            # Recorder stores its float32 representation before normalization.
            action = env.expert()
            recorded = action.astype(np.float32)
            if env.task.fixed_gripper is not None:
                recorded[-1] = env.task.fixed_gripper
            if not np.array_equal(recorded, commands[tick]):
                raise ValueError(f"Action mismatch at {path} tick {tick}")
            if tick < stop and tick % STRIDE == 0:
                rgb[tick // STRIDE] = env.render("ee", SIZE)
            obs = env.step(action)[0]
        if not env.success or not env.ended or env.steps != steps:
            raise ValueError(f"Terminal outcome mismatch in {path}")
    # The previous target of the next interval is its last issued command.
    with NamedTemporaryFile(dir=out) as handle:
        np.savez_compressed(
            handle,
            state=states[:stop:STRIDE],
            action=commands[STRIDE - 1 : stop : STRIDE],
            rgb=rgb,
            residual=residual[STRIDE - 1 : stop : STRIDE],
            task_id=task,
            seed=seed,
            options=options,
            success=True,
            native_steps=steps,
            sample_stride=STRIDE,
            fps=HZ // STRIDE,
        )
        handle.flush()
        dest.hardlink_to(handle.name)
    return len(rgb)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", type=Path, required=True, help="Native profile directories, in order")
    parser.add_argument("--out", type=Path, required=True, help="Parent directory for the 20 Hz profiles")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or len({p.name for p in args.dataset}) != len(args.dataset):
        parser.error("Expected positive workers and distinct source folder names")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LP_NUM_THREADS"):
        os.environ[name] = "1"
    print("MUJOCO", mj.__version__, "WORKERS", args.workers, flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for dataset in args.dataset:
            paths = sorted(dataset.glob("*.npz"))
            if not paths:
                raise FileNotFoundError(f"No native episodes in {dataset}")
            folder = args.out / dataset.name
            folder.mkdir(parents=True, exist_ok=False)
            start = monotonic()
            print("BEGIN", dataset.name, len(paths), flush=True)
            jobs = {pool.submit(replay, path, folder): path for path in paths}
            frames = 0
            for index, job in enumerate(as_completed(jobs), 1):
                count = job.result()
                frames += count
                print("EP", jobs[job].name, index, count, round(monotonic() - start, 2), flush=True)
            print("DONE", dataset.name, len(paths), frames, round(monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
