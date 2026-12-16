# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Record the first successful native demonstrations for each registered profile."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np

from . import PROFILES, Profile
from .env import HZ, Environment
from .recording import Recorder

MAX_ATTEMPTS = 500


def directory(profile: Profile) -> str:
    """Preserve the original standard PID folder names."""
    parts = [profile.task, profile.robot]
    if profile.base_joint:
        parts.append("BaseJoint")
    if profile.controller != "PID":
        parts.append(profile.controller)
    if profile.fast:
        parts.append("Fast")
    return "-".join(parts)


def profiles(subset: str) -> list[Profile]:
    selected = []
    for profile in PROFILES.values():
        group = "standard" if profile.controller == "PID" and not profile.fast else "other"
        if subset in ("all", group):
            selected.append(profile)
    if not selected or len({directory(p) for p in selected}) != len(selected):
        raise ValueError("Expected nonempty profiles with unique output directories")
    # Run expensive MPC jobs early to limit the tail of the parallel run.
    return sorted(selected, key=lambda p: p.controller != "MPC")


def record(profile: Profile, seed: int, out: Path) -> tuple[bool, int]:
    """Keep pre-action measurements and full 120 Hz commands, without images."""
    with Environment(profile.id) as env:
        obs, _ = env.reset(seed=seed)
        recorder = Recorder(env, out / directory(profile), size=0)
        while not env.ended:
            command = env.expert()
            recorder.append(obs, command, None)
            obs = env.step(command)[0]
        if env.success:
            recorder.save_success()
            with np.load(recorder.path, allow_pickle=False) as ep:
                if (
                    ep["task_id"].item() != profile.id
                    or ep["seed"].item() != seed
                    or ep["fps"].item() != HZ
                    or not ep["success"].item()
                    or "rgb" in ep
                    or "base_rgb" in ep
                ):
                    raise ValueError(f"Invalid demonstration metadata in {recorder.path}")
                dim = 12 if profile.base_joint else 8
                for field, width in (("state", dim), ("action", dim), ("residual", 3)):
                    values = ep[field]
                    if values.shape != (env.steps, width) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {field} in {recorder.path}")
        return env.success, env.steps


def collect(out: Path, selected: list[Profile], workers: int, seed: int, episodes: int) -> None:
    """Reserve one seed per requested success, replacing only explicit failures."""
    if workers < 1 or seed < 0 or not 1 <= episodes <= MAX_ATTEMPTS:
        raise ValueError(f"Expected positive workers, nonnegative seed and 1..{MAX_ATTEMPTS} episodes")
    folders = [out / directory(p) for p in selected]
    for folder in folders:
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"Refusing to mix demonstrations in {folder}")
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)

    start = monotonic()
    print("MUJOCO", mj.__version__, "WORKERS", workers, "PROFILES", len(selected), flush=True)
    queue = deque((p, i) for p in selected for i in range(seed, seed + episodes))
    successes = dict.fromkeys(selected, 0)
    attempts = dict.fromkeys(selected, episodes)
    active = {}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        while queue or active:
            while queue and len(active) < workers:
                profile, index = queue.popleft()
                active[pool.submit(record, profile, index, out)] = (profile, index)
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                profile, index = active.pop(future)
                success, steps = future.result()
                successes[profile] += int(success)
                elapsed = round(monotonic() - start, 2)
                name = directory(profile)
                print("EP", elapsed, name, index, int(success), steps, successes[profile], flush=True)
                if not success and attempts[profile] < MAX_ATTEMPTS:
                    queue.appendleft((profile, seed + attempts[profile]))
                    attempts[profile] += 1
                if successes[profile] == episodes:
                    print("DONE", name, episodes, attempts[profile], elapsed, flush=True)
    for profile in selected:
        print("TOTAL", directory(profile), successes[profile], attempts[profile], flush=True)
    print("FINISHED", sum(successes.values()), sum(attempts.values()), round(monotonic() - start, 2), flush=True)
    if any(value < episodes for value in successes.values()):
        raise RuntimeError(f"Not enough successes within {MAX_ATTEMPTS} attempts. See TOTAL rows.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=410001)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--subset", choices=("standard", "other", "all"), default="all")
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LP_NUM_THREADS"):
        os.environ[name] = "1"
    collect(args.out, profiles(args.subset), args.workers, args.seed, args.episodes)


if __name__ == "__main__":
    main()
