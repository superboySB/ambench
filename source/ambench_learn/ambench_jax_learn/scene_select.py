# SPDX-License-Identifier: Apache-2.0
"""Choose a fixed timing and contact calibration per checkpoint on development scenes."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .scene import ScenePolicy
from .scene_eval import _trial
from .select import checksum, write_json

# Only one constant changes at a time. Prefer the earliest setting on ties.
GRID = (
    (1.0, 0.0, 0),
    (1.0, 0.0, 8),
    (1.0, 0.0, 24),
    (1.0, 0.002, 0),
    (1.0, 0.008, 0),
    (0.965, 0.0, 0),
    (1.02, 0.0, 0),
    (1.0, -0.04, 0),
    (1.0, 0.04, 0),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    paths = sorted(args.input.glob("*.npz"))
    if not paths or args.seed < 0 or min(args.episodes, args.workers) < 1:
        parser.error("Provide checkpoints, a nonnegative seed and positive counts")
    seeds = list(range(args.seed, args.seed + args.episodes))
    models = {}
    hashes = {}
    for path in paths:
        policy = ScenePolicy(path)
        task = policy.metadata["task_id"]
        if task in models or "calibration" in policy.metadata:
            raise ValueError("Expected one uncalibrated model per task")
        models[task] = path
        hashes[task] = checksum(path)
    report = {task: [] for task in models}
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for speed, depth, extra in GRID:
            setting = dict(speed=speed, depth=depth, extra=extra)
            jobs = [
                (str(path), hashes[task], task, seed)
                for task, path in models.items()
                if not report[task] or report[task][-1]["successes"] < len(seeds)
                for seed in seeds
            ]
            if not jobs:
                break
            results = workers.map(partial(_trial, calibration=setting), jobs)
            for i in range(0, len(jobs), len(seeds)):
                task = jobs[i][2]
                rows = [next(results) for _ in seeds]
                attempts = report[task]
                attempts.append(dict(calibration=setting, successes=sum(row["success"] for row in rows), results=rows))
            write_json(args.out / "selection.json", report)
            print(setting, len(jobs), sum(max(r["successes"] for r in scores) for scores in report.values()))
    locked = {}
    for task, path in models.items():
        best = max(report[task], key=lambda row: row["successes"])
        model = ScenePolicy(path)
        if checksum(path) != hashes[task]:
            raise ValueError("Input changed during selection")
        model.metadata.update(calibration=best["calibration"], selection_seeds=seeds)
        out = args.out / path.name
        with out.open("xb") as stream:
            np.savez_compressed(stream, metadata=json.dumps(model.metadata), **model.weights)
        locked[task] = dict(raw=hashes[task], selected=checksum(out), calibration=best["calibration"])
    write_json(args.out / "locked.json", dict(selection_sha256=checksum(args.out / "selection.json"), models=locked))


if __name__ == "__main__":
    main()
