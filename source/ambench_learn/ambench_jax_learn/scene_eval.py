# SPDX-License-Identifier: Apache-2.0
"""Run complete MuJoCo episodes on an immutable set of scene policy checkpoints."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
from ambench_jax.__main__ import evaluate
from ambench_jax.env import Environment
from ambench_jax.policy import ScenePlayer

from .scene import ScenePolicy
from .select import checksum, write_json


def _trial(item: tuple[str, str, str, int], *, calibration: dict | None = None, mean_scene: bool = False) -> dict:
    path, sha, task, seed = item
    player = ScenePlayer(Path(path))
    if checksum(Path(path)) != sha:
        raise ValueError("Checkpoint changed during evaluation")
    if calibration is not None:
        player.policy.metadata["calibration"] = calibration
    if mean_scene:
        player.policy.weights["visual/kernel"].fill(0)
    args = argparse.Namespace(command="eval", steps=None, video=[], tracking=False, size=384)
    with Environment(task) as env:
        return evaluate(env, player, args, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--mean-scene", action="store_true", help="Ablate visual variation by using training-mean landmarks"
    )
    args = parser.parse_args()
    if args.seed < 0 or args.episodes < 1 or args.workers < 1:
        parser.error("Use nonnegative seeds and positive episode and worker counts")
    seeds = list(range(args.seed, args.seed + args.episodes))
    models = {}
    jobs = []
    for path in args.checkpoints:
        model = ScenePolicy(path)
        task = model.metadata["task_id"]
        if set(seeds).intersection(model.metadata.get("selection_seeds", [])):
            raise ValueError("Cannot score a calibrated model on its selection seeds")
        if task in models:
            raise ValueError(f"Duplicate task {task}")
        sha = checksum(path)
        models[task] = dict(path=str(path), sha256=sha, **model.metadata)
        jobs.extend((str(path), sha, task, seed) for seed in seeds)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(
        args.out / "locked.json",
        dict(seeds=seeds, models=models, mean_scene=args.mean_scene, mujoco=mujoco.__version__),
    )
    results = {task: [] for task in models}
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for row in workers.map(partial(_trial, mean_scene=args.mean_scene), jobs):
            task = row["task_id"]
            rows = results[task]
            rows.append(row)
            if len(rows) == len(seeds):
                if [r["seed"] for r in rows] != seeds or not all(r["success"] != r["timeout"] for r in rows):
                    raise ValueError(f"Incomplete evaluation for {task}")
                summary = dict(
                    successes=sum(r["success"] for r in rows),
                    tracking_rmse_m=float(np.mean([r["tracking_rmse_m"] for r in rows])),
                )
                print(task, json.dumps(summary), flush=True)
                write_json(
                    args.out / f"{task}.json",
                    dict(model=models[task], results=rows, summary=summary, mean_scene=args.mean_scene),
                )
    rows = [row for group in results.values() for row in group]
    print(json.dumps(dict(trials=len(rows), successes=sum(row["success"] for row in rows))))


if __name__ == "__main__":
    main()
