# SPDX-License-Identifier: Apache-2.0
"""Select a JAX ACT, DP or JEPA checkpoint on paired MuJoCo trials and freeze it before final evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from ambench_jax import PROFILES
from ambench_jax.__main__ import DEFAULT, evaluate
from ambench_jax.env import Environment
from ambench_jax.policy import Player

from .policy import Policy


def checksum(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path: Path, report: dict) -> None:
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def inventory(run: Path, checkpoints: list[Path] | None, require_eight: bool) -> list[dict]:
    paths = checkpoints or sorted(run.glob("step-*.npz"))
    if not paths or (require_eight and len(paths) != 8):
        raise ValueError(f"Expected {'eight' if require_eight else 'one or more'} snapshots, found {len(paths)}")
    losses = {}
    metrics = run / "metrics.jsonl"
    if metrics.exists():
        for line in metrics.read_text().splitlines():
            row = json.loads(line)
            if "validation_loss" in row:
                losses[row["step"]] = row["validation_loss"]
    candidates = []
    for path in paths:
        with np.load(path, allow_pickle=False) as file:
            step = int(file["step"])
            fingerprint = file["fingerprint"].item()
            config = json.loads(file["config"].item())
        loss = losses.get(step)
        if losses and (loss is None or not math.isfinite(loss)):
            raise ValueError(f"Missing or nonfinite validation loss for step {step}")
        candidates.append(
            dict(
                path=str(path),
                step=step,
                sha256=checksum(path),
                fingerprint=fingerprint,
                config=config,
                validation_loss=loss,
            )
        )
    if len({c["fingerprint"] for c in candidates}) > 1 or any(
        c["config"] != candidates[0]["config"] for c in candidates
    ):
        raise ValueError("All snapshots must belong to the same training run")
    config_file = run / "config.json"
    if config_file.exists():
        run_config = json.dumps(json.loads(config_file.read_text()), sort_keys=True)
        if hashlib.sha256(run_config.encode()).hexdigest() != candidates[0]["fingerprint"]:
            raise ValueError("Snapshots do not belong to the supplied training run")
    if len({c["step"] for c in candidates}) != len(candidates):
        raise ValueError("Duplicate checkpoint step")
    return candidates


def rank(candidate: dict) -> tuple:
    loss = candidate["validation_loss"]
    return (
        -candidate["summary"]["successes"],
        math.inf if loss is None else loss,
        -candidate["step"],
        candidate["sha256"],
    )


def summary(rows: list[dict]) -> dict:
    return dict(
        trials=len(rows),
        successes=sum(row["success"] for row in rows),
        timeouts=sum(row["timeout"] for row in rows),
        capped=sum(not (row["timeout"] or row["success"]) for row in rows),
        mean_tracking_rmse_m=float(np.mean([row["tracking_rmse_m"] for row in rows])),
    )


def _trial(path: Path, sha256: str, args: argparse.Namespace, options: dict, seed: int) -> dict:
    policy = Policy(path, args.policy_seed)
    if checksum(path) != sha256:
        raise ValueError(f"Checkpoint changed during selection: {path}")
    with Environment(args.task, **options) as env:
        return evaluate(env, Player(policy, args.research_state, args.size), args, seed)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Training directory with snapshots and metrics.jsonl")
    parser.add_argument("--checkpoints", nargs="+", type=Path, help="Explicit snapshots from this run")
    parser.add_argument("--require-eight", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", default=DEFAULT, choices=sorted(PROFILES))
    parser.add_argument("--selection-seed", type=int, default=23001)
    parser.add_argument("--final-seed", type=int, default=33001)
    parser.add_argument("--selection-episodes", type=int, default=10)
    parser.add_argument("--final-episodes", type=int, default=30)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent native CPU rollouts")
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--final-video", nargs="+", choices=("scene", "base", "ee"), default=[])
    parser.add_argument("--video-size", type=int, default=192, help="Square video resolution independent of policy RGB")
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--research-state", action="store_true")
    parser.add_argument("--robot-meshes", help="Directory of converted Scorpion meshes")
    parser.add_argument("--saturation", action="store_true")
    appearance = parser.add_mutually_exclusive_group()
    appearance.add_argument("--research-visuals", action="store_true")
    appearance.add_argument("--visual-randomization", action="store_true")
    parser.add_argument("--steps", type=int, help="Smoke test only, cap steps per episode")
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.workers > 1 and os.environ.get("JAX_PLATFORMS") != "cpu"):
        parser.error("Use a positive worker count and CPU Docker for parallel rollouts")
    if args.research_visuals and PROFILES[args.task].task != "PressButton":
        parser.error("--research-visuals requires PressButton")
    if not 1 <= args.size <= 1280 or not 2 <= args.video_size <= 1280 or args.video_size % 2:
        parser.error("Use an image size of 1–1280 and an even video size of 2–1280")
    if len(set(args.final_video)) != len(args.final_video):
        parser.error("Select each video camera once")
    if min(args.selection_episodes, args.final_episodes, args.substeps, args.size) < 1 or (
        args.steps is not None and args.steps < 1
    ):
        parser.error("Episode counts, steps, substeps and size must be positive")
    selection = list(range(args.selection_seed, args.selection_seed + args.selection_episodes))
    final = list(range(args.final_seed, args.final_seed + args.final_episodes))
    if set(selection).intersection(final) or min(args.selection_seed, args.final_seed, args.policy_seed) < 0:
        parser.error("Use nonnegative seeds and disjoint selection and final seeds")
    candidates = inventory(args.run, args.checkpoints, args.require_eight)
    args.out.mkdir(parents=True, exist_ok=False)
    options = dict(
        substeps=args.substeps,
        robot_meshes=args.robot_meshes,
        saturation=args.saturation,
        research_visuals=args.research_visuals,
        visual_randomization=args.visual_randomization,
    )
    protocol = dict(
        task_id=args.task,
        selection_seeds=selection,
        final_seeds=final,
        policy_seed=args.policy_seed,
        size=args.size,
        final_video=args.final_video,
        video_size=args.video_size,
        **options,
        research_state=args.research_state,
        steps=args.steps,
        smoke_only=args.steps is not None,
        ranking=["-successes", "validation_loss", "-step", "sha256"],
    )
    report = dict(protocol=protocol, candidates=candidates)
    selection_file = args.out / "selection.json"
    write_json(selection_file, report)
    args.command, args.tracking, args.video = "eval", False, []
    executor = (
        ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"))
        if args.workers > 1
        else nullcontext()
    )
    with executor as pool, Environment(args.task, **options) as env:
        policy = None

        def trials(path: Path, expected: str, seeds: list[int], *, record: bool = False) -> list[dict]:
            nonlocal policy
            trial_args = argparse.Namespace(**vars(args))
            if record:
                trial_args.video = args.final_video
            if pool is not None:
                jobs = [pool.submit(_trial, path, expected, trial_args, options, seed) for seed in seeds]
                return [job.result() for job in jobs]
            loaded = Policy(path, args.policy_seed)
            if checksum(path) != expected:
                raise ValueError(f"Checkpoint changed during selection: {path}")
            if policy is None:
                policy = loaded
            else:
                # Keep the same JIT callable for all snapshots with identical static configuration.
                policy.params, policy.stats, policy.step = loaded.params, loaded.stats, loaded.step
            player = Player(policy, args.research_state, args.size)
            return [evaluate(env, player, trial_args, seed) for seed in seeds]

        for candidate in candidates:
            rows = trials(Path(candidate["path"]), candidate["sha256"], selection)
            candidate.update(results=rows, summary=summary(rows))
            write_json(selection_file, report)
            print(json.dumps(dict(step=candidate["step"], selection=candidate["summary"])), flush=True)
        best = min(candidates, key=rank)
        selected = args.out / "selected.npz"
        shutil.copyfile(best["path"], selected)
        if checksum(selected) != best["sha256"]:
            raise ValueError("Selected checkpoint changed during selection")
        lock = dict(
            protocol=protocol,
            selection_sha256=checksum(selection_file),
            selected={k: v for k, v in best.items() if k != "results"},
        )
        lock_file = args.out / "locked.json"
        write_json(lock_file, lock)
        lock_sha = checksum(lock_file)
        rows = trials(selected, best["sha256"], final, record=True)
        result = dict(**lock, lock_sha256=lock_sha, results=rows, summary=summary(rows))
        write_json(args.out / "results.json", result)
        print(json.dumps(dict(step=best["step"], final=result["summary"])), flush=True)


if __name__ == "__main__":
    main()
