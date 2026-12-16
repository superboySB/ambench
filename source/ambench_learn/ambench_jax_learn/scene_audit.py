# SPDX-License-Identifier: Apache-2.0
"""Audit calibrated scene JEPA checkpoints and paired native evaluations without writing files."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from ambench_jax import PROFILES, matrix

from .scene import ScenePolicy
from .scene_select import GRID
from .select import checksum


def _unique(pairs: list[tuple[str, object]]) -> dict:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return values


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _same(actual: object, expected: object, label: str) -> None:
    # Python equality treats a Boolean and the corresponding integer as equal.
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False):
        raise ValueError(f"Inconsistent {label}")


def _seeds(seeds: list[int]) -> list[int]:
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or seeds != list(range(seeds[0], seeds[0] + len(seeds)))
    ):
        raise ValueError("Expected consecutive, distinct nonnegative seeds")
    return seeds


def _trials(task: str, rows: list[dict], seeds: list[int], successes: int) -> list[dict]:
    if not isinstance(rows, list) or len(rows) != len(seeds):
        raise ValueError(f"Missing or extra trials for {task}")
    trials = []
    for row, seed in zip(rows, seeds, strict=True):
        if row["task_id"] != task or type(row["seed"]) is not int or row["seed"] != seed:
            raise ValueError(f"Unexpected task or seed for {task} seed {seed}")
        outcome = matrix._outcome(row, PROFILES[task].task, cap=None)
        trials.append(dict(task_id=task, outcome=outcome, tracking_rmse_m=row["tracking_rmse_m"]))
    if type(successes) is not int or sum(t["outcome"] == "success" for t in trials) != successes:
        raise ValueError(f"Wrong success count for {task}")
    return trials


def _best(task: str, attempts: list[dict], seeds: list[int]) -> dict:
    if not 1 <= len(attempts) <= len(GRID):
        raise ValueError(f"Invalid calibration count for {task}")
    for index, attempt in enumerate(attempts):
        setting = dict(zip(("speed", "depth", "extra"), GRID[index], strict=True))
        _same(attempt["calibration"], setting, f"calibration grid for {task}")
        _trials(task, attempt["results"], seeds, attempt["successes"])
        if attempt["successes"] == len(seeds) and index + 1 != len(attempts):
            raise ValueError(f"Extra calibration after full success for {task}")
    if len(attempts) < len(GRID) and attempts[-1]["successes"] != len(seeds):
        raise ValueError(f"Incomplete calibration grid for {task}")
    return max(attempts, key=lambda item: item["successes"])["calibration"]


def _checkpoints(root: Path, models: dict) -> list[int]:
    lock = _read(root / "locked.json")
    if checksum(root / "selection.json") != lock["selection_sha256"]:
        raise ValueError("Selection SHA-256 mismatch")
    selection = _read(root / "selection.json")
    if not (selection.keys() == lock["models"].keys() == models.keys() == PROFILES.keys()):
        raise ValueError("Expected exactly one selection and model per registered profile")
    seeds = _seeds(next(iter(models.values()))["selection_seeds"])
    names = {Path(model["path"]).name for model in models.values()}
    if len(names) != len(models) or names != {p.name for p in root.glob("*.npz")}:
        raise ValueError("Missing, duplicate or unexpected checkpoints")
    for task, model in models.items():
        path = root / Path(model["path"]).name
        identity = lock["models"][task]
        if checksum(path) != identity["selected"] or model["sha256"] != identity["selected"]:
            raise ValueError(f"Selected SHA-256 mismatch for {task}")
        policy = ScenePolicy(path)
        metadata = policy.metadata
        if metadata["task_id"] != task or _seeds(metadata["selection_seeds"]) != seeds:
            raise ValueError(f"Mismatched checkpoint task or calibration seeds for {task}")
        _same(model, dict(path=model["path"], sha256=identity["selected"], **metadata), f"model for {task}")
        best = _best(task, selection[task], seeds)
        _same(identity["calibration"], best, f"first best calibration for {task}")
        _same(metadata["calibration"], best, f"deployed calibration for {task}")
        # scene_select adds just these two fields to the scene_train archive.
        # Recreate the original serialization in memory without requiring the training directory.
        raw = {k: v for k, v in metadata.items() if k not in ("selection_seeds", "calibration")}
        stream = io.BytesIO()
        np.savez_compressed(stream, metadata=json.dumps(raw), **policy.weights)
        if hashlib.sha256(stream.getvalue()).hexdigest() != identity["raw"]:
            raise ValueError(f"Original SHA-256 mismatch for {task}")
    return seeds


def _evaluation(root: Path, lock: dict, mean_scene: bool) -> dict:
    if lock["mean_scene"] is not mean_scene:
        raise ValueError(f"Wrong mean_scene label in {root}")
    if {p.stem for p in root.glob("*.json")} != {"locked", *PROFILES}:
        raise ValueError(f"Missing or unexpected reports in {root}")
    families = defaultdict(list)
    perfect = []
    all_trials = []
    for task in sorted(PROFILES):
        report = _read(root / f"{task}.json")
        if report["mean_scene"] is not mean_scene:
            raise ValueError(f"Wrong mean_scene label for {task}")
        _same(report["model"], lock["models"][task], f"reported model for {task}")
        summary = report["summary"]
        trials = _trials(task, report["results"], lock["seeds"], summary["successes"])
        error = summary["tracking_rmse_m"]
        if type(error) not in (float, int) or not math.isclose(
            error, float(np.mean([t["tracking_rmse_m"] for t in trials])), rel_tol=1e-12
        ):
            raise ValueError(f"Wrong tracking RMSE for {task}")
        if summary["successes"] == len(trials):
            perfect.append(task)
        families[PROFILES[task].task].extend(trials)
        all_trials.extend(trials)
    summary = matrix._summary(all_trials)
    summary["perfect_profiles"] = len(perfect)
    return dict(
        mean_scene=mean_scene,
        summary=summary,
        families={family: matrix._summary(rows) for family, rows in sorted(families.items())},
        perfect_ids=perfect,
    )


def audit(weights: Path, results: Path, ablation: Path) -> dict:
    """Check calibration and all registered profiles on paired held-out seeds."""
    test, baseline = (_read(root / "locked.json") for root in (results, ablation))
    _same(test["models"], baseline["models"], "paired checkpoint identities")
    seeds = _seeds(test["seeds"])
    if seeds != _seeds(baseline["seeds"]):
        raise ValueError("Unpaired evaluation seeds")
    if not isinstance(test["mujoco"], str) or not test["mujoco"] or test["mujoco"] != baseline["mujoco"]:
        raise ValueError("Unpaired MuJoCo versions")
    development = _checkpoints(weights, test["models"])
    if set(development).intersection(seeds):
        raise ValueError("Calibration and held-out seeds overlap")
    roots = dict(weights=weights, results=results, ablation=ablation)
    return dict(
        lock_sha256={key: checksum(root / "locked.json") for key, root in roots.items()},
        mujoco=test["mujoco"],
        selection_seeds=development,
        seeds=seeds,
        results=_evaluation(results, test, False),
        ablation=_evaluation(ablation, baseline, True),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "results", "ablation"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, AttributeError, KeyError, EOFError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
