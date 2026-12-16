# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Validate and consolidate native matrix and eval reports without selecting or discarding trials."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from . import PROFILES
from .env import HZ
from .tasks import TASKS

# These fields describe the shard and its artifacts. Keep all physics,
# observation and policy options (including a step cap) in the comparison.
_RUN_FIELDS = {
    "command",
    "task",
    "seed",
    "episodes",
    "out",
    "video",
    "tracking",
    "no_rgb",
    "base_rgb",
    "raw_axes",
}
_FINAL_CRITERIA = {
    "CabinetPickPlace": "can_placed_on_drawer",
    "FrameAssembly": "frame_placed_on_pegs",
    "LemonHarvesting": "lemon_delivered_released",
    "NDT": "inspection_target_held",
    "OpenDoor": "door_opened",
    "PullLever": "lever_pulled",
    "PushSlider": "slider_pushed",
    "RotateValve": "valve_rotated",
    "TossBall": "ball_delivered",
}


def _integer(value: object, key: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected integer {key} >= {minimum}")
    return value


def _outcome(row: dict, family: str, cap: int | None) -> str:
    steps = _integer(row["steps"], "steps")
    success, timeout = row["success"], row["timeout"]
    if not isinstance(success, bool) or not isinstance(timeout, bool) or (success and timeout):
        raise ValueError("Invalid success/timeout flags")
    horizon = round(HZ * TASKS[family].duration)
    if steps > horizon or (cap is not None and steps > cap):
        raise ValueError("Step count exceeds task horizon or configured cap")
    if timeout and steps != horizon:
        raise ValueError("Timeout before the task horizon")
    if not success and not timeout and (steps != cap or steps >= horizon):
        raise ValueError("Unfinished trial does not match a step cap")
    error = row["tracking_rmse_m"]
    if type(error) not in (float, int) or not math.isfinite(error) or error < 0:
        raise ValueError("Expected a finite nonnegative tracking RMSE")
    subtasks = row["subtasks"]
    if not isinstance(subtasks, dict) or not all(isinstance(v, bool) for v in subtasks.values()):
        raise ValueError("Invalid subtask flags")
    if row.get("success_criteria", subtasks) != subtasks:
        raise ValueError("Inconsistent success criteria")
    # Intermediate or previously achieved goals cannot prove terminal success.
    if family in _FINAL_CRITERIA and subtasks.get(_FINAL_CRITERIA[family]) != success:
        raise ValueError(f"Outcome disagrees with terminal criterion for {family}")
    if family == "WipeWindow":
        if set(subtasks) != {f"stain_{i}_removed" for i in range(4)} or all(subtasks.values()) != success:
            raise ValueError("Wipe outcome disagrees with stain removal")
    if family == "PressButton":
        depth = row["plunger_m"]
        if type(depth) not in (float, int) or not math.isfinite(depth) or success != (depth >= TASKS[family].threshold):
            raise ValueError("Button outcome disagrees with physical plunger travel")
    # PegInHole has no named final criterion or recorded terminal depth.
    # Its native success flag is the only available insertion measurement.
    if success:
        return "success"
    return "timeout" if timeout else "capped"


def _summary(rows: list[dict]) -> dict:
    counts = {key: sum(row["outcome"] == key for row in rows) for key in ("success", "timeout", "capped")}
    return {
        "trials": len(rows),
        "successes": counts["success"],
        "timeouts": counts["timeout"],
        "capped": counts["capped"],
        "profiles": len({row["task_id"] for row in rows}),
        "success_rate": None if counts["capped"] else counts["success"] / len(rows),
        "mean_tracking_rmse_m": fmean(row["tracking_rmse_m"] for row in rows),
    }


def merge_reports(paths: list[Path]) -> dict:
    """Accept disjoint subsets of (registered environment, seed), retaining source order."""
    if not paths:
        raise ValueError("Supply at least one results.json")
    seen: set[tuple[str, int]] = set()
    sources, results = [], []
    families = defaultdict(list)
    seeds = defaultdict(list)
    signature = None
    for path in paths:
        raw = path.read_bytes()
        report = json.loads(raw)
        config, summary, rows = report["config"], report["summary"], report["results"]
        if config["command"] not in ("matrix", "eval") or not isinstance(rows, list) or not rows:
            raise ValueError(f"{path} must be a nonempty native matrix or eval report")
        seed = _integer(config["seed"], "seed", minimum=0)
        stop = seed + _integer(config["episodes"], "episodes")
        cap = config.get("steps")
        if cap is not None:
            _integer(cap, "steps")
        options = {k: v for k, v in config.items() if k not in _RUN_FIELDS and v is not None}
        models = {k: v for k, v in summary.items() if k.endswith("sha256")}
        # A remote endpoint may serve a different snapshot between runs.
        if "openpi" in summary:
            models["openpi"] = {k: v for k, v in summary["openpi"].items() if k != "episode_seed"}
        current = json.dumps([options, models], sort_keys=True, allow_nan=False)
        if signature is not None and current != signature:
            raise ValueError(f"Incompatible configuration or model identity in {path}")
        signature = current

        source = len(sources)
        sources.append(
            {
                "path": str(path),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "config": config,
                "summary": summary,
            }
        )
        start = len(results)
        for row in rows:
            task_id = row["task_id"]
            if task_id not in PROFILES or (config["command"] == "eval" and config["task"] != task_id):
                raise ValueError(f"Unregistered or mismatched task in {path}: {task_id}")
            trial = _integer(row["seed"], "seed", minimum=0)
            if not seed <= trial < stop:
                raise ValueError(f"Seed {trial} outside the requested range in {path}")
            if (task_id, trial) in seen:
                raise ValueError(f"Duplicate trial {task_id} seed {trial} in {path}")
            seen.add((task_id, trial))
            family = PROFILES[task_id].task
            outcome = _outcome(row, family, cap)
            result = dict(row, source_index=source, family=family, outcome=outcome)
            results.append(result)
            families[family].append(result)
            seeds[str(trial)].append(result)
        actual = _summary(results[start:])
        for field in ("trials", "successes", "timeouts"):
            if _integer(summary[field], field, minimum=0) != actual[field]:
                raise ValueError(f"Incorrect summary {field} in {path}")
    return {
        "summary": _summary(results),
        "families": {k: _summary(rows) for k, rows in sorted(families.items())},
        "seeds": {k: _summary(rows) for k, rows in seeds.items()},
        "sources": sources,
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, help="One or more native results.json files")
    parser.add_argument("--output", type=Path, required=True, help="New output JSON file")
    parser.add_argument("--expect-count", type=int, help="Expected total number of distinct trials")
    parser.add_argument("--expect-families", type=int, help="Expected number of task families")
    parser.add_argument("--require-success", action="store_true", help="Fail on timeouts or capped trials")
    args = parser.parse_args()
    try:
        report = merge_reports(args.reports)
        contents = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(contents + "\n")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    summary = report["summary"]
    print(json.dumps(summary))
    for key, expected, actual in (
        ("trials", args.expect_count, summary["trials"]),
        ("families", args.expect_families, len(report["families"])),
    ):
        if expected is not None and expected != actual:
            print(f"Expected {expected} {key}, got {actual}")
            return 1
    return int(args.require_success and summary["successes"] != summary["trials"])


if __name__ == "__main__":
    raise SystemExit(main())
