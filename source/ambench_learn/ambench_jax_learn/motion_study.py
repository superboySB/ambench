# SPDX-License-Identifier: Apache-2.0
"""Rank paired UAQuad pressing motions with a fixed detector and servo, then verify held-out trials.

Run from the same directory as the original evaluations. Keep all reports and
checkpoints available for verification, and save the printed lock digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from ambench_jax.matrix import merge_reports

from .select import checksum, write_json

_TASK = "PressButton-Am-UAQuad-Abs-PID-Direct-v0"
_WEIGHTS = {"motion": "sha256", "low_level": "low_level_sha256", "detector": "detector_sha256"}
_ARTIFACTS = {
    "command",
    "task",
    "seed",
    "episodes",
    "out",
    "video",
    "video_size",
    "tracking",
    "no_rgb",
    "base_rgb",
    "raw_axes",
    *_WEIGHTS,
}


def rank(candidates: dict[str, list[Path]]) -> dict:
    """Compare every candidate on exactly the same (condition, environment seed) pairs."""
    if len(candidates) < 2:
        raise ValueError("Supply at least two distinct candidate names")
    entries = []
    motions = set()
    reference = None
    for name, paths in sorted(candidates.items()):
        entry, pairs = _candidate(name, paths)
        hashes = entry["hashes"]
        if reference is None:
            reference = pairs
        if pairs != reference:
            raise ValueError(f"Unpaired conditions or seeds for {name}")
        for role in ("low_level", "detector"):
            if entries and hashes[role] != entries[0]["hashes"][role]:
                raise ValueError(f"Candidates must share the same {role} weights")
        if hashes["motion"] in motions:
            raise ValueError(f"Duplicate motion weights for {name}")
        motions.add(hashes["motion"])
        entries.append(entry)
    entries.sort(
        key=lambda e: (
            -e["summary"]["successes"],
            e["summary"]["mean_tracking_rmse_m"],
            e["summary"]["mean_steps"],
            e["hashes"]["motion"],
        )
    )
    return {
        "task": _TASK,
        "ranking": ["-successes", "mean_tracking_rmse_m", "mean_steps", "motion_sha256"],
        "conditions": [json.loads(key) for key in sorted(reference)],
        "candidates": entries,
        "selected": {key: value for key, value in entries[0].items() if key != "reports"},
    }


def verify(study: Path, finals: list[Path], lock_sha256: str | None = None) -> dict:
    """Rebuild the ranking from source reports and check the independent evaluation."""
    raw = (study / "locked.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if lock_sha256 is not None and lock_sha256 != digest:
        raise ValueError("Incorrect locked.json SHA-256")
    lock = json.loads(raw)
    original = {entry["name"]: [Path(report["path"]) for report in entry["reports"]] for entry in lock["candidates"]}
    rebuilt = rank(original)
    if json.dumps(rebuilt, sort_keys=True) != json.dumps(lock, sort_keys=True):
        raise ValueError("Selection reports or locked ranking changed")
    selected = rebuilt["selected"]
    final, pairs = _candidate(selected["name"], finals)
    if final["hashes"] != selected["hashes"]:
        raise ValueError("Final model hashes differ from the locked selection")
    if [json.loads(key) for key in sorted(pairs)] != rebuilt["conditions"]:
        raise ValueError("Final conditions differ from selection")
    development = {
        seed
        for report in rebuilt["candidates"][0]["reports"]
        for seed in range(report["seed"], report["seed"] + report["episodes"])
    }
    if any(development.intersection(seeds) for seeds in pairs.values()):
        raise ValueError("Final and development seeds overlap")
    return {"task": _TASK, "lock_sha256": digest, "conditions": rebuilt["conditions"], **final}


def _condition(config: dict) -> str:
    if config["command"] != "eval" or config["task"] != _TASK or config["steps"] is not None:
        raise ValueError("Expected uncapped UAQuad PressButton eval reports")
    conflicting = ("checkpoint", "servo", "openpi", "execute", "ensemble_with", "max_target_distance")
    if config.get("hold") or config.get("research_state") or any(config.get(k) is not None for k in conflicting):
        raise ValueError("Expected only --motion, --low-level and --detector")
    for key in ("drag", "wall_effect", "ground_effect", "saturation", "visual_randomization"):
        if type(config[key]) is not bool:
            raise ValueError(f"Invalid {key} option")
    for key, lower in (("policy_seed", 0), ("substeps", 1), ("size", 1)):
        if type(config[key]) is not int or config[key] < lower:
            raise ValueError(f"Invalid {key} option")
    # Older eval reports predate optional mesh and palette settings. Keep
    # every non-null physics and policy option, including future additions.
    settings = {k: v for k, v in config.items() if k not in _ARTIFACTS and v is not None}
    settings.setdefault("research_visuals", False)
    return json.dumps(settings, sort_keys=True, allow_nan=False)


def _candidate(name: str, paths: list[Path]) -> tuple[dict, dict[str, set[int]]]:
    if not name.strip() or not paths:
        raise ValueError("Empty candidate name or report list")
    conditions = defaultdict(set)
    trials, reports = [], []
    paths = sorted(path / "results.json" if path.is_dir() else path for path in paths)
    for path in paths:
        # Native validation checks seed bounds, terminal flags, full timeout
        # length, 4 mm plunger travel, finite errors and reported totals.
        report = merge_reports([path])
        source = report["sources"][0]
        config, summary = source["config"], source["summary"]
        condition = _condition(config)
        rows = report["results"]
        seeds = {row["seed"] for row in rows}
        if len(seeds) != config["episodes"]:
            raise ValueError(f"Missing episodes in {path}")
        if conditions[condition].intersection(seeds):
            raise ValueError(f"Duplicate trial across reports for {name}")
        conditions[condition].update(seeds)
        weights = {role: config[role] for role in _WEIGHTS}
        digests = {role: summary[field] for role, field in _WEIGHTS.items()}
        for role, filename in weights.items():
            if not isinstance(filename, str) or not filename or checksum(Path(filename)) != digests[role]:
                raise ValueError(f"Invalid {role} SHA-256 in {path}")
        if not reports:
            models, hashes = weights, digests
        elif digests != hashes:
            raise ValueError(f"Mixed model hashes for {name}")
        reports.append(
            dict(
                path=str(path),
                sha256=source["sha256"],
                condition=condition,
                seed=config["seed"],
                episodes=config["episodes"],
                summary=_summary(rows),
            )
        )
        trials.extend(rows)
    keys = sorted(conditions)
    for report in reports:
        report["condition"] = keys.index(report["condition"])
    return dict(name=name, models=models, hashes=hashes, reports=reports, summary=_summary(trials)), conditions


def _summary(rows: list[dict]) -> dict:
    # Keep timeouts in both means. Do not weight an episode by its length.
    return dict(
        trials=len(rows),
        successes=sum(r["success"] for r in rows),
        timeouts=sum(r["timeout"] for r in rows),
        mean_tracking_rmse_m=fmean(r["tracking_rmse_m"] for r in rows),
        mean_steps=fmean(r["steps"] for r in rows),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    choose = commands.add_parser("rank", help="Lock a paired comparison of two or more motion checkpoints")
    choose.add_argument("--candidate", action="append", required=True, metavar="NAME=DIR", help="Repeat for each batch")
    check = commands.add_parser("verify", help="Check held-out reports against the locked winner")
    check.add_argument("--study", type=Path, required=True, help="Directory containing locked.json")
    check.add_argument("--lock-sha256", help="Digest printed by rank, recorded independently")
    check.add_argument("--final", type=Path, action="append", required=True, help="Repeat for each final directory")
    for command in (choose, check):
        command.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args(argv)
    try:
        if args.command == "rank":
            candidates = defaultdict(list)
            for argument in args.candidate:
                name, _, path = argument.partition("=")
                if not name.strip() or not path:
                    raise ValueError("Expected --candidate NAME=DIR")
                candidates[name].append(Path(path))
            report = rank(candidates)
            filename = "locked.json"
        else:
            report = verify(args.study, args.final, args.lock_sha256)
            filename = "results.json"
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / filename, report)
        digest = report.get("lock_sha256") or checksum(args.out / filename)
        selected = report.get("selected", report)
        print(json.dumps(dict(lock_sha256=digest, selected=selected["name"], summary=selected["summary"])))
    except (ValueError, TypeError, OSError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
