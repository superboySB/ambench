# SPDX-License-Identifier: Apache-2.0
"""Check a completed select directory, its frozen checkpoint, trials and final videos offline."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from ambench_jax import PROFILES

from .select import checksum, rank, summary

_OPTION_DEFAULTS = {"robot_meshes": None, "research_visuals": False, "visual_randomization": False, "saturation": False}


def _finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _protocol(protocol: dict) -> None:
    if protocol["task_id"] not in PROFILES or protocol["ranking"] != [
        "-successes",
        "validation_loss",
        "-step",
        "sha256",
    ]:
        raise ValueError("Unknown task or ranking protocol")
    for name in ("selection_seeds", "final_seeds"):
        seeds = protocol[name]
        if (
            not seeds
            or any(type(s) is not int or s < 0 for s in seeds)
            or seeds != list(range(seeds[0], seeds[0] + len(seeds)))
        ):
            raise ValueError(f"Invalid {name}")
    if set(protocol["selection_seeds"]).intersection(protocol["final_seeds"]):
        raise ValueError("Selection and final seeds overlap")
    for key, lower in (("policy_seed", 0), ("size", 1), ("substeps", 1)):
        if type(protocol[key]) is not int or protocol[key] < lower:
            raise ValueError(f"Invalid {key}")
    cap = protocol["steps"]
    if protocol["smoke_only"] is not (cap is not None) or (cap is not None and (type(cap) is not int or cap < 1)):
        raise ValueError("Inconsistent smoke_only flag or step limit")
    if type(protocol["research_state"]) is not bool:
        raise ValueError("Invalid observation frame")
    for name, default in _OPTION_DEFAULTS.items():
        value = protocol.get(name, default)
        if name == "robot_meshes":
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError("Invalid robot_meshes path")
        elif type(value) is not bool:
            raise ValueError(f"Invalid {name}")
    views = protocol.get("final_video", [])
    if not isinstance(views, list) or len(set(views)) != len(views) or set(views) - {"scene", "ee", "base"}:
        raise ValueError("Invalid final_video cameras")
    if views:
        size = protocol["video_size"]
        if type(size) is not int or size < 2 or size % 2:
            raise ValueError("Invalid video_size")


def _trials(report: dict, protocol: dict, seeds: list[int], *, reference: bool = False) -> dict:
    rows = report["results"]
    if [row["seed"] for row in rows] != seeds or any(type(r["seed"]) is not int for r in rows):
        raise ValueError("Trial seeds disagree with protocol")
    cap = protocol["steps"]
    for row in rows:
        steps, success, timeout = row["steps"], row["success"], row["timeout"]
        if row["task_id"] != protocol["task_id"] or type(steps) is not int or steps < 1 or (cap and steps > cap):
            raise ValueError(f"Wrong task or steps at seed {row['seed']}")
        if type(success) is not bool or type(timeout) is not bool or (success and timeout):
            raise ValueError(f"Invalid termination at seed {row['seed']}")
        if not (success or timeout) and steps != cap:
            raise ValueError(f"Unexpected truncated trial at seed {row['seed']}")
        if not _finite(row["tracking_rmse_m"]) or row["tracking_rmse_m"] < 0:
            raise ValueError("Invalid tracking_rmse_m")
        if PROFILES[row["task_id"]].task == "PressButton":
            if not _finite(row["plunger_m"]) or success != (row["plunger_m"] >= 0.004):
                raise ValueError(f"PressButton success disagrees with 4 mm displacement at seed {row['seed']}")
    computed = summary(rows)
    for name, value in computed.items():
        if reference and name in ("capped", "mean_tracking_rmse_m") and name not in report["summary"]:
            continue
        actual = report["summary"][name]
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Incorrect summary {name}")
    return computed


def _videos(root: Path, protocol: dict, rows: list[dict]) -> dict:
    views = protocol.get("final_video", [])
    if not views:
        return {"files": 0, "frames": 0}
    import av

    size = protocol["video_size"]
    files = {f"{r['task_id']}-{r['seed']:08d}-{camera}.mp4": (r["steps"] + 3) // 4 for r in rows for camera in views}
    difference = set(files).symmetric_difference(p.name for p in root.glob("*.mp4"))
    if difference:
        raise ValueError(f"Missing or unexpected final videos: {sorted(difference)}")
    for name, expected in files.items():
        with av.open(str(root / name), mode="r") as container:
            if len(container.streams.video) != 1:
                raise ValueError(f"Expected one video stream in {name}")
            stream = container.streams.video[0]
            if stream.codec_context.name != "h264" or stream.average_rate != 30:
                raise ValueError(f"Expected H.264 at 30 fps in {name}")
            stream.codec_context.thread_count = 1
            count = 0
            for frame in container.decode(stream):
                if frame.is_corrupt or frame.width != size or frame.height != size:
                    raise ValueError(f"Corrupt frame or unexpected resolution in {name}")
                if frame.pts is None or frame.pts * frame.time_base * 30 != count:
                    raise ValueError(f"Unexpected frame timestamp in {name}")
                count += 1
            if count != expected:
                raise ValueError(f"Expected {expected} decoded frames in {name}, found {count}")
    return {"files": len(files), "frames": sum(files.values()), "size": size, "fps": 30, "codec": "h264"}


def _compare(reference: dict, result: dict) -> None:
    protocol = result["protocol"]
    if "protocol" in reference:
        keys = {k: v for k, v in protocol.items() if k not in ("final_video", "video_size")}
        other = {k: v for k, v in reference["protocol"].items() if k not in ("final_video", "video_size")}
        if (_OPTION_DEFAULTS | keys) != (_OPTION_DEFAULTS | other):
            raise ValueError("Incompatible reference protocol")
        digest = reference["selected"]["sha256"]
    else:
        config = reference["config"]
        if config["task"] != protocol["task_id"]:
            raise ValueError("Expected a reference for the same task")
        if config.get("ensemble_with") or "ensemble_sha256" in reference["summary"]:
            raise ValueError("A paired policy cannot verify a single selected checkpoint")
        if config.get("max_target_distance") is not None:
            raise ValueError("Reference target distance limit differs from the selection protocol")
        if config.get("execute") not in (None, result["selected"]["config"].get("execute")):
            raise ValueError("Reference execution length differs from the selected policy")
        defaults = dict(
            ik="analytic",
            drag=False,
            wall_effect=False,
            ground_effect=False,
            wind=[0.0, 0.0, 0.0],
            response_time=0,
            acceleration_limit=None,
            observation_noise=0,
            action_noise=0,
        )
        for key, value in defaults.items():
            if config.get(key, value) != value:
                raise ValueError(f"Reference configuration differs for {key}")
        for key in ("policy_seed", "size", "substeps", "steps", "research_state"):
            if config[key] != protocol[key]:
                raise ValueError(f"Reference configuration differs for {key}")
        for key, default in _OPTION_DEFAULTS.items():
            if config.get(key, default) != protocol.get(key, default):
                raise ValueError(f"Reference configuration differs for {key}")
        digest = reference["summary"]["sha256"]
    if digest != result["selected"]["sha256"]:
        raise ValueError("Reference checkpoint SHA-256 differs")
    reference["results"].sort(key=lambda row: row["seed"])
    _trials(reference, protocol, protocol["final_seeds"], reference=True)
    for before, after in zip(reference["results"], result["results"], strict=True):
        for key in (
            "seed",
            "steps",
            "success",
            "timeout",
            "tracking_rmse_m",
            "plunger_m",
            "subtasks",
            "ever_achieved",
            "success_criteria",
        ):
            if before.get(key) != after.get(key):
                raise ValueError(f"Reference differs at seed {after['seed']} for {key}")


def audit(root: Path, reference: Path | None = None, *, results_sha256: str | None = None) -> dict:
    """Recompute all internal hashes and expose the final report hash for external pinning."""
    hashes = {name: checksum(root / name) for name in ("selection.json", "locked.json", "selected.npz", "results.json")}
    if results_sha256 is not None and hashes["results.json"] != results_sha256:
        raise ValueError("Unexpected results.json SHA-256")
    selection, lock, result = (
        json.loads((root / name).read_text()) for name in ("selection.json", "locked.json", "results.json")
    )
    if lock["selection_sha256"] != hashes["selection.json"] or result["lock_sha256"] != hashes["locked.json"]:
        raise ValueError("Invalid selection or lock SHA-256")
    if (
        any(result[k] != lock[k] for k in ("protocol", "selected", "selection_sha256"))
        or selection["protocol"] != lock["protocol"]
    ):
        raise ValueError("Protocol or selected checkpoint changed after locking")
    protocol = lock["protocol"]
    _protocol(protocol)
    candidates = selection["candidates"]
    if (
        not candidates
        or len({c["step"] for c in candidates}) != len(candidates)
        or len({c["sha256"] for c in candidates}) != len(candidates)
    ):
        raise ValueError("Expected distinct candidates")
    for candidate in candidates:
        if (
            type(candidate["step"]) is not int
            or candidate["step"] < 1
            or not re.fullmatch("[0-9a-f]{64}", candidate["sha256"])
        ):
            raise ValueError("Invalid candidate identity")
        if any(candidate[k] != candidates[0][k] for k in ("fingerprint", "config")):
            raise ValueError("Inconsistent candidate training runs")
        if candidate["validation_loss"] is not None and not _finite(candidate["validation_loss"]):
            raise ValueError("Invalid candidate validation loss")
        _trials(candidate, protocol, protocol["selection_seeds"])
    best = min(candidates, key=rank)
    if {k: v for k, v in best.items() if k != "results"} != lock["selected"]:
        raise ValueError("Locked candidate does not match the ranking")
    if best["sha256"] != hashes["selected.npz"]:
        raise ValueError("Unexpected selected.npz SHA-256")
    with np.load(root / "selected.npz", allow_pickle=False) as checkpoint:
        if (
            int(checkpoint["step"]) != best["step"]
            or checkpoint["fingerprint"].item() != best["fingerprint"]
            or json.loads(checkpoint["config"].item()) != best["config"]
        ):
            raise ValueError("Checkpoint metadata disagrees with selected candidate")
    final = _trials(result, protocol, protocol["final_seeds"])
    videos = _videos(root, protocol, result["results"])
    if reference is not None:
        other = json.loads(reference.read_text())
        _compare(other, result)
        if "protocol" in other:
            recording = other["protocol"]
        else:
            cfg = other["config"]
            recording = dict(
                protocol, final_video=cfg.get("video", []), video_size=cfg.get("video_size") or cfg["size"]
            )
        if recording.get("final_video"):
            if protocol.get("final_video"):
                raise ValueError("Compare the recording with an independent run without video")
            _protocol(recording)
            videos = _videos(reference.parent, recording, other["results"])
    return dict(
        status="passed",
        task_id=protocol["task_id"],
        smoke_only=protocol["smoke_only"],
        candidates=len(candidates),
        selection_trials=len(candidates) * len(protocol["selection_seeds"]),
        selected_step=best["step"],
        summary=final,
        sha256=hashes,
        videos=videos,
        reference_sha256=checksum(reference) if reference is not None else None,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Independent results.json, optionally recorded after selection")
    parser.add_argument("--results-sha256", help="Externally recorded digest of results.json")
    parser.add_argument(
        "--require-success", nargs="?", const="all", help="Require all final trials or at least N successes"
    )
    args = parser.parse_args(argv)
    try:
        report = audit(args.input, args.reference, results_sha256=args.results_sha256)
        if args.require_success:
            required = report["summary"]["trials"] if args.require_success == "all" else int(args.require_success)
            if required < 1 or report["summary"]["successes"] < required:
                raise ValueError(
                    f"Expected at least {required} final successes, found {report['summary']['successes']}"
                )
    except (ValueError, TypeError, OSError, KeyError, IndexError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}), file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
