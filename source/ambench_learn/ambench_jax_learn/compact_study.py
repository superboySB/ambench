# SPDX-License-Identifier: Apache-2.0
"""Select the smallest accurate INTACT motion and verify independent paired evaluations.

Run from the evaluation working directory and retain the original reports and
checkpoints. Record the printed lock digest before running any final trials.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import motion_study
from .intact import ACT_LIMIT, FORMAT, IntactMotion
from .select import checksum

_RMSE_TARGET_M = 0.0155
_FALLBACK_MARGIN = 0.05


def parameter_counts(path: Path, expected_sha256: str) -> tuple[int, int]:
    """Count actual deployed scalars and check the recorded training budget."""
    if checksum(path) != expected_sha256:
        raise ValueError(f"Motion SHA-256 changed for {path}")
    with np.load(path, allow_pickle=False) as data:
        if len(set(data.files)) != len(data.files):
            raise ValueError(f"Duplicate arrays in {path}")
        policy = data["policy"]
        if policy.ndim or policy.item() != FORMAT:
            raise ValueError(f"Expected {FORMAT} motion in {path}")
        for key in ("training_params", "inference_params"):
            if key not in data or data[key].ndim or data[key].dtype.kind not in "iu":
                raise ValueError(f"Expected an integer {key} in {path}")
        deployed = sum(data[key].size for key in data.files if key.startswith("w/"))
        training = int(data["training_params"])
        if deployed != int(data["inference_params"]) or not 0 < deployed < training <= ACT_LIMIT:
            raise ValueError(f"Invalid parameter budget for {path}: deployed={deployed}, training={training}")
    # The runtime also verifies shapes, finite weights and the training-only heads
    # implied by the exported configuration.
    IntactMotion(path)
    return deployed, training


def rank(candidates: dict[str, list[Path]]) -> dict:
    """Screen by success and tracking before comparing deployment size."""
    lock = motion_study.rank(candidates)
    entries = lock["candidates"]
    for entry in entries:
        deployed, training = parameter_counts(Path(entry["models"]["motion"]), entry["hashes"]["motion"])
        entry.update(deployment_params=deployed, training_params=training)

    successes = max(entry["summary"]["successes"] for entry in entries)
    leaders = [entry for entry in entries if entry["summary"]["successes"] == successes]
    best = min(entry["summary"]["mean_tracking_rmse_m"] for entry in leaders)
    fallback = best > _RMSE_TARGET_M
    limit = best * (1 + _FALLBACK_MARGIN) if fallback else _RMSE_TARGET_M
    shortlist = [entry for entry in leaders if entry["summary"]["mean_tracking_rmse_m"] <= limit]
    shortlist.sort(
        key=lambda e: (
            e["deployment_params"],
            e["summary"]["mean_tracking_rmse_m"],
            e["summary"]["mean_steps"],
            e["hashes"]["motion"],
        )
    )
    lock["ranking"] = dict(
        policy=FORMAT,
        max_training_params=ACT_LIMIT,
        max_successes=successes,
        best_rmse_at_max_successes_m=best,
        target_rmse_m=_RMSE_TARGET_M,
        fallback_margin=_FALLBACK_MARGIN,
        used_fallback=fallback,
        rmse_limit_m=limit,
        shortlist_order=["deployment_params", "mean_tracking_rmse_m", "mean_steps", "motion_sha256"],
    )
    lock["shortlist"] = [entry["name"] for entry in shortlist]
    lock["candidates"] = shortlist + [e for e in entries if e["name"] not in lock["shortlist"]]
    lock["selected"] = {key: value for key, value in shortlist[0].items() if key != "reports"}
    return lock


def verify(study: Path, finals: list[Path], lock_sha256: str) -> dict:
    """Rebuild the compact selection, then check all held-out conditions and model identities."""
    digest, rebuilt, final = motion_study._verify_reports(study, finals, lock_sha256, rank, compact=True)
    selected = rebuilt["selected"]
    return {
        "lock_sha256": digest,
        "task": rebuilt["task"],
        "conditions": rebuilt["conditions"],
        "ranking": rebuilt["ranking"],
        "shortlist": rebuilt["shortlist"],
        "deployment_params": selected["deployment_params"],
        "training_params": selected["training_params"],
        **final,
    }


def main(argv: list[str] | None = None) -> None:
    motion_study._run_cli(argv, __doc__, rank, verify, compact=True)


if __name__ == "__main__":
    main()
