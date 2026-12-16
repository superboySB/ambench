# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Native demonstration subsets, seed ordering, quotas and recording integrity."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from ambench_jax import PROFILES, Profile, scene_record
from ambench_jax.scene_record import collect, directory, profiles


def test_registered_folders_are_disjoint() -> None:
    standard, other = profiles("standard"), profiles("other")
    assert len(standard) == 63 and len(other) == 43
    assert set(profiles("all")) == set(PROFILES.values()) == set(standard + other)
    assert len({directory(p) for p in standard + other}) == 106
    assert all(p.controller == "PID" and not p.fast for p in standard)
    assert directory(Profile("PressButton", "FAHexa", "PID", base_joint=True)) == "PressButton-FAHexa-BaseJoint"
    assert directory(Profile("PressButton", "FAHexa", "L1", base_joint=True)) == "PressButton-FAHexa-BaseJoint-L1"
    assert directory(Profile("PressButton", "EE", "PID", fast=True)) == "PressButton-EE-Fast"
    assert directory(Profile("PressButton", "FAHexa", "MPC")) == "PressButton-FAHexa-MPC"


def test_native_recording_and_overwrite_protection(tmp_path: Path) -> None:
    selected = [Profile("PressButton", "EE", "PID", fast=True), Profile("PressButton", "FAHexa", "L1", True)]
    collect(tmp_path, selected, workers=2, seed=42, episodes=1)
    for profile in selected:
        path = tmp_path / directory(profile) / f"{profile.id}-00000042.npz"
        with np.load(path, allow_pickle=False) as ep:
            assert ep["task_id"] == profile.id and ep["seed"] == 42 and ep["success"]
            assert ep["state"].shape == ep["action"].shape
            assert ep["action"].shape[1] == (12 if profile.base_joint else 8)
            assert "rgb" not in ep and "base_rgb" not in ep
    with pytest.raises(FileExistsError, match="Refusing to mix"):
        collect(tmp_path, selected, workers=2, seed=100, episodes=1)
    assert len(list(tmp_path.rglob("*.npz"))) == 2


def test_ordered_successes_and_attempt_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def executor(workers, **kwargs):
        return ThreadPoolExecutor(workers)

    def record(profile, seed, out):
        success = seed % 3 != 0
        (out / directory(profile) / f"{seed}").write_text(str(int(success)))
        return success, 10

    monkeypatch.setattr(scene_record, "ProcessPoolExecutor", executor)
    monkeypatch.setattr(scene_record, "record", record)
    monkeypatch.setattr(scene_record, "MAX_ATTEMPTS", 8)
    selected = profiles("other")[:2]
    collect(tmp_path / "ok", selected, workers=3, seed=9, episodes=4)
    for profile in selected:
        paths = list((tmp_path / "ok" / directory(profile)).iterdir())
        assert sorted(int(p.name) for p in paths if p.read_text() == "1") == [10, 11, 13, 14]
        assert len(paths) == 6
    with pytest.raises(RuntimeError, match="within 8 attempts"):
        collect(tmp_path / "short", selected, workers=3, seed=9, episodes=7)
    for profile in selected:
        assert len(list((tmp_path / "short" / directory(profile)).iterdir())) == 8
