# SPDX-License-Identifier: Apache-2.0
"""Audit a complete synthetic registry and reject inconsistent evaluation artifacts."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from ambench_jax import PROFILES, matrix
from ambench_jax.__main__ import DEFAULT
from ambench_jax_learn import scene, scene_audit
from ambench_jax_learn.scene_select import GRID
from ambench_jax_learn.select import checksum, write_json


def _row(task: str, seed: int, success: bool) -> dict:
    family = PROFILES[task].task
    flags = {}
    if family == "WipeWindow":
        flags = {f"stain_{i}_removed": success for i in range(4)}
    elif family in matrix._FINAL_CRITERIA:
        flags[matrix._FINAL_CRITERIA[family]] = success
    row = dict(
        task_id=task,
        seed=seed,
        success=success,
        timeout=not success,
        steps=100 if success else round(matrix.HZ * matrix.TASKS[family].duration),
        subtasks=flags,
        tracking_rmse_m=0.012,
    )
    if family == "PressButton":
        row["plunger_m"] = 0.004 if success else 0.001
    return row


def _model(path: Path, task: str, setting: dict) -> tuple[dict, dict]:
    dim = 12 if PROFILES[task].base_joint else 8
    rank, latent = scene.RANK, scene.LATENT
    tensors = dict(
        center=np.ones(4),
        scale=np.ones(4),
        origin=np.ones(3),
        radius=np.ones(3),
        basis=np.ones((rank + 1, 2, dim)),
        times=np.arange(2),
    )
    fixed = sum(v.size for v in tensors.values())
    for name, n, m in (("encoder", 3 * scene.SAMPLES, latent), ("visual", 4, latent), ("actor", 3 * latent, rank)):
        tensors[name + "/kernel"] = np.ones((n, m), np.float32)
        tensors[name + "/bias"] = np.zeros(m, np.float32)
    deployed = sum(v.size for v in tensors.values())
    metadata = dict(
        task_id=task,
        format=scene.FORMAT,
        fixed=fixed,
        deployed=deployed,
        training=deployed + (latent + rank + 1) * latent,
    )
    raw = io.BytesIO()
    np.savez_compressed(raw, metadata=json.dumps(metadata), **tensors)
    metadata.update(calibration=setting, selection_seeds=[100, 101])
    np.savez_compressed(path, metadata=json.dumps(metadata), **tensors)
    identity = dict(raw=hashlib.sha256(raw.getvalue()).hexdigest(), selected=checksum(path), calibration=setting)
    return identity, dict(path=f"original/{path.name}", sha256=identity["selected"], **metadata)


def _suite(root: Path, tasks: list[str]) -> tuple[Path, Path, Path]:
    weights, results, baseline = (root / name for name in ("weights", "results", "ablation"))
    for directory in (weights, results, baseline):
        directory.mkdir()
    selection, identities, models = {}, {}, {}
    for task in tasks:
        attempts = []
        for speed, depth, extra in GRID:
            setting = dict(speed=speed, depth=depth, extra=extra)
            rows = [_row(task, 100, True), _row(task, 101, task != DEFAULT)]
            attempts.append(dict(calibration=setting, successes=sum(row["success"] for row in rows), results=rows))
            if task != DEFAULT:
                break
        selection[task] = attempts
        identities[task], models[task] = _model(weights / f"{task}.npz", task, attempts[0]["calibration"])
        for directory, mean in ((results, False), (baseline, True)):
            rows = [_row(task, 200, not mean), _row(task, 201, not mean and task != DEFAULT)]
            summary = dict(successes=sum(row["success"] for row in rows), tracking_rmse_m=0.012)
            write_json(
                directory / f"{task}.json", dict(model=models[task], results=rows, summary=summary, mean_scene=mean)
            )
    write_json(weights / "selection.json", selection)
    write_json(weights / "locked.json", dict(selection_sha256=checksum(weights / "selection.json"), models=identities))
    for directory, mean in ((results, False), (baseline, True)):
        write_json(directory / "locked.json", dict(models=models, mean_scene=mean, seeds=[200, 201], mujoco="3.3.7"))
    return weights, results, baseline


def test_complete_read_only_cli(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    roots = _suite(tmp_path, list(PROFILES))
    original = {p: checksum(p) for p in tmp_path.glob("*/*")}
    scene_audit.main(["--weights", str(roots[0]), "--results", str(roots[1]), "--ablation", str(roots[2])])
    report = json.loads(capsys.readouterr().out)
    assert report["lock_sha256"]["weights"] == checksum(roots[0] / "locked.json")
    assert report["results"]["summary"]["profiles"] == len(PROFILES) == 106
    assert report["results"]["summary"]["successes"] == 211
    assert report["results"]["perfect_ids"] == sorted(set(PROFILES) - {DEFAULT})
    assert len(report["results"]["families"]) == 12
    assert report["results"]["families"]["PressButton"]["timeouts"] == 1
    assert report["ablation"]["summary"]["trials"] == 212
    assert report["ablation"]["summary"]["successes"] == 0
    assert report["ablation"]["perfect_ids"] == []
    assert original == {p: checksum(p) for p in tmp_path.glob("*/*")}


def test_missing_registry_profiles_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="registered profile"):
        scene_audit.audit(*_suite(tmp_path, [DEFAULT]))


@pytest.fixture
def small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    monkeypatch.setattr(scene_audit, "PROFILES", {DEFAULT: PROFILES[DEFAULT]})
    return _suite(tmp_path, [DEFAULT])


@pytest.mark.parametrize("bad", ["selected", "raw", "selection_sha256", "tie", "grid", "truncated", "early", "row"])
def test_calibration_provenance(small: tuple[Path, Path, Path], bad: str) -> None:
    weights = small[0]
    lock = json.loads((weights / "locked.json").read_text())
    selection = json.loads((weights / "selection.json").read_text())
    attempts = selection[DEFAULT]
    if bad in ("selected", "raw"):
        lock["models"][DEFAULT][bad] = "0" * 64
    elif bad == "selection_sha256":
        lock["selection_sha256"] = "0" * 64
    elif bad == "tie":
        lock["models"][DEFAULT]["calibration"] = attempts[1]["calibration"]
    elif bad == "grid":
        attempts.reverse()
    elif bad == "truncated":
        attempts.pop()
    elif bad == "early":
        attempts[0].update(successes=2, results=[_row(DEFAULT, seed, True) for seed in (100, 101)])
    else:
        attempts[1]["results"][0]["seed"] = 101
    write_json(weights / "selection.json", selection)
    if bad != "selection_sha256":
        lock["selection_sha256"] = checksum(weights / "selection.json")
    write_json(weights / "locked.json", lock)
    with pytest.raises(ValueError):
        scene_audit.audit(*small)


@pytest.mark.parametrize("bad", ["seeds", "overlap", "mujoco", "mean_scene", "model", "duplicate", "extra", "missing"])
def test_lock_pairing_and_coverage(small: tuple[Path, Path, Path], bad: str) -> None:
    _, results, baseline = small
    path = baseline / "locked.json"
    lock = json.loads(path.read_text())
    if bad == "seeds":
        lock["seeds"] = [200, 200]
    elif bad == "overlap":
        lock["seeds"] = [101, 102]
        other = json.loads((results / "locked.json").read_text())
        write_json(results / "locked.json", other | {"seeds": lock["seeds"]})
    elif bad == "mujoco":
        lock["mujoco"] = "4.0.0"
    elif bad == "mean_scene":
        lock["mean_scene"] = 1
    elif bad == "model":
        lock["models"][DEFAULT]["sha256"] = "0" * 64
    elif bad == "extra":
        write_json(results / "extra.json", {})
    elif bad == "missing":
        (results / f"{DEFAULT}.json").unlink()
    write_json(path, lock)
    if bad == "duplicate":
        path.write_text('{"mean_scene": false, ' + path.read_text()[1:])
    with pytest.raises(ValueError):
        scene_audit.audit(*small)


@pytest.mark.parametrize(
    "bad", ["seed", "profile", "capped", "timeout", "physical", "mean_scene", "model", "count", "rmse"]
)
def test_invalid_trials_and_summaries(small: tuple[Path, Path, Path], bad: str) -> None:
    path = small[1] / f"{DEFAULT}.json"
    report = json.loads(path.read_text())
    first, last = report["results"]
    if bad == "seed":
        first["seed"] = last["seed"]
    elif bad == "profile":
        last["task_id"] = DEFAULT.replace("UAQuad", "FAHexa")
    elif bad == "capped":
        last.update(steps=12, timeout=False)
    elif bad == "timeout":
        last["steps"] = 12
    elif bad == "physical":
        first["plunger_m"] = 0.001
    elif bad == "mean_scene":
        report["mean_scene"] = True
    elif bad == "model":
        report["model"]["sha256"] = "0" * 64
    elif bad == "count":
        report["summary"]["successes"] = 2
    else:
        report["summary"]["tracking_rmse_m"] = 0.0
    write_json(path, report)
    with pytest.raises(ValueError):
        scene_audit.audit(*small)
