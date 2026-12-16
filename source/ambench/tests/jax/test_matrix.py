# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Validate provenance, coverage and physical outcomes across native evaluation shards."""

import hashlib
import json
import sys
from pathlib import Path

import pytest
from ambench_jax.matrix import main, merge_reports

_BUTTON = "PressButton-Am-UAQuad-Abs-PID-Direct-v0"
_LEVER = "PullLever-Am-UAHexa-Abs-PID-Direct-v0"


def _button(seed: int, success: bool = True) -> dict:
    return dict(
        task_id=_BUTTON,
        seed=seed,
        steps=1100 if success else 2400,
        success=success,
        timeout=not success,
        tracking_rmse_m=0.03,
        plunger_m=0.004 if success else 0.001,
        subtasks={},
    )


def _save(path: Path, rows: list[dict], **options) -> Path:
    config = {"command": "eval", "task": _BUTTON, "seed": 42, "episodes": 2, "steps": None, **options}
    summary = dict(
        trials=len(rows), successes=sum(r["success"] for r in rows), timeouts=sum(r["timeout"] for r in rows)
    )
    path.write_text(json.dumps(dict(config=config, summary=summary, results=rows)))
    return path


def test_partial_profiles_retain_successes_and_timeouts(tmp_path: Path) -> None:
    lever = dict(
        task_id=_LEVER,
        seed=42,
        steps=2400,
        success=False,
        timeout=True,
        tracking_rmse_m=0.08,
        subtasks={"lever_engaged": True, "lever_pulled": False},
    )
    part = _save(tmp_path / "first.json", [lever, _button(42)], command="matrix")
    last = _save(tmp_path / "second.json", [_button(43, False)], seed=43, episodes=1)
    report = merge_reports([part, last])
    assert report["summary"]["profiles"] == 2
    assert report["summary"]["trials"] == 3
    assert report["summary"]["timeouts"] == 2
    assert report["summary"]["success_rate"] == pytest.approx(1 / 3)
    assert report["families"]["PullLever"]["successes"] == 0
    assert report["families"]["PressButton"]["success_rate"] == 0.5
    assert report["seeds"]["42"]["trials"] == 2
    assert report["seeds"]["43"]["trials"] == 1
    assert report["sources"][0]["sha256"] == hashlib.sha256(part.read_bytes()).hexdigest()
    assert [r["source_index"] for r in report["results"]] == [0, 0, 1]
    assert [r["outcome"] for r in report["results"]] == ["timeout", "success", "timeout"]
    assert report["results"][0]["subtasks"] == lever["subtasks"]


def test_cap_is_neither_success_nor_timeout(tmp_path: Path) -> None:
    cap = dict(_button(42, False), steps=8, timeout=False)
    path = _save(tmp_path / "probe.json", [cap], steps=8)
    summary = merge_reports([path])["summary"]
    assert summary["timeouts"] == summary["successes"] == 0
    assert summary["capped"] == 1 and summary["success_rate"] is None
    _save(path, [dict(cap, success=True)], steps=8)
    with pytest.raises(ValueError, match="plunger"):
        merge_reports([path])
    _save(path, [dict(cap, timeout=True)], steps=8)
    with pytest.raises(ValueError, match="Timeout"):
        merge_reports([path])


@pytest.mark.parametrize(
    "bad",
    (
        {"seed": 44},
        {"task_id": _LEVER},
        {"task_id": "missing"},
        {"success": 1},
        {"timeout": True},
        {"steps": 0},
        {"steps": 2401},
        {"tracking_rmse_m": float("nan")},
        {"success": False, "plunger_m": 0.0},
    ),
)
def test_reject_inconsistent_trial(tmp_path: Path, bad: dict) -> None:
    path = _save(tmp_path / "report.json", [dict(_button(42), **bad)])
    with pytest.raises(ValueError):
        merge_reports([path])


def test_no_silent_deduplication(tmp_path: Path) -> None:
    a = _save(tmp_path / "a.json", [_button(42)])
    b = _save(tmp_path / "b.json", [_button(42, False)])
    for paths in ([a, a], [a, b], [_save(tmp_path / "c.json", [_button(42), _button(42)])]):
        with pytest.raises(ValueError, match="Duplicate"):
            merge_reports(paths)


def test_reject_different_physics_checkpoints_and_false_totals(tmp_path: Path) -> None:
    a = _save(tmp_path / "a.json", [_button(42)], saturation=True)
    b = _save(tmp_path / "b.json", [_button(43)], saturation=False)
    with pytest.raises(ValueError, match="Incompatible"):
        merge_reports([a, b])
    data = json.loads(b.read_text())
    data["config"]["saturation"] = True
    data["summary"]["sha256"] = "b" * 64
    b.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Incompatible"):
        merge_reports([a, b])
    data["summary"]["successes"] = 0
    b.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="summary"):
        merge_reports([b])


def test_cli_completeness_and_no_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _save(tmp_path / "input.json", [_button(42, False)])
    output = tmp_path / "combined.json"
    argv = [
        "matrix",
        str(path),
        "--output",
        str(output),
        "--expect-count",
        "1",
        "--expect-families",
        "1",
        "--require-success",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert main() == 1
    saved = output.read_bytes()
    assert json.loads(saved)["summary"]["timeouts"] == 1
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert output.read_bytes() == saved
