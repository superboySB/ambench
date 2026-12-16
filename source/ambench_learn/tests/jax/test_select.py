# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ambench_jax_learn import select


def snapshot(root: Path, step: int, run: str = "same") -> Path:
    path = root / f"step-{step}.npz"
    np.savez(path, config=json.dumps(dict(policy="act")), step=step, fingerprint=run)
    return path


def test_inventory_and_seeds(tmp_path: Path) -> None:
    first = snapshot(tmp_path, 1)
    with pytest.raises(ValueError, match="eight"):
        select.inventory(tmp_path, None, True)
    with pytest.raises(ValueError, match="Duplicate"):
        select.inventory(tmp_path, [first, first], False)
    snapshot(tmp_path, 2, "other")
    with pytest.raises(ValueError, match="same training run"):
        select.inventory(tmp_path, None, False)
    with pytest.raises(SystemExit):
        select.main(["--run", str(tmp_path), "--out", str(tmp_path / "out"), "--final-seed", "23010"])
    assert not (tmp_path / "out").exists()


def test_paired_trials_then_locked_final(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    metrics = []
    for step in range(1, 9):
        snapshot(tmp_path, step)
        metrics.append(json.dumps(dict(step=step, validation_loss=0.1 if step in (1, 2, 5) else 0.5)))
    (tmp_path / "metrics.jsonl").write_text("\n".join(metrics))
    calls = []

    def load(path, seed):
        with np.load(path) as file:
            return SimpleNamespace(params=None, stats=None, step=int(file["step"]))

    def evaluate(env, player, args, seed):
        step = player.policy.step
        calls.append((step, seed))
        assert player.size == 64
        if seed >= 33001:
            assert args.video == ["base", "scene", "ee"] and args.size == 64 and args.video_size == 192
            lock = json.loads((out / "locked.json").read_text())
            assert lock["selected"]["step"] == step == 2
            assert lock["selected"]["sha256"] == select.checksum(out / "selected.npz")
        else:
            assert not args.video
            assert not (out / "locked.json").exists()
        return dict(success=step != 5, timeout=step == 5, tracking_rmse_m=0.003)

    monkeypatch.setattr(select, "Policy", load)
    monkeypatch.setattr(select, "evaluate", evaluate)
    select.main(
        [
            "--run",
            str(tmp_path),
            "--out",
            str(out),
            "--require-eight",
            "--size",
            "64",
            "--final-video",
            "base",
            "scene",
            "ee",
        ]
    )
    assert calls[:80] == [(step, seed) for step in range(1, 9) for seed in range(23001, 23011)]
    assert calls[80:] == [(2, seed) for seed in range(33001, 33031)]
    result = json.loads((out / "results.json").read_text())
    assert result["summary"]["successes"] == 30
    assert result["lock_sha256"] == select.checksum(out / "locked.json")
    assert result["selection_sha256"] == select.checksum(out / "selection.json")
