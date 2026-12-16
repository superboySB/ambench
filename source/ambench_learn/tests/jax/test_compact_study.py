# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the INTACT release rule and its independent evaluation."""

import json
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np
import pytest
from ambench_jax.__main__ import DEFAULT
from ambench_jax_learn.compact_study import main, parameter_counts, rank, verify
from ambench_jax_learn.intact import Intact, IntactConfig
from ambench_jax_learn.select import checksum, write_json
from flax.traverse_util import flatten_dict


def checkpoint(hidden: int) -> dict:
    cfg = IntactConfig(hidden=hidden)
    x = jax.ShapeDtypeStruct((1, 4), np.float32)
    tree = jax.eval_shape(Intact(cfg).init, jax.random.PRNGKey(0), x, x, x, np.zeros(1, np.int32))
    tensors = flatten_dict(tree["params"], sep="/")
    return dict(
        policy="intact-v1",
        task=DEFAULT,
        duration=1000,
        step=12,
        terminal_frames=0,
        mean=np.zeros(4),
        scale=np.ones(4),
        center=np.zeros(4),
        std=np.ones(4),
        training_params=cfg.training_params,
        inference_params=cfg.inference_params,
        config=json.dumps(asdict(cfg)),
        **{"w/" + key: np.zeros(v.shape, v.dtype) for key, v in tensors.items()},
    )


def batch(
    root: Path,
    name: str,
    hidden: int,
    error: float,
    *,
    seed: int = 10,
    stress: bool = False,
    success: bool = True,
    steps: int = 1000,
) -> Path:
    out = root / f"{name}-{seed}-{stress}"
    out.mkdir()
    motion = root / f"{name}.npz"
    if not motion.exists():
        np.savez(motion, label=name, **checkpoint(hidden))
    config = dict(
        command="eval",
        task=DEFAULT,
        steps=None,
        seed=seed,
        episodes=1,
        policy_seed=42,
        size=384,
        substeps=2,
        wall_effect=False,
        ground_effect=False,
        drag=stress,
        visual_randomization=stress,
        observation_noise=0.002 if stress else 0.0,
        saturation=stress,
        motion=str(motion),
    )
    summary = dict(trials=1, successes=int(success), timeouts=int(not success), sha256=checksum(motion))
    for role in ("low_level", "detector"):
        path = root / role
        path.write_bytes(role.encode())
        config[role] = str(path)
        summary[f"{role}_sha256"] = checksum(path)
    row = dict(
        task_id=DEFAULT,
        seed=seed,
        success=success,
        timeout=not success,
        steps=steps if success else 2400,
        tracking_rmse_m=error,
        subtasks={},
        plunger_m=0.004 if success else 0.0039,
    )
    write_json(out / "results.json", dict(config=config, summary=summary, results=[row]))
    return out


def test_absolute_threshold_inclusive_and_size_precedes_error(tmp_path: Path) -> None:
    entries = {
        "accurate": [batch(tmp_path, "accurate", 32, 0.009)],
        "compact": [batch(tmp_path, "compact", 6, 0.0155)],
        "excessive": [batch(tmp_path, "excessive", 5, 0.015501)],
        "timeout": [batch(tmp_path, "timeout", 3, 0.002, success=False)],
    }
    result = rank(entries)
    assert result["shortlist"] == ["compact", "accurate"]
    assert not result["ranking"]["used_fallback"]
    assert result["selected"]["deployment_params"] == IntactConfig(hidden=6).inference_params
    assert result["selected"]["training_params"] == IntactConfig(hidden=6).training_params
    assert result == rank(dict(reversed(entries.items())))


def test_relative_fallback_uses_only_max_success_models(tmp_path: Path) -> None:
    result = rank(
        {
            "fast": [batch(tmp_path, "fast", 9, 0.02)],
            "edge": [batch(tmp_path, "edge", 6, 0.021)],
            "outside": [batch(tmp_path, "outside", 4, 0.021001)],
            "failed": [batch(tmp_path, "failed", 3, 0.001, success=False)],
        }
    )
    assert result["ranking"]["used_fallback"]
    assert result["ranking"]["rmse_limit_m"] == pytest.approx(0.021)
    assert result["shortlist"] == ["edge", "fast"]
    assert result["selected"]["name"] == "edge"


def test_ties_use_error_then_steps_then_motion_hash(tmp_path: Path) -> None:
    result = rank(
        {
            "high": [batch(tmp_path, "high", 5, 0.015, steps=500)],
            "long": [batch(tmp_path, "long", 5, 0.014, steps=1200)],
            "a": [batch(tmp_path, "a", 5, 0.014)],
            "b": [batch(tmp_path, "b", 5, 0.014)],
        }
    )
    tied = sorted(("a", "b"), key=lambda n: checksum(tmp_path / f"{n}.npz"))
    assert result["shortlist"] == [*tied, "long", "high"]


@pytest.mark.parametrize(
    "change",
    [
        {"policy": "act"},
        {"policy": ["intact-v1"]},
        {"training_params": 39_109},
        {"training_params": 7},
        {"training_params": 400},
        {"inference_params": 1},
        {"training_params": 12.0},
        {"training_params": True},
        {"w/encoder/bias": np.array([np.nan, 1.0], np.float32)},
        {"w/kernel": np.empty(0)},
        {"w/kernel": np.array(["bad"])},
    ],
)
def test_validate_deployment_arrays_and_training_budget(tmp_path: Path, change: dict) -> None:
    model = tmp_path / "release.npz"
    np.savez(model, **(checkpoint(6) | change))
    with pytest.raises(ValueError):
        parameter_counts(model, checksum(model))


def test_parameter_budget_includes_predictor_but_deployment_excludes_metadata(tmp_path: Path) -> None:
    model = tmp_path / "model.npz"
    data = checkpoint(6)
    np.savez(model, **{k: v for k, v in data.items() if not k.startswith("w/")})
    with pytest.raises(ValueError):
        parameter_counts(model, checksum(model))
    np.savez(model, unrelated=np.ones(20), **data)
    assert parameter_counts(model, checksum(model)) == (data["inference_params"], data["training_params"])
    with pytest.raises(ValueError, match="SHA-256"):
        parameter_counts(model, "0" * 64)


def test_cli_locks_smaller_model_and_checks_every_condition(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    study, out = tmp_path / "study", tmp_path / "verified"
    args = ["rank", "--out", str(study)]
    for name, size, error in (("small", 4, 0.015), ("large", 8, 0.009)):
        for stress in (False, True):
            folder = batch(tmp_path, name, size, error, stress=stress)
            args.extend(["--candidate", f"{name}={folder}"])
    main(args)
    printed = json.loads(capsys.readouterr().out)
    cfg = IntactConfig(hidden=4)
    assert printed["selected"] == "small" and printed["deployment_params"] == cfg.inference_params
    digest = printed["lock_sha256"]
    assert checksum(study / "locked.json") == digest
    final = [batch(tmp_path, "small", 4, 0.02, seed=30, stress=s, success=not s) for s in (False, True)]
    check = ["verify", "--study", str(study), "--out", str(out), "--lock-sha256", digest]
    for path in final:
        check.extend(["--final", str(path)])
    main(check)
    report = json.loads((out / "results.json").read_text())
    assert report["lock_sha256"] == digest
    assert report["summary"]["trials"] == 2 and report["summary"]["successes"] == 1
    assert report["shortlist"] == ["small", "large"]
    assert report["deployment_params"] == cfg.inference_params and report["training_params"] == cfg.training_params
    with pytest.raises(ValueError, match="SHA-256"):
        verify(study, final, "0" * 64)
    with pytest.raises(ValueError, match="conditions"):
        verify(study, final[:1], digest)
    with pytest.raises(ValueError, match="overlap"):
        verify(study, [final[0], tmp_path / "small-10-True"], digest)
    wrong = [batch(tmp_path, "large", 8, 0.01, seed=30, stress=s) for s in (False, True)]
    with pytest.raises(ValueError, match="model"):
        verify(study, wrong, digest)
    with pytest.raises(SystemExit):
        main(args)
    lock = json.loads((study / "locked.json").read_text())
    lock["shortlist"].reverse()
    write_json(study / "locked.json", lock)
    with pytest.raises(ValueError, match="ranking changed"):
        verify(study, final, checksum(study / "locked.json"))


def test_reject_unpaired_or_changed_reports(tmp_path: Path) -> None:
    first = batch(tmp_path, "small", 4, 0.013)
    second = batch(tmp_path, "large", 6, 0.011, seed=11)
    with pytest.raises(ValueError, match="Unpaired"):
        rank({"small": [first], "large": [second]})
    (tmp_path / "small.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        rank({"small": [first], "large": [second]})
