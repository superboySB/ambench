# SPDX-License-Identifier: Apache-2.0
"""Paired high-level motion comparisons and independent final evaluation."""

import json
from pathlib import Path

import pytest
from ambench_jax.__main__ import DEFAULT
from ambench_jax_learn.motion_study import main, rank, verify
from ambench_jax_learn.select import checksum, write_json

_STRESS = dict(drag=True, observation_noise=0.002, saturation=True, visual_randomization=True)


def batch(
    root: Path,
    name: str,
    motion: str,
    seed: int = 10,
    outcomes: tuple[bool, ...] = (True, True),
    error: float = 0.02,
    steps: int = 1000,
    **options,
) -> Path:
    folder = root / name
    folder.mkdir()
    config = dict(
        command="eval",
        task=DEFAULT,
        steps=None,
        seed=seed,
        episodes=len(outcomes),
        size=384,
        substeps=2,
        policy_seed=42,
        drag=False,
        saturation=False,
        visual_randomization=False,
        wall_effect=False,
        ground_effect=False,
        observation_noise=0.0,
        motion=str(root / motion),
        detector=str(root / "detector"),
        low_level=str(root / "servo"),
    )
    config.update(options)
    summary = dict(trials=len(outcomes), successes=sum(outcomes), timeouts=len(outcomes) - sum(outcomes))
    for key in ("motion", "low_level", "detector"):
        model = Path(config[key])
        if not model.exists():
            model.write_bytes(model.name.encode())
        summary["sha256" if key == "motion" else key + "_sha256"] = checksum(model)
    rows = [
        dict(
            task_id=DEFAULT,
            seed=seed + i,
            success=success,
            timeout=not success,
            steps=steps if success else 2400,
            subtasks={},
            tracking_rmse_m=error,
            plunger_m=0.004 if success else 0.0039,
        )
        for i, success in enumerate(outcomes)
    ]
    write_json(folder / "results.json", dict(config=config, summary=summary, results=rows))
    return folder


def test_rank_all_attempts_and_partition_independence(tmp_path: Path) -> None:
    root = tmp_path
    candidates = {
        "fast": [batch(root, "part2", "a", seed=11, outcomes=(True,)), batch(root, "part1", "a", outcomes=(True,))],
        "slow": [batch(root, "slow", "b", steps=1100)],
        "error": [batch(root, "err", "c", error=0.1, steps=900)],
        "failed": [batch(root, "miss", "d", error=0.001, outcomes=(True, False))],
    }
    lock = rank(candidates)
    assert [item["name"] for item in lock["candidates"]] == ["fast", "slow", "error", "failed"]
    assert lock["candidates"][-1]["summary"]["mean_steps"] == 1700
    assert lock["selected"]["hashes"]["motion"] == checksum(root / "a")
    assert lock == rank({k: v[::-1] for k, v in reversed(candidates.items())})


def test_cli_paired_conditions_and_independent_verification(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    study, output = tmp_path / "study", tmp_path / "verified"
    args = ["rank", "--out", str(study)]
    for name, error in (("act", 0.05), ("dp", 0.04)):
        for i, options in enumerate(({}, _STRESS)):
            folder = batch(tmp_path, name + str(i), name, error=error, **options)
            args.extend(["--candidate", f"{name}={folder}"])
    main(args)
    message = json.loads(capsys.readouterr().out)
    assert message["selected"] == "dp"
    assert message["lock_sha256"] == checksum(study / "locked.json")
    plain = batch(tmp_path, "plain", "dp", seed=98, video=["scene"], video_size=128)
    stress = batch(tmp_path, "stress", "dp", seed=98, outcomes=(False, True), **_STRESS)
    main(
        [
            "verify",
            "--study",
            str(study),
            "--lock-sha256",
            message["lock_sha256"],
            "--final",
            str(stress),
            "--final",
            str(plain / "results.json"),
            "--out",
            str(output),
        ]
    )
    result = json.loads((output / "results.json").read_text())
    assert result["summary"]["successes"] == 3 and result["summary"]["trials"] == 4
    assert len(result["conditions"]) == 2
    assert result["lock_sha256"] == message["lock_sha256"]
    with pytest.raises(SystemExit):
        main(args)
    assert checksum(study / "locked.json") == message["lock_sha256"]
    with pytest.raises(ValueError, match="conditions"):
        verify(study, [plain])
    with pytest.raises(ValueError, match="overlap"):
        verify(study, [plain, tmp_path / "dp1"])
    with pytest.raises(ValueError, match="SHA-256"):
        verify(study, [plain, stress], "0" * 64)


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"seed": 11}, "Unpaired"),
        ({"policy_seed": 99}, "Unpaired"),
        ({"observation_noise": 0.002}, "Unpaired"),
        ({"command": "matrix"}, "uncapped"),
        ({"hold": True}, "only --motion"),
        ({"saturation": 1}, "saturation"),
        ({"detector": "mask2"}, "same detector"),
        ({"low_level": "servo2"}, "same low_level"),
    ],
)
def test_rank_rejects_unpaired_inputs(tmp_path: Path, changes: dict, problem: str) -> None:
    options = {k: str(tmp_path / v) if k in ("detector", "low_level") else v for k, v in changes.items()}
    a = batch(tmp_path, "first", "a")
    b = batch(tmp_path, "second", "b", **options)
    with pytest.raises(ValueError, match=problem):
        rank({"a": [a], "b": [b]})


@pytest.mark.parametrize("field", ["missing", "repeated", "outcome", "cap", "summary", "hash", "file"])
def test_rank_rejects_inconsistent_reports(tmp_path: Path, field: str) -> None:
    a = batch(tmp_path, "first", "a")
    b = batch(tmp_path, "second", "b")
    path = b / "results.json"
    data = json.loads(path.read_text())
    if field == "missing":
        data["config"]["episodes"] = 3
    elif field == "repeated":
        data["results"][1]["seed"] = 10
    elif field == "outcome":
        data["results"][1]["plunger_m"] = 0.0
    elif field == "cap":
        data["config"]["steps"] = 1000
    elif field == "summary":
        data["summary"]["successes"] = 0
    elif field == "hash":
        data["summary"]["sha256"] = "a" * 64
    else:
        (tmp_path / "b").write_bytes(b"changed")
    write_json(path, data)
    with pytest.raises(ValueError):
        rank({"a": [a], "b": [b]})


def test_no_duplicate_or_mixed_weights(tmp_path: Path) -> None:
    a = batch(tmp_path, "first", "a")
    b = batch(tmp_path, "second", "b")
    with pytest.raises(ValueError, match="Duplicate motion"):
        rank({"a": [a], "alias": [a]})
    with pytest.raises(ValueError, match="Duplicate trial"):
        rank({"a": [a, a], "b": [b]})
    with pytest.raises(ValueError, match="Mixed model"):
        rank({"a": [a, batch(tmp_path, "third", "b", seed=12)], "b": [b]})


def test_recompute_lock_and_check_final_identity(tmp_path: Path) -> None:
    a = batch(tmp_path, "first", "a")
    b = batch(tmp_path, "second", "b", error=0.04)
    lock = rank({"a": [a], "b": [b]})
    path = tmp_path / "locked.json"
    write_json(path, lock)
    wrong = batch(tmp_path, "wrong", "b", seed=20)
    with pytest.raises(ValueError, match="Final model"):
        verify(tmp_path, [wrong])
    final = batch(tmp_path, "final", "a", seed=20)
    write_json(path, {**lock, "selected": lock["candidates"][1]})
    with pytest.raises(ValueError, match="ranking changed"):
        verify(tmp_path, [final])
    write_json(path, lock)
    with (b / "results.json").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="ranking changed"):
        verify(tmp_path, [final])
