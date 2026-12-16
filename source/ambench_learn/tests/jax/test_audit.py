# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pytest
from ambench_jax.__main__ import DEFAULT
from ambench_jax_learn.audit import audit, main
from ambench_jax_learn.select import checksum, summary, write_json


def trial(seed: int, success: bool) -> dict:
    return dict(
        task_id=DEFAULT,
        seed=seed,
        steps=5 if success else 2400,
        success=success,
        timeout=not success,
        subtasks={},
        tracking_rmse_m=0.025,
        plunger_m=0.004 if success else 0.00399,
    )


def make_run(root: Path, *, record: bool = False, smoke: bool = False) -> None:
    policy = {"policy": "dp", "dim": 8}
    fingerprint = "c" * 64
    np.savez(root / "selected.npz", step=20, fingerprint=fingerprint, config=json.dumps(policy))
    protocol = dict(
        task_id=DEFAULT,
        selection_seeds=[101],
        final_seeds=[201, 202],
        policy_seed=42,
        research_state=False,
        size=64,
        substeps=2,
        steps=5 if smoke else None,
        smoke_only=smoke,
        ranking=["-successes", "validation_loss", "-step", "sha256"],
    )
    if record:
        protocol.update(final_video=["scene"], video_size=32)
    rows = [trial(101, True)]
    candidate = dict(
        path="c1",
        step=10,
        sha256="a" * 64,
        fingerprint=fingerprint,
        config=policy,
        validation_loss=0.2,
        summary=summary(rows),
        results=rows,
    )
    selected = {**candidate, "path": "c2", "step": 20, "sha256": checksum(root / "selected.npz")}
    write_json(root / "selection.json", dict(protocol=protocol, candidates=[candidate, selected]))
    lock = dict(
        protocol=protocol,
        selection_sha256=checksum(root / "selection.json"),
        selected={k: v for k, v in selected.items() if k != "results"},
    )
    write_json(root / "locked.json", lock)
    final = [trial(201, True), trial(202, False)]
    if smoke:
        final[1].update(steps=5, timeout=False)
    write_json(
        root / "results.json",
        dict(**lock, lock_sha256=checksum(root / "locked.json"), results=final, summary=summary(final)),
    )


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_old_protocol_with_reference(tmp_path: Path) -> None:
    make_run(tmp_path)
    report = audit(tmp_path)
    assert report["selected_step"] == 20
    assert report["videos"]["files"] == 0
    final = load(tmp_path / "results.json")
    reference = tmp_path / "reference.json"
    config = dict(task=DEFAULT, policy_seed=42, research_state=False, size=64, substeps=2, steps=None, video=[])
    write_json(
        reference,
        dict(
            config=config,
            summary=dict(trials=2, successes=1, timeouts=1, sha256=final["selected"]["sha256"]),
            results=list(reversed(final["results"])),
        ),
    )
    assert audit(tmp_path, reference)["reference_sha256"] == checksum(reference)
    explicit = load(reference)
    explicit["config"].update(robot_meshes=None, research_visuals=False, visual_randomization=False, saturation=False)
    write_json(reference, explicit)
    assert audit(tmp_path, reference)["summary"] == final["summary"]
    for key in ("robot_meshes", "research_visuals", "visual_randomization", "saturation"):
        changed = load(reference)
        changed["config"][key] = "outputs/meshes" if key == "robot_meshes" else True
        bad = tmp_path / "bad.json"
        write_json(bad, changed)
        with pytest.raises(ValueError, match=key):
            audit(tmp_path, bad)
    for key, value in (("steps", 6), ("seed", 204), ("plunger_m", 0.006), ("tracking_rmse_m", 0.001)):
        changed = load(reference)
        changed["results"][1][key] = value
        bad = tmp_path / "bad.json"
        write_json(bad, changed)
        with pytest.raises(ValueError):
            audit(tmp_path, bad)
    with pytest.raises(ValueError, match="results.json"):
        audit(tmp_path, results_sha256="d" * 64)
    main(["--input", str(tmp_path), "--require-success", "1"])
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(tmp_path), "--require-success"])
    assert exc.value.code == 1


@pytest.mark.parametrize("name", ["selection.json", "locked.json", "selected.npz"])
def test_stale_hashes(tmp_path: Path, name: str) -> None:
    make_run(tmp_path)
    with (tmp_path / name).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        audit(tmp_path)


@pytest.mark.parametrize(
    "error",
    [
        "rank",
        "candidate_seed",
        "candidate_summary",
        "overlap",
        "lock",
        "result_seed",
        "summary",
        "physical",
        "capped",
        "nan",
        "checkpoint",
    ],
)
def test_semantic_checks_even_after_rehashing(tmp_path: Path, error: str) -> None:
    make_run(tmp_path)
    selection = load(tmp_path / "selection.json")
    lock = load(tmp_path / "locked.json")
    result = load(tmp_path / "results.json")
    first = selection["candidates"][0]
    if error == "rank":
        first["validation_loss"] = 0.01
    elif error == "candidate_seed":
        first["results"][0]["seed"] += 1
    elif error == "candidate_summary":
        first["summary"]["successes"] = 0
    elif error == "overlap":
        for r in (selection, lock, result):
            r["protocol"]["final_seeds"] = [101, 102]
    elif error == "lock":
        result["protocol"]["substeps"] = 1
    elif error == "result_seed":
        result["results"][0]["seed"] = 202
    elif error == "summary":
        result["summary"]["mean_tracking_rmse_m"] += 0.01
    elif error == "physical":
        result["results"][0]["plunger_m"] = 0.0039999
    elif error == "capped":
        result["results"][1]["timeout"] = False
    elif error == "nan":
        result["results"][0]["tracking_rmse_m"] = float("nan")
    else:
        for row in (*selection["candidates"], lock["selected"], result["selected"]):
            row["fingerprint"] = "f" * 64
    write_json(tmp_path / "selection.json", selection)
    lock["selection_sha256"] = result["selection_sha256"] = checksum(tmp_path / "selection.json")
    write_json(tmp_path / "locked.json", lock)
    result["lock_sha256"] = checksum(tmp_path / "locked.json")
    (tmp_path / "results.json").write_text(json.dumps(result))
    with pytest.raises(ValueError):
        audit(tmp_path)


def video(path: Path, *, frames: int = 2, fps: int = 30, size: int = 32, codec: str = "libx264") -> None:
    with av.open(str(path), "w") as writer:
        stream = writer.add_stream(codec, rate=fps)
        stream.codec_context.width = stream.codec_context.height = size
        stream.codec_context.pix_fmt = "yuv420p"
        for _ in range(frames):
            frame = av.VideoFrame.from_ndarray(np.zeros((size, size, 3), np.uint8), format="rgb24")
            writer.mux(stream.encode(frame))
        writer.mux(stream.encode())


def test_separately_recorded_reference(tmp_path: Path) -> None:
    make_run(tmp_path, smoke=True)
    final = load(tmp_path / "results.json")
    recording = tmp_path / "recording"
    recording.mkdir()
    ref = recording / "results.json"
    config = dict(
        task=DEFAULT, policy_seed=42, research_state=False, size=64, substeps=2, steps=5, video=["scene"], video_size=32
    )
    report = dict(
        config=config, summary=dict(final["summary"], sha256=final["selected"]["sha256"]), results=final["results"]
    )
    write_json(ref, report)
    with pytest.raises(ValueError, match="Missing"):
        audit(tmp_path, ref)
    for seed in (201, 202):
        video(recording / f"{DEFAULT}-{seed:08d}-scene.mp4")
    assert audit(tmp_path, ref)["videos"]["frames"] == 4
    config["wind"] = [2, 0, 0]
    write_json(ref, report)
    with pytest.raises(ValueError, match="wind"):
        audit(tmp_path, ref)


def test_video_and_smoke(tmp_path: Path) -> None:
    make_run(tmp_path, record=True, smoke=True)
    paths = [tmp_path / f"{DEFAULT}-{seed:08d}-scene.mp4" for seed in (201, 202)]
    video(paths[0])
    with pytest.raises(ValueError, match="Missing"):
        audit(tmp_path)
    video(paths[1])
    report = audit(tmp_path)
    assert report["summary"]["capped"] == 1 and report["smoke_only"]
    assert report["videos"] == dict(files=2, frames=4, size=32, fps=30, codec="h264")
    for options in (dict(frames=1), dict(size=16), dict(fps=25), dict(codec="mpeg4")):
        video(paths[1], **options)
        with pytest.raises(ValueError):
            audit(tmp_path)
