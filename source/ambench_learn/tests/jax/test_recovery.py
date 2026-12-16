# SPDX-License-Identifier: Apache-2.0
"""Recover only complete episodes with independent successful outcomes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from ambench_jax_learn import recovery
from ambench_jax_learn.canonical import V3_PATH, export, read, sha256, validate, write_json
from ambench_jax_learn.data import CAMERA


def selection(source: Path, *indices: int) -> Path:
    entries = [{"episode_index": i, "data_file": V3_PATH.format(chunk_index=0, file_index=i)} for i in indices]
    path = source.parent / "selected.json"
    write_json(path, {"source_root": "original/lerobot", "episodes": entries})
    return path


@pytest.fixture
def source(tmp_path: Path) -> Path:
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    for index in range(4):
        n = 3 + index
        state = np.zeros((n, 8), np.float32)
        state[:, 0] = index
        state[:, 3] = 1
        rgb = np.random.default_rng(index).integers(256, size=(n, 8, 8, 3), dtype=np.uint8)
        np.savez(
            recordings / f"{index}.npz",
            task_id="PressButton-Am-UAQuad-Abs-PID-Direct-v0",
            seed=index + 40,
            success=index != 1,
            state=state,
            action=state.copy(),
            fps=120,
            rgb=rgb,
            base_rgb=rgb[:, :, ::-1],
            residual=state[:, :3],
            options=json.dumps({"substeps": 2}),
        )
    source = tmp_path / "original"
    export([recordings], source, "press the button", False)
    return source


def test_recovery_skips_damaged_metadata_and_unselected_data(source: Path) -> None:
    chosen = selection(source, 0, 2)
    expected = list(read(source))[::2]
    data = source / "lerobot"
    (data / "meta/episodes/chunk-000/file-000.parquet").write_bytes(b"unfinished")
    (data / "meta/stats.json").write_bytes(b"unfinished")
    (data / "data/chunk-000/file-003.parquet").write_bytes(b"PAR1unfinished")
    before = recovery.file_hashes(source)
    out = source.parent / "recovered"
    recovery.main(["--selection-json", str(chosen), "--output-root", str(out / "lerobot"), "--repo-id", "am/press"])
    assert recovery.file_hashes(source) == before
    assert validate(out) == {"episodes": 2, "frames": 8, "fps": 120, "successes": 2}
    for item, recovered in zip(expected, read(out), strict=True):
        assert item.seed == recovered.seed
        assert item.source == recovered.source
        assert item.options == recovered.options
        for key in ("state", "action", "residual", "rgb", "base_rgb"):
            np.testing.assert_array_equal(getattr(item, key), getattr(recovered, key))
    report = json.loads((out / "recovery_report.json").read_text())
    assert report["selected_source_episode_indices"] == [0, 2]
    assert report["source_bytes_unchanged"]
    assert report["episode_mapping"][1]["source_seed"] == 42
    assert report["selection_sha256"] == sha256(chosen)
    assert report["output_files_sha256"] == recovery.file_hashes(out / "lerobot")
    stats = json.loads((out / "lerobot/meta/stats.json").read_text())
    assert stats["action"]["mean"][0] == pytest.approx(1.25)
    assert stats["action"]["max"][0] == 2
    assert stats["index"]["max"] == [7]
    assert stats["episode_index"]["max"] == [1]
    assert stats[CAMERA]["count"] == [8]
    with pytest.raises(FileExistsError):
        recovery.recover(chosen, out)


def test_multiple_episodes_in_one_shard(source: Path) -> None:
    chosen = selection(source, 0, 2)
    manifest = json.loads(chosen.read_text())
    root = source / "lerobot"
    paths = [root / e["data_file"] for e in manifest["episodes"]]
    table = pa.concat_tables([pq.read_table(p) for p in paths])
    (source / "checksums.json").unlink()
    pq.write_table(table, paths[0])
    for entry in manifest["episodes"]:
        entry["data_file"] = paths[0].relative_to(root).as_posix()
        entry["data_sha256"] = sha256(paths[0])
    manifest["source_root"] = str(source)
    write_json(chosen, manifest)
    out = source.parent / "recovered"
    assert recovery.recover(chosen, out)["frames"] == 8
    assert [e.seed for e in read(out)] == [40, 42]


@pytest.mark.parametrize("indices", [(), (True,), (0, 0), (2, 0), (-1,), (1,), (6,)])
def test_invalid_selection(source: Path, indices: tuple[int, ...]) -> None:
    chosen = selection(source, *indices)
    out = source.parent / "new"
    with pytest.raises(ValueError):
        recovery.recover(chosen, out)
    assert not out.exists()


@pytest.mark.parametrize(
    "path", ["../lerobot/data/chunk-000/file-000.parquet", "data/../meta/tasks.parquet", "/bad.parquet"]
)
def test_unsafe_input_path(source: Path, path: str) -> None:
    chosen = selection(source, 0)
    manifest = json.loads(chosen.read_text())
    manifest["episodes"][0]["data_file"] = path
    write_json(chosen, manifest)
    with pytest.raises(ValueError, match="data_file"):
        recovery.recover(chosen, source.parent / "new")


def test_nested_or_linked_output(source: Path) -> None:
    chosen = selection(source, 0)
    alias = source.parent / "alias"
    alias.symlink_to(source / "lerobot", target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        recovery.recover(chosen, alias / "inside")
    with pytest.raises(FileExistsError):
        recovery.recover(chosen, source / "lerobot")
    (source / "lerobot/data/bad.parquet").symlink_to(source / "episode_outcomes.json")
    with pytest.raises(ValueError, match="regular files"):
        recovery.recover(chosen, source.parent / "new")


def test_selection_and_source_checksums(source: Path) -> None:
    chosen = selection(source, 0)
    manifest = json.loads(chosen.read_text())
    manifest["episodes"][0]["sha256"] = "0" * 64
    write_json(chosen, manifest)
    out = source.parent / "new"
    with pytest.raises(ValueError, match="SHA-256"):
        recovery.recover(chosen, out)
    chosen = selection(source, 0)
    outcomes = source / "episode_outcomes.json"
    outcomes.write_bytes(outcomes.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum"):
        recovery.recover(chosen, out)
    assert not out.exists()


@pytest.mark.parametrize(
    "feature", ["frame_index", "index", "timestamp", "task_index", "episode_index", "action", CAMERA]
)
def test_bad_frame_or_payload(source: Path, feature: str) -> None:
    chosen = selection(source, 0, 2)
    out = source.parent / "new"
    (source / "checksums.json").unlink()
    shard = source / "lerobot/data/chunk-000/file-002.parquet"
    table = pq.read_table(shard)
    rows = table.to_pylist()
    if feature == "action":
        rows[1]["action"][1] = float("nan")
    elif feature == CAMERA:
        rows[1][CAMERA] = {"bytes": None, "path": "elsewhere.png"}
    else:
        rows[1][feature] += 1
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), shard)
    with pytest.raises(ValueError):
        recovery.recover(chosen, out)
    assert not out.exists()
    assert not list(out.parent.glob(".recovery-*"))


@pytest.mark.parametrize("error", ["short", "unterminated", "video", "wrong_rate", "step_count"])
def test_invalid_shard_and_session(source: Path, error: str) -> None:
    chosen = selection(source, 0)
    out = source.parent / "new"
    (source / "checksums.json").unlink()
    info = source / "lerobot/meta/info.json"
    path = source / "lerobot/data/chunk-000/file-000.parquet"
    if error == "short":
        path.write_bytes(path.read_bytes()[:-4])
    elif error == "unterminated":
        path.write_bytes(b"PAR1brokenPAR1")
    elif error == "step_count":
        outcomes = source / "episode_outcomes.json"
        rows = json.loads(outcomes.read_text())
        rows["episodes"][0]["step_count"] = 1
        write_json(outcomes, rows)
    else:
        data = json.loads(info.read_text())
        if error == "video":
            data["features"][CAMERA]["dtype"] = "video"
        else:
            data["fps"] = 20
        write_json(info, data)
    with pytest.raises(ValueError):
        recovery.recover(chosen, out)
    assert not out.exists()


def test_reject_change_during_recovery(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chosen = selection(source, 0)
    out = source.parent / "new"

    def concurrent_change(staged):
        result = validate(staged)
        (source / "lerobot/unselected.bin").write_bytes(b"changed")
        return result

    monkeypatch.setattr(recovery, "validate", concurrent_change)
    with pytest.raises(ValueError, match="changed"):
        recovery.recover(chosen, out)
    assert not out.exists()
    assert not list(out.parent.glob(".recovery-*"))


def test_global_offset_from_prior_outcomes(source: Path) -> None:
    chosen = selection(source, 2)
    (source / "checksums.json").unlink()
    shard = source / "lerobot/data/chunk-000/file-002.parquet"
    table = pq.read_table(shard)
    rows = table.to_pylist()
    for row in rows:
        row["index"] += 1
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), shard)
    with pytest.raises(ValueError, match="global index"):
        recovery.recover(chosen, source.parent / "new")


def test_state_only_and_unavailable_replay_seed(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    state = np.zeros((3, 8), np.float32)
    state[:, 3] = 1
    np.savez(
        inputs / "state.npz",
        task_id="PressButton-Am-UAQuad-Abs-PID-Direct-v0",
        seed=24,
        success=True,
        state=state,
        action=state,
        fps=120,
    )
    source = tmp_path / "original"
    export([inputs], source, "press the button", False)
    (source / "checksums.json").unlink()
    outcomes = source / "episode_outcomes.json"
    rows = json.loads(outcomes.read_text())
    del rows["episodes"][0]["seed"]
    rows["seed"] = 41
    write_json(outcomes, rows)
    chosen = selection(source, 0)
    out = tmp_path / "new"
    recovery.recover(chosen, out)
    episode = next(read(out))
    assert episode.seed == -1
    assert episode.rgb is None
    assert episode.base_rgb is None
    np.testing.assert_array_equal(episode.state, state)
