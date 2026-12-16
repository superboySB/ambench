# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from ambench_jax_learn.canonical import export, openpi, read, validate
from ambench_jax_learn.data import CAMERA


def make_recording(root: Path, success: bool, seed: int) -> None:
    root.mkdir(exist_ok=True)
    state = np.zeros((18, 8), np.float32)
    state[:, 0] = np.arange(18)
    state[:, 3] = 1
    rgb = np.random.default_rng(seed).integers(256, size=(18, 24, 24, 3), dtype=np.uint8)
    np.savez(
        root / f"episode-{seed}.npz",
        task_id="PressButton-Am-UAQuad-Abs-PID-Direct-v0",
        seed=seed,
        fps=120,
        success=success,
        state=state,
        action=state,
        rgb=rgb,
    )


def test_merge_and_export(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    make_recording(a, True, 3)
    make_recording(a, False, 4)
    make_recording(b, True, 5)
    merged = tmp_path / "merged"
    report = export([a, b], merged, "press the button", True)
    assert report == {"episodes": 2, "frames": 36, "successes": 2, "fps": 120}
    stats = json.loads((merged / "lerobot/meta/stats.json").read_text())
    assert stats[CAMERA]["count"] == [36]
    for seed, item in zip((3, 5), read(merged), strict=True):
        assert item.seed == seed
        with np.load((a if seed == 3 else b) / f"episode-{seed}.npz") as data:
            np.testing.assert_array_equal(item.rgb, data["rgb"])
            np.testing.assert_array_equal(item.state, data["state"])
    info = openpi([merged], tmp_path, "am_bench/press", 1)
    assert info["total_frames"] == 3
    rows = pq.read_table(tmp_path / "am_bench/press/data/chunk-000/episode_000000.parquet").to_pylist()
    assert [row["ee_pos"][0] for row in rows] == [0, 6, 12]
    with (merged / "episode_outcomes.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        validate(merged)


def test_openpi_refuses_failed_episode(tmp_path: Path) -> None:
    make_recording(tmp_path, False, 7)
    export([tmp_path], tmp_path / "session", "press the button", False)
    with pytest.raises(ValueError, match="Failed episode"):
        openpi([tmp_path / "session"], tmp_path, "am_bench/failure", 1)


def test_synchronized_camera_merge(tmp_path: Path) -> None:
    make_recording(tmp_path, True, 8)
    path = tmp_path / "episode-8.npz"
    with np.load(path) as data:
        arrays = dict(data)
    base = arrays["rgb"][:, :, ::-1]
    np.savez(path, **arrays, base_rgb=base)
    out = tmp_path / "session"
    export([tmp_path], out, None, True)
    recorded = next(read(out))
    np.testing.assert_array_equal(recorded.base_rgb, base)
    np.testing.assert_array_equal(recorded.rgb, arrays["rgb"])
