# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Validate native playback bundles and their decoded multi-camera previews."""

import json
from pathlib import Path

import av
import numpy as np
import pytest
from ambench_jax.playback import generate
from PIL import Image

_TASK = "PressButton-Am-UAQuad-Abs-PID-Direct-v0"


def test_viewer_uses_matching_episodes_only(tmp_path: Path) -> None:
    note = "</script><script>unsafe()</script>"
    rows = [
        dict(
            task_id=_TASK,
            seed=seed,
            steps=60,
            success=seed == 2,
            timeout=seed != 2,
            subtasks={note: seed == 2},
        )
        for seed in (1, 2, 3)
    ]
    (tmp_path / "results.json").write_text(json.dumps({"results": rows}))
    for seed, camera in ((1, "scene"), (2, "ee"), (2, "base"), (4, "scene")):
        (tmp_path / f"{_TASK}-{seed:08d}-{camera}.mp4").touch()
    page = generate(tmp_path).read_text()
    assert not (tmp_path / "preview.gif").exists()
    assert note not in page and "https://" not in page and "fetch(" not in page
    data, _ = json.JSONDecoder().raw_decode(page.split("const runs = ", 1)[1])
    assert [item["seed"] for item in data] == [1, 2]
    assert data[0]["timeout"] and data[1]["success"]
    assert data[0]["subtasks"] == {note: False}
    assert data[1]["files"] == {"base": f"{_TASK}-00000002-base.mp4", "ee": f"{_TASK}-00000002-ee.mp4"}


def test_preview_decodes_first_episode_in_camera_order(tmp_path: Path) -> None:
    rows = [dict(task_id=_TASK, seed=123, steps=24, success=True, timeout=False)]
    (tmp_path / "results.json").write_text(json.dumps({"results": rows}))
    for name, channel in (("scene", 0), ("ee", 1)):
        with av.open(str(tmp_path / f"{_TASK}-00000123-{name}.mp4"), "w") as writer:
            stream = writer.add_stream("libx264", rate=30)
            stream.codec_context.width = stream.codec_context.height = 16
            for i in range(6):
                frame = np.zeros((16, 16, 3), np.uint8)
                frame[:, :, channel] = 255 if i < 3 else 100
                writer.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
            writer.mux(stream.encode())
    generate(tmp_path, gif=True)
    with Image.open(tmp_path / "preview.gif") as image:
        assert image.n_frames == 2 and image.size == (32, 16)
        assert image.info["duration"] == 100
        pixels = np.array(image.convert("RGB"))
        assert pixels[5, 5, 0] > 220 and pixels[5, 24, 1] > 220
        image.seek(1)
        assert 80 < image.convert("RGB").getpixel((5, 5))[0] < 120


def test_no_matching_videos(tmp_path: Path) -> None:
    (tmp_path / "results.json").write_text('{"results":[]}')
    with pytest.raises(ValueError, match="No matching MP4"):
        generate(tmp_path)
