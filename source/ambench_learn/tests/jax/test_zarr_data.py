# SPDX-License-Identifier: Apache-2.0

import io
from pathlib import Path

import numpy as np
import pytest
import zarr
from ambench_jax_learn.data import Windows, episodes
from ambench_jax_learn.zarr_data import LegacyJpeg2k, export, main, read
from PIL import Image
from scipy.spatial.transform import Rotation


@pytest.mark.parametrize(("dim", "suffix"), [(8, ".zarr"), (12, ".zarr.zip")])
def test_round_trip(tmp_path: Path, dim: int, suffix: str) -> None:
    out = tmp_path / ("out" + suffix)
    restored = tmp_path / "restored"
    rng = np.random.default_rng(9)
    for n in [6, 8]:
        state = rng.normal(size=(n, dim)).astype(np.float32)
        state[:, 3:7] = Rotation.random(n, rng=rng).as_quat(canonical=True)[:, [3, 0, 1, 2]]
        rgb = rng.integers(256, size=(n, 8, 8, 3), dtype=np.uint8)
        np.savez(tmp_path / f"{n}.npz", state=state, action=state[::-1], rgb=rgb, base_rgb=255 - rgb)
    export(tmp_path, out, 8, True)
    main(["validate", "--input", str(out), "--image-size", "8", "--base-camera"])
    main(["import", "--input", str(out), "--out", str(restored), "--base-camera"])
    for a, b, c in zip(episodes(tmp_path, 8), episodes(out, 8), episodes(restored, 8), strict=True):
        for x, y, z in zip(a, b, c, strict=True):
            np.testing.assert_allclose(x, y, atol=2e-7)
            np.testing.assert_array_equal(y, z)
    with np.load(restored / "episode-000001.npz") as file:
        np.testing.assert_array_equal(file["base_rgb"], 255 - rgb)
    windows = Windows.read(out, "dp", 4, 1, 2)
    assert windows.episode_ends.tolist() == [5, 12]
    assert windows.rgb.shape == (14, 4, 4, 3)
    if suffix == ".zarr":
        root = zarr.open_group(str(out), mode="a")
        root["data/action"][2, 0] = np.nan
        with pytest.raises(ValueError, match="Nonfinite"):
            list(read(out))
        root["meta/episode_ends"][0] = 0
        with pytest.raises(ValueError, match="episode_ends"):
            list(read(out))


def test_legacy_jp2() -> None:
    image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG2000")
    dest = np.empty((1, 32, 32, 3), np.uint8)
    LegacyJpeg2k(level=50).decode(buf.getvalue(), out=dest)
    np.testing.assert_array_equal(dest[0], image)
