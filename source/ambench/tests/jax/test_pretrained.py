# SPDX-License-Identifier: Apache-2.0

import hashlib
from pathlib import Path

import pytest
from ambench_jax.pretrained import BUNDLE, CHECKSUMS, resolve


def test_accuracy_bundle_manifest() -> None:
    assert BUNDLE == Path("outputs/pretrained/press-intact-v2")
    assert CHECKSUMS.name == "press-intact-v2.sha256"
    entries = [line.split() for line in CHECKSUMS.read_text().splitlines()]
    assert [name for _, name in entries] == ["motion.npz", "detector.npz", "servo.npz"]
    assert entries[0][0] == "ca52c8bc3ed940516838f49ff833a2fc670410007d1a72324111f2a6f957c76c"


def test_bundle_rejects_corruption_and_missing_files(tmp_path: Path) -> None:
    paths = tuple(tmp_path / f"{part}.npz" for part in ("motion", "detector", "servo"))
    for path in paths:
        path.write_bytes(path.stem.encode())
    manifest = tmp_path / "weights.sha256"
    manifest.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in paths))
    assert resolve(tmp_path, manifest) == paths
    paths[-1].write_bytes(b"another-servo")
    with pytest.raises(ValueError, match="SHA-256"):
        resolve(tmp_path, manifest)
    paths[0].unlink()
    with pytest.raises(FileNotFoundError, match="motion.npz"):
        resolve(tmp_path, manifest)
