# SPDX-License-Identifier: Apache-2.0

import hashlib
from pathlib import Path

import pytest
from ambench_jax.pretrained import resolve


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
