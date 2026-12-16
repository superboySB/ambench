# SPDX-License-Identifier: Apache-2.0
"""Resolve the experimental PressButton bundle, keeping raw checkpoint flags available."""

import hashlib
from pathlib import Path

BUNDLE = Path("outputs/pretrained/press-intact-v1")
CHECKSUMS = Path(__file__).with_name("press-intact-v1.sha256")


def resolve(root: Path = BUNDLE, checksums: Path = CHECKSUMS) -> tuple[Path, Path, Path]:
    """Check the deployed trio against version-controlled digests before loading."""
    digests = {name: digest for digest, name in (line.split() for line in checksums.read_text().splitlines())}
    paths = root / "motion.npz", root / "detector.npz", root / "servo.npz"
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See the pretrained bundle instructions in README.md")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digests.get(path.name):
            raise ValueError(f"Incorrect pretrained SHA-256 for {path}")
    return paths
