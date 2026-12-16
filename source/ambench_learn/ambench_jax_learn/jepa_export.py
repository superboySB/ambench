# SPDX-License-Identifier: Apache-2.0
"""Export a frozen high-level JEPA policy with an explicit terminal constraint."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .jepa import JepaMotion


def export(source: Path, out: Path, frames: int) -> None:
    model = JepaMotion(source)
    if not 1 <= frames <= model.config.horizon or model.terminal_frames:
        raise ValueError("Use a raw policy and a positive blend length within one chunk")
    with np.load(source, allow_pickle=False) as data:
        payload = dict(data)
    payload["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    payload["terminal_frames"] = frames
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as file:
        np.savez(file, **payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--terminal-frames", type=int, required=True)
    args = parser.parse_args()
    export(args.motion, args.out, args.terminal_frames)


if __name__ == "__main__":
    main()
