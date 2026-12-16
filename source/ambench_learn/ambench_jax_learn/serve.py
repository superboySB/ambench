# SPDX-License-Identifier: Apache-2.0
"""Serve ACT or DP on loopback. Use an SSH tunnel for remote evaluation."""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .policy import Policy
from .protocol import serve


class Backend:
    def __init__(self, checkpoint: Path) -> None:
        path = checkpoint.resolve(strict=True)
        with path.open("rb") as stream:
            self.sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        self.policy = Policy(path)
        self.policy_name = self.policy.cfg.policy

    def info(self) -> dict:
        return {"config": asdict(self.policy.cfg), "step": self.policy.step, "sha256": self.sha256}

    def infer(self, obs: np.ndarray, images: np.ndarray, seed: int, sha256: str) -> dict:
        if sha256 != self.sha256:
            raise ValueError("Policy checkpoint changed during evaluation")
        if not isinstance(obs, np.ndarray) or not isinstance(images, np.ndarray) or not 0 <= seed < 2**32:
            raise ValueError("Invalid array or seed")
        return {"actions": self.policy.chunk(obs, images, seed)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--port", default=8123, type=int)
    args = parser.parse_args()
    serve(Backend(args.checkpoint), "127.0.0.1", args.port)


if __name__ == "__main__":
    main()
