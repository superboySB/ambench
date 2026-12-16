# SPDX-License-Identifier: Apache-2.0
"""Compare learned parameter counts for UAQuad PressButton --motion checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import BadZipFile

import jax
import numpy as np
from ambench_jax.servo import initialize
from flax.traverse_util import flatten_dict

from .intact import FORMAT, IntactMotion
from .models import ACT, Diffusion
from .trajectory import MotionConfig


def motion_counts(path: Path) -> tuple[str, int, int]:
    """Count training weights and the subset used by the deployment modules."""
    with np.load(path, allow_pickle=False) as data:
        policy = data["policy"].item() if "policy" in data else "dp"
        if policy == FORMAT:
            # The export omits the predictor and log-std head. The loader checks
            # the training count against the architecture and every deployed tensor.
            motion = IntactMotion(path)
            return "INTACT", motion.config.training_params, sum(v.size for v in jax.tree.leaves(motion.weights))
        if policy not in ("act", "dp"):
            raise ValueError(f"Unsupported motion policy {policy!r} in {path}")

        cfg = MotionConfig(policy=policy)
        key = jax.random.key(0)
        inputs = np.zeros((1, 1, 3), np.float32), np.empty((1, 0), np.float32)
        actions = np.zeros((1, cfg.horizon, cfg.channels), np.float32)
        if policy == "act":
            model = ACT(cfg)
            rng = {"params": key, "sample": key}
            train = jax.eval_shape(model.init, rng, *inputs, actions, np.ones(actions.shape[:2], bool))
            # Without teacher actions the posterior is absent. The zero-latent projection remains.
            deploy = jax.eval_shape(model.init, key, *inputs)
        else:
            train = deploy = jax.eval_shape(Diffusion(cfg).init, key, *inputs, actions, np.zeros(1, np.int32))
        shapes = {k: v.shape for k, v in flatten_dict({"w": train["params"]}, sep="/").items()}
        if {k for k in data.files if k.startswith("w/")} != shapes.keys():
            raise ValueError(f"Unexpected {policy} weight names in {path}")
        training = _count(data, shapes)
        inference = sum(data[k].size for k in flatten_dict({"w": deploy["params"]}, sep="/"))
        return policy.upper(), training, inference


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, nargs="+", required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--low-level", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        with np.load(args.detector, allow_pickle=False) as data:
            hidden = data["head"].size
            detector = _count(data, dict(kernel=(3, hidden), bias=(hidden,), head=(hidden,), offset=()))
        with np.load(args.low_level, allow_pickle=False) as data:
            servo = jax.eval_shape(initialize, jax.random.key(0))
            low = _count(data, {k: v.shape for k, v in servo.items()})
        rows = [motion_counts(path) for path in args.motion]
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
        parser.error(str(exc))

    print("| 高层 | 权重 | 高层训练 | 高层推理 | 检测器 | 低层 | 全链路训练 | 全链路推理 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for path, (name, train, infer) in zip(args.motion, rows, strict=True):
        counts = (train, infer, detector, low, train + detector + low, infer + detector + low)
        print(f"| {name} | `{path}` | " + " | ".join(f"{n:,}" for n in counts) + " |")
    print("\n全链路训练为各网络独立训练的参数之和。推理按部署模块计数，共享权重只计一次。")
    if any(name == "ACT" for name, _, _ in rows):
        print("ACT 推理排除后验编码器，保留零隐变量投影的权重和偏置。")


def _count(data: np.lib.npyio.NpzFile, shapes: dict[str, tuple]) -> int:
    if len(data.files) != len(set(data.files)):
        raise ValueError("Duplicate checkpoint arrays")
    total = 0
    for key, shape in shapes.items():
        value = data[key]
        if value.shape != shape or value.dtype.kind != "f" or not value.size or not np.isfinite(value).all():
            raise ValueError(f"Invalid weight {key}, expected finite floats of shape {shape}")
        total += value.size
    return total


if __name__ == "__main__":
    main()
