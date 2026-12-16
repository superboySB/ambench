# SPDX-License-Identifier: Apache-2.0
"""Count and optionally export just the inference tensors from a JAX image policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from flax.traverse_util import flatten_dict

from .models import ACT, Config, Diffusion, WristJEPA


def parameter_shapes(cfg: Config, training: bool) -> dict[str, tuple[int, ...]]:
    """Trace the actual Flax path so training-only layers are counted once."""
    history = 1 if cfg.policy == "act" else 2
    dim = cfg.dim * 2 + 1 if cfg.command_history else cfg.dim
    obs = np.zeros((1, history, dim), np.float32)
    shape = (cfg.image_size, cfg.image_size, 3) if cfg.image_size else (0,)
    rgb = np.zeros((1, history, *shape), np.uint8)
    target = np.zeros((1, cfg.horizon, cfg.channels), np.float32)
    key = jax.random.key(0)
    if cfg.policy == "act":
        labels = (target, np.ones((1, cfg.horizon), bool)) if training else ()
        tree = jax.eval_shape(ACT(cfg).init, dict(params=key, sample=key), obs, rgb, *labels)
    elif cfg.policy == "jepa":
        labels = (np.zeros((1, 3), np.float32), target) if training else ()
        tree = jax.eval_shape(WristJEPA(cfg).init, key, obs, rgb, *labels)
    else:
        tree = jax.eval_shape(Diffusion(cfg).init, key, obs, rgb, target, np.zeros(1, np.float32))
    return {name: value.shape for name, value in flatten_dict(tree, sep="/").items()}


def export(checkpoint: Path, out: Path | None = None) -> dict:
    with np.load(checkpoint, allow_pickle=False) as weights:
        cfg = Config(**json.loads(weights["config"].item()))
        train = parameter_shapes(cfg, True)
        direct = parameter_shapes(cfg, False)
        shapes = {k: weights[k].shape for k in weights.files if k.startswith("params/")}
        if shapes not in (train, direct) or not direct.items() <= shapes.items():
            raise ValueError("Incompatible image weights")
        if out is not None:
            fields = ("config", "step", "obs_mean", "obs_scale", "target_mean", "target_scale")
            tensors = {k: weights[k] for k in (*fields, *direct)}
            if not all(np.isfinite(v).all() for k, v in tensors.items() if k != "config"):
                raise ValueError("Nonfinite image weights")
            with out.open("xb") as stream:
                np.savez_compressed(stream, **tensors)
        return dict(
            policy=cfg.policy,
            dim=cfg.dim,
            step=int(weights["step"]),
            training=int(sum(np.prod(shape) for shape in train.values())),
            inference=int(sum(np.prod(shape) for shape in direct.values())),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.out)))


if __name__ == "__main__":
    main()
