# SPDX-License-Identifier: Apache-2.0
"""Inference-only exports must match the direct model and exclude training state."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from ambench_jax_learn.image_export import export, parameter_shapes
from ambench_jax_learn.models import Config
from ambench_jax_learn.policy import Policy


@pytest.mark.parametrize("kind", ["jepa", "act", "dp"])
def test_image_export(kind: str, tmp_path: Path) -> None:
    cfg = Config(kind, 8, width=16, image_size=16, horizon=4, execute=2, visual_plan=kind == "jepa")
    full = parameter_shapes(cfg, True)
    direct = parameter_shapes(cfg, False)
    assert direct.items() <= full.items()
    if kind != "dp":
        assert len(direct) < len(full)
    source = tmp_path / "train.npz"
    target = tmp_path / "deploy.npz"
    values = {name: np.zeros(shape, np.float32) for name, shape in full.items()}
    np.savez(
        source,
        **values,
        config=json.dumps(asdict(cfg)),
        step=42,
        train_state=np.ones(6),
        obs_mean=np.zeros(cfg.dim),
        obs_scale=np.ones(cfg.dim),
        target_mean=np.zeros(cfg.channels),
        target_scale=np.ones(cfg.channels),
    )
    info = export(source, target)
    assert info["training"] == sum(x.size for x in values.values())
    assert info["inference"] == sum(values[k].size for k in direct)
    assert Policy(target).cfg == cfg
    with np.load(target, allow_pickle=False) as archive:
        assert "train_state" not in archive and "params/predictor/kernel" not in archive
    with pytest.raises(FileExistsError):
        export(source, target)
    assert export(target) == info
    values.pop(next(iter(direct)))
    np.savez(source, **values, config=json.dumps(asdict(cfg)), step=42)
    with pytest.raises(ValueError, match="Incompatible"):
        export(source)
