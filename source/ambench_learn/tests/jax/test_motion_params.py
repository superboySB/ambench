# SPDX-License-Identifier: Apache-2.0
"""Count deployed modules from synthetic checkpoints without running training."""

import json
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np
import pytest
from ambench_jax_learn.intact import FORMAT, Intact, IntactConfig
from ambench_jax_learn.jepa import TASK
from ambench_jax_learn.models import ACT, Diffusion
from ambench_jax_learn.motion_params import main, motion_counts
from ambench_jax_learn.trajectory import MotionConfig
from flax.traverse_util import flatten_dict


@pytest.fixture(scope="module")
def models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("motion-params")
    key = jax.random.key(0)
    obs, rgb, actions = np.zeros((1, 1, 3)), np.zeros((1, 0)), np.zeros((1, 64, 4))
    x = np.zeros((1, 4))
    cfg = IntactConfig(latent=4, hidden=12)
    templates = {
        "act": jax.eval_shape(ACT(MotionConfig(policy="act")).init, key, obs, rgb, actions, np.ones((1, 64), bool)),
        "dp": jax.eval_shape(Diffusion(MotionConfig()).init, key, obs, rgb, actions, np.zeros(1)),
        FORMAT: jax.eval_shape(Intact(cfg).init, key, x, x, x, np.zeros(1, np.int32)),
    }
    for policy, tree in templates.items():
        weights = flatten_dict({"w": tree["params"]}, sep="/")
        np.savez(
            root / f"{policy}.npz",
            policy=policy,
            task=TASK,
            config=json.dumps(asdict(cfg)),
            step=10,
            duration=1000,
            training_params=824,
            inference_params=688,
            terminal_frames=16,
            mean=np.zeros(4),
            scale=np.ones(4),
            center=np.zeros(4),
            std=np.ones(4),
            **{k: np.zeros(v.shape, np.float32) for k, v in weights.items()},
        )
    np.savez(root / "det.npz", kernel=np.zeros((3, 16)), bias=np.zeros(16), head=np.zeros(16), offset=0.0, loss=1.0)
    np.savez(
        root / "servo.npz",
        step=10,
        **{f"w{i}": np.zeros(s) for i, s in enumerate(((9, 48), (48, 48), (48, 6)))},
        **{f"b{i}": np.zeros(n) for i, n in enumerate((48, 48, 6))},
    )
    return root


def test_markdown_comparison(models: Path, capsys: pytest.CaptureFixture) -> None:
    paths = [str(models / f"{name}.npz") for name in ("act", "dp", FORMAT)]
    main(["--motion", *paths, "--detector", str(models / "det.npz"), "--low-level", str(models / "servo.npz")])
    rows = capsys.readouterr().out.splitlines()
    assert rows[2:5] == [
        f"| ACT | `{paths[0]}` | 57,188 | 39,108 | 81 | 3,126 | 60,395 | 42,315 |",
        f"| DP | `{paths[1]}` | 289,700 | 289,700 | 81 | 3,126 | 292,907 | 292,907 |",
        f"| INTACT | `{paths[2]}` | 824 | 688 | 81 | 3,126 | 4,031 | 3,895 |",
    ]


@pytest.mark.parametrize("damage", ["unknown", "missing", "extra", "shape", "nan"])
def test_invalid_actor(models: Path, tmp_path: Path, damage: str) -> None:
    with np.load(models / "act.npz") as snapshot:
        fields = dict(snapshot)
    if damage == "unknown":
        fields["policy"] = "other"
    elif damage == "missing":
        del fields["w/position"]
    elif damage == "extra":
        fields["w/unused"] = np.zeros(1)
    elif damage == "shape":
        fields["w/latent/kernel"] = fields["w/latent/kernel"].T
    else:
        fields["w/queries"].fill(np.nan)
    path = tmp_path / "bad.npz"
    np.savez(path, **fields)
    with pytest.raises(ValueError):
        motion_counts(path)


@pytest.mark.parametrize(("filename", "key"), [("det.npz", "kernel"), ("servo.npz", "w0")])
def test_reject_invalid_shared_weights(models: Path, tmp_path: Path, filename: str, key: str) -> None:
    files = {name: str(models / name) for name in ("det.npz", "servo.npz")}
    with np.load(files[filename]) as snapshot:
        fields = dict(snapshot)
    fields[key] = fields[key].T
    files[filename] = str(tmp_path / filename)
    np.savez(files[filename], **fields)
    with pytest.raises(SystemExit) as error:
        main(["--motion", str(models / "act.npz"), "--detector", files["det.npz"], "--low-level", files["servo.npz"]])
    assert error.value.code == 2
