# SPDX-License-Identifier: Apache-2.0
"""Exercise JEPA data boundaries, transfer and deployment without optimization."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ambench_jax_learn import jepa_export, jepa_train
from ambench_jax_learn.jepa import (
    FORMAT,
    FRAMES,
    SIZE,
    TASK,
    Intent,
    JepaACT,
    JepaConfig,
    JepaMotion,
    demonstrations,
    wrist,
)
from flax.traverse_util import flatten_dict


def recording(path: Path, *, length: int = 77, distance: float = 1.0, **fields) -> None:
    phase = np.linspace(0, 1, length, dtype=np.float32)
    command = np.zeros((length, 8), dtype=np.float32)
    command[:, 0] = 0.35 + distance * phase
    command[:, 1] = 0.2 * phase
    command[:, 2] = 0.75 + 0.1 * phase**2
    command[:, 3] = 1.0
    command[:, -1] = 1 - 2 * phase
    state = command.copy()
    state[:, -1] = 0.045 * (1 - phase)
    rgb = np.broadcast_to(np.arange(length, dtype=np.uint8)[:, None, None, None], (length, SIZE, SIZE, 3))
    payload = dict(task_id=TASK, seed=40, fps=120, success=True, state=state, action=command, rgb=rgb)
    np.savez(path, **(payload | fields))


@pytest.mark.parametrize(
    "bad",
    [
        {"task_id": TASK.replace("PressButton", "WipeWindow")},
        {"fps": 20},
        {"success": False},
        {"success": "false"},
        {"success": 1},
        {"success": [True]},
        {"seed": -1},
        {"seed": True},
        {"seed": 3.5},
        {"seed": [3]},
    ],
)
def test_invalid_record(bad: dict, tmp_path: Path) -> None:
    recording(tmp_path / "demo.npz", **bad)
    with pytest.raises(ValueError):
        demonstrations(tmp_path)


def test_data_identity_and_seed_order(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        demonstrations(tmp_path)
    recording(tmp_path / "b.npz", seed=5, length=85)
    recording(tmp_path / "a.npz", seed=5)
    with pytest.raises(ValueError, match="Duplicate"):
        demonstrations(tmp_path)
    recording(tmp_path / "a.npz", seed=9)
    data, fingerprint = demonstrations(tmp_path)
    assert data["seed"].tolist() == [9, 5]
    assert data["duration"].tolist() == [77, 85]
    assert data["rgb"].shape == (2, FRAMES, SIZE, SIZE, 3)
    assert data["state"].shape == data["motion"].shape == (2, FRAMES, 4)
    np.testing.assert_array_equal(data["state"][:, 0, :3], 0)
    np.testing.assert_allclose(data["goal"], [[1, 0.2, 0.1]] * 2, atol=1e-6)
    np.testing.assert_allclose(data["motion"][:, -1], [[1, 0, 0, -1]] * 2)
    assert demonstrations(tmp_path)[1] == fingerprint
    recording(tmp_path / "b.npz", seed=6, length=85)
    assert demonstrations(tmp_path)[1] != fingerprint


def test_wrist_matches_area_average() -> None:
    rgb = np.zeros((2, SIZE * 2, SIZE * 2, 3), np.uint8)
    rgb[1, ::2, 1::2] = [100, 140, 200]
    expected = np.zeros((2, SIZE, SIZE, 3), np.uint8)
    expected[1] = [25, 35, 50]
    np.testing.assert_array_equal(wrist(rgb), expected)
    np.testing.assert_array_equal(wrist(rgb[1]), expected[1])
    with pytest.raises(ValueError):
        wrist(rgb[:, :-1])


def test_windows_preserve_episode_boundaries() -> None:
    cfg = JepaConfig(horizon=6, replan=2, lookahead=3)
    values = jnp.arange(2 * FRAMES).reshape(2, FRAMES, 1).astype(jnp.float32)
    data = {
        "state": values,
        "motion": values + 100,
        "rgb": values + 200,
        "initial": jnp.array([-1.0]),
        "goal": jnp.array([[1], [2]]),
    }
    ids = jnp.array([1, 0, 1, 0])
    t = jnp.array([0, FRAMES - 2, 8, FRAMES - 1])
    batch = jax.jit(jepa_train.windows, static_argnums=3)(data, ids, t, cfg)
    state, image, goal, phase, previous, actions, future, next_image = map(np.asarray, batch)
    np.testing.assert_array_equal(state[:, 0], [FRAMES, FRAMES - 2, FRAMES + 8, FRAMES - 1])
    np.testing.assert_array_equal(image, state + 200)
    np.testing.assert_array_equal(goal[:, 0], [2, 1, 2, 1])
    np.testing.assert_allclose(phase[:, 0], t / (FRAMES - 1))
    np.testing.assert_array_equal(previous[:, 0], [-1, FRAMES + 97, FRAMES + 107, FRAMES + 98])
    np.testing.assert_array_equal(actions[0, :, 0], FRAMES + 100 + np.arange(6))
    np.testing.assert_array_equal(actions[1, :, 0], [FRAMES + 98] + [FRAMES + 99] * 5)
    np.testing.assert_array_equal(actions[3, :, 0], FRAMES + 99)
    np.testing.assert_array_equal(future[:, 0], [FRAMES + 3, FRAMES - 1, FRAMES + 11, FRAMES - 1])
    np.testing.assert_array_equal(next_image, future + 200)


def test_normalization_uses_training_split_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recording(tmp_path / "a.npz", seed=1, length=78)
    recording(tmp_path / "b.npz", seed=2, length=90, distance=30.0)
    args = argparse.Namespace(
        dataset=tmp_path,
        out=tmp_path / "run",
        mode="hybrid",
        no_rgb=False,
        pretrain=False,
        steps=1,
        save_every=1,
        batch_size=1,
        seed=42,
        train_episodes=2,
        init=None,
    )
    with pytest.raises(ValueError, match="disjoint"):
        jepa_train.train(args)
    args.train_episodes = 1

    class SampleCaptured(Exception):
        pass

    def capture(data, ids, t, cfg):
        state = np.asarray(data["state"])
        np.testing.assert_allclose(state[0].mean(0), 0, atol=2e-6)
        assert state[1, -1, 0] > 50
        assert np.asarray(data["seed"]).tolist() == [1, 2]
        raise SampleCaptured

    # Stop at the first model input, before initialization or optimization.
    monkeypatch.setattr(jepa_train, "windows", capture)
    with pytest.raises(SampleCaptured):
        jepa_train.train(args)
    run = json.loads((args.out / "config.json").read_text())
    assert run["training_seeds"] == [1] and run["validation_seeds"] == [2]
    assert run["duration"] == 78


def test_intent_reversal_and_detached_state() -> None:
    model = Intent(16)
    z = jnp.arange(48, dtype=jnp.float32).reshape(3, 16) / 48
    goal = jnp.array([[1.0, -0.1, 0.2], [0.4, 0.1, -0.5], [1.2, 0.0, 0.0]])
    phase = jnp.array([[0.0], [0.5], [1.0]])
    params = model.init(jax.random.key(1), z, goal, phase)
    apply = jax.jit(model.apply)
    forward = apply(params, z, goal, phase)
    assert np.linalg.norm(forward) > 0
    np.testing.assert_allclose(apply(params, z, -goal, phase), -forward, atol=1e-6)
    np.testing.assert_array_equal(apply(params, z, jnp.zeros_like(goal), phase), 0)
    grad_z = jax.grad(lambda state: model.apply(params, state, goal, phase).sum())(z)
    np.testing.assert_array_equal(grad_z, 0)


def test_transfer_checks_dataset_and_split(tmp_path: Path) -> None:
    cfg = JepaConfig(width=16)
    modules = ("encoder", "intent", "predictor", "previous", "actor")
    params = {key: {"w": jnp.zeros(3)} for key in modules}
    values = {f"w/{key}/w": np.full(3, i + 1, np.float32) for i, key in enumerate(modules)}
    checkpoint = tmp_path / "pretrain.npz"
    np.savez(
        checkpoint,
        policy="jepa-pretrain-v1",
        task=TASK,
        config=json.dumps(asdict(cfg)),
        data_sha256="train",
        train_episodes=4,
        **values,
    )
    loaded = jepa_train.initialize_from(checkpoint, params, cfg, "train", 4)
    for i, module in enumerate(modules):
        np.testing.assert_array_equal(loaded[module]["w"], i + 1 if i < 3 else 0)
        np.testing.assert_array_equal(params[module]["w"], 0)
    for config, digest, split in [(cfg, "train", 3), (cfg, "other", 4), (replace(cfg, rgb=False), "train", 4)]:
        with pytest.raises(ValueError, match="mismatch"):
            jepa_train.initialize_from(checkpoint, params, config, digest, split)


def test_terminal_export_only_blends_last_xyz(tmp_path: Path) -> None:
    cfg = JepaConfig(width=16, horizon=8, replan=2, lookahead=3)
    model = JepaACT(cfg)
    inputs = (jnp.zeros((1, 4)), jnp.zeros((1, SIZE, SIZE, 3)), jnp.ones((1, 3)), jnp.zeros((1, 1)), jnp.ones((1, 4)))
    variables = model.init(jax.random.key(17), *inputs)
    source = tmp_path / "motion.npz"
    dest = tmp_path / "constrained.npz"
    zeros = np.zeros(4, np.float32)
    ones = np.ones(4, np.float32)
    np.savez(
        source,
        policy=FORMAT,
        task=TASK,
        config=json.dumps(asdict(cfg)),
        mean=zeros,
        scale=ones * 0.1,
        center=zeros,
        std=ones,
        duration=1120,
        step=10,
        **flatten_dict({"w": variables["params"]}, sep="/"),
    )
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    for length in (0, cfg.horizon + 1):
        with pytest.raises(ValueError):
            jepa_export.export(source, dest, length)
    jepa_export.export(source, dest, 3)
    with np.load(dest, allow_pickle=False) as archive:
        assert archive["source_sha256"].item() == digest
        assert archive["terminal_frames"].item() == 3
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        jepa_export.export(source, dest, 3)
    with pytest.raises(ValueError):
        jepa_export.export(dest, tmp_path / "twice.npz", 3)
    raw = JepaMotion(source)
    constrained = JepaMotion(dest)
    args = zeros, np.zeros((SIZE, SIZE, 3), np.uint8), ones[:3], ones
    np.testing.assert_array_equal(raw.chunk(0, *args), constrained.chunk(0, *args))
    index = FRAMES - cfg.horizon
    original = raw.chunk(index, *args)
    changed = constrained.chunk(index, *args)
    np.testing.assert_array_equal(changed[:-3], original[:-3])
    np.testing.assert_array_equal(changed[:, -1], original[:, -1])
    weights = np.array([7 / 27, 20 / 27, 1])[:, None]
    target = np.array([1, 0, 0])
    expected = original[-3:, :3] + weights * (target - original[-3:, :3])
    np.testing.assert_allclose(changed[-3:, :3], expected, atol=1e-6)
    assert np.all(np.linalg.norm(changed[-3:, :3] - original[-3:, :3], axis=1) > 0)
