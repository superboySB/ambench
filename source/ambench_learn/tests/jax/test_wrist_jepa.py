# SPDX-License-Identifier: Apache-2.0
"""Episode boundaries and gradient routing of the wrist-only JEPA policy."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ambench_jax_learn.data import Windows, absolute
from ambench_jax_learn.models import Config, WristJEPA, loss, predict
from test_jax_learn import make_episode


def test_wrist_pairs_and_future_stay_in_episode(tmp_path: Path) -> None:
    for i in range(2):
        state, action, rgb = make_episode(12, 8, i)
        state[:, 3:7] = [0.5, -0.5, -0.5, 0.5]
        np.savez(tmp_path / f"episode-{i}.npz", state=state, action=action, rgb=rgb)
    data = Windows.read(tmp_path, "jepa", 16, stride=2, horizon=4, command_history=True)
    np.testing.assert_array_equal(data.episode_ends, [5, 10])
    np.testing.assert_array_equal(data.frames[4:6], [[2, 4], [12, 12]])
    np.testing.assert_array_equal(data.obs[5, -1, 11:15], [1, 0, 0, 0])
    np.testing.assert_allclose(data.future[[0, 4, 5, 9], 0], [0.08, 0.11, 1.08, 1.11])
    decoded = absolute(data.obs[5, -1, 8:16], data.target[5], six_d=False)
    np.testing.assert_allclose(decoded, action[[1, 3, 5, 7]], atol=1e-6)
    with pytest.raises(ValueError, match="wrist images"):
        Config(policy="jepa", dim=8, image_size=0)
    world = Windows.read(tmp_path, "jepa", 16, 2, 4, command_history=True, world_actions=True)
    np.testing.assert_allclose(world.target[5], action[[1, 3, 5, 7]], atol=1e-6)
    with pytest.raises(ValueError, match="command history"):
        Config("jepa", 8, world_actions=True)
    with pytest.raises(ValueError, match="contrast"):
        Config("dp", 8, wrist_contrast=True)


@pytest.mark.parametrize(("dim", "train", "deploy"), [(8, 33_199, 32_103), (12, 39_023, 37_415)])
def test_default_wrist_parameter_budget(dim: int, train: int, deploy: int) -> None:
    cfg = Config(policy="jepa", dim=dim, command_history=True, visual_plan=True)
    model = WristJEPA(cfg)
    key = jax.random.key(0)
    obs = np.zeros((1, 2, 2 * dim + 1), np.float32)
    rgb = np.zeros((1, 2, cfg.image_size, cfg.image_size, 3), np.uint8)
    future = np.zeros((1, 3), np.float32)
    actions = np.zeros((1, cfg.horizon, dim), np.float32)
    full = jax.eval_shape(model.init, key, obs, rgb, future, actions)
    direct = jax.eval_shape(model.init, key, obs, rgb)
    assert full["params"].keys() - direct["params"].keys() == {"predictor"}
    assert sum(v.size for v in jax.tree.leaves(full)) == train < 39_108
    assert sum(v.size for v in jax.tree.leaves(direct)) == deploy


def test_direct_has_no_teacher_input_and_goal_is_detached() -> None:
    cfg = Config("jepa", 8, width=16, horizon=4, execute=2, image_size=16, visual_plan=True)
    model = WristJEPA(cfg)
    rng = np.random.default_rng(1)
    key = jax.random.key(42)
    obs = rng.normal(size=(2, 2, 8)).astype(np.float32)
    rgb = rng.integers(0, 256, (2, 2, 16, 16, 3), dtype=np.uint8)
    labels = rng.normal(size=(2, 6)).astype(np.float32)
    future = labels[:, 3:]
    actions = rng.normal(size=(2, 4, 8)).astype(np.float32)
    mask = jnp.ones((2, 4), bool)
    p = model.init(key, obs, rgb, future, actions)["params"]
    with pytest.raises(ValueError, match="both future"):
        model.apply({"params": p}, obs, rgb, future)
    with pytest.raises(ValueError, match="endpoint"):
        loss(p, cfg, obs, rgb, actions, mask, key, training=True)
    direct, local, *_ = model.apply({"params": p}, obs, rgb, future, actions)
    changed = model.apply({"params": p}, obs, rgb, -future, -actions)
    np.testing.assert_array_equal(changed[0], direct)
    assert not np.allclose(changed[1], local)
    exported = {k: v for k, v in p.items() if k != "predictor"}
    np.testing.assert_array_equal(predict(exported, cfg, obs, rgb, key), direct)
    assert not np.allclose(predict(exported, cfg, obs, 255 - rgb, key), direct)

    def objective(params, training):
        return loss(
            params, cfg, obs, rgb, actions, mask, key, training=training, endpoint=labels if training else None
        ).mean()

    # The direct action loss cannot tune the predicted endpoint. Its own
    # supervised loss trains it, and only training uses the dynamics head.
    validate = jax.grad(objective)(p, False)
    train = jax.grad(objective)(p, True)
    assert all(np.isfinite(v).all() for v in jax.tree.leaves(train))
    for name in ("goal", "predictor"):
        np.testing.assert_array_equal(validate[name]["kernel"], 0)
        assert np.linalg.norm(train[name]["kernel"]) > 0
    assert np.linalg.norm(validate["encoder"]["kernel"]) > 0


def test_wrist_contrast_rejects_orange_tool_and_handles_empty_frame() -> None:
    cfg = Config(
        "jepa",
        8,
        width=16,
        horizon=4,
        execute=2,
        image_size=16,
        visual_plan=True,
        command_history=True,
        wrist_contrast=True,
        world_actions=True,
    )
    model = WristJEPA(cfg)
    obs = np.ones((1, 2, 17), np.float32)
    images = np.full((1, 2, 16, 16, 3), 220, np.uint8)
    variables = model.init(jax.random.key(42), obs, images)
    direct = model.apply(variables, obs, images)[0]
    assert np.isfinite(direct).all()
    images[:, :, 10:] = [224, 143, 34]
    np.testing.assert_array_equal(model.apply(variables, obs, images)[0], direct)
    images[:, :, 3:5, 2:4] = [210, 100, 110]
    assert not np.allclose(model.apply(variables, obs, images)[0], direct)
