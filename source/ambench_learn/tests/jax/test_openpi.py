# SPDX-License-Identifier: Apache-2.0

import threading

import jax
import msgpack
import numpy as np
import pytest
from ambench_jax.__main__ import DEFAULT
from ambench_jax.env import Environment
from ambench_jax.policy import OpenPIPlayer
from ambench_jax_learn.policy import OpenPIPolicy
from ambench_jax_learn.seeded_openpi import SeededPolicy
from websockets.sync.server import serve


def test_seeded_sampler() -> None:
    class Sampler:
        _is_pytorch_model = False
        _rng = jax.random.key(0)
        metadata = {"variant": "pi05"}

        def infer(self, obs):
            assert obs == {"prompt": "press the button"}
            self._rng, key = jax.random.split(self._rng)
            return {"actions": jax.random.key_data(key)}

    policy = SeededPolicy(Sampler())
    obs = {"prompt": "press the button"}
    first = policy.infer(obs)["actions"]
    second = policy.infer(obs)["actions"]
    assert not np.array_equal(first, second)
    np.testing.assert_array_equal(first, jax.random.key_data(jax.random.split(jax.random.key(42))[1]))
    np.testing.assert_array_equal(first, policy.infer({**obs, "am_bench/inference_seed": 42})["actions"])
    with pytest.raises(ValueError):
        policy.reset(-1)


def test_link_observation_command_anchor_and_reseed() -> None:
    requests = []
    with Environment(DEFAULT) as env:
        obs, _ = env.reset(seed=42)
        action = np.r_[obs["link_pos"] + [0.06, 0, 0], obs["ee_quat"], 1].astype(np.float32)
        actions = np.tile(action, (50, 1))

        def respond(client):
            client.send(msgpack.packb({"action_representation": "ee_local_relative", "supports_episode_seed": True}))
            for _ in range(3):
                requests.append(msgpack.unpackb(client.recv(timeout=5)))
                array = {b"__ndarray__": True, b"data": actions.tobytes(), b"dtype": "<f4", b"shape": [50, 8]}
                client.send(msgpack.packb({"actions": array}))

        with serve(respond, "127.0.0.1", 0) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                model = OpenPIPolicy(
                    "127.0.0.1", server.socket.getsockname()[1], "press the button", execute=1, seed=37
                )
                player = OpenPIPlayer(model, research=True, size=32)
                player.reset(env, obs)
                outputs = np.stack([player.act(env, obs)[0] for _ in range(7)])
                np.testing.assert_allclose(outputs[0, :3], obs["ee_pos"] + [0.01, 0, 0], atol=1e-6)
                np.testing.assert_allclose(outputs[0, 3:7], obs["ee_quat"], atol=1e-6)
                np.testing.assert_allclose(outputs[:6, -1], np.arange(1, 7) / 6)
                np.testing.assert_allclose(outputs[6], env.robot.link_action_to_tool(action), atol=1e-6)
                player.reset(env, obs)
                np.testing.assert_allclose(player.act(env, obs)[0], outputs[0])
                model.close()
            finally:
                server.shutdown()
                worker.join()
    assert [r.get("am_bench/inference_seed") for r in requests] == [37, None, 37]
    assert requests[0]["am_bench/ee_quat"][b"data"] == obs["link_quat"].tobytes()
    assert requests[0]["am_bench/gripper_width"][b"data"] == obs["link_gripper_width"].tobytes()
