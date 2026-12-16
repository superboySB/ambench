# SPDX-License-Identifier: Apache-2.0

import io
import json
import sys
import threading
from collections import deque
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace

import jax
import msgpack
import numpy as np
import pytest
from ambench_jax_learn import OpenPIPolicy, Policy
from ambench_jax_learn.data import CAMERA, Windows, absolute, episodes, interpolate, relative
from ambench_jax_learn.policy import PairedPolicy
from ambench_jax_learn.protocol import make_handler
from ambench_jax_learn.serve import Backend
from ambench_jax_learn.train import jitter_rgb, main, normalize
from PIL import Image
from scipy.spatial.transform import Rotation
from websockets.sync.server import ServerConnection, serve


def make_episode(n: int, dim: int, x: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = np.zeros((n, dim), np.float32)
    state[:, 0] = x + np.arange(n) * 0.01
    state[:, 3] = 1
    state[:, -1] = 0.03
    action = state.copy()
    action[:, 0] += 0.01
    action[:, -1] = -1
    rgb = np.zeros((n, 20, 20, 3), np.uint8)
    rgb[:, 5:8, 3:10, 0] = 255
    return state, action, rgb


@pytest.mark.parametrize("dim", [8, 12])
@pytest.mark.parametrize("six_d", [True, False])
def test_relative_roundtrip(dim: int, six_d: bool) -> None:
    rng = np.random.default_rng(42)
    state = rng.normal(size=(3, dim))
    state[:, 3:7] = Rotation.random(3, rng=rng).as_quat(scalar_first=True)
    actions = rng.uniform(-1, 1, size=(3, 5, dim))
    actions[..., 3:7] = Rotation.random(15, rng=rng).as_quat(scalar_first=True).reshape(3, 5, 4)
    local = relative(state, actions, six_d=six_d)
    for s, local_chunk, reference in zip(state, local, actions, strict=True):
        decoded = absolute(s, local_chunk, six_d=six_d)
        np.testing.assert_allclose(decoded[:, :3], reference[:, :3], atol=1e-6)
        np.testing.assert_allclose(decoded[:, 7:], reference[:, 7:], atol=1e-6)
        np.testing.assert_allclose(np.abs((decoded[:, 3:7] * reference[:, 3:7]).sum(-1)), 1, atol=1e-6)


def test_interpolation_hemisphere_and_rate() -> None:
    _, action, _ = make_episode(16, 8, 0)
    action[::2, 3] *= -1
    expanded = interpolate(action, 6)
    assert expanded.shape == (96, 8)
    np.testing.assert_allclose(expanded[:, 0], np.linspace(0.01, 0.16, 96), atol=1e-6)
    np.testing.assert_allclose(expanded[:, 3], -1)
    np.testing.assert_allclose(interpolate(action[1:], 6, action[0])[5::6, 0], action[1:, 0])


def test_openpi_wire_format_and_execution() -> None:
    requests = []
    state, action, rgb = make_episode(50, 8, 0)

    def respond(client: ServerConnection) -> None:
        client.send(msgpack.packb({"variant": "pi05"}))
        requests.append(msgpack.unpackb(client.recv(timeout=5)))
        array = {b"__ndarray__": True, b"data": action.tobytes(), b"dtype": "<f4", b"shape": [50, 8]}
        client.send(msgpack.packb({"actions": array}))

    with serve(respond, "127.0.0.1", 0) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            model = OpenPIPolicy("127.0.0.1", server.socket.getsockname()[1], "press the button")
            outputs = np.stack([model.act(state[i], rgb[i] if model.needs_rgb else None) for i in range(48)])
            np.testing.assert_allclose(outputs[5::6], action[:8])
            assert model.needs_rgb and model.metadata["variant"] == "pi05"
            assert len(requests) == 1 and requests[0]["prompt"] == "press the button"
            assert requests[0]["am_bench/ee_image"][b"data"] == rgb[0].tobytes()
            assert requests[0]["am_bench/ee_quat"][b"data"] == state[0, 3:7].tobytes()
            model.close()
        finally:
            server.shutdown()
            worker.join()


def test_windows_and_split(tmp_path: Path) -> None:
    for episode in (10, 2):
        state, action, rgb = make_episode(12, 8, episode)
        np.savez(tmp_path / f"episode_{episode}.npz", state=state, action=action, rgb=rgb)
    dp = Windows.read(tmp_path, "dp", 16, 2, 4)
    np.testing.assert_equal(dp.episode_ends, [6, 12])
    np.testing.assert_allclose(dp.endpoints[:, 0], [2.11, 10.11])
    np.testing.assert_equal(dp.frames[6], [12, 12])
    np.testing.assert_equal(dp.frames[10], [14, 16])
    np.testing.assert_allclose(dp.target[0, :, 0], [0.01, 0.03, 0.05, 0.07], atol=1e-6)
    assert normalize(dp, 6, "dp")["obs_mean"][0] < 3
    act = Windows.read(tmp_path, "act", 0, 2, 4)
    np.testing.assert_equal(act.mask[5], [True, False, False, False])
    np.testing.assert_allclose(act.target[6, 0, 0], 0.01, atol=1e-6)


def test_command_history_is_causal_and_uses_control_ticks(tmp_path: Path) -> None:
    state, action, rgb = make_episode(12, 8, 0)
    action[:, 1] = np.arange(len(action)) * 0.005
    np.savez(tmp_path / "episode.npz", state=state, action=action, rgb=rgb)
    data = Windows.read(tmp_path, "dp", 16, 2, 4, command_history=True, sample_stride=3)
    np.testing.assert_equal(data.episode_ends, [5])
    assert data.obs.shape == (5, 2, 17)
    np.testing.assert_allclose(data.obs[0, :, 8:15], state[[0, 0], :-1])
    np.testing.assert_equal(data.obs[0, :, 15:], 0)
    np.testing.assert_allclose(data.obs[4, :, 8:16], action[[1, 3]])
    np.testing.assert_allclose(data.obs[4, :, 16], [0.05, 0.1])
    decoded = absolute(data.obs[4, -1, 8:16], data.target[4], six_d=True)
    np.testing.assert_allclose(decoded, action[[5, 7, 9, 11]], atol=1e-6)
    plan = interpolate(decoded, 6, data.obs[4, -1, 8:16])
    np.testing.assert_allclose(plan[5::6], action[[5, 7, 9, 11]], atol=1e-6)


def test_jitter_preserves_temporal_alignment() -> None:
    views = np.full((16, 2, 16, 16, 3), [63, 127, 255], np.uint8)
    changed = np.asarray(jitter_rgb(views, jax.random.key(42)))
    np.testing.assert_array_equal(changed, jitter_rgb(views, jax.random.key(42)))
    np.testing.assert_array_equal(changed[:, 0], changed[:, 1])
    assert (changed != views).any() and 0 <= changed.min() <= changed.max() <= 255
    assert not np.array_equal(changed, jitter_rgb(views, jax.random.key(43)))


def test_pair_blends_world_commands_on_the_short_arc(monkeypatch: pytest.MonkeyPatch) -> None:
    plans = np.zeros((2, 2, 12), dtype=np.float32)
    plans[0, :, 3] = 1
    plans[1, 0, 3] = -1
    plans[1, 1, 4] = 1
    plans[1, :, [0, 7, 11]] = 0.5
    seen = []

    def load(self, checkpoint, seed):
        self.cfg = str(checkpoint).split("-")[0]
        self.plan = plans[int(str(checkpoint)[-1])]

    def chunk(self, obs, images, seed):
        seen.append((id(obs), id(images), seed))
        return self.plan

    monkeypatch.setattr(Policy, "__init__", load)
    monkeypatch.setattr(Policy, "chunk", chunk)
    with pytest.raises(ValueError, match="identical"):
        PairedPolicy("dp-0", "act-1")
    model = PairedPolicy("dp-0", "dp-1")
    blended = model.chunk(np.empty(0), np.empty(0), 117)
    assert seen[0] == seen[1]
    np.testing.assert_allclose(blended[:, [0, 7, 11]], 0.25)
    np.testing.assert_allclose(blended[0, 3:7], [1, 0, 0, 0])
    np.testing.assert_allclose(blended[1, 3:7], [2**-0.5, 2**-0.5, 0, 0])
    assert plans[1, 0, 3] == -1


@pytest.mark.parametrize("dim", [8, 12])
def test_target_distance_limit_applies_between_queries(dim: int) -> None:
    policy = Policy.__new__(Policy)
    policy.cfg = SimpleNamespace(stride=6)
    policy.tick = 1
    policy.max_target_distance = 0.125
    state = np.zeros(dim, np.float32)
    state[3] = 1
    target = state.copy()
    target[:3] = [0.3, 0, 0.4]
    target[-1] = -1
    policy.pending = deque([target, target])
    limited = policy.act(state)
    np.testing.assert_allclose(limited[:3], [0.075, 0, 0.1])
    np.testing.assert_array_equal(limited[3:], target[3:])
    np.testing.assert_array_equal(policy.previous, limited)
    np.testing.assert_array_equal(policy.act(target), target)


def test_lerobot_parquet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ambench_jax import demos

    root = tmp_path / "lerobot"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    info = {
        "features": {"action": {"shape": [8]}, CAMERA: {"dtype": "image"}},
        "total_episodes": 2,
        "total_frames": 8,
        "fps": 120,
        "ambench": {"state_keys": ["ee_pos", "ee_quat", "gripper_width"]},
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    rows = []
    for episode in range(2):
        state, action, rgb = make_episode(4, 8, episode)
        for i in range(4):
            image = io.BytesIO()
            Image.fromarray(rgb[i]).save(image, "PNG")
            rows.append(
                {
                    "episode_index": episode,
                    "frame_index": i,
                    "observation.state": state[i],
                    "action": action[i],
                    CAMERA: {"bytes": image.getvalue(), "path": None},
                }
            )
    # Episode 0 spans two files. Episode 1 shares the second file with it.
    pq.write_table(pa.Table.from_pylist(rows[:2]), root / "data/chunk-000/file-000.parquet")
    pq.write_table(pa.Table.from_pylist(rows[2:]), root / "data/chunk-000/file-001.parquet")
    samples = list(episodes(tmp_path, 20))
    assert len(samples) == 2
    np.testing.assert_array_equal(samples[1][0], state)
    np.testing.assert_array_equal(samples[1][2], rgb)
    out = tmp_path / "cache"
    monkeypatch.setattr(
        sys, "argv", ["demos", "--dataset", str(root), "--out", str(out), "--workers", "2", "--size", "20"]
    )
    demos.main()
    for expected, decoded in zip(samples, episodes(out, 20), strict=True):
        for src, dst in zip(expected, decoded, strict=True):
            np.testing.assert_array_equal(src, dst)


@pytest.mark.parametrize(
    ("family", "dim", "size", "visual_plan", "history"),
    [
        ("dp", 8, 16, False, False),
        ("act", 12, 0, False, False),
        ("dp", 12, 16, True, False),
        ("dp", 8, 16, True, True),
        ("jepa", 8, 16, True, True),
        ("jepa", 12, 16, True, False),
    ],
)
def test_train_reload_and_replan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, dim: int, size: int, visual_plan: bool, history: bool
) -> None:
    for index in range(2):
        state, action, rgb = make_episode(12, dim, index)
        np.savez(tmp_path / f"{index}.npz", state=state, action=action, rgb=rgb)
    out = tmp_path / "result"
    cli = [
        "train",
        "--policy",
        family,
        "--dataset",
        str(tmp_path),
        "--out",
        str(out),
        "--batch-size",
        "2",
        "--width",
        "16",
        "--image-size",
        str(size),
        "--steps",
        "2",
        "--save-every",
        "1",
        "--stride",
        "2",
        "--horizon",
        "4",
        "--execute",
        "2",
        "--inference-steps",
        "3",
    ]
    if visual_plan and family != "jepa":
        cli.append("--visual-plan")
    if history:
        cli.extend(["--command-history", "--color-jitter", "--state-noise", "0.12"])
    monkeypatch.setattr(sys, "argv", cli)
    main()
    model = Policy(out / "latest.npz")
    assert model.cfg.visual_plan == visual_plan
    assert model.cfg.command_history == history
    assert model.step == 2
    assert model.needs_rgb == bool(size)

    def run() -> np.ndarray:
        return np.stack([model.act(s, frame if model.needs_rgb else None) for s, frame in zip(state, rgb, strict=True)])

    result = run()
    assert result.shape == (12, dim) and np.isfinite(result).all()
    np.testing.assert_allclose(np.linalg.norm(result[:, 3:7], axis=1), 1, atol=1e-6)
    model.reset()
    np.testing.assert_allclose(run(), result)
    summary = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
    assert summary["validation_loss"] >= 0
    (out / "latest.npz").unlink()
    (out / "latest.npz").symlink_to("step-0000001.npz")
    monkeypatch.setattr(sys, "argv", cli + ["--resume"])
    main()
    model = Policy(out / "latest.npz")
    np.testing.assert_allclose(run(), result, atol=1e-6)
    if history:
        model = PairedPolicy(out / "latest.npz", out / "latest.npz")
        np.testing.assert_allclose(run(), result, atol=1e-6)
    backend = Backend(out / "latest.npz")
    with HTTPServer(("127.0.0.1", 0), make_handler(backend)) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            model = Policy(f"http://127.0.0.1:{server.server_port}")
            np.testing.assert_allclose(run(), result, atol=1e-6)
        finally:
            server.shutdown()
            worker.join()
