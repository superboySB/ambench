# SPDX-License-Identifier: Apache-2.0
"""Write, merge and verify AM-Bench LeRobot v3 sessions and OpenPI v2.1 data."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from .data import BASE_CAMERA, CAMERA, episodes

ROBOTS = {"UAQuad": "ua_quad", "FAHexa": "fa_hexa", "UAHexa": "ua_hexa", "OmniHexa": "omni_hexa", "EE": "ee"}
V3_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
V2_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"


@dataclass
class Episode:
    task: str
    seed: int
    success: bool
    state: np.ndarray
    action: np.ndarray
    rgb: np.ndarray | None
    source: str
    options: dict
    residual: np.ndarray
    base_rgb: np.ndarray | None = None

    def check(self) -> None:
        dim = 12 if "-BaseJoint-" in self.task else 8
        n = len(self.state)
        if n == 0 or self.state.shape != (n, dim) or self.action.shape != (n, dim):
            raise ValueError(f"Expected nonempty paired (N,{dim}) trajectories")
        if self.rgb is not None and (
            self.rgb.ndim != 4
            or self.rgb.shape[0] != n
            or self.rgb.shape[-1] != 3
            or self.rgb.dtype != np.uint8
            or self.rgb.shape[1] != self.rgb.shape[2]
        ):
            raise ValueError("Expected N square uint8 RGB images")
        if self.base_rgb is not None and (
            self.rgb is None or self.base_rgb.shape != self.rgb.shape or self.base_rgb.dtype != np.uint8
        ):
            raise ValueError("Base camera must match wrist recording dimensions and type")
        for values in (self.state, self.action):
            if not np.isfinite(values).all() or np.max(np.abs(np.linalg.norm(values[:, 3:7], axis=-1) - 1)) > 1e-3:
                raise ValueError("Nonfinite trajectory or invalid quaternion")
        if (np.abs(self.action[:, -1]) > 1.00001).any():
            raise ValueError("Gripper command outside [-1,1]")
        if self.residual.shape != (n, 3) or not np.isfinite(self.residual).all():
            raise ValueError("Expected finite per-step residual corrections")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def read(root: Path) -> Iterator[Episode]:
    """Read native NPZ episodes or sessions with per-episode provenance."""
    if (root / "meta/info.json").exists():
        base = root
    else:
        base = root / "lerobot"
    if (base / "meta/info.json").exists():
        info = json.loads((base / "meta/info.json").read_text())
        if info["fps"] != 120:
            raise ValueError("Expected a 120 Hz session")
        outcomes = json.loads((base.parent / "episode_outcomes.json").read_text())
        rows = {e["exported_episode_index"]: e for e in outcomes["episodes"] if e["exported"]}
        size = info["features"][CAMERA]["shape"][0] if CAMERA in info["features"] else 0
        base_frames = episodes(base, size, camera=BASE_CAMERA) if BASE_CAMERA in info["features"] else None
        residuals = None
        if "control.residual" in info["features"]:
            values = pq.read_table(sorted((base / "data").rglob("*.parquet")), columns=["control.residual"])
            residuals = np.asarray(values["control.residual"].to_pylist(), dtype=np.float32)
        start = 0
        for i, (state, action, rgb) in enumerate(episodes(base, size)):
            row = rows[i]
            if row["step_count"] != len(state):
                raise ValueError(f"Length mismatch in episode {i}")
            yield Episode(
                outcomes["task"],
                row.get("seed", -1),
                row["termination_reason"] == "success",
                state,
                action,
                rgb if size else None,
                row.get("source_sha256", ""),
                row.get("options", {}),
                residuals[start : start + len(state)]
                if residuals is not None
                else np.zeros((len(state), 3), np.float32),
                next(base_frames)[2] if base_frames is not None else None,
            )
            start += len(state)
        return
    paths = sorted(root.glob("*.npz"), key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.name)])
    if not paths:
        raise ValueError(f"No native recordings in {root}")
    settings = {}
    if (root / "results.json").exists():
        config = json.loads((root / "results.json").read_text()).get("config", {})
        settings = {
            k: config[k]
            for k in (
                "substeps",
                "drag",
                "ground_effect",
                "wall_effect",
                "saturation",
                "action_noise",
                "observation_noise",
            )
            if k in config
        }
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if data["fps"].item() != 120 or data["success"].dtype != bool:
                raise ValueError(f"Recording must have native 120 Hz data and Boolean success in {path}")
            rgb = data["rgb"] if "rgb" in data else None
            if rgb is not None and not rgb.size:
                rgb = None
            state = data["state"].astype(np.float32)
            yield Episode(
                str(data["task_id"].item()),
                int(data["seed"]),
                bool(data["success"]),
                state,
                data["action"].astype(np.float32),
                rgb,
                sha256(path),
                json.loads(data["options"].item()) if "options" in data else settings,
                data["residual"].astype(np.float32) if "residual" in data else np.zeros((len(state), 3), np.float32),
                data["base_rgb"] if "base_rgb" in data else None,
            )


def statistics(values: np.ndarray) -> dict:
    """Use full per-channel histograms to avoid a float copy of the image sequence."""
    quantiles = (0.01, 0.1, 0.5, 0.9, 0.99)
    if values.ndim == 4:
        pixels = values.reshape(-1, 3)
        hist = np.stack([np.bincount(pixels[:, c], minlength=256) for c in range(3)])
        levels = np.arange(256) / 255
        mean = hist @ levels / len(pixels)
        stats = {
            "min": pixels.min(0) / 255,
            "max": pixels.max(0) / 255,
            "mean": mean,
            "std": np.sqrt(np.maximum(hist @ (levels**2) / len(pixels) - mean**2, 0)),
        }
        for q in quantiles:
            stats[f"q{int(q * 100):02d}"] = (hist.cumsum(axis=1) < q * len(pixels)).sum(axis=1) / 255
        stats = {key: value[:, None, None] for key, value in stats.items()}
    else:
        x = values.reshape(len(values), -1).astype(np.float64)
        stats = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0)}
        for q in quantiles:
            stats[f"q{int(q * 100):02d}"] = np.quantile(x, q, axis=0)
    return {k: v.tolist() for k, v in stats.items()} | {"count": [len(values)]}


def aggregate(stats: list[dict]) -> dict:
    """Match LeRobot's count-weighted population variance and approximate quantiles."""
    result = {}
    for key in stats[0]:
        weights = np.array([item[key]["count"][0] for item in stats])
        arrays = {name: np.stack([s[key][name] for s in stats]) for name in stats[0][key]}
        mean = np.average(arrays["mean"], axis=0, weights=weights)
        var = np.average(arrays["std"] ** 2 + (arrays["mean"] - mean) ** 2, axis=0, weights=weights)
        result[key] = {
            "count": [int(weights.sum())],
            "min": arrays["min"].min(0).tolist(),
            "max": arrays["max"].max(0).tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(var).tolist(),
            **{
                name: np.average(x, axis=0, weights=weights).tolist()
                for name, x in arrays.items()
                if name.startswith("q")
            },
        }
    return result


def write_parquet(
    path: Path, arrays: dict[str, np.ndarray], episode: int, start: int, task: int, *, openpi: bool
) -> tuple[dict, dict]:
    """Store images as embedded lossless PNG bytes and attach the matching HF Features."""
    n = len(next(iter(arrays.values())))
    columns = {
        **arrays,
        "timestamp": np.arange(n, dtype=np.float32) / (20 if openpi else 120),
        "frame_index": np.arange(n, dtype=np.int64),
        "episode_index": np.full(n, episode, np.int64),
        "index": np.arange(start, start + n, dtype=np.int64),
        "task_index": np.full(n, task, np.int64),
    }
    data, hf, features = {}, {}, {}
    for key, x in columns.items():
        if x.ndim == 4:
            encoded = []
            for frame in x:
                buf = io.BytesIO()
                Image.fromarray(frame).save(buf, format="PNG", compress_level=2)
                encoded.append({"bytes": buf.getvalue(), "path": None})
            data[key] = pa.array(encoded, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
            hf[key] = {"_type": "Image"}
            shape = [x.shape[3], *x.shape[1:3]] if openpi else list(x.shape[1:])
            names = ["channel", "height", "width"] if openpi else ["height", "width", "channels"]
            features[key] = {"dtype": "image", "shape": shape, "names": names}
        else:
            width = 1 if x.ndim == 1 else x.shape[1]
            value = {"_type": "Value", "dtype": x.dtype.name}
            features[key] = {"dtype": x.dtype.name, "shape": [width], "names": None}
            if width == 1:
                data[key] = pa.array(x.reshape(-1))
                hf[key] = value
            else:
                data[key] = pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), width)
                hf[key] = {"_type": "Sequence" if openpi else "List", "length": width, "feature": value}
    table = pa.table(data, metadata={b"huggingface": json.dumps({"info": {"features": hf}}).encode()})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=128)
    return features, {key: statistics(x) for key, x in columns.items()}


def task_table(prompt: str) -> pa.Table:
    """LeRobot uses the Pandas index of meta/tasks.parquet as the task string."""
    index = "__index_level_0__"
    pandas = {
        "index_columns": [index],
        "column_indexes": [],
        "columns": [
            {
                "name": "task_index",
                "field_name": "task_index",
                "pandas_type": "int64",
                "numpy_type": "int64",
                "metadata": None,
            },
            {"name": None, "field_name": index, "pandas_type": "unicode", "numpy_type": "object", "metadata": None},
        ],
    }
    return pa.table({"task_index": [0], index: [prompt]}, metadata={b"pandas": json.dumps(pandas).encode()})


def export(inputs: list[Path], out: Path, prompt: str | None, successful_only: bool) -> dict:
    """Concatenate matching sessions in order, preserving reset seeds and outcomes."""
    if prompt is not None and not prompt.strip():
        raise ValueError("Supply a task instruction")
    root = out / "lerobot"
    out.mkdir(parents=True, exist_ok=False)
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    rows, outcomes, stats = [], [], []
    seen = set()
    start = 0
    for source in inputs:
        for episode in read(source):
            if successful_only and not episode.success:
                continue
            episode.check()
            index = len(rows)
            if episode.source and episode.source in seen:
                raise ValueError("Duplicate recording")
            seen.add(episode.source)
            if index == 0:
                task = episode.task
                if prompt is None:
                    from ambench_jax import PROFILES, PROMPTS

                    prompt = PROMPTS[PROFILES[task].task]
                contract = episode.rgb.shape[1:] if episode.rgb is not None else None
                has_base = episode.base_rgb is not None
            elif (
                episode.task != task
                or (episode.rgb.shape[1:] if episode.rgb is not None else None) != contract
                or has_base != (episode.base_rgb is not None)
            ):
                raise ValueError("Task or camera layout changed within a session")
            chunk, file = divmod(index, 1000)
            path = root / V3_PATH.format(chunk_index=chunk, file_index=file)
            arrays = {
                "observation.state": episode.state,
                "action": episode.action,
                "control.residual": episode.residual,
            }
            if episode.rgb is not None:
                arrays[CAMERA] = episode.rgb
            if episode.base_rgb is not None:
                arrays[BASE_CAMERA] = episode.base_rgb
            features, summary = write_parquet(path, arrays, index, start, 0, openpi=False)
            stats.append(summary)
            n = len(episode.state)
            rows.append(
                {
                    "episode_index": index,
                    "tasks": [prompt],
                    "length": n,
                    "dataset_from_index": start,
                    "dataset_to_index": start + n,
                    "data/chunk_index": chunk,
                    "data/file_index": file,
                    "meta/episodes/chunk_index": 0,
                    "meta/episodes/file_index": 0,
                    **{f"stats/{k}/{name}": v for k, record in summary.items() for name, v in record.items()},
                }
            )
            outcomes.append(
                {
                    "episode_index": index,
                    "exported": True,
                    "exported_episode_index": index,
                    "step_count": n,
                    "termination_reason": "success" if episode.success else "failure",
                    "seed": episode.seed,
                    "source_sha256": episode.source,
                    "options": episode.options,
                }
            )
            start += n
    if not rows:
        raise ValueError("No matching episodes")
    body = "-BaseJoint-" in task
    info = {
        "codebase_version": "v3.0",
        "fps": 120,
        "robot_type": ROBOTS[task.split("-Am-")[1].split("-")[0]],
        "total_episodes": len(rows),
        "total_frames": start,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "splits": {"train": f"0:{len(rows)}"},
        "data_path": V3_PATH,
        "video_path": None,
        "features": features,
        "ambench": {
            "action_semantics": "base_joint_absolute" if body else "ee_absolute",
            "state_keys": ["base_pos", "base_quat", "arm_joint_pos", "gripper_width"]
            if body
            else ["ee_pos", "ee_quat", "gripper_width"],
        },
    }
    pq.write_table(task_table(prompt), root / "meta/tasks.parquet")
    pq.write_table(pa.Table.from_pylist(rows), root / "meta/episodes/chunk-000/file-000.parquet")
    write_json(root / "meta/stats.json", aggregate(stats))
    write_json(root / "meta/info.json", info)
    write_json(out / "episode_outcomes.json", {"task": task, "episodes": outcomes})
    write_json(
        out / "checksums.json", {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    )
    return validate(out)


def validate(session: Path) -> dict:
    root = session / "lerobot"
    if (session / "checksums.json").exists():
        for path, digest in json.loads((session / "checksums.json").read_text()).items():
            if sha256(session / path) != digest:
                raise ValueError(f"Checksum mismatch in {path}")
    info = json.loads((root / "meta/info.json").read_text())
    rows = pq.read_table(root / "meta/episodes").to_pylist()
    stats = json.loads((root / "meta/stats.json").read_text())
    if info["codebase_version"] != "v3.0" or len(rows) != info["total_episodes"]:
        raise ValueError("Wrong LeRobot version or episode count")
    count = successes = 0
    for index, (episode, row) in enumerate(zip(read(session), rows, strict=True)):
        episode.check()
        if row["episode_index"] != index or row["dataset_from_index"] != count or row["length"] != len(episode.state):
            raise ValueError("Episode length or starting index mismatch")
        if list(episode.state.shape[1:]) != info["features"]["observation.state"]["shape"]:
            raise ValueError("State dimensions disagree with metadata")
        if list(episode.action.shape[1:]) != info["features"]["action"]["shape"]:
            raise ValueError("Action dimensions disagree with metadata")
        count += len(episode.state)
        successes += int(episode.success)
        if row["dataset_to_index"] != count:
            raise ValueError("Final frame offset mismatch")
    if count != info["total_frames"] or stats["action"]["count"] != [count]:
        raise ValueError("Frame statistics mismatch")
    return {"episodes": len(rows), "frames": count, "successes": successes, "fps": info["fps"]}


def openpi(inputs: list[Path], out: Path, repo_id: str, count: int) -> dict:
    """Select the first training episodes without ever substituting failures."""
    if not re.fullmatch(r"[\w-]+/[\w.-]+", repo_id) or ".." in repo_id or count < 1:
        raise ValueError("Expected owner/name and positive training episode count")
    root = out / repo_id
    (root / "meta").mkdir(parents=True, exist_ok=False)
    tasks, reports, summaries, moments = [], [], [], []
    start = 0
    layout = None
    for session in inputs:
        validate(session)
        base = session / "lerobot"
        info = json.loads((base / "meta/info.json").read_text())
        if CAMERA not in info["features"] or count > info["total_episodes"]:
            raise ValueError("OpenPI requires EE images and the requested number of episodes")
        schema = (info["robot_type"], info["ambench"], info["features"][CAMERA]["shape"])
        if layout is not None and layout != schema:
            raise ValueError("OpenPI sources must have matching robot, state, action and RGB layout")
        layout = schema
        outcome_path = session / "episode_outcomes.json"
        task = json.loads(outcome_path.read_text())["task"]
        rows = pq.read_table(base / "meta/episodes").to_pylist()
        selected, mapping = [], []
        for i, episode in enumerate(read(session)):
            if i >= count:
                break
            if not episode.success or len(rows[i]["tasks"]) != 1:
                raise ValueError(f"Failed episode or ambiguous task instruction in {session}, episode {i}")
            prompt = rows[i]["tasks"][0]
            if prompt not in tasks:
                tasks.append(prompt)
            length = len(episode.state) // 6
            if not length:
                raise ValueError("Episode shorter than one policy step")
            sample = slice(0, length * 6, 6)
            state = episode.state[sample]
            arrays = {
                "ee_image": episode.rgb[sample],
                "actions": episode.action[sample],
                "gripper_width": state[:, -1:],
            }
            if state.shape[-1] == 8:
                arrays.update(ee_pos=state[:, :3], ee_quat=state[:, 3:7])
            else:
                arrays.update(base_pos=state[:, :3], base_quat=state[:, 3:7], arm_joint_pos=state[:, 7:11])
            index = len(summaries)
            path = root / V2_PATH.format(episode_chunk=index // 1000, episode_index=index)
            features, summary = write_parquet(path, arrays, index, start, tasks.index(prompt), openpi=True)
            summaries.append({"episode_index": index, "tasks": [prompt], "length": length})
            moments.append({"episode_index": index, "stats": summary})
            start += length
            selected.append(i)
            mapping.append(
                {
                    "source_episode_index": i,
                    "output_episode_index": index,
                    "raw_frames": len(episode.state),
                    "logical_frames": length,
                }
            )
        reports.append(
            {
                "task_id": task,
                "robot_type": info["robot_type"],
                "selected_episode_indices": selected,
                "selected_successful_episodes": len(selected),
                "success_verified": True,
                "episode_outcomes_sha256": sha256(outcome_path),
                "episodes": mapping,
                "source_files_sha256": {
                    str(p.relative_to(base)): sha256(p) for p in sorted(base.rglob("*")) if p.is_file()
                },
            }
        )
    for name, records in (
        ("tasks", [{"task_index": i, "task": task} for i, task in enumerate(tasks)]),
        ("episodes", summaries),
        ("episodes_stats", moments),
    ):
        (root / "meta" / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, allow_nan=False) + "\n" for row in records)
        )
    info = {
        "codebase_version": "v2.1",
        "fps": 20,
        "robot_type": "am_bench",
        "total_episodes": len(summaries),
        "total_frames": start,
        "total_tasks": len(tasks),
        "total_chunks": (len(summaries) + 999) // 1000,
        "chunks_size": 1000,
        "total_videos": 0,
        "splits": {"train": f"0:{len(summaries)}"},
        "data_path": V2_PATH,
        "video_path": None,
        "features": features,
        "ambench": {
            "openpi_export": {
                "source_action_semantics": layout[1]["action_semantics"],
                "target_hz": 20,
                "schema": "openpi_am_bench",
                "lerobot_version": "v2.1",
                "include_base_image": False,
            }
        },
    }
    write_json(root / "meta/info.json", info)
    result = {
        "repo_id": repo_id,
        "target_hz": 20,
        "include_base_image": False,
        "require_success": True,
        "success_verified": True,
        "total_episodes": len(summaries),
        "total_frames": start,
    }
    write_json(root / "ambench_openpi_export_report.json", result | {"sources": reports})
    return result


def replay(session: Path, index: int) -> dict:
    """Reapply native commands in MuJoCo and report pre-action drift and outcome."""
    from ambench_jax.env import Environment

    episode = next((e for i, e in enumerate(read(session)) if i == index), None)
    if episode is None or episode.seed < 0:
        raise ValueError("A native episode with a recorded reset seed is required")
    env = Environment(episode.task, **episode.options)
    try:
        obs, _ = env.reset(seed=episode.seed)
        error = 0.0
        for reference, action, residual in zip(episode.state, episode.action, episode.residual, strict=True):
            actual = env.state(obs)
            if actual[3:7] @ reference[3:7] < 0:
                actual[3:7] *= -1
            error = max(error, float(np.abs(actual - reference).max()))
            obs, _, success, timeout, _ = env.step(action, residual=residual)
            if success or timeout:
                break
        return {
            "seed": episode.seed,
            "steps": env.steps,
            "recorded_steps": len(episode.state),
            "max_abs_state_error": error,
            "success": success,
            "recorded_success": episode.success,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    create = commands.add_parser("export", help="Merge NPZ directories or canonical sessions into one v3 session")
    create.add_argument("--input", nargs="+", type=Path, required=True)
    create.add_argument("--out", type=Path, required=True)
    create.add_argument("--prompt", help="Override the task's default language instruction")
    create.add_argument("--successful-only", action="store_true")
    check = commands.add_parser("validate")
    check.add_argument("--input", type=Path, required=True)
    play = commands.add_parser("replay")
    play.add_argument("--input", type=Path, required=True)
    play.add_argument("--episode", type=int, default=0)
    convert = commands.add_parser("openpi")
    convert.add_argument("--input", nargs="+", type=Path, required=True)
    convert.add_argument("--out", type=Path, required=True)
    convert.add_argument("--repo-id", required=True)
    convert.add_argument("--train-episodes", type=int, default=80)
    args = parser.parse_args()
    if args.command == "export":
        result = export(args.input, args.out, args.prompt, args.successful_only)
    elif args.command == "validate":
        result = validate(args.input)
    elif args.command == "replay":
        result = replay(args.input, args.episode)
    else:
        result = openpi(args.input, args.out, args.repo_id, args.train_episodes)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
