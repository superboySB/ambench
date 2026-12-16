# SPDX-License-Identifier: Apache-2.0
"""Rebuild a 120 Hz LeRobot v3 session from explicitly selected, successful AM-Bench episodes."""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from .canonical import ROBOTS, V3_PATH, Episode, aggregate, sha256, task_table, validate, write_json, write_parquet
from .data import BASE_CAMERA, CAMERA

_INDEX = {"episode_index", "frame_index", "index", "task_index"}
_STATE = "observation.state"
_RESIDUAL = "control.residual"


def file_hashes(root: Path) -> dict[str, str]:
    """Fingerprint even unreadable Parquet fragments without interpreting their contents."""
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Expected regular files and directories under {root}, found {path}")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = sha256(path)
    return result


def _snapshot(root: Path, selection: Path) -> dict:
    records = {"lerobot": file_hashes(root), "selection": sha256(selection)}
    for name in ("episode_outcomes.json", "checksums.json"):
        path = root.parent / name
        if path.is_symlink():
            raise ValueError(f"Refusing symbolic link {path}")
        if name == "episode_outcomes.json" or path.exists():
            records[name] = sha256(path)
    return records


def _check_layout(info: dict, task: str) -> None:
    features = info["features"]
    base = "-BaseJoint-" in task
    dim = 12 if base else 8
    expected = (
        ["base_pos", "base_quat", "arm_joint_pos", "gripper_width"] if base else ["ee_pos", "ee_quat", "gripper_width"]
    )
    if info.get("codebase_version") != "v3.0" or info.get("fps") != 120:
        raise ValueError("Expected LeRobot v3.0 at 120 Hz")
    if any(feature["dtype"] == "video" for feature in features.values()):
        raise ValueError("Recovery requires inline RGB images")
    if "-Am-" not in task or ROBOTS.get(task.split("-Am-")[1].split("-")[0]) != info["robot_type"]:
        raise ValueError("Task and robot_type disagree")
    metadata = info["ambench"]
    semantics = "base_joint_absolute" if base else "ee_absolute"
    if metadata.get("action_semantics") != semantics or metadata.get("state_keys") != expected:
        raise ValueError("Action semantics or state order disagree with task")
    required = {*_INDEX, "timestamp", _STATE, "action"}
    if not required <= features.keys() <= required | {CAMERA, BASE_CAMERA, _RESIDUAL}:
        raise ValueError("Unsupported or missing canonical features")
    widths = {_STATE: dim, "action": dim, _RESIDUAL: 3}
    for key, feature in features.items():
        shape = feature["shape"]
        if key in (CAMERA, BASE_CAMERA):
            if feature["dtype"] != "image" or len(shape) != 3 or shape[0] < 1 or shape[0] != shape[1] or shape[2] != 3:
                raise ValueError(f"Invalid image feature {key}")
        elif feature["dtype"] != ("int64" if key in _INDEX else "float32") or shape != [widths.get(key, 1)]:
            raise ValueError(f"Invalid numeric feature {key}")


def _decode(path: Path, index: int, n: int, task: str, features: dict) -> tuple[dict, int]:
    """Read one whole episode, including both cameras and the applied residual."""
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    if set(schema.names) != set(features) or len(schema.names) != len(features):
        raise ValueError(f"Parquet features disagree with meta/info.json in {path}")
    for name, feature in features.items():
        dtype = schema.field(name).type
        if feature["dtype"] == "image":
            if not pa.types.is_struct(dtype):
                raise ValueError(f"Expected inline image for {name}")
        elif name in _INDEX or name == "timestamp":
            if dtype != pa.from_numpy_dtype(feature["dtype"]):
                raise ValueError(f"Wrong scalar type for {name}")
        elif not (pa.types.is_list(dtype) or pa.types.is_fixed_size_list(dtype)) or dtype.value_type != pa.float32():
            raise ValueError(f"Expected float32 vector for {name}")
    if n > parquet.metadata.num_rows:
        raise ValueError(f"Episode {index} step_count exceeds shard length")
    values = {k: [] for k in features if k not in _INDEX and k != "timestamp"}
    start = None
    count = 0
    for batch in parquet.iter_batches(batch_size=32):
        for row in batch.to_pylist():
            if row["episode_index"] != index:
                continue
            if any(type(row[k]) is not int for k in _INDEX) or row["frame_index"] != count or row["task_index"] != 0:
                raise ValueError(f"Invalid frame, episode or task index in episode {index}")
            if start is None:
                start = row["index"]
            if start < 0 or row["index"] != start + count:
                raise ValueError(f"Discontinuous global index in episode {index}")
            if row["timestamp"] is None or not np.isclose(row["timestamp"], count / 120, rtol=0, atol=1e-5):
                raise ValueError(f"Invalid timestamp in episode {index} at frame {count}")
            for key, frames in values.items():
                value = row[key]
                if key in (CAMERA, BASE_CAMERA):
                    if not isinstance(value, dict) or not value.get("bytes"):
                        raise ValueError(f"Missing inline bytes for {key} in episode {index}")
                    with Image.open(io.BytesIO(value["bytes"])) as image:
                        if [image.height, image.width, 3] != features[key]["shape"]:
                            raise ValueError(f"Image size disagrees with metadata for {key}")
                        value = np.asarray(image.convert("RGB"))
                frames.append(value)
            count += 1
    if count != n or start is None:
        raise ValueError(f"Episode {index} has {count} frames, expected step_count {n}")
    arrays = {k: np.asarray(v, dtype=np.uint8 if k in (CAMERA, BASE_CAMERA) else np.float32) for k, v in values.items()}
    Episode(
        task,
        -1,
        True,
        arrays[_STATE],
        arrays["action"],
        arrays.get(CAMERA),
        "",
        {},
        arrays.get(_RESIDUAL, np.zeros((n, 3), np.float32)),
        arrays.get(BASE_CAMERA),
    ).check()
    return arrays, start


def recover(selection_json: Path, output_root: Path, repo_id: str | None = None) -> dict:
    """Recover into a new session directory, publishing only after validation."""
    selection_json = selection_json.resolve(strict=True)
    selection_sha = sha256(selection_json)
    selection = json.loads(selection_json.read_text())
    selected = selection["episodes"]
    ids = [row["episode_index"] for row in selected]
    if not ids or any(type(i) is not int or i < 0 for i in ids) or ids != sorted(set(ids)):
        raise ValueError("Select unique, strictly increasing nonnegative integer episode IDs")
    if repo_id is not None and (not re.fullmatch(r"[\w-]+/[\w.-]+", repo_id) or ".." in repo_id):
        raise ValueError("Expected a repository ID of the form owner/name")
    source = selection_json.parent / Path(selection["source_root"]).expanduser()
    if (source / "lerobot").is_dir():
        source = source / "lerobot"
    if source.is_symlink():
        raise ValueError("Refusing a symbolic link as the dataset root")
    source = source.resolve(strict=True)
    output = output_root.expanduser()
    if output.name == "lerobot":
        output = output.parent
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Recovery requires a new session directory: {output}")
    output = output.resolve()
    if output.is_relative_to(source.parent):
        raise ValueError("Recovery output must be outside the source session")

    before = _snapshot(source, selection_json)
    if selection_sha != before["selection"]:
        raise ValueError("Selection changed during recovery")
    inventory = before["lerobot"]
    session = source.parent
    checksums = json.loads((session / "checksums.json").read_text()) if "checksums.json" in before else None
    required = {"meta/info.json", "meta/tasks.parquet"}
    if "env_cfg.yaml" in inventory:
        required.add("env_cfg.yaml")
    for entry in selected:
        path = Path(entry["data_file"])
        if path.is_absolute() or ".." in path.parts or not path.is_relative_to("data") or path.suffix != ".parquet":
            raise ValueError("data_file must be a relative Parquet path under data/")
        key = path.as_posix()
        if key not in inventory or (source / path).resolve() != source / path:
            raise ValueError(f"Missing or unsafe data_file {key}")
        for field in ("data_sha256", "sha256"):
            if field in entry and entry[field] != inventory[key]:
                raise ValueError(f"SHA-256 mismatch for {key}")
        required.add(key)
    if checksums is not None:
        expected = {f"{source.name}/{k}": inventory[k] for k in required}
        expected["episode_outcomes.json"] = before["episode_outcomes.json"]
        for key, digest in expected.items():
            if checksums.get(key) != digest:
                raise ValueError(f"Missing or mismatched checksum for {key}")

    outcomes = json.loads((session / "episode_outcomes.json").read_text())
    task = outcomes["task"]
    info = json.loads((source / "meta/info.json").read_text())
    _check_layout(info, task)
    tasks = pq.read_table(source / "meta/tasks.parquet").to_pylist()
    if len(tasks) != 1 or tasks[0].get("task_index") != 0:
        raise ValueError("Expected a single task with task_index 0")
    prompt = tasks[0].get("__index_level_0__", tasks[0].get("task"))
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Missing task instruction")
    exported = {}
    for row in outcomes["episodes"]:
        if row.get("exported") is True:
            index = row.get("exported_episode_index")
            if type(index) is not int or index < 0 or index in exported:
                raise ValueError("Invalid or duplicate exported episode index")
            exported[index] = row
    for index in ids:
        row = exported.get(index, {})
        if row.get("termination_reason") != "success" or row.get("success", True) is not True:
            raise ValueError(f"Episode {index} lacks a successful exported outcome")
        if type(row.get("step_count")) is not int or row["step_count"] < 1:
            raise ValueError(f"Invalid step_count for episode {index}")
        if row.get("source_sha256") and not re.fullmatch(r"[0-9a-f]{64}", row["source_sha256"]):
            raise ValueError(f"Invalid source_sha256 for episode {index}")
        if "seed" in row and (type(row["seed"]) is not int or row["seed"] < 0):
            raise ValueError(f"Invalid reset seed for episode {index}")

    # Closed outcome records can establish global offsets even when the entire
    # meta/episodes directory is gone. A gap limits checks to relative order.
    offsets = {0: 0}
    for index in range(len(exported)):
        steps = exported.get(index, {}).get("step_count")
        if type(steps) is not int or steps < 1:
            break
        offsets[index + 1] = offsets[index] + steps

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".recovery-") as work:
        staged = Path(work) / "session"
        target = staged / "lerobot"
        (target / "meta/episodes/chunk-000").mkdir(parents=True)
        rows, restored, stats, mapping = [], [], [], []
        cursor = prior_end = 0
        for new_index, entry in enumerate(selected):
            index = entry["episode_index"]
            outcome = exported[index]
            n = outcome["step_count"]
            shard = Path(entry["data_file"]).as_posix()
            arrays, first = _decode(source / shard, index, n, task, info["features"])
            if (
                first < prior_end
                or (index in offsets and first != offsets[index])
                or (new_index and index == ids[new_index - 1] + 1 and first != prior_end)
            ):
                raise ValueError(f"Invalid global index range for episode {index}")
            prior_end = first + n
            chunk, file = divmod(new_index, 1000)
            path = target / V3_PATH.format(chunk_index=chunk, file_index=file)
            features, summary = write_parquet(path, arrays, new_index, cursor, 0, openpi=False)
            stats.append(summary)
            rows.append(
                {
                    "episode_index": new_index,
                    "tasks": [prompt],
                    "length": n,
                    "dataset_from_index": cursor,
                    "dataset_to_index": cursor + n,
                    "data/chunk_index": chunk,
                    "data/file_index": file,
                    "meta/episodes/chunk_index": 0,
                    "meta/episodes/file_index": 0,
                    **{f"stats/{k}/{name}": value for k, item in summary.items() for name, value in item.items()},
                }
            )
            provenance = dict(
                source_episode_index=index,
                source_seed=outcome.get("seed", outcomes.get("seed")),
                source_data_file=shard,
                source_data_sha256=inventory[shard],
            )
            restored.append({**outcome, **provenance, "episode_index": new_index, "exported_episode_index": new_index})
            mapping.append({**provenance, "output_episode_index": new_index, "frames": n, "source_start_index": first})
            cursor += n
            del arrays

        info.update(
            features=features,
            total_tasks=1,
            total_frames=cursor,
            total_episodes=len(ids),
            splits={"train": f"0:{len(ids)}"},
            chunks_size=1000,
            data_path=V3_PATH,
            video_path=None,
        )
        if repo_id is not None:
            info["repo_id"] = repo_id
        write_json(target / "meta/info.json", info)
        write_json(target / "meta/stats.json", aggregate(stats))
        pq.write_table(task_table(prompt), target / "meta/tasks.parquet")
        pq.write_table(pa.Table.from_pylist(rows), target / "meta/episodes/chunk-000/file-000.parquet")
        if "env_cfg.yaml" in inventory:
            shutil.copyfile(source / "env_cfg.yaml", target / "env_cfg.yaml")
        write_json(
            staged / "episode_outcomes.json",
            {
                "task": task,
                "episodes": restored,
                "successful_episodes": len(ids),
                "seed": outcomes.get("seed"),
                "status": "recovered_selected_successes",
                "source_session_status": outcomes.get("status"),
            },
        )
        result = validate(staged)
        if result["successes"] != len(ids) or result["frames"] != cursor:
            raise ValueError("Recovered session does not match the selection")
        report = {
            "status": "passed",
            "source_root": str(source),
            "source_file_sha256_before_and_after": inventory,
            "source_episode_outcomes_sha256": before["episode_outcomes.json"],
            "selection_sha256": selection_sha,
            "source_checksums_sha256": before.get("checksums.json"),
            "source_bytes_unchanged": True,
            "selected_source_episode_indices": ids,
            "episode_mapping": mapping,
            "output_repo_id": repo_id,
            "output_root": str(output / "lerobot"),
            "output_files_sha256": file_hashes(target),
            "statistics_writer": "ambench_jax_learn.canonical",
            "no_new_physics_episodes": True,
        }
        write_json(staged / "recovery_report.json", report)
        write_json(staged / "checksums.json", file_hashes(staged))
        if _snapshot(source, selection_json) != before:
            raise ValueError("Source bytes or selection changed during recovery")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    return {**result, "status": "passed", "output_root": str(output / "lerobot")}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-json", type=Path, required=True)
    parser.add_argument(
        "--output-root", "--out", type=Path, required=True, help="New session directory or its lerobot child"
    )
    parser.add_argument("--repo-id", help="Optional repository name to store in the recovered metadata")
    args = parser.parse_args(argv)
    print(json.dumps(recover(args.selection_json, args.output_root, args.repo_id)))


if __name__ == "__main__":
    main()
