# SPDX-License-Identifier: Apache-2.0
"""Read, validate and export AM-Bench UMI Zarr v2 datasets."""

from __future__ import annotations

import argparse
import io
import json
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import zarr
from numcodecs.abc import Codec
from numcodecs.compat import ndarray_copy
from numcodecs.registry import codec_registry, register_codec
from PIL import Image
from scipy.spatial.transform import Rotation

from .data import BASE_CAMERA, Trajectory, episodes, resize, rotations


class LegacyJpeg2k(Codec):
    """Read the single-frame JPEG 2000 chunks from historical UMI exports."""

    codec_id = "imagecodecs_jpeg2k"

    def __init__(self, **options):
        self.options = options

    def encode(self, buf):
        raise NotImplementedError("Legacy JPEG 2000 is read-only")

    def decode(self, buf, out=None):
        with Image.open(io.BytesIO(buf), formats=["JPEG2000"]) as image:
            return ndarray_copy(np.asarray(image.convert("RGB")), out)


if LegacyJpeg2k.codec_id not in codec_registry:
    register_codec(LegacyJpeg2k)


def encode(state: np.ndarray, action: np.ndarray, rgb: np.ndarray) -> dict[str, np.ndarray]:
    n = len(state)
    if not n or state.ndim != 2 or state.shape[1] not in (8, 12) or state.shape != action.shape:
        raise ValueError("Expected matching nonempty 8D EE or 12D BaseJoint states and actions")
    if rgb.ndim != 4 or len(rgb) != n or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected one uint8 wrist RGB frame per step")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("Nonfinite states or actions")
    base = state.shape[1] == 12
    body = "base" if base else "eef"
    demo = "robot0_base_demo" if base else "robot0_demo"
    pose = np.column_stack((state[:, :3], rotations(state).as_rotvec())).astype(np.float32)
    data = {
        f"robot0_{body}_pos": pose[:, :3],
        f"robot0_{body}_rot_axis_angle": pose[:, 3:],
        f"{demo}_start_pose": np.repeat(pose[:1], n, axis=0),
        f"{demo}_end_pose": np.repeat(pose[-1:], n, axis=0),
        "robot0_gripper_width": state[:, -1:],
        "camera0_rgb": rgb,
        "action": np.column_stack((action[:, :3], rotations(action).as_rotvec(), action[:, 7:])).astype(np.float32),
    }
    if base:
        data["robot0_joint_pos"] = state[:, 7:11]
    return data


def export(source: Path, out: Path, size: int, base_camera: bool = False) -> None:
    if size < 1:
        raise ValueError("Image size must be positive")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        folder = Path(work) / "data.zarr"
        root = zarr.open_group(str(folder), mode="w")
        data = root.create_group("data")
        ends = []
        base_frames = episodes(source, size, camera=BASE_CAMERA) if base_camera else None
        for trajectory in episodes(source, size):
            arrays = encode(*trajectory)
            if base_frames is not None:
                arrays["camera1_rgb"] = next(base_frames)[2]
                if arrays["camera1_rgb"].shape != arrays["camera0_rgb"].shape:
                    raise ValueError("Mismatched camera frames")
            n = len(arrays["action"])
            if ends and arrays["action"].shape[1:] != data["action"].shape[1:]:
                raise ValueError("Cannot combine EE and BaseJoint in one store")
            for key, array in arrays.items():
                if not ends:
                    chunks = (1 if key.endswith("_rgb") else 1024, *array.shape[1:])
                    data.create_dataset(key, data=array, chunks=chunks)
                else:
                    data[key].append(array)
            ends.append((ends[-1] if ends else 0) + n)
        if not ends:
            raise ValueError("No episodes")
        root.create_group("meta").create_dataset("episode_ends", data=np.asarray(ends, dtype=np.int64))
        if out.suffix == ".zip":
            archive = Path(work) / "data.zarr.zip"
            with zarr.ZipStore(str(archive), mode="w") as store:
                zarr.copy_store(root.store, store)
            archive.rename(out)
        else:
            folder.rename(out)


def read(path: Path, size: int | None = None, *, camera: str = "camera0_rgb") -> Iterator[Trajectory]:
    """Validate each episode and decode rotvec to WXYZ. None keeps native RGB and zero skips it."""
    store = zarr.DirectoryStore(str(path)) if path.is_dir() else zarr.ZipStore(str(path), mode="r")
    try:
        root = zarr.open_group(store=store, mode="r")
        data = root["data"]
        ends = root["meta/episode_ends"][:]
        if (
            ends.ndim != 1
            or ends.dtype.kind not in "iu"
            or not len(ends)
            or ends[0] < 1
            or np.any(ends[1:] <= ends[:-1])
        ):
            raise ValueError("Expected strictly increasing positive integer episode_ends")
        n = int(ends[-1])
        shape = data["action"].shape
        if shape not in ((n, 7), (n, 11)):
            raise ValueError("Expected 7D EE or 11D BaseJoint actions ending at the last episode boundary")
        base = shape[1] == 11
        body = "base" if base else "eef"
        demo = "robot0_base_demo" if base else "robot0_demo"
        pos, rot = f"robot0_{body}_pos", f"robot0_{body}_rot_axis_angle"
        required = {pos, rot, f"{demo}_start_pose", f"{demo}_end_pose", "camera0_rgb", "robot0_gripper_width"}
        if base:
            required.add("robot0_joint_pos")
        missing = required.difference(data.keys())
        if missing:
            raise ValueError(f"Missing UMI arrays: {sorted(missing)}")
        numeric = []
        for key, array in data.arrays():
            if not array.shape or array.shape[0] != n:
                raise ValueError(f"Inconsistent step count for {key}")
            if key.endswith("_rgb"):
                if array.ndim != 4 or array.shape[-1] != 3 or min(array.shape[1:]) < 1 or array.dtype != np.uint8:
                    raise ValueError(f"Invalid RGB array {key}")
            elif key.startswith("robot0_") or key == "action":
                width = {"robot0_gripper_width": 1, "robot0_joint_pos": 4, "action": shape[1]}.get(
                    key, 6 if key.endswith("_pose") else 3
                )
                if array.shape != (n, width) or array.dtype.kind != "f":
                    raise ValueError(f"Invalid numeric array {key}")
                numeric.append(key)

        start = 0
        for end in ends.tolist():
            values = {key: data[key][start:end] for key in numeric}
            if not all(np.isfinite(x).all() for x in values.values()):
                raise ValueError("Nonfinite UMI data")
            pose = np.column_stack((values[pos], values[rot]))
            for label, index in (("start", 0), ("end", -1)):
                if not np.allclose(values[f"{demo}_{label}_pose"], pose[index], atol=1e-6):
                    raise ValueError(f"Inconsistent {label} pose")
            quat = Rotation.from_rotvec(values[rot]).as_quat(canonical=True)[:, [3, 0, 1, 2]]
            parts = [values[pos], quat]
            if base:
                parts.append(values["robot0_joint_pos"])
            state = np.column_stack([*parts, values["robot0_gripper_width"]]).astype(np.float32)
            action = values["action"]
            quat = Rotation.from_rotvec(action[:, 3:6]).as_quat(canonical=True)[:, [3, 0, 1, 2]]
            action = np.column_stack((action[:, :3], quat, action[:, 6:])).astype(np.float32)
            rgb = np.empty((end - start, 0), dtype=np.uint8)
            if size != 0:
                rgb = data[camera][start:end]
                if size and rgb.shape[1:3] != (size, size):
                    rgb = np.stack([resize(frame, size) for frame in rgb])
            yield state, action, rgb
            start = end
    finally:
        store.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "import", "validate"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--base-camera", action="store_true", help="Also process camera1_rgb")
    args = parser.parse_args(argv)
    if args.command != "validate" and args.out is None:
        parser.error("--out is required for export or import")
    if args.image_size is not None and args.image_size < 1:
        parser.error("Image size must be positive")
    if args.command == "export":
        export(args.input, args.out, args.image_size or 224, args.base_camera)
        return
    if args.command == "import":
        args.out.mkdir(parents=True, exist_ok=False)
    steps = 0
    base_frames = read(args.input, camera="camera1_rgb") if args.base_camera else None
    for count, (state, action, rgb) in enumerate(read(args.input), start=1):
        if args.image_size and rgb.shape[1:3] != (args.image_size, args.image_size):
            raise ValueError("Unexpected camera0_rgb resolution")
        steps += len(state)
        extra = {}
        if base_frames is not None:
            extra["base_rgb"] = next(base_frames)[2]
            if extra["base_rgb"].shape != rgb.shape:
                raise ValueError("Mismatched camera frames")
        if args.command == "import":
            np.savez_compressed(args.out / f"episode-{count - 1:06d}.npz", state=state, action=action, rgb=rgb, **extra)
    print(json.dumps(dict(episodes=count, steps=steps, mode="ee" if state.shape[1] == 8 else "base_joint")))


if __name__ == "__main__":
    main()
