"""Run the AM-Bench registry on native MuJoCo."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import av
import numpy as np

from . import PROFILES, PROMPTS
from .env import Environment
from .policy import OpenPIPlayer, Player, PressMotion, ScenePlayer, VisualServo
from .recording import Recorder

DEFAULT = "PressButton-Am-UAQuad-Abs-PID-Direct-v0"


def make_player(args: argparse.Namespace) -> Player:
    policy = None
    if getattr(args, "scene_jepa", None):
        return ScenePlayer(args.scene_jepa)
    if args.servo:
        policy = VisualServo(args.servo)
    elif args.motion:
        policy = PressMotion(args.motion, args.policy_seed, args.low_level)
    elif args.checkpoint:
        from ambench_jax_learn.policy import PairedPolicy, Policy

        if args.ensemble_with:
            policy = PairedPolicy(args.checkpoint, args.ensemble_with, args.policy_seed)
        else:
            policy = Policy(args.checkpoint, args.policy_seed)
        policy.max_target_distance = args.max_target_distance
        if args.execute is not None:
            policy.cfg = replace(policy.cfg, execute=args.execute)
    elif args.openpi:
        from ambench_jax_learn import OpenPIPolicy

        host, port = args.openpi.rsplit(":", 1)
        prompt = args.prompt or PROMPTS[PROFILES[args.task].task]
        policy = OpenPIPolicy(host, int(port), prompt, execute=args.execute or 8, seed=args.policy_seed)
        return OpenPIPlayer(policy, args.research_state, args.size)
    if args.detector:
        from ambench_jax_learn.detector import load_mask

        policy.mask = load_mask(args.detector)
    return Player(policy, args.research_state, args.size, hold=args.hold)


def evaluate(env: Environment, player: Player, args: argparse.Namespace, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    player.reset(env, obs)
    errors = []
    recording = (
        Recorder(env, args.out, 0 if args.no_rgb else args.size, args.base_rgb) if args.command == "record" else None
    )
    label = f"{env.profile.id}-{seed:08d}"
    if args.tracking:
        from .tracking.collect import Tracking

        tracking = Tracking(env, args.out / label)
    with ExitStack() as stack:
        videos = {}
        video_size = getattr(args, "video_size", None) or args.size
        # In-process encoding avoids forking an initialized JAX runtime.
        for name in dict.fromkeys(args.video):
            output = stack.enter_context(av.open(str(args.out / f"{label}-{name}.mp4"), mode="w"))
            stream = output.add_stream("libx264", rate=30, options={"preset": "veryfast"})
            stream.codec_context.width = stream.codec_context.height = video_size
            stream.codec_context.pix_fmt = "yuv420p"
            videos[name] = (output, stream)
        while True:
            if env.steps % 4 == 0:
                for name, (output, stream) in videos.items():
                    frame = av.VideoFrame.from_ndarray(env.render(name, video_size), format="rgb24")
                    output.mux(stream.encode(frame))
            action, residual = player.act(env, obs)
            if recording:
                recording.append(obs, action, residual)
            obs, _, success, timeout, info = env.step(action, residual=residual)
            if args.tracking:
                tracking.collect()
            measured = env.robot.base.xpos if env.profile.base_joint else env.robot.tool.xpos
            errors.append(float(np.linalg.norm(env.executed_action[:3] - measured)))
            if env.ended or (args.steps and env.steps >= args.steps):
                break
        for output, stream in videos.values():
            output.mux(stream.encode())
    if recording and success:
        recording.save_success()
    row = dict(
        task_id=env.profile.id,
        seed=seed,
        steps=env.steps,
        timeout=timeout,
        **info,
        tracking_rmse_m=float(np.sqrt(np.mean(np.square(errors)))),
    )
    if env.profile.task == "PressButton":
        row["plunger_m"] = float(env.data.joint("PlungerSlideJoint").qpos[0])
    if args.tracking:
        tracking.finish(row)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "eval", "record", "play", "matrix"))
    parser.add_argument("--task", default=DEFAULT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, help="Cap simulation steps per episode")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--video", nargs="+", choices=("ee", "base", "scene"), default=[])
    parser.add_argument("--video-size", type=int, help="Square video resolution, defaults to --size")
    cameras = parser.add_mutually_exclusive_group()
    cameras.add_argument("--no-rgb", action="store_true")
    cameras.add_argument("--base-rgb", action="store_true", help="Record synchronized base and wrist RGB")
    parser.add_argument("--raw-axes", action="store_true", help="Interpret joystick as centered 6-axis input in play")
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--robot-meshes", type=Path, help="Directory of converted Scorpion visual meshes")
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--execute", type=int, help="Number of ACT, DP or OpenPI actions executed before replanning")
    parser.add_argument("--low-level", type=Path, help="Track --motion waypoints with a BPTT servo checkpoint")
    parser.add_argument("--detector", type=Path, help="Use a learned wrist foreground model with --motion or --servo")
    parser.add_argument("--research-state", action="store_true", help="Original link-frame EE dataset")
    parser.add_argument("--prompt", help="Override the task's default language instruction")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--hold", action="store_true", help="Hold the initial pose with open fingers")
    modes.add_argument("--servo", type=Path)
    modes.add_argument("--motion", type=Path)
    modes.add_argument("--scene-jepa", type=Path, help="Plan from a calibrated reset RGB-D image")
    modes.add_argument(
        "--pretrained", action="store_true", help="Use the high-accuracy INTACT UAQuad PressButton bundle"
    )
    modes.add_argument("--checkpoint", help="Local ACT/DP/JEPA checkpoint or HTTP policy URL")
    parser.add_argument("--ensemble-with", type=Path, help="Average plans with a second compatible local checkpoint")
    parser.add_argument(
        "--max-target-distance", type=float, help="Limit position setpoints from measured pose in metres"
    )
    modes.add_argument("--openpi", help="OpenPI host:port")
    appearance = parser.add_mutually_exclusive_group()
    appearance.add_argument("--visual-randomization", action="store_true")
    appearance.add_argument("--research-visuals", action="store_true", help="Approximate historical PressButton colors")
    for flag in ("saturation", "drag", "ground-effect", "wall-effect"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument("--action-noise", type=float, default=0.0)
    parser.add_argument("--observation-noise", type=float, default=0.0)
    parser.add_argument("--wind", type=float, nargs=3, default=(0.0, 0.0, 0.0), help="World-frame force in N")
    parser.add_argument("--response-time", type=float, default=0.0, help="Rotor time constant, seconds")
    parser.add_argument("--acceleration-limit", type=float, help="Maximum normalized rotor speed change per second")
    parser.add_argument("--ik", choices=("analytic", "bounded"), default="analytic")
    parser.add_argument("--tracking", action="store_true", help="Log per-step telemetry and plot tracking errors")
    args = parser.parse_args()
    if args.command == "list":
        print("\n".join(sorted(PROFILES)))
        return
    if vars(args).pop("pretrained"):
        if args.task != DEFAULT or args.command == "matrix" or args.detector or args.low_level:
            parser.error("--pretrained contains the UAQuad PressButton detector, motion and servo")
        from .pretrained import resolve

        try:
            args.motion, args.detector, args.low_level = resolve()
        except (ValueError, OSError) as error:
            parser.error(str(error))
    if args.episodes < 1 or (args.steps is not None and args.steps < 1) or args.task not in PROFILES:
        parser.error("Use a registered task and positive episode and step counts")
    if args.research_visuals and (args.command == "matrix" or PROFILES[args.task].task != "PressButton"):
        parser.error("--research-visuals requires an individual PressButton task")
    if (args.command == "record" or args.video or args.tracking) and not args.out:
        parser.error("Recording requires --out")
    if args.command == "play" and (args.tracking or args.video):
        parser.error("Use eval for tracking and video. For interactive demos use play --out DIR.")
    if args.command == "matrix" and any((args.checkpoint, args.servo, args.motion, args.scene_jepa, args.openpi)):
        parser.error("A single policy cannot serve all action layouts. Use eval --task with a compatible policy.")
    if args.scene_jepa and (
        args.research_state or args.research_visuals or args.visual_randomization or args.robot_meshes
    ):
        parser.error("--scene-jepa uses the native calibrated scene and tool frames")
    if args.detector and not (args.motion or args.servo):
        parser.error("--detector requires a visual servo or goal-conditioned motion policy")
    if args.low_level and not args.motion:
        parser.error("--low-level requires a --motion checkpoint")
    if args.ensemble_with and (not args.checkpoint or not Path(args.checkpoint).is_file()):
        parser.error("--ensemble-with requires a local --checkpoint")
    if args.max_target_distance is not None and (
        not args.checkpoint or not np.isfinite(args.max_target_distance) or args.max_target_distance <= 0
    ):
        parser.error("--max-target-distance requires a positive finite distance and --checkpoint")
    if args.execute is not None and (not (args.checkpoint or args.openpi) or args.execute < 1):
        parser.error("--execute requires a positive step count and --checkpoint or --openpi")
    if not 1 <= args.size <= 1280:
        parser.error("Size must be in [1, 1280]")
    if args.video_size is not None and not args.video:
        parser.error("--video-size requires --video")
    video_size = args.size if args.video_size is None else args.video_size
    if args.video and (not 2 <= video_size <= 1280 or video_size % 2):
        parser.error("Video size must be even and in [2, 1280]")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    options = {
        k: getattr(args, k)
        for k in (
            "substeps",
            "drag",
            "wall_effect",
            "ground_effect",
            "saturation",
            "action_noise",
            "observation_noise",
            "wind",
            "response_time",
            "acceleration_limit",
            "ik",
            "visual_randomization",
            "research_visuals",
            "robot_meshes",
        )
    }
    player = make_player(args)
    if args.command == "play":
        from .gui import play

        play(
            args.task,
            player,
            args.seed,
            options,
            args.steps,
            args.out,
            0 if args.no_rgb else args.size,
            args.raw_axes,
            args.base_rgb,
        )
        return
    profiles = PROFILES if args.command == "matrix" else [args.task]
    results = []
    for task_id in profiles:
        with Environment(task_id, **options) as env:
            for seed in range(args.seed, args.seed + args.episodes):
                row = evaluate(env, player, args, seed)
                print(json.dumps(row), flush=True)
                results.append(row)
    summary = dict(
        trials=len(results),
        successes=sum(row["success"] for row in results),
        timeouts=sum(row["timeout"] for row in results),
    )
    print(json.dumps(summary))
    if args.out:
        checkpoint = args.servo or args.motion or args.scene_jepa or args.checkpoint
        if checkpoint and Path(checkpoint).is_file():
            summary["sha256"] = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        if args.ensemble_with:
            summary["ensemble_sha256"] = hashlib.sha256(args.ensemble_with.read_bytes()).hexdigest()
        if args.detector:
            summary["detector_sha256"] = hashlib.sha256(args.detector.read_bytes()).hexdigest()
        if args.low_level:
            summary["low_level_sha256"] = hashlib.sha256(args.low_level.read_bytes()).hexdigest()
        if args.openpi:
            summary["openpi"] = {
                "server": player.policy.metadata,
                "episode_seed": player.policy.episode_seed,
                "execute": player.policy.execute,
                "stride": player.policy.stride,
                "prompt": player.policy.prompt,
            }
        report = dict(config=vars(args), summary=summary, results=results)
        (args.out / "results.json").write_text(json.dumps(report, default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
