"""Collect physical measurements after mj_step, including the terminal sample."""

from pathlib import Path

import numpy as np

from ..env import HZ, Environment
from .log import TrackingLog
from .metrics import finalize_tracking_log
from .plots import plot_tracking_log

ARM_REACH_M = {"FAHexa": 1.24, "UAHexa": 1.24, "UAQuad": 0.67, "OmniHexa": 0.5}


def rotation_error(q: np.ndarray, ref: np.ndarray) -> float:
    return float(2 * np.arccos(np.clip(abs(q @ ref), 0.0, 1.0)))


class Tracking:
    def __init__(self, env: Environment, out: Path) -> None:
        self.env, self.out = env, out
        self.reach = ARM_REACH_M.get(env.profile.robot)
        self.log = TrackingLog(out / "tracking.jsonl", {"task": env.profile.id, "seed": env.seed_value})
        self.log.start_rollout(rollout_idx=0)
        self.previous = None

    def collect(self) -> None:
        env = self.env
        robot = env.robot
        actual = robot.observe()
        action = env.executed_action
        base = robot.last_target
        delta = base[:3] - actual["base_pos"]
        low, high = robot.gripper_limits
        desired_width = 2 * low + (1 + np.clip(action[-1], -1.0, 1.0)) * (high - low)
        error = {
            "base_pos": delta,
            "base_pos_norm_m": np.linalg.norm(delta),
            "base_rot_rad": rotation_error(actual["base_quat"], base[3:7]),
            "gripper_width_m": desired_width - actual["gripper_width"][0],
        }
        if not env.profile.base_joint:
            ee_error = action[:3] - actual["ee_pos"]
            error.update(
                ee_pos=ee_error,
                ee_pos_norm_m=np.linalg.norm(ee_error),
                ee_rot_rad=rotation_error(actual["ee_quat"], action[3:7]),
            )
        if robot.arm_names:
            if self.reach:
                error["normalized_base_deviation"] = error["base_pos_norm_m"] / self.reach
                if "ee_pos_norm_m" in error:
                    error["normalized_ee_error"] = error["ee_pos_norm_m"] / self.reach
            joints = base[7:-1] - actual["arm_joint_pos"]
            error.update(
                joint=joints,
                joint_l2_rad=np.linalg.norm(joints),
                joint_abs_max_rad=np.max(np.abs(joints)),
                joint_mean_abs_rad=np.mean(np.abs(joints)),
            )
        control = {
            "base_tilt_rad": np.arccos(np.clip(robot.base.xmat[8], -1.0, 1.0)),
            "generalized_base_force": env.data.qfrc_applied[robot.twist],
        }
        if self.previous is not None:
            control.update(
                base_cmd_step_pos_norm_m=np.linalg.norm(base[:3] - self.previous[:3]),
                base_cmd_step_rot_rad=rotation_error(base[3:7], self.previous[3:7]),
            )
            if robot.arm_names:
                change = base[7:-1] - self.previous[7:-1]
                control.update(
                    joint_cmd_step_l2_rad=np.linalg.norm(change), joint_cmd_step_max_abs_rad=np.max(np.abs(change))
                )
        self.previous = base.copy()
        if robot.rotors:
            thrust = robot.thrust
            control.update(
                motor_thrusts=thrust,
                motor_min_thrust=thrust.min(),
                motor_max_thrust=thrust.max(),
                motor_mean_thrust=thrust.mean(),
                saturation_enabled=robot.rotors.saturation,
                motor_saturated=bool(np.any((thrust >= 23.0 - 1e-5) | (thrust <= 1e-5))),
                motor_outside_limits=bool(np.any((thrust > 23.0 + 1e-5) | (thrust < -1e-5))),
            )
        record = dict(
            dt=1 / HZ,
            step=env.steps,
            time_s=env.data.time,
            action=action,
            actual=actual,
            desired_base_joint=base,
            error=error,
            control=control,
            terminal=env.ended,
        )
        if robot.tilt_names:
            record["motor_tilt"] = dict(
                joint_names=robot.tilt_names,
                allocated_rad=robot.rotors.tilt,
                actual_post_step_rad=actual["motor_arm_joint_pos"],
                velocity_post_step_rad_s=env.data.qvel[robot.rates[-6:]],
            )
        self.log.write_timestep(rollout_idx=0, record=record)

    def finish(self, row: dict) -> None:
        reason = "success" if row["success"] else ("timeout" if row["timeout"] else "step_limit")
        flags = list(row.get("ever_achieved", row["subtasks"]).values())
        self.log.finish_rollout(
            rollout_idx=0,
            success=row["success"],
            executed_steps=row["steps"],
            subtask_completion=float(np.mean(flags)) if flags else None,
            termination_reason=reason,
            summary=row,
        )
        finalize_tracking_log(self.log, self.out)
        plot_tracking_log(self.log.path)
