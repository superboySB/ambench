"""AM-Bench environments for native MuJoCo evaluation."""

from dataclasses import dataclass

import gymnasium as gym


@dataclass(frozen=True)
class Profile:
    task: str
    robot: str
    controller: str
    base_joint: bool = False
    fast: bool = False

    @property
    def id(self) -> str:
        control = "BaseJoint-Abs" if self.base_joint else "Abs"
        version = "Fast-v0" if self.fast else "v0"
        return f"{self.task}-Am-{self.robot}-{control}-{self.controller}-Direct-{version}"


PROMPTS = {
    "CabinetPickPlace": "open the cabinet sliding door, pick up the red can, and place it on top of the cabinet",
    "FrameAssembly": "pick up the frame and install it on the four posts",
    "LemonHarvesting": "pick the yellow lemon and place it in the bin",
    "NDT": "hold the inspection tool at the marked point on the wall",
    "OpenDoor": "open the door",
    "PegInHole": "insert the peg into the hole",
    "PressButton": "press the button",
    "PullLever": "pull the lever upwards",
    "PushSlider": "push the slider to the right",
    "RotateValve": "rotate the valve clockwise",
    "TossBall": "toss the ball into the bin",
    "WipeWindow": "clear the red stain on the window",
}
TASKS = tuple(PROMPTS)
CONTROLLERS = {
    "EE": ("PID", "L1"),
    "FAHexa": ("PID", "L1", "MPC"),
    "OmniHexa": ("PID",),
    "UAQuad": ("PID",),
    "UAHexa": ("PID",),
}
PROFILES: dict[str, Profile] = {}
for _task in TASKS:
    _profiles = [Profile(_task, robot, ctrl) for robot, modes in CONTROLLERS.items() for ctrl in modes]
    if _task in {"PressButton", "PushSlider", "RotateValve"}:
        _profiles.extend(Profile(_task, "FAHexa", mode, base_joint=True) for mode in ("PID", "L1"))
    if _task in {"PressButton", "PushSlider", "RotateValve", "LemonHarvesting"}:
        _profiles.append(Profile(_task, "EE", "PID", fast=True))
    for _profile in _profiles:
        PROFILES[_profile.id] = _profile
        gym.register(_profile.id, entry_point="ambench_jax.env:PolicyObservation", kwargs={"task_id": _profile.id})
