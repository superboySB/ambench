# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Construct a sampled MuJoCo scene by AM-Bench task family."""

from .base import Task
from .fixtures import OpenDoor, PressButton, PullLever, PushSlider, RotateValve
from .inspection import NDT, PegInHole, WipeWindow
from .transport import CabinetPickPlace, FrameAssembly, LemonHarvesting, TossBall

TASKS = {
    cls.__name__: cls
    for cls in (
        CabinetPickPlace,
        FrameAssembly,
        LemonHarvesting,
        TossBall,
        NDT,
        PegInHole,
        WipeWindow,
        OpenDoor,
        PressButton,
        PullLever,
        PushSlider,
        RotateValve,
    )
}


def create_task(name: str, robot: str, seed: int, fast: bool = False) -> Task:
    if name not in TASKS:
        raise ValueError(f"Unknown task family {name!r}")
    return TASKS[name](robot, seed, fast)
