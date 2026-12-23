"""Repeatable single-skill trials on randomly placed objects. Object poses are read from the simulator."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .arm import Arm, Unreachable
from .scene import OBJECTS, Placement, build_model

LIFTED = 0.05  # metres above the resting height
UPRIGHT = np.cos(np.radians(15))


@dataclass
class Result:
    seed: int
    ok: bool
    note: str
    error_mm: float = 0.0


def move_aside_trial(seed: int, kind: str = "cup") -> Result:
    """Move a cup 8 to 20 cm away. Success: standing upright within 2 cm of the goal."""
    rng = np.random.default_rng(seed)
    start = rng.uniform([0.20, -0.12], [0.30, 0.12])
    while True:
        goal = rng.uniform([0.18, -0.18], [0.30, 0.18])
        if 0.08 < np.linalg.norm(goal - start) < 0.20:
            break
    model = build_model({"object": Placement(kind, *start)})
    data = mujoco.MjData(model)
    arm = Arm.in_sim(model, data)
    try:
        arm.move_aside(start, goal, width=OBJECTS[kind].size[0], height=grasp_height(kind))
    except Unreachable as e:
        return Result(seed, False, f"unreachable: {e}")
    arm.step(0.5)
    body = data.body("object")
    error = float(np.linalg.norm(body.xpos[:2] - goal))
    if body.xmat[8] < UPRIGHT:
        return Result(seed, False, "fell over", error * 1000)
    return Result(seed, error < 0.02, "ok" if error < 0.02 else "missed goal", error * 1000)


def grasp_trial(seed: int, kind: str = "mouse") -> Result:
    """Pick up a randomly placed and rotated object. Success: still held 1 s after lifting."""
    rng = np.random.default_rng(seed)
    x, y, yaw = rng.uniform(0.18, 0.30), rng.uniform(-0.12, 0.12), rng.uniform(-np.pi / 2, np.pi / 2)
    size = OBJECTS[kind].size
    model = build_model({"object": Placement(kind, x, y, yaw)})
    data = mujoco.MjData(model)
    arm = Arm.in_sim(model, data)
    try:
        arm.grasp((x, y), yaw + np.pi / 2, width=size[1], height=grasp_height(kind))
    except Unreachable as e:
        return Result(seed, False, f"unreachable: {e}")
    arm.step(1.0)
    held = data.body("object").xpos[2] - size[2] / 2 > LIFTED
    return Result(seed, bool(held), "ok" if held else "not lifted")


def grasp_height(kind: str) -> float:
    """Fingertip height for a grasp: low on flat objects, mid-height on upright ones."""
    tall = OBJECTS[kind].size[2]
    return tall * 0.45 if OBJECTS[kind].is_round else min(0.012, tall / 2)
