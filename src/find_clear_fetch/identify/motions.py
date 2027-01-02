"""Movements that show what the motors do, and the check that nothing is in their way.

Each joint moves alone: in small stairs (slack and sag), at an even slow and quick speed (delay and rate) and
in waves that get quicker. Then all joints move together in random waves. Nothing is fitted to these, so they
test whether the model has understood the motors or only learned the movements by heart.
"""

from collections.abc import Iterator
from itertools import product

import mujoco
import numpy as np

from find_clear_fetch.robot.sim import SimRobot
from find_clear_fetch.sim.arm import REST, Arm
from find_clear_fetch.sim.scene import build_model

# In the first the weight pulls the shoulder back, in the second forwards, so sag and slack can be told apart.
POSES = {"folded": np.array([0.0, -1.3, 0.0, 0.9, 0.0]), "stretched": np.array([0.0, -0.5, 0.0, 0.4, 0.0])}
REACH = np.radians([20, 9, 9, 15, 30])  # how far each joint moves to either side
STAIR, ON_STAIR = np.radians(3), 0.5  # radians and seconds
EVEN = np.radians([10, 40])  # radians per second
WAVES, WAVE_SECONDS = (0.2, 1.2), 6.0  # Hz at the start and at the end
FASTEST = np.radians(45)  # per second, in the waves
MIXED_SECONDS = 60.0
SPACE = 0.04  # metres between the sagging arm and the table
SAG = np.radians([0, 14, 15, 5, 0])  # more than weak motors with the heaviest payload should hang down


def alone(pose: np.ndarray, step: float) -> Iterator[tuple[str, np.ndarray]]:
    """(name, goals) for each joint by itself, `step` seconds apart. Each begins and ends at `pose`."""
    for j, reach in enumerate(REACH):
        up = np.arange(1, int(reach / STAIR) + 1) * STAIR
        levels = np.r_[up, up[-2::-1], 0, -up, -up[-2::-1], 0]
        corners = np.array([0, reach, -reach, 0])
        ways = {"stairs": np.repeat(levels, round(ON_STAIR / step))}
        for name, speed in zip(("slow", "quick"), EVEN, strict=True):
            at = np.r_[0, np.cumsum(np.abs(np.diff(corners)))] / speed
            ways[name] = np.interp(np.arange(0, at[-1] + step, step), at, corners)
        t = np.arange(0, WAVE_SECONDS + step, step)
        hertz = np.interp(t, [0, WAVE_SECONDS], WAVES)
        high = np.minimum(reach, FASTEST / (2 * np.pi * hertz))
        ways["waves"] = high * np.sin(2 * np.pi * np.cumsum(hertz) * step) * _fade(t)
        for name, way in ways.items():
            goals = np.tile(pose, (len(way), 1))
            goals[:, j] += way
            yield f"{j} {name}", goals


def together(pose: np.ndarray, step: float, seed: int) -> np.ndarray:
    rng, t = np.random.default_rng(seed), np.arange(0, MIXED_SECONDS, step)
    hertz, phase = rng.uniform(0.08, 0.5, (3, 5)), rng.uniform(0, 2 * np.pi, (3, 5))
    waves = np.sin(2 * np.pi * hertz * t[:, None, None] + phase).mean(1)
    quickest = (2 * np.pi * hertz).mean(0) * REACH
    return pose + waves * REACH * np.minimum(1, FASTEST / quickest) * _fade(t)[:, None]


def _fade(t: np.ndarray) -> np.ndarray:
    return np.clip(np.minimum(t, t[-1] - t), 0, 1)


def check(goals: np.ndarray, hand_camera: np.ndarray | None = None) -> float:
    """Metres that stay free above the table, also if the arm sags. 0 if the arm would hit itself."""
    model = build_model({}, hand_camera=hand_camera)
    data = mujoco.MjData(model)
    arm = Arm(SimRobot(model, data), model)
    table, line = model.geom("table").id, np.zeros(6)
    moving = [
        g
        for g in range(model.ngeom)
        if arm._part[model.geom_bodyid[g]]
        and model.geom_contype[g]
        and model.body(model.geom_bodyid[g]).name not in ("base", "shoulder")  # these never leave their place
    ]
    free = np.inf
    for q in goals:
        for lift, elbow in product((0, 1, -1), repeat=2):
            data.qpos[arm.qadr] = q + SAG * [0, lift, elbow, elbow, 0]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            if arm._collides(data):
                return 0.0
            free = min(free, *(mujoco.mj_geomDistance(model, data, g, table, 0.3, line) for g in moving))
    return float(free)


def everything(step: float) -> np.ndarray:
    """All goals of one round, with the ways there and back."""
    parts = []
    for k, pose in enumerate(POSES.values()):
        parts += [np.linspace(REST, pose, 40), *(g for _, g in alone(pose, step)), together(pose, step, k)]
    return np.concatenate(parts)
