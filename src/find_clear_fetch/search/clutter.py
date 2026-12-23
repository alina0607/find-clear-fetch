"""Random tables where several cups stand around and the target is somewhere out of sight."""

from dataclasses import dataclass

import numpy as np

from .geometry import Cup, Pose, Visibility, overlaps_cup, poses_to_array

# The detector still recognises a half-hidden mouse (10 of 10) but not one that is 75% hidden (3 of 10).
FOUND_AT = 0.5

# The arm reaches a ring around its shoulder, and the search area is the part of that ring in front of it.
SHOULDER_X = 0.0388
TARGET_REACH, CUP_REACH = (0.130, 0.280), (0.170, 0.300)
HALF_WIDTH = 0.17
CUP_RADIUS, CUP_HEIGHT = (0.030, 0.039), (0.070, 0.100)
CUP_COUNTS = (3, 4, 5)
MIN_GAP = 0.030  # between cups, so that a finger fits


@dataclass(frozen=True)
class Clutter:
    cups: list[Cup]
    target: Pose


def random_points(rng: np.random.Generator, n: int, reach: tuple[float, float]) -> np.ndarray:
    """Points spread evenly over the part of the reachable ring that belongs to the search area."""
    points = np.zeros((0, 2))
    while len(points) < n:
        xy = rng.uniform([0.12, -HALF_WIDTH], [SHOULDER_X + reach[1], HALF_WIDTH], (2 * n + 20, 2))
        distance = np.hypot(xy[:, 0] - SHOULDER_X, xy[:, 1])
        points = np.concatenate([points, xy[(distance > reach[0]) & (distance < reach[1])]])
    return points[:n]


def possible_poses(rng: np.random.Generator, n: int, cups: list[Cup]) -> np.ndarray:
    """`n` target poses, spread evenly over the search area, that do not touch any cup."""
    poses = np.zeros((0, 3))
    for _ in range(200):
        xy = random_points(rng, 2 * n, TARGET_REACH)
        batch = np.column_stack([xy, rng.uniform(-np.pi / 2, np.pi / 2, len(xy))])
        poses = np.concatenate([poses, batch[~overlaps_cup(batch, cups)]])
        if len(poses) >= n:
            return poses[:n]
    raise ValueError("the cups leave no room for the target")


def random_cups(rng: np.random.Generator, n: int) -> list[Cup]:
    cups: list[Cup] = []
    tries = 0
    while len(cups) < n:
        tries += 1
        if tries > 200:
            cups, tries = [], 0
        x, y = random_points(rng, 1, CUP_REACH)[0]
        cup = Cup(float(x), float(y), rng.uniform(*CUP_RADIUS), rng.uniform(*CUP_HEIGHT))
        if all(np.hypot(cup.x - o.x, cup.y - o.y) > cup.radius + o.radius + MIN_GAP for o in cups):
            cups.append(cup)
    return cups


def random_clutter(seed: int) -> Clutter:
    """Cups at random, then a target drawn evenly from every pose the camera cannot recognise."""
    rng = np.random.default_rng(seed)
    while True:
        cups = random_cups(rng, int(rng.choice(CUP_COUNTS)))
        poses = possible_poses(rng, 200, cups)
        hidden = poses[Visibility(poses, cups).fraction(np.ones(len(cups))) < FOUND_AT]
        if len(hidden):
            return Clutter(cups, Pose(*map(float, hidden[0])))


def is_found(clutter: Clutter, present) -> bool:
    seen = Visibility(poses_to_array([clutter.target]), clutter.cups).fraction(present)[0]
    return bool(seen >= FOUND_AT)
