"""Random tables where several cups stand around and the target is somewhere out of sight."""

from dataclasses import dataclass

import numpy as np

from .geometry import Cup, Pose, Visibility, overlaps_cup, poses_to_array

# The detector still recognises a half-hidden mouse (10 of 10) but not one that is 75% hidden (3 of 10).
FOUND_AT = 0.5
# Scenes start with the target almost out of sight, or in the strict version with nothing showing at all.
HIDDEN_AT = 0.05

# The arm reaches a ring around its shoulder, and the search area is the part of that ring in front of it.
SHOULDER_X = 0.0388
TARGET_REACH, CUP_REACH = (0.130, 0.280), (0.170, 0.300)
HALF_WIDTH = 0.17
CUP_RADIUS, CUP_HEIGHT = (0.030, 0.039), (0.070, 0.100)
CUP_COUNTS = (3, 4, 5)
MIN_GAP = 0.030  # between cups, so that a finger fits

# Where moved cups go: beside the arm, out of the way of every line of sight into the search area.
PARKING = [(0.04, 0.29), (0.04, 0.16), (-0.05, 0.225), (0.04, -0.29), (0.04, -0.16), (-0.05, -0.225)]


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


def possible_poses(rng: np.random.Generator, n: int, cups: list[Cup], target: str = "mouse") -> np.ndarray:
    """`n` target poses, spread evenly over the search area, that do not touch any cup."""
    poses = np.zeros((0, 3))
    for _ in range(200):
        xy = random_points(rng, 2 * n, TARGET_REACH)
        batch = np.column_stack([xy, rng.uniform(-np.pi / 2, np.pi / 2, len(xy))])
        poses = np.concatenate([poses, batch[~overlaps_cup(batch, cups, target)]])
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


def random_layout(
    rng: np.random.Generator, strict: bool = False, target: str = "mouse"
) -> tuple[list[Cup], np.ndarray]:
    """Random cups, plus target poses drawn evenly from everywhere that is hidden from the camera."""
    while True:
        cups = random_cups(rng, int(rng.choice(CUP_COUNTS)))
        try:
            poses = possible_poses(rng, 500, cups, target)
        except ValueError:  # too crowded, try another layout
            continue
        hidden = poses[Visibility(poses, cups, target).fraction(np.ones(len(cups))) < HIDDEN_AT]
        if strict and len(hidden):
            hidden = hidden[Visibility(hidden, cups, target, per_side=15).fraction(np.ones(len(cups))) == 0]
        if len(hidden):
            return cups, hidden


def random_clutter(seed: int, strict: bool = False) -> Clutter:
    cups, hidden = random_layout(np.random.default_rng(seed), strict)
    return Clutter(cups, Pose(*map(float, hidden[0])))


def visible_share(clutter: Clutter, present) -> float:
    return float(Visibility(poses_to_array([clutter.target]), clutter.cups).fraction(present)[0])


def misjudge(cups: list[Cup], sigma: float, rng: np.random.Generator) -> list[Cup]:
    """Cups as a robot with imperfect measurements would report them.

    Positions are off by `sigma` metres (standard deviation, per axis), radius and height by half of that.
    """
    return [
        Cup(
            c.x + rng.normal(0, sigma),
            c.y + rng.normal(0, sigma),
            max(0.015, c.radius + rng.normal(0, sigma / 2)),
            max(0.040, c.height + rng.normal(0, sigma / 2)),
        )
        for c in cups
    ]
