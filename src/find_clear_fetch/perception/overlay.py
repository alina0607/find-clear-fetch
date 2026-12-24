"""Lay several views of the same snacks over each other.

The arm's joints have some play, so that each view is shifted and turned against the others by up to two
centimetres, which is as much as the distance between two snacks. Near its edge a picture is also a little
stretched. The pattern of the snacks themselves shows how the views belong together.
"""

from collections.abc import Iterator
from itertools import combinations

import numpy as np

MOST_SHIFT, MOST_TURN = 0.035, np.radians(12)  # by which a view can be wrong, metres
FITS = 0.008  # metres between the same snack in two views that lie over each other
SAME = 0.018  # metres between the same snack in two views near the edge of a picture
ENOUGH = 5  # snacks in both views from which on the stretching can be told


def aligned(seen: np.ndarray, known: np.ndarray) -> np.ndarray:
    """`seen` shifted and turned so that as many snacks as possible lie on `known` ones."""
    return max([seen, *_moved(seen, known)], key=lambda spots: _fit(spots, known))


def _moved(seen: np.ndarray, known: np.ndarray) -> Iterator[np.ndarray]:
    """`seen` in every way in which two of them lie on two `known` ones."""
    length = np.linalg.norm(known[:, None] - known[None], axis=2)
    for a, b in combinations(seen, 2):
        side = b - a
        for k, m in np.argwhere(np.abs(length - np.linalg.norm(side)) < FITS):
            other = known[m] - known[k]
            turn = np.arctan2(side[0] * other[1] - side[1] * other[0], side @ other)
            if k == m or abs(turn) > MOST_TURN:
                continue
            c, s = np.cos(turn), np.sin(turn)
            moved = (seen - (a + b) / 2) @ np.array([[c, s], [-s, c]]) + (known[k] + known[m]) / 2
            if np.linalg.norm(moved.mean(axis=0) - seen.mean(axis=0)) < MOST_SHIFT:
                yield moved


def _fit(seen: np.ndarray, known: np.ndarray) -> tuple[int, float]:
    """Snacks that lie on each other, and how well they do."""
    if not len(seen) or not len(known):
        return 0, 0.0
    away = np.linalg.norm(seen[:, None] - known[None], axis=2)
    near = away.min(axis=0)[away.min(axis=0) < FITS]
    return len(near), -float(near.sum())


def pairs(seen: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Which of `seen` is which of `known`: those that are nearest to each other."""
    if not len(seen) or not len(known):
        return np.zeros((0, 2), int)
    away = np.linalg.norm(seen[:, None] - known[None], axis=2)
    nearest = away.argmin(axis=1)
    return np.array(
        [(i, k) for i, k in enumerate(nearest) if away[i, k] < SAME and away[:, k].argmin() == i], int
    ).reshape(-1, 2)


def stretched(seen: np.ndarray, known: np.ndarray) -> np.ndarray:
    """`seen`, already about right, stretched so that it fits `known` as well as possible."""
    for _ in range(3):
        same = pairs(seen, known)
        if len(same) < ENOUGH:
            break
        flat = np.column_stack([seen, np.ones(len(seen))])
        change = np.linalg.lstsq(flat[same[:, 0]], known[same[:, 1]], rcond=None)[0]
        seen = flat @ change
    return seen


def together(views: list[np.ndarray]) -> np.ndarray:
    """Every snack that some view shows, once. The view with the most snacks counts as right."""
    found = np.zeros((0, 2))
    for seen in sorted(views, key=len, reverse=True):
        moved = stretched(aligned(seen, found), found)
        new = np.setdiff1d(np.arange(len(seen)), pairs(moved, found)[:, 0])
        found = np.vstack([found, moved[new]])
    return found
