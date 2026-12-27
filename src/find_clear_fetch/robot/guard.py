"""Hold the arm still while a person or an animal is within its reach, or while nobody can tell."""

import threading
import time
from collections.abc import Callable

import numpy as np

from find_clear_fetch.perception.table_camera import LIVING, Lens, Masks, on_table, sight

REACH = 0.50  # metres from the arm's base
INSIDE = 0.25  # share of an outline over the reachable part of the table that also counts as too close
RAISED = 0.05  # share of a person's outline in front of the arm's space that is too close
LARGE = 0.05  # share of the picture
EVERY = 0.2  # seconds
AGREE = 3  # pictures in a row without anybody before the arm goes on
BLIND = 1.0  # seconds without a new picture after which the arm holds still; one round takes about 0.3


def too_close(lens: Lens, masks: Masks) -> str | None:
    """Name of somebody who stands within reach, or whose hand or tail covers much of that part."""
    for label, mask in masks:
        rows, columns = np.nonzero(mask)
        if label not in LIVING or not len(rows):
            continue
        lowest = on_table(lens, np.array([np.median(columns[rows == rows.max()]), rows.max()]), mask.shape)
        some = np.linspace(0, len(rows) - 1, min(100, len(rows))).astype(int)
        spots = np.array([on_table(lens, np.array([columns[i], rows[i]]), mask.shape) for i in some])
        if within_reach(lowest[None])[0] or within_reach(spots).mean() > INSIDE:
            return label
        ways = np.array([sight(lens, np.array([columns[i], rows[i]]), mask.shape) for i in some])
        if label == "person" and is_large(mask) and before_the_arm(lens, ways).mean() > RAISED:
            return label
    return None


def is_large(mask: np.ndarray) -> bool:
    """Whether somebody is close to the table: cut off by the picture's edge, or filling much of it.

    People further back in the room are seen whole and small, and they do not matter.
    """
    return bool(mask[:, [0, -1]].any() or mask[-1].any() or mask.mean() > LARGE)


def before_the_arm(lens: Lens, ways: np.ndarray) -> np.ndarray:
    """Whether each line of sight passes through the space that the arm can reach.

    A hand held up in the air would otherwise seem to lie far behind the arm.
    """
    ways = ways / np.linalg.norm(ways, axis=1, keepdims=True)
    points = lens.position + ways[:, None] * np.arange(0.2, 1.6, 0.03)[:, None]
    away = np.linalg.norm(points[..., :2], axis=2)
    return ((away < REACH) & (points[..., 2] > 0) & (points[..., 2] < REACH)).any(axis=1)


def within_reach(spots: np.ndarray) -> np.ndarray:
    """Points above the horizon come out behind the camera or far behind the arm, so they do not count."""
    return (np.linalg.norm(spots, axis=1) < REACH) & (spots[:, 0] > -0.10)


class Guard:
    """Watches in the background while the `with` block runs. Give `may_move` to the robot."""

    def __init__(
        self,
        peek: Callable[[], np.ndarray | None],
        find: Callable[[np.ndarray], Masks],
        lens: Lens,
        tell: Callable[[str], None] = print,
    ):
        """`find` gives the outlines of living things in a picture as the camera delivers it."""
        self.peek, self.find, self.lens, self.tell = peek, find, lens, tell
        self._clear, self._over = threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._quiet = AGREE - 1  # one free picture is enough at the start
        self._seen, self._blind = time.monotonic(), False  # when the last picture was taken that was checked

    def __enter__(self) -> "Guard":
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._over.set()
        self._thread.join(timeout=5)

    def may_move(self) -> bool:
        """Also False if the guard itself has stopped working, or gets no new pictures."""
        if self._over.is_set():
            return True
        blind = time.monotonic() - self._seen > BLIND
        if blind:  # what it saw before no longer counts
            self._quiet = 0
            self._clear.clear()
            if not self._blind:
                self.tell("I hold still: I get no new pictures of the table.")
        self._blind = blind
        return self._clear.is_set() and self._thread.is_alive()

    def check(self, picture: np.ndarray) -> None:
        taken = time.monotonic()
        who = too_close(self.lens, self.find(picture))
        self._seen = taken
        self._quiet = 0 if who else self._quiet + 1
        if who and self._clear.is_set():
            self.tell(f"I hold still: there is a {who} next to me.")
            self._clear.clear()
        elif not self._clear.is_set() and self._quiet >= AGREE:
            self._clear.set()

    def _watch(self) -> None:
        before = None
        while not self._over.wait(EVERY):
            picture = self.peek()
            # Two pictures are never exactly alike, unless the camera has frozen.
            if picture is not None and (before is None or not np.array_equal(picture, before)):
                self.check(picture)
                before = picture
