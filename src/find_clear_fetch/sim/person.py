"""A simulated person who lays snacks beside the arm, one after the other, and changes their mind."""

import numpy as np

from .snack_table import SnackTable

FLIGHT, LIFT = 0.7, 0.05  # seconds that a snack is in the person's hand, and how high they lift it


class Person:
    """Moves snacks of a `SnackTable` that the arm does not use."""

    def __init__(self, table: SnackTable, names: list[str]):
        self.table, self.names = table, names
        self._moves: list[tuple[str, np.ndarray]] = []
        self._now: tuple[str, np.ndarray, np.ndarray, float] | None = None
        height = table.data.body(names[0]).xpos[2]
        self._height = float(height)

    def lay(self, moves: dict[int, np.ndarray]) -> None:
        """Put the snacks with these numbers there, one after the other."""
        self._moves += [(self.names[i], np.asarray(spot, float)) for i, spot in moves.items()]

    @property
    def is_busy(self) -> bool:
        return bool(self._moves or self._now)

    def step(self) -> None:
        """Call this after every step of the simulation."""
        time = self.table.data.time
        if self._now is None:
            if not self._moves:
                return
            name, goal = self._moves.pop(0)
            self._now = name, self.table.data.body(name).xpos[:2].copy(), goal, time
        name, begin, goal, since = self._now
        share = min(1.0, (time - since) / FLIGHT)
        joint = self.table.data.joint(name)
        joint.qpos[:2] = begin + share * (goal - begin)
        joint.qpos[2] = self._height + LIFT * np.sin(np.pi * share)
        joint.qpos[3:], joint.qvel[:] = (1, 0, 0, 0), 0
        if share >= 1:
            self._now = None
