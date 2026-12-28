"""The desk with snacks behind the helper's `Desk` interface: it lays them out as patterns."""

from collections.abc import Callable

import numpy as np

from find_clear_fetch.sim.arm import Unreachable

from .arranger import Arranger, snacks


class SnackDesk:
    def __init__(self, arranger: Arranger, allow: Callable[[str], bool] = lambda what: True):
        """`allow` asks the person next to the arm. Nothing moves unless it returns True."""
        self.arranger, self.allow = arranger, allow

    def look(self) -> list[tuple[str, float, float]]:
        return []  # the hand camera only sees the table once the arm moves

    def fetch(self, thing: str, remembered: tuple[float, float] | None = None) -> tuple[bool, str]:
        return False, "I only lay out snacks at the moment"

    def count(self) -> str:
        """Go and look how many snacks there are."""
        if not self.allow("The arm will move now to look at the snacks."):
            return "I was not allowed to move."
        try:
            pile, laid = self.arranger.count()
        except Unreachable as e:
            return f"I could not look at the table: {e}."
        if not laid:
            return f"I see {snacks(pile)} in the pile."
        return f"I see {snacks(pile)} in the pile and {snacks(laid)} on the side where I build."

    def arrange(self, pattern: str, count: int) -> tuple[bool, str]:
        if not self.allow(f"The arm will move now to lay out a {pattern} of {count} snacks."):
            return False, "I was not allowed to move."
        cleared = self.arranger.clear()
        if cleared.reason != "done":
            return False, f"I could not clear the table first: {cleared.reason}."
        report = self.arranger.arrange(pattern, count)
        if report.ok:
            took = f" It took me {report.seconds:.0f} seconds." if report.seconds else ""
            return True, f"Your {pattern} of {count} snacks is ready.{took}"
        return False, f"I laid {len(report.lying)} of {count} snacks and stopped: {report.reason}."

    def copy(self) -> tuple[bool, str, np.ndarray]:
        """Lay the same as the person beside the arm. Also returns what they laid. Needs a `Copier`."""
        nothing = np.zeros((0, 2))
        if not self.allow("The arm will move now, while you lay out snacks beside it."):
            return False, "I was not allowed to move.", nothing
        cleared = self.arranger.clear()
        if cleared.reason != "done":
            return False, f"I could not clear the table first: {cleared.reason}.", nothing
        report = self.arranger.copy()
        yours = self.arranger.yours
        if not len(yours):
            return False, "I saw no snacks on your side.", yours
        if report.ok:
            return True, f"My copy of your {snacks(len(yours))} is ready.", yours
        return False, f"I stopped before my copy was right: {report.reason}.", yours

    def repeat(self, spots: np.ndarray) -> tuple[bool, str]:
        """Lay a pattern again that somebody showed. Needs a `Copier`."""
        if not self.allow(f"The arm will move now to lay out a pattern of {snacks(len(spots))}."):
            return False, "I was not allowed to move."
        cleared = self.arranger.clear()
        if cleared.reason != "done":
            return False, f"I could not clear the table first: {cleared.reason}."
        report = self.arranger.repeat(spots)
        if report.ok:
            return True, f"The pattern of {snacks(len(spots))} is ready."
        return False, f"I stopped before the pattern was right: {report.reason}."
