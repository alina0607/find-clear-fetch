"""The desk with snacks behind the helper's `Desk` interface: it lays them out as patterns."""

from collections.abc import Callable

from .arranger import Arranger


class SnackDesk:
    def __init__(self, arranger: Arranger, allow: Callable[[str], bool] = lambda what: True):
        """`allow` asks the person next to the arm. Nothing moves unless it returns True."""
        self.arranger, self.allow = arranger, allow

    def look(self) -> list[tuple[str, float, float]]:
        return []  # the hand camera only sees the table once the arm moves

    def fetch(self, thing: str, remembered: tuple[float, float] | None = None) -> tuple[bool, str]:
        return False, "I only lay out snacks at the moment"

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
