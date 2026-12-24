"""Lay snacks out as a pattern: look, ask the planner where the missing ones belong, move one, look again."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from find_clear_fetch.learning.pattern import UNIT
from find_clear_fetch.sim.arm import Unreachable

from .snack_hand import CRUMB, Attempt, SnackHand, Survey

CENTRE = 0.235, 0.105  # of the pattern, metres from the arm's base
PILE = 0.16, -0.31  # middle of the snacks to take from
PILE_AREA = 0.07, 0.27, -0.43, -0.12
EDGE = 1.15  # units of the pattern; what lies farther out does not belong to it
TAKEN = 0.018  # metres around a place in which nothing else may lie
SAME = 0.012  # metres within which a snack is the one that was just laid


@dataclass
class Report:
    kind: str
    count: int
    lying: np.ndarray  # places of the pattern's snacks, in its own units
    attempts: list[Attempt] = field(default_factory=list)
    landed: list[float] = field(default_factory=list)  # metres from the wanted place
    pushes: int = 0
    reason: str = "done"

    @property
    def ok(self) -> bool:
        return len(self.lying) >= self.count


class Arranger:
    def __init__(self, hand: SnackHand, policy, planner, note: Callable[[str], None] = print):
        """`planner(kind, count, lying)` returns the places that are still missing."""
        self.hand, self.policy, self.planner, self.note = hand, policy, planner, note
        self.correction = np.zeros(2)  # metres by which snacks land beside their place, learned on the way
        self.on_change: Callable[[Report], None] = lambda report: None

    def arrange(self, kind: str, count: int, most_misses: int = 3, most_pushes: int = 6) -> Report:
        report = Report(kind, count, np.zeros((0, 2)))
        self.hand.get_ready()
        try:
            self._run(report, most_misses, most_pushes)
        except Unreachable as e:
            report.reason = str(e)
        self.hand.arm.rest()
        return report

    def _run(self, report: Report, most_misses: int, most_pushes: int) -> None:
        wanted, avoided = None, []
        while True:
            spots = self._look(report, wanted)
            if report.ok:
                return
            wanted, pile = None, self.hand.survey(PILE, "pile")
            before = len(report.attempts)
            jaw = self._take(report, pile, avoided)
            if jaw is not None:
                wanted = self._lay(report, spots, jaw)
                if wanted is None:
                    self.hand.close_gently()
                    report.reason = "I found no free place for the snack I am holding"
                    return
            elif sum(not a.held for a in report.attempts) > most_misses:
                report.reason = "I missed too often"
                return
            elif len(report.attempts) == before and not self._make_room(report, pile, most_pushes):
                report.reason = "I cannot get my fingers around any more snacks"
                return

    def _look(self, report: Report, wanted: np.ndarray | None) -> np.ndarray:
        """Where snacks lie around the pattern."""
        table = self.hand.survey(CENTRE, "pattern")
        spots = np.array([s.spot for s in table.snacks if s.radius > CRUMB]).reshape(-1, 2)
        places = from_table(spots)
        report.lying = places[np.abs(places).max(axis=1) < EDGE]
        if wanted is not None:
            self._learn(report, spots, wanted)
        self.on_change(report)
        self.note(f"{report.kind}: {len(report.lying)} of {report.count}")
        return spots

    def _make_room(self, report: Report, pile: Survey, most: int) -> bool:
        if report.pushes >= most or not self.hand.push_apart(pile, PILE_AREA):
            return False
        report.pushes += 1
        return True

    def _take(self, report: Report, pile: Survey, avoided: list[np.ndarray]) -> float | None:
        """The jaw angle around the snack that was picked up. Snacks missed twice are left alone."""
        for snack in pile.with_room():
            tried = sum(np.linalg.norm(snack.spot - spot) < 0.006 for spot in avoided)
            if tried > 1 or not self.hand.hover(snack, pile):
                continue
            attempt, _ = self.hand.attempt(self.policy)
            report.attempts.append(attempt)
            self.hand.picture("held" if attempt.held else "missed")
            if attempt.held:
                return attempt.jaw
            self.note("I closed my fingers on nothing.")
            avoided.append(snack.spot)
            return None
        return None

    def _lay(self, report: Report, spots: np.ndarray, jaw: float) -> np.ndarray | None:
        places = to_table(self.planner(report.kind, report.count, report.lying))
        for place in sorted(places, key=lambda p: (-p[1], -p[0])):  # the farthest from the pile first
            if min((np.linalg.norm(place - s) for s in spots), default=1.0) < TAKEN:
                continue
            if self.hand.lay(place + self.correction, spots, jaw):
                return place
        return None

    def _learn(self, report: Report, spots: np.ndarray, wanted: np.ndarray) -> None:
        """Compare where the last snack lies with where it should, and allow for a part of the difference."""
        if not len(spots):
            return
        off = min((s - wanted for s in spots), key=np.linalg.norm)
        report.landed.append(float(np.linalg.norm(off)))
        if np.linalg.norm(off) < SAME:
            self.correction = np.clip(self.correction - 0.3 * off, -0.005, 0.005)


def to_table(places: np.ndarray) -> np.ndarray:
    """The top of a pattern points to the arm, so that it stands upright for the person opposite."""
    return np.array(CENTRE) + UNIT * np.column_stack([-places[:, 1], places[:, 0]])


def from_table(spots: np.ndarray) -> np.ndarray:
    return np.column_stack([spots[:, 1] - CENTRE[1], CENTRE[0] - spots[:, 0]]) / UNIT
