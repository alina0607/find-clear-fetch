"""Lay snacks out as a pattern: look, ask the planner where the missing ones belong, move one, look again."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from find_clear_fetch.learning.pattern import UNIT, misfit
from find_clear_fetch.sim.arm import Unreachable

from .snack_hand import CRUMB, Attempt, SnackHand, Survey

CENTRE = 0.235, 0.105  # of the pattern, metres from the arm's base
Area = tuple[float, float, float, float]
# The fingers hide a part of each picture, and these two views hide different parts of the pattern.
VIEWS = (CENTRE[0], CENTRE[1] - 0.06), (CENTRE[0] - 0.03, CENTRE[1])
PILE = 0.16, -0.31  # middle of the snacks to take from
PILE_AREA = 0.07, 0.27, -0.43, -0.12  # x from, to, y from, to
# Snacks may be taken from farther around than they are put. Whether the arm gets there is planned for each.
TAKE_AREA = -0.05, 0.40, -0.50, -0.10
PATTERN_AREA = CENTRE[0] - 0.12, CENTRE[0] + 0.12, CENTRE[1] - 0.12, CENTRE[1] + 0.12
APART = 0.028  # metres between snacks that are put back, so that the fingers fit in between next time
EDGE = 1.15  # units of the pattern; what lies farther out does not belong to it
TAKEN = 0.018  # metres around a place in which nothing else may lie
TWICE = 0.016  # metres within which two views show the same snack
REPAIRS = 5  # snacks that may be laid again because they spoil the pattern
MISSED, OUT_OF_PLACE = "I missed it. I try again.", "One snack is out of place. I lay it again."
AGAIN = 2  # snacks that may be taken without looking at the pile again
SAME = 0.012  # metres within which a snack is the one that was just laid


@dataclass
class Report:
    kind: str
    count: int
    lying: np.ndarray  # places of the pattern's snacks, in its own units
    attempts: list[Attempt] = field(default_factory=list)
    landed: list[float] = field(default_factory=list)  # metres from the wanted place
    pushes: int = 0
    fruitless: int = 0  # pushes since the last snack was picked up
    spoiler: int | None = None  # which of `lying` spoils the pattern
    repairs: int = 0
    seconds: float = 0.0  # that the arm took
    reason: str = "done"

    @property
    def ok(self) -> bool:
        return len(self.lying) == self.count and self.spoiler is None


@dataclass(frozen=True)
class Limits:
    misses: int  # in a row
    pushes: int  # without picking anything up in between


class Arranger:
    def __init__(self, hand: SnackHand, policy, planner, note: Callable[[str], None] = print):
        """`planner(kind, count, lying)` returns the places that are still missing."""
        self.hand, self.policy, self.planner, self.note = hand, policy, planner, note
        self.correction = np.zeros(2)  # metres by which snacks land beside their place, learned on the way
        self.on_change: Callable[[Report], None] = lambda report: None
        self.pile: Survey | None = None  # the last look at the pile, for as long as it can be trusted
        self.looks_saved = 0

    def arrange(self, kind: str, count: int, most_misses: int = 3, most_pushes: int = 4) -> Report:
        self.pile, self.looks_saved = None, 0
        report, robot = Report(kind, count, np.zeros((0, 2))), self.hand.arm.robot
        began = robot.now()
        self.hand.get_ready()
        try:
            self._run(report, Limits(most_misses, most_pushes))
        except Unreachable as e:
            report.reason = str(e)
        report.seconds = robot.now() - began
        self.hand.arm.rest()
        return report

    def count(self) -> tuple[int, int]:
        """Snacks in the pile, and snacks where the pattern goes."""
        self.hand.get_ready()
        pile = self.hand.survey(PILE, "pile")
        laid = max(len(self._inside(self.hand.survey(view, "pattern"))) for view in VIEWS)
        self.hand.arm.rest()
        return len([s for s in pile.whole()[0] if not within(s, PATTERN_AREA)]), laid

    @staticmethod
    def _inside(table: Survey) -> list:
        return [s for s in table.snacks if s.radius > CRUMB and within(s.spot, PATTERN_AREA)]

    def clear(self, most_misses: int = 6, most_pushes: int = 4) -> Report:
        """Carry the snacks that lie where the pattern goes back to the pile."""
        report = Report("empty table", 0, np.zeros((0, 2)))
        self.hand.get_ready()
        try:
            self._clear(report, Limits(most_misses, most_pushes))
        except Unreachable as e:
            report.reason = str(e)
        self.hand.arm.rest()
        return report

    def _clear(self, report: Report, limits: Limits) -> None:
        avoided = []
        while True:
            pile = self.hand.survey(PILE, "pile")
            for view in VIEWS:
                table = self.hand.survey(view, "pattern")
                inside = self._inside(table)
                if inside:
                    break
            report.lying = from_table(np.array([s.spot for s in inside]).reshape(-1, 2))
            self.on_change(report)
            self.note(clearing(len(inside), first=not report.attempts))
            if not inside:
                return
            before = len(report.attempts)
            jaw = self._take(report, table, avoided, PATTERN_AREA)
            if jaw is not None:
                if not self._put_away(pile, jaw):
                    report.reason = "there is no room left for the snack I am holding"
                    return
            elif not self._go_on(report, before, table, PATTERN_AREA, limits):
                return

    def _put_away(self, pile: Survey, jaw: float) -> bool:
        others = np.array([s.spot for s in pile.snacks]).reshape(-1, 2)
        x0, x1, y0, y1 = PILE_AREA
        spots = np.stack(np.meshgrid(np.arange(x0, x1, 0.01), np.arange(y0, y1, 0.01)), -1).reshape(-1, 2)
        far = np.array([min((np.linalg.norm(o - s) for o in others), default=1.0) for s in spots])
        order = np.argsort(np.linalg.norm(spots - PILE, axis=1))
        free = [spots[i] for i in order if far[i] > APART and pile.sees(spots[i])]
        return any(self.hand.lay(spot, others, jaw) for spot in free[:15])

    def _run(self, report: Report, limits: Limits) -> None:
        wanted, avoided = None, []
        while True:
            spots, surveys = self._look(report, wanted)
            if report.ok:
                return
            wanted, before = None, len(report.attempts)
            if report.spoiler is None:
                seen, area, room = self._look_at_pile(), TAKE_AREA, PILE_AREA
            else:
                if report.repairs >= REPAIRS:
                    report.reason = "the pattern did not become neat"
                    return
                report.repairs += 1
                spoiler = to_table(report.lying[[report.spoiler]])[0]
                self.note(OUT_OF_PLACE)
                seen, area, room = self._best_view(surveys, spoiler), around(spoiler), PATTERN_AREA
                report.lying = np.delete(report.lying, report.spoiler, axis=0)
                spots = spots[np.linalg.norm(spots - spoiler, axis=1) > 0.001]
            jaw = self._take(report, seen, avoided, area)
            if jaw is not None:
                wanted = self._lay(report, spots, jaw)
                if wanted is None:
                    self.hand.close_gently()
                    report.reason = "I found no free place for the snack I am holding"
                    return
            elif not self._go_on(report, before, seen, room, limits):
                return

    def _look_at_pile(self) -> Survey:
        """The last look if it still holds. Close to a snack the policy sees for itself where it lies."""
        if self.pile is None or self.looks_saved >= AGAIN:
            self.looks_saved = 0
            seen = self.hand.survey(PILE, "pile")
            self.note(in_pile(len(seen.whole()[0])))
            return seen
        self.looks_saved += 1
        return self.pile

    def _best_view(self, surveys: list[Survey], spot: np.ndarray) -> Survey:
        """The view that shows this snack, looked at again from there."""

        def distance(i: int) -> float:
            return min((np.linalg.norm(s.spot - spot) for s in surveys[i].snacks), default=1.0)

        return self.hand.survey(VIEWS[min(range(len(VIEWS)), key=distance)], "pattern")

    def _look(self, report: Report, wanted: np.ndarray | None) -> tuple[np.ndarray, list[Survey]]:
        """Where snacks lie around the pattern. One view is enough while everything lies as expected."""
        spots, surveys, before = np.zeros((0, 2)), [], to_table(report.lying)
        for view in VIEWS:
            surveys.append(self.hand.survey(view, "pattern"))
            seen = [s.spot for s in surveys[-1].snacks if s.radius > CRUMB]
            fresh = [s for s in seen if (np.linalg.norm(spots - s, axis=1) > TWICE).all()]
            spots = np.vstack([spots, *fresh])
            places = from_table(spots)
            report.lying = places[np.abs(places).max(axis=1) < EDGE]
            report.spoiler = misfit(report.kind, report.count, report.lying)
            if wanted is not None and report.spoiler is None and len(before) + 1 < report.count:
                if all_there(np.vstack([before, wanted]), spots):
                    break
        if wanted is not None:
            self._learn(report, spots, wanted)
        self.on_change(report)
        if wanted is None and not len(report.lying):
            self.note(f"Now I lay out the {report.kind} with {snacks(report.count)}.")
        else:
            self.note(laid(len(report.lying), report.count))
        return spots, surveys

    def _go_on(self, report: Report, before: int, seen: Survey, area: Area, limits: Limits) -> bool:
        """After no snack was picked up: whether there is a point in trying again."""
        lately = report.attempts[-limits.misses - 1 :]
        if len(lately) > limits.misses and not any(a.held for a in lately):
            report.reason = "I missed too often"
            return False
        if len(report.attempts) > before:
            return True
        if report.fruitless >= limits.pushes or not self.hand.push_apart(seen, area):
            report.reason = "I cannot get my fingers around any more snacks"
            return False
        report.pushes += 1
        report.fruitless += 1
        return True

    def _take(self, report: Report, pile: Survey, avoided: list[np.ndarray], area: Area) -> float | None:
        """The jaw angle around the snack that was picked up. Snacks missed twice are left alone."""

        def wanted(snack) -> bool:
            tried = sum(np.linalg.norm(snack.spot - spot) < 0.006 for spot in avoided)
            return tried < 2 and within(snack.spot, area)

        self.pile = None
        for snack, ways in self.hand.grasps(pile, wanted):
            if not self.hand.hover(ways):
                continue
            attempt, _ = self.hand.attempt(self.policy)
            report.attempts.append(attempt)
            self.hand.picture("held" if attempt.held else "missed")
            if attempt.held:
                report.fruitless = 0
                self.pile = pile.without(snack) if area == TAKE_AREA else None
                return attempt.jaw
            self.note(MISSED)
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


def snacks(number: int) -> str:
    return "one snack" if number == 1 else f"{number} snacks"


def laid(number: int, count: int) -> str:
    return f"I have laid {number} of {snacks(count)}."


def in_pile(number: int) -> str:
    return f"I see {snacks(number)} in the pile."


def clearing(number: int, first: bool) -> str:
    """What the robot says while it makes room for the pattern."""
    if not number:
        return "The table is clear."
    if first:
        return f"First I clear the table. I see {snacks(number)} where the pattern goes."
    return f"{snacks(number).capitalize()} left to clear away."


def all_there(expected: np.ndarray, spots: np.ndarray) -> bool:
    """Whether a snack lies close to each expected place."""
    return len(spots) > 0 and all(np.linalg.norm(spots - e, axis=1).min() < SAME for e in expected)


def around(spot: np.ndarray, reach: float = 0.006) -> Area:
    return spot[0] - reach, spot[0] + reach, spot[1] - reach, spot[1] + reach


def within(spot: np.ndarray, area: Area) -> bool:
    return area[0] < spot[0] < area[1] and area[2] < spot[1] < area[3]


def to_table(places: np.ndarray) -> np.ndarray:
    """The top of a pattern points to the arm, so that it stands upright for the person opposite."""
    return np.array(CENTRE) + UNIT * np.column_stack([-places[:, 1], places[:, 0]])


def from_table(spots: np.ndarray) -> np.ndarray:
    return np.column_stack([spots[:, 1] - CENTRE[1], CENTRE[0] - spots[:, 0]]) / UNIT
