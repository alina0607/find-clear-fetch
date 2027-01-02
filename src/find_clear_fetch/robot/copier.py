"""Copy what somebody lays out beside the arm, while they are still at it.

The person lays snacks on their side of the table and the arm lays the same on its own. With every snack in
its fingers it first looks over to the person's side and only then decides where the snack goes. So it notices
when the person changes their mind, says so, and changes its own pattern. A pattern can also be laid again
from memory, with nobody showing it.
"""

from collections.abc import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from find_clear_fetch.perception.overlay import aligned
from find_clear_fetch.sim.arm import Unreachable

from .arranger import (
    CENTRE,
    PATTERN_AREA,
    PILE_AREA,
    TAKE_AREA,
    TAKEN,
    VIEWS,
    Arranger,
    Limits,
    Report,
    around,
    fresh,
    snacks,
    within,
)
from .snack_hand import CRUMB, Lost, SnackHand, Survey

YOURS = 0.16, 0.35  # middle of the person's side; the arm only looks there and never reaches down
ASIDE = YOURS[0], YOURS[1] - 0.045  # from here a snack in the fingers hides nothing of that side
YOUR_AREA = YOURS[0] - 0.10, YOURS[0] + 0.10, YOURS[1] - 0.10, YOURS[1] + 0.10
SPOT = 0.012  # metres within which two snacks count as in the same place
SURE = 4  # snacks that must lie as before to tell from them how far a look is shifted
LOOKS = 10  # at most, until two in a row show the same: a hand may still be in the way
PATIENCE = 4  # looks without any change until the arm takes the pattern for finished
WAIT = 20  # looks until it gives up if nobody lays anything
PAUSE = 1.5  # seconds between two of them
CLUMSY = 3  # snacks in a row for which there was no place


class Copier(Arranger):
    """An `Arranger` that can also copy. It needs a planner only for the patterns it has learned."""

    def __init__(
        self,
        hand: SnackHand,
        policy,
        planner=None,
        note: Callable[[str], None] = print,
        from_behind: bool = False,
    ):
        super().__init__(hand, policy, planner, note, from_behind)
        self.yours = np.zeros((0, 2))  # what the person laid, metres around the middle of their side

    def copy(self, patience: int = PATIENCE) -> Report:
        """Follow the person until their pattern and the copy are alike and nothing changes any more."""
        self.yours = np.zeros((0, 2))
        return self._work(lambda report: self._follow(report, patience), "copy")

    def repeat(self, spots: np.ndarray, name: str = "pattern") -> Report:
        """Lay a pattern again that was shown before. `spots` as in `yours`."""
        self.yours = np.array(spots, float).reshape(-1, 2)
        return self._work(lambda report: self._follow(report, None), name)

    def _work(self, work: Callable[[Report], None], name: str) -> Report:
        self.pile, self.looks_saved = None, 0
        report, robot = Report(name, 0, np.zeros((0, 2))), self.hand.arm.robot
        began = robot.now()
        self.hand.get_ready()
        try:
            work(report)
        except Unreachable as e:
            report.reason = str(e)
        report.seconds = robot.now() - began
        self.hand.arm.rest()
        return report

    def _follow(self, report: Report, patience: int | None) -> None:
        """`patience` None: nobody shows anything, the pattern is known."""
        limits, avoided, laid, quiet, clumsy = Limits(3, 4), [], None, 0, 0
        if patience is not None:
            self._watch()
        while True:
            mine, surveys = self._mine()
            if laid is not None:
                self._learn(report, mine, laid)
            goal, laid = self._goal(), None
            missing, extra = differences(goal, mine)
            report.count, report.lying = len(goal), self.from_table(mine)
            report.spoiler = int(extra[0]) if len(extra) else None
            self.on_change(report)
            if not len(missing) and not len(extra):
                if patience is None or quiet >= (patience if len(self.yours) else WAIT):
                    return
                quiet = 0 if self._watch() else quiet + 1
                if quiet:
                    self.hand.arm.step(PAUSE)
                continue
            quiet, before = 0, len(report.attempts)
            if len(extra):
                spot = mine[extra[0]]
                seen, area, room = self._best_view(surveys, spot), around(spot), PATTERN_AREA
            else:
                seen, area, room = self._look_at_pile(report), TAKE_AREA, PILE_AREA
            jaw = self._take(report, seen, avoided, area)
            if jaw is None:
                if not self._go_on(report, before, seen, room, limits):
                    return
                continue
            if len(extra):
                mine = np.delete(mine, extra[0], axis=0)
            if patience is not None:
                self._watch(holding=True)  # it may have changed while the arm was busy
            try:
                laid = self._lay_missing(mine, jaw)
                clumsy = 0 if laid is not None else clumsy + 1
                if laid is None and self._put_away(self._pile_while_holding(), jaw) is None:
                    report.reason = "there is no room left for the snack I am holding"
                    return
            except Lost as e:
                if not self._go_on_without(report, e, limits):
                    return
                continue
            report.lost_lately = 0
            if clumsy >= CLUMSY:
                report.reason = "I cannot get my fingers to where the next snack goes"
                return

    def _goal(self) -> np.ndarray:
        """Places on the arm's side. Of two snacks that touch, the fingers can only lay one."""
        kept: list[np.ndarray] = []
        for spot in self.yours + CENTRE:
            if all(np.linalg.norm(spot - k) >= TAKEN for k in kept):
                kept.append(spot)
        return np.array(kept).reshape(-1, 2)

    def _mine(self) -> tuple[np.ndarray, list[Survey]]:
        spots, surveys = np.zeros((0, 2)), []
        for view in VIEWS:
            surveys.append(self.hand.survey(view, "pattern"))
            seen = [s.spot for s in surveys[-1].snacks if s.radius > CRUMB and within(s.spot, PATTERN_AREA)]
            spots = np.vstack([spots, *fresh(seen, spots)])
        return spots, surveys

    def _lay_missing(self, mine: np.ndarray, jaw: float) -> np.ndarray | None:
        goal = self._goal()
        missing, _ = differences(goal, mine)
        for place in sorted(goal[missing], key=lambda p: (-p[1], -p[0])):  # the farthest from the pile first
            if min((np.linalg.norm(place - s) for s in mine), default=1.0) >= TAKEN:
                if self.hand.lay(place + self.correction, mine, jaw):
                    return place
        return None

    # --- the person's side -------------------------------------------------------------------------

    def _watch(self, holding: bool = False) -> bool:
        """Look at the person's side. Whether something has changed there; if so, say what."""
        seen = self._look_over(holding)
        gone, new = differences(self.yours, seen)
        if not len(gone) and not len(new):
            return False
        for _ in range(LOOKS):  # they may be in the middle of it
            self.hand.arm.step(0.5)
            before, seen = seen, self._look_over(holding)
            if not any(map(len, differences(before, seen))):
                break
        gone, new = differences(self.yours, seen)
        if not len(gone) and not len(new):
            return False
        self.note(reaction(len(self.yours), len(gone), len(new)))
        self.yours = seen
        return True

    def _look_over(self, holding: bool) -> np.ndarray:
        view = self.hand.survey(ASIDE if holding else YOURS, "yours", holding)
        spots = [s.spot for s in view.snacks if s.radius > CRUMB and within(s.spot, YOUR_AREA)]
        seen = np.array(spots).reshape(-1, 2) - YOURS
        moved = aligned(seen, self.yours)
        same = len(self.yours) - len(differences(self.yours, moved)[0])
        if same >= max(SURE, len(self.yours) / 2 + 1):  # else it is a new pattern, which must not be bent
            seen = moved
        hidden = [y for y in self.yours if view.hides(y + YOURS)]
        return np.vstack([seen, *fresh(hidden, seen)])


def differences(wanted: np.ndarray, there: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numbers of the `wanted` places at which nothing lies, and of what lies `there` in no wanted place."""
    if not len(wanted) or not len(there):
        return np.arange(len(wanted)), np.arange(len(there))
    away = np.linalg.norm(wanted[:, None] - there[None], axis=2)
    a, b = linear_sum_assignment(np.minimum(away, 2 * SPOT))
    same = away[a, b] < SPOT
    return np.setdiff1d(np.arange(len(wanted)), a[same]), np.setdiff1d(np.arange(len(there)), b[same])


def reaction(before: int, gone: int, new: int) -> str:
    """What the arm says when the person's pattern is not as it was."""
    if not before:
        return f"You have laid {snacks(new)}. I copy that."
    if not gone:
        return f"You added {snacks(new)}. I add that, too."
    if not new:
        return f"You took {snacks(gone)} away. I take mine away, too."
    if gone > before / 2 and gone > 2:
        return "You changed the whole pattern! I change mine, too."
    return f"You moved {snacks(max(gone, new))}! I move mine, too."
