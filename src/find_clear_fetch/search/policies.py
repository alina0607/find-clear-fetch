"""Which cup to move next. Policies know the cups and what the camera shows, never the target pose."""

from dataclasses import dataclass

import numpy as np

from find_clear_fetch.sim.scene import CAMERA_EYE

from .clutter import FOUND_AT, TARGET_REACH, Clutter, random_points, visible_share
from .geometry import Cup, Visibility, cup_table, overlaps_cup

SLIVER = 0.01  # the smallest visible share that counts as "something shows"


@dataclass(frozen=True)
class View:
    """One look at the table."""

    present: tuple[int, ...]  # cups still in the search area
    visible: float  # share of the target that shows; policies may only use it as "something shows" or not
    image: np.ndarray | None = None


class Random:
    """Any cup."""

    def __init__(self, cups: list[Cup], seed: int = 0, sigma: float = 0.0):
        self.rng = np.random.default_rng(seed + 10_000)

    def choose(self, view: View) -> int:
        return int(self.rng.choice(view.present))


class Nearest:
    """The cup closest to the arm."""

    def __init__(self, cups: list[Cup], seed: int = 0, sigma: float = 0.0):
        self.distance = [np.hypot(c.x, c.y) for c in cups]

    def choose(self, view: View) -> int:
        return min(view.present, key=self.distance.__getitem__)


class Frontmost:
    """The cup closest to the camera, which casts the longest blind spot."""

    def __init__(self, cups: list[Cup], seed: int = 0, sigma: float = 0.0):
        self.distance = [np.hypot(c.x - CAMERA_EYE[0], c.y - CAMERA_EYE[1]) for c in cups]

    def choose(self, view: View) -> int:
        return min(view.present, key=self.distance.__getitem__)


class Largest:
    """The cup with the largest outline."""

    def __init__(self, cups: list[Cup], seed: int = 0, sigma: float = 0.0):
        self.size = [c.radius * c.height for c in cups]

    def choose(self, view: View) -> int:
        return max(view.present, key=self.size.__getitem__)


class Belief:
    """Track every pose where the target could still be and minimise the expected number of moves.

    Each sample is a target pose together with its own guess of the true cups, spread by the measurement
    error `sigma`. Every look removes the samples that disagree with it: a target that would have been
    recognised, or that would show a corner when none is seen. Dynamic programming over the remaining cups
    then finds the order with the fewest expected moves.
    """

    def __init__(self, cups: list[Cup], seed: int = 0, sigma: float = 0.0, samples: int = 12_000):
        rng = np.random.default_rng(seed + 20_000)
        poses = np.column_stack(
            [random_points(rng, samples, TARGET_REACH), rng.uniform(-np.pi / 2, np.pi / 2, samples)]
        )
        spread = np.array([1, 1, 0.5, 0.5]) * sigma
        guesses = cup_table(cups) + rng.normal(size=(samples, len(cups), 4)) * spread
        free = ~overlaps_cup(poses, guesses)
        self.n = len(cups)
        self.poses, self.guesses = poses[free], guesses[free]
        self.visibility = Visibility(self.poses, self.guesses)
        self.alive = np.ones(len(self.poses), bool)
        self.fallback = Frontmost(cups)

    def shares(self, present: tuple[int, ...]) -> np.ndarray:
        return self.visibility.fraction(np.isin(np.arange(self.n), present))

    def observe(self, view: View) -> None:
        shares = self.shares(view.present)
        agrees = (shares < FOUND_AT) & ((shares >= SLIVER) == (view.visible >= SLIVER))
        if (self.alive & agrees).any():
            self.alive &= agrees

    def choose(self, view: View) -> int:
        self.observe(view)
        weight = self.visibility.weight[self.alive]
        blocked = self.visibility.blocked[self.alive]
        memo: dict[tuple[int, ...], tuple[float, int]] = {}

        def plan(present: tuple[int, ...]) -> tuple[float, int]:
            """Expected further moves over the samples that are still hidden, and the best next cup."""
            if present not in memo:
                hidden = 0.0
                if present:
                    seen = (weight * ~blocked[..., list(present)].any(axis=-1)).sum(axis=1)
                    hidden = float((seen < FOUND_AT).mean())
                if hidden == 0:
                    memo[present] = 0.0, -1
                else:
                    cost, cup = min((plan(tuple(c for c in present if c != i))[0], i) for i in present)
                    memo[present] = hidden + cost, cup
            return memo[present]

        cup = plan(view.present)[1] if self.alive.any() else -1
        self.expected_moves = memo[view.present][0] if view.present in memo else float("nan")
        return cup if cup >= 0 else self.fallback.choose(view)

    def hiding_places(self) -> np.ndarray:
        """Poses that agree with everything seen so far."""
        return self.poses[self.alive]


POLICIES = {
    "random": Random,
    "nearest": Nearest,
    "largest": Largest,
    "frontmost": Frontmost,
    "belief": Belief,
}


def without(present: tuple[int, ...], cup: int) -> tuple[int, ...]:
    return tuple(c for c in present if c != cup)


def moves_until_found(clutter: Clutter, policy, take_picture=None) -> int:
    """`take_picture(present)` supplies the camera image for policies that want one."""
    n = len(clutter.cups)
    present, moves = tuple(range(n)), 0
    while (share := visible_share(clutter, np.isin(np.arange(n), present))) < FOUND_AT:
        image = take_picture(present) if take_picture else None
        present = without(present, policy.choose(View(present, share, image)))
        moves += 1
    return moves


def fewest_moves(clutter: Clutter) -> int:
    """Lower bound: moves needed by someone who already knows where the target is."""
    n = len(clutter.cups)
    for bits in sorted(range(2**n), key=lambda b: -b.bit_count()):
        if visible_share(clutter, [bool(bits >> i & 1) for i in range(n)]) >= FOUND_AT:
            return n - bits.bit_count()
    raise AssertionError("an empty table hides nothing")
