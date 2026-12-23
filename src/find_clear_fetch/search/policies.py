"""Which cup to move next. Policies see the cups, never the target."""

from functools import cache

import numpy as np

from find_clear_fetch.sim.scene import CAMERA_EYE

from .clutter import FOUND_AT, Clutter, is_found, possible_poses
from .geometry import Cup, Visibility


class Random:
    """Any cup."""

    def __init__(self, cups: list[Cup], seed: int = 0):
        self.rng = np.random.default_rng(seed + 10_000)

    def choose(self, present: tuple[int, ...]) -> int:
        return int(self.rng.choice(present))


class Nearest:
    """The cup closest to the arm."""

    def __init__(self, cups: list[Cup], seed: int = 0):
        self.distance = [np.hypot(c.x, c.y) for c in cups]

    def choose(self, present: tuple[int, ...]) -> int:
        return min(present, key=self.distance.__getitem__)


class Frontmost:
    """The cup closest to the camera, which casts the longest blind spot."""

    def __init__(self, cups: list[Cup], seed: int = 0):
        self.distance = [np.hypot(c.x - CAMERA_EYE[0], c.y - CAMERA_EYE[1]) for c in cups]

    def choose(self, present: tuple[int, ...]) -> int:
        return min(present, key=self.distance.__getitem__)


class Largest:
    """The cup with the largest outline."""

    def __init__(self, cups: list[Cup], seed: int = 0):
        self.size = [c.radius * c.height for c in cups]

    def choose(self, present: tuple[int, ...]) -> int:
        return max(present, key=self.size.__getitem__)


class Belief:
    """Track every pose where the target could still be hiding and minimise the expected number of moves.

    A cup can only be removed once and "still not found" is the only news on the way, so the best plan is a
    fixed order. Dynamic programming over the remaining cups finds it, given an even prior over poses.
    """

    def __init__(self, cups: list[Cup], seed: int = 0, samples: int = 3000):
        self.poses = possible_poses(np.random.default_rng(seed + 20_000), samples, cups)
        visibility = Visibility(self.poses, cups)

        @cache
        def hidden(present: tuple[int, ...]) -> np.ndarray:
            flags = np.isin(np.arange(len(cups)), present)
            return visibility.fraction(flags) < FOUND_AT

        @cache
        def plan(present: tuple[int, ...]) -> tuple[float, int]:
            """Expected further moves, weighted by the share of poses still hidden, and the best next cup."""
            still_hidden = float(hidden(present).mean())
            if not present or still_hidden == 0:
                return 0.0, present[0] if present else -1
            cost, cup = min((plan(tuple(c for c in present if c != i))[0], i) for i in present)
            return still_hidden + cost, cup

        self.hidden, self.plan = hidden, plan

    def choose(self, present: tuple[int, ...]) -> int:
        return self.plan(present)[1]

    def hiding_places(self, present: tuple[int, ...]) -> np.ndarray:
        """Poses that agree with not having found the target yet."""
        return self.poses[self.hidden(present)]


POLICIES = {
    "random": Random,
    "nearest": Nearest,
    "frontmost": Frontmost,
    "largest": Largest,
    "belief": Belief,
}


def moves_until_found(clutter: Clutter, policy) -> int:
    present, moves = tuple(range(len(clutter.cups))), 0
    while not is_found(clutter, np.isin(np.arange(len(clutter.cups)), present)):
        cup = policy.choose(present)
        present = tuple(c for c in present if c != cup)
        moves += 1
    return moves


def fewest_moves(clutter: Clutter) -> int:
    """Lower bound: moves needed by someone who already knows where the target is."""
    n = len(clutter.cups)
    subsets = sorted(range(2**n), key=lambda bits: -bits.bit_count())
    for bits in subsets:
        if is_found(clutter, [bool(bits >> i & 1) for i in range(n)]):
            return n - bits.bit_count()
    raise AssertionError("an empty table hides nothing")
