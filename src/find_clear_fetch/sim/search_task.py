"""Search a cluttered table with the simulated arm: look, move a cup, look again, fetch the target.

The policy never receives the target's pose. The camera decides when the target counts as found, using the
rendered image; only then does the arm get its pose. Cup poses come from the simulator.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np

from find_clear_fetch.search.clutter import FOUND_AT, random_clutter
from find_clear_fetch.search.policies import POLICIES

from .arm import Arm, Unreachable, tangent
from .scene import OBJECTS, Placement, build_model, visible_fraction
from .trials import LIFTED, UPRIGHT, grasp_height

PARKING = [(0.04, 0.29), (0.04, 0.16), (-0.05, 0.225), (0.04, -0.29), (0.04, -0.16), (-0.05, -0.225)]
DELIVERY = (0.13, -0.28)
JAW_MARGINS = (0.030, 0.016)  # extra opening: generous first, then tight
MAX_ACTIONS = 12


@dataclass
class SearchResult:
    seed: int
    policy: str
    ok: bool = False
    note: str = ""
    found: bool = False
    moves: int = 0  # cups moved because the policy asked for it
    extra_moves: int = 0  # cups moved only to make room for the hand
    slips: int = 0  # cups that did not end up where they were meant to go
    toppled: int = 0
    seconds: float = 0.0  # simulated time
    order: list[int] = field(default_factory=list)


class SearchTask:
    def __init__(self, seed: int, policy: str, target: str = "mouse", make_recorder: Callable | None = None):
        self.clutter = random_clutter(seed)
        self.target = target
        t = self.clutter.target
        placements = {"target": Placement(target, t.x, t.y, t.yaw)}
        for i, c in enumerate(self.clutter.cups):
            placements[f"cup{i}"] = Placement("cup", c.x, c.y, size=(2 * c.radius, 2 * c.radius, c.height))
        self.model = build_model(placements)
        self.data = mujoco.MjData(self.model)
        recorder = make_recorder(self) if make_recorder else None
        self.arm = Arm(self.model, self.data, recorder)
        self.make_policy = lambda cups: POLICIES[policy](cups, seed)
        self.policy = self.make_policy(self.clutter.cups)
        self.present = tuple(range(len(self.clutter.cups)))  # cups still in the search area
        self.cups = list(self.clutter.cups)  # where the robot believes they are
        self.actions = 0
        self.result = SearchResult(seed, policy)

    def cup_xy(self, i: int) -> np.ndarray:
        return self.data.body(f"cup{i}").xpos[:2].copy()

    def can_see_target(self) -> bool:
        return visible_fraction(self.model, self.data, "target") >= FOUND_AT

    def grasp(self, xy, directions, width: float, height: float, skip: int | None = None) -> None:
        """Grasp with the first of `directions` (preferred first) that keeps the hand clear of the cups."""
        self.arm.set_obstacles(f"cup{i}" for i in range(len(self.clutter.cups)) if i != skip)
        for margin in JAW_MARGINS:
            for yaw in directions:
                try:
                    return self.arm.grasp(xy, yaw, width, height, margin, both_ways=False)
                except Unreachable:
                    continue
        raise Unreachable(f"no free grasp at {np.round(xy, 3)}")

    def is_upright(self, i: int) -> bool:
        return bool(self.data.body(f"cup{i}").xmat[8] > UPRIGHT)

    def free_spots(self, near) -> list[tuple[float, float]]:
        taken = [self.cup_xy(i) for i in range(len(self.clutter.cups))]
        free = [s for s in PARKING if all(np.linalg.norm(s - t) > 0.085 for t in taken)]
        return sorted(free, key=lambda s: np.linalg.norm(s - near))

    def move_cup(self, i: int) -> None:
        """Park cup `i`, then look where it really ended up."""
        if not self.is_upright(i) or self.actions >= MAX_ACTIONS:
            raise Unreachable(f"cup {i} cannot be moved")
        cup, xy = self.clutter.cups[i], self.cup_xy(i)
        width, height = 2 * cup.radius, 0.45 * cup.height
        # A cup can be held from any side. Start with the directions that need the least wrist roll.
        turns = sorted(np.radians(np.arange(0, 360, 20)), key=lambda a: abs(np.sin(a)))
        spots = self.free_spots(xy)
        self.grasp(xy, tangent(xy) + np.array(turns), width, height, skip=i)
        self.actions += 1
        for spot in spots:
            try:
                self.arm.place(spot, tangent(spot), width, height)
                break
            except Unreachable:
                continue
        else:
            raise Unreachable(f"no free parking spot for cup {i}")
        self.arm.rest()
        self.result.order.append(i)
        if np.linalg.norm(self.cup_xy(i) - spot) < 0.04 or not self.is_upright(i):
            self.present = tuple(c for c in self.present if c != i)
        else:
            self.result.slips += 1
        self.update_policy()

    def update_policy(self) -> None:
        """Plan again if any cup in the search area is not where the policy thinks it is."""
        if all(np.hypot(*(self.cup_xy(i) - [self.cups[i].x, self.cups[i].y])) < 0.01 for i in self.present):
            return
        self.cups = [replace(c, x=self.cup_xy(i)[0], y=self.cup_xy(i)[1]) for i, c in enumerate(self.cups)]
        self.policy = self.make_policy(self.cups)

    def clear_neighbour(self, xy, skip: int | None = None) -> None:
        """Move the closest movable cup, parked ones included, to make room for the hand at `xy`."""
        cups = [i for i in range(len(self.clutter.cups)) if i != skip]
        for i in sorted(cups, key=lambda i: np.linalg.norm(self.cup_xy(i) - xy)):
            try:
                self.move_cup(i)
                self.result.extra_moves += 1
                return
            except Unreachable:
                continue
        raise Unreachable(f"nothing left to move near {np.round(xy, 3)}")

    def fetch_target(self) -> None:
        width, height = OBJECTS[self.target].size[1], grasp_height(self.target)
        body = self.data.body("target")
        while True:
            xy, across = body.xpos[:2].copy(), np.arctan2(body.xmat[3], body.xmat[0]) + np.pi / 2
            try:
                self.grasp(xy, (across, across + np.pi), width, height)
                break
            except Unreachable:
                self.clear_neighbour(xy)
        if body.xpos[2] - OBJECTS[self.target].size[2] / 2 < LIFTED:
            self.result.note = "not lifted"
            return
        self.arm.place(DELIVERY, tangent(DELIVERY), width, height + 0.004)
        self.arm.rest()
        self.result.ok = bool(np.linalg.norm(body.xpos[:2] - DELIVERY) < 0.05)
        self.result.note = "ok" if self.result.ok else "missed drop zone"

    def run(self) -> SearchResult:
        r = self.result
        self.arm.step(0.3)
        try:
            while not (seen := self.can_see_target()) and self.present:
                cup = self.policy.choose(self.present)
                try:
                    self.move_cup(cup)
                    r.moves += 1
                except Unreachable:
                    self.clear_neighbour(self.cup_xy(cup), skip=cup)
            r.found = seen
            if seen:
                self.fetch_target()
            else:
                r.note = "never seen"
        except Unreachable as e:
            r.note = f"unreachable: {e}"
        cups = range(len(self.clutter.cups))
        r.toppled = sum(not self.is_upright(i) for i in cups)
        r.seconds = self.data.time
        return r


def run_search(seed: int, policy: str = "belief", make_recorder: Callable | None = None) -> SearchResult:
    return SearchTask(seed, policy, make_recorder=make_recorder).run()
