"""Find an object, clear what hides it, and fetch it, checking after every step whether it worked.

The agent knows only what its sensors report: pictures with object masks, and the angle of its own gripper. It
runs the same way with the simulated and the physical arm.

What can go wrong, how it is noticed, and what happens then:

- The camera returns an old or empty picture: its time stamp stands still or known objects vanish. Look again.
- The jaws close on nothing: they close further than any object allows. Look again, grasp a little beside it.
- An object slips out on the way: the jaws suddenly close further. Look where it fell and pick it up there.
- Something moved in the meantime: every step starts from a fresh picture, so the next one accounts for it.
- A cup fell over: its outline no longer fits a standing cup. Treat it as an obstacle and work around it.
- Nothing helps, or the arm itself reports a fault: stop, and say why.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .perception.pose import Camera, Seen, is_upright, locate
from .robot import RobotFault
from .search.clutter import FOUND_AT, PARKING
from .search.geometry import Cup, Visibility
from .search.policies import View
from .sim.arm import GRIPPER_CLOSED, Arm, Unreachable, tangent
from .sim.scene import OBJECTS, Placement, build_model

DELIVERY = np.array([0.13, -0.28])
SEARCH_AREA_X = 0.10  # cups closer to the base than this are parked
MAX_CUPS, MAX_BOXES = 7, 6
MAX_ACTIONS = 14
MAX_LOOKS = 5
JAW_MARGINS = (0.030, 0.016)
BOX_SIZES = {name: kind.size for name, kind in OBJECTS.items() if not kind.is_round}
RETRY_SHIFTS = (0.0, 0.010, -0.010, 0.018, -0.018)  # along the closing direction, after 0, 1, 2 ... misses

# Closing directions for round things, measured from the one that needs the least wrist roll.
TURNS = np.array(sorted(np.radians(np.arange(0, 360, 20)), key=lambda a: abs(np.sin(a))))


class CameraSource(Protocol):
    believed: Camera

    def look(self): ...


@dataclass
class Scene:
    image: np.ndarray
    standing: list[Seen]
    fallen: list[Seen]
    target: Seen | None
    others: list[Seen] = field(default_factory=list)  # everything else that is neither target nor cup

    @property
    def in_the_way(self) -> list[Seen]:
        return [c for c in self.standing if c.x > SEARCH_AREA_X]


@dataclass
class Report:
    ok: bool = False
    reason: str = ""
    events: list[tuple[float, str, str]] = field(default_factory=list)  # time, kind, what happened
    recoveries: int = 0


class GiveUp(Exception):
    """The agent cannot finish and says why."""


def planning_model():
    """An arm on an empty table, with spare cups and boxes that are put where the camera sees obstacles."""
    spares = {f"cup{i}": Placement("cup", 5, i, 0) for i in range(MAX_CUPS)}
    return build_model(spares | {f"box{i}": Placement("mouse", 6, i, 0) for i in range(MAX_BOXES)})


class FetchAgent:
    def __init__(
        self,
        arm: Arm,
        camera: CameraSource,
        make_policy: Callable[[list[Cup]], object],
        target: str = "mouse",
        recover: bool = True,
        tell: Callable[[str], None] | None = None,
        remembered: tuple[float, float] | None = None,
        sizes: dict[str, tuple] = BOX_SIZES,
        is_upright: Callable[[Seen], bool] = is_upright,
        delivery: np.ndarray = DELIVERY,
    ):
        """With `recover=False` it trusts every step to have worked: a baseline to compare with."""
        self.arm, self.camera, self.make_policy = arm, camera, make_policy
        self.target, self.recover, self.tell = target, recover, tell
        self.remembered = remembered  # where the target was seen last, if ever
        self.sizes = sizes  # as `locate` wants them
        self.delivery = delivery
        self.is_upright = is_upright  # tells standing round things from fallen ones
        self.report = Report()
        self.reaching_for: np.ndarray | None = None
        self.expected = 0  # objects seen last time
        self.last_time = -1.0
        self.misses: list[np.ndarray] = []  # where grasps failed

    # --- sensing ---------------------------------------------------------------------------------

    def note(self, kind: str, text: str) -> None:
        self.report.events.append((round(self.arm.robot.now(), 1), kind, text))
        if self.tell:
            self.tell(text)

    def look(self) -> Scene:
        for _ in range(MAX_LOOKS):
            frame = self.camera.look()
            stale = frame.time <= self.last_time
            empty = not frame.masks and self.expected > 0
            if not self.recover or not (stale or empty):
                break
            self.recovered("camera", "The picture is old or empty, looking again.")
            self.arm.step(0.3)
        else:
            raise GiveUp("the camera stopped sending usable pictures")
        self.last_time, self.expected = frame.time, len(frame.masks)
        seen = locate(self.camera.believed, frame.masks, self.sizes)
        cups = [s for s in seen if s.label == "cup"]
        targets = [s for s in seen if s.label == self.target]
        return Scene(
            frame.image,
            [c for c in cups if self.is_upright(c)],
            [c for c in cups if not self.is_upright(c)],
            max(targets, key=lambda s: s.visible, default=None),
            [s for s in seen if s.label not in ("cup", self.target)],
        )

    def recovered(self, kind: str, text: str) -> None:
        self.report.recoveries += 1
        self.note(kind, text)

    def avoid(self, scene: Scene, skip: Seen | None = None) -> None:
        """Tell the planner where the obstacles are, except for the one about to be picked up."""
        obstacles = [(c.x, c.y, c.size[0] / 2, c.size[2]) for c in scene.standing if c is not skip]
        obstacles += [(c.x, c.y, 0.055, 0.08) for c in scene.fallen]
        names = []
        for i, (x, y, radius, height) in enumerate(obstacles[:MAX_CUPS]):
            names.append(self._occupy(f"cup{i}", x, y, 0.0, (radius, height / 2, 0), height / 2))
        boxes = scene.others + ([scene.target] if scene.target else [])
        for i, box in enumerate([b for b in boxes if not same(b, skip)][:MAX_BOXES]):
            half = np.array(box.size) / 2
            names.append(self._occupy(f"box{i}", box.x, box.y, box.yaw, half, half[2]))
        self.arm.set_obstacles(names)

    def _occupy(self, name: str, x, y, yaw, size, z) -> str:
        a = self.arm.model.joint(name).qposadr[0]
        self.arm.scene[a : a + 7] = [x, y, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.arm.sizes[self.arm.model.geom(name).id] = size
        return name

    # --- acting ----------------------------------------------------------------------------------

    def pick(
        self, scene: Scene, thing: Seen, directions, width: float, height: float, both_ways: bool = False
    ) -> bool:
        """Grasp and lift. Returns whether something is really in the hand."""
        self.avoid(scene, skip=thing)
        # The camera may be slightly off, so repeating the same grasp would repeat the same miss.
        again = sum(np.linalg.norm(m - thing.xy) < 0.05 for m in self.misses)
        shift = RETRY_SHIFTS[again % len(RETRY_SHIFTS)]
        directions = np.roll(directions, -2 * again) if len(directions) > 2 else directions
        self.reaching_for = thing.xy
        for margin in JAW_MARGINS:
            for yaw in directions:
                center = thing.xy + shift * np.array([np.cos(yaw), np.sin(yaw)])
                try:
                    self.arm.grasp(
                        center, yaw, width, height, margin, both_ways=both_ways, clearance=0.4 * margin
                    )
                except Unreachable:
                    continue
                if not self.recover or self.arm.is_holding():
                    return True
                self.misses.append(thing.xy)
                self.recovered("missed", f"I closed on nothing at the {thing.label}, trying again.")
                self.arm.set_gripper(GRIPPER_CLOSED)
                self.arm.rest()
                return False
        raise Unreachable(f"no free grasp for the {thing.label} at {np.round(thing.xy, 2)}")

    def put(self, spot, width: float, height: float, label: str) -> bool:
        """Carry what is in the hand to `spot`. Returns False if it was lost on the way."""
        check = self.arm.is_holding if self.recover else None
        if self.arm.place(spot, tangent(spot), width, height, still_holding=check):
            self.arm.rest()
            return True
        self.recovered("dropped", f"I dropped the {label}, looking where it went.")
        self.arm.set_gripper(GRIPPER_CLOSED)
        self.arm.rest()
        return False

    def move_cup(self, scene: Scene, cup: Seen) -> bool:
        width, height = cup.size[0], 0.45 * cup.size[2]
        others = [c.xy for c in scene.standing + scene.fallen if c is not cup]
        free = [s for s in PARKING if all(np.linalg.norm(s - o) > 0.085 for o in others)]
        if not self.pick(scene, cup, tangent(cup.xy) + TURNS, width, height):
            return False
        for spot in sorted(free, key=lambda s: np.linalg.norm(s - cup.xy)):
            try:
                return self.put(spot, width, height, "cup")
            except Unreachable:
                continue
        raise GiveUp("there is no free place to put the cup")

    def make_room(self, scene: Scene, near: np.ndarray, skip: Seen | None = None) -> None:
        for cup in sorted(scene.standing, key=lambda c: np.linalg.norm(c.xy - near)):
            if cup is skip:
                continue
            try:
                self.move_cup(scene, cup)
                return
            except Unreachable:
                continue
        raise GiveUp("I cannot reach it, and there is nothing left that I can move")

    def fetch(self, scene: Scene) -> bool:
        thing = scene.target
        if len(self.sizes[self.target]) == 2:
            return self.fetch_round(scene, thing)
        across = thing.yaw + np.pi / 2
        lengthwise = np.array([np.cos(thing.yaw), np.sin(thing.yaw)])
        _, width, tall = thing.size
        height = 0.45 * tall if tall > 0.05 else min(0.012, tall / 2)
        for offset in (0.0, 0.02, -0.02):  # the middle first, then towards either end
            spot = Seen(thing.label, *(thing.xy + offset * lengthwise), thing.yaw, thing.size, 1.0, 1.0)
            try:
                if not self.pick(scene, spot, np.array([across, across + np.pi]), width, height):
                    return False
                return self.put(self.delivery, width, height + 0.004, self.target)
            except Unreachable:
                continue
        self.make_room(scene, thing.xy)
        return False

    def fetch_round(self, scene: Scene, thing: Seen) -> bool:
        if not self.is_upright(thing):
            raise GiveUp(f"the {thing.label} fell over, please stand it up again")
        width, height = thing.size[0], 0.45 * thing.size[2]
        try:
            if not self.pick(scene, thing, tangent(thing.xy) + TURNS, width, height, both_ways=True):
                return False
            # It swings in the hand, so press its foot flat on the table before letting go.
            return self.put(self.delivery, width, height - 0.004, self.target)
        except Unreachable:
            self.make_room(scene, thing.xy)
            return False

    def arrived(self) -> bool:
        target = self.look().target
        round_thing = len(self.sizes[self.target]) == 2
        lying = target is not None and round_thing and not self.is_upright(target)
        if target is not None and not lying and np.linalg.norm(target.xy - self.delivery) < 0.04:
            return True
        self.recovered("misplaced", f"The {self.target} is not where I meant to put it, trying again.")
        return False

    def run(self) -> Report:
        try:
            self._run()
        except GiveUp as e:
            self.report.reason = str(e)
        except RobotFault as e:
            self.report.reason = f"arm fault: {e}"
        except Unreachable as e:
            self.report.reason = f"unreachable: {e}"
        self.note("done" if self.report.ok else "stopped", self.report.reason)
        return self.report

    def next_cup(self, scene: Scene, cups: list[Seen]) -> Seen:
        """The cup in front of the remembered place, or the search policy's choice without a useful memory."""
        shapes = [Cup(c.x, c.y, c.size[0] / 2, c.size[2]) for c in cups]
        if self.remembered is not None:
            choice = likely_cover(shapes, self.remembered, self.target)
            if choice is not None:
                self.note("clear", f"I last saw the {self.target} where this cup stands now.")
                return cups[choice]
            self.remembered = None
            self.note("memory", f"The {self.target} is no longer where I last saw it.")
        policy = self.make_policy(shapes)
        choice = policy.choose(View(tuple(range(len(cups))), 0.0, shrink(scene.image)))
        self.note("clear", f"The {self.target} is hidden, moving a cup.")
        return cups[choice]

    def _run(self) -> None:
        for _ in range(MAX_ACTIONS):
            scene = self.look()
            if scene.target is not None:
                self.note("found", f"I can see the {self.target}.")
                if self.fetch(scene) and (not self.recover or self.arrived()):
                    self.report.ok, self.report.reason = True, f"Here is the {self.target}."
                    return
                continue
            cups = scene.in_the_way
            if not cups:
                raise GiveUp(f"I moved everything I could and still do not see the {self.target}")
            cup = self.next_cup(scene, cups)
            try:
                self.move_cup(scene, cup)
            except Unreachable:
                self.make_room(scene, cup.xy, skip=cup)
        raise GiveUp("too many attempts")


def likely_cover(cups: list[Cup], spot: tuple[float, float], target: str) -> int | None:
    """The cup that hides `spot` from the camera, or None if an object there would be in plain sight."""
    yaws = np.arange(6) * np.pi / 6  # how it lies may have been misjudged or changed
    poses = np.column_stack([np.tile(spot, (len(yaws), 1)), yaws])
    visibility = Visibility(poses, cups, target)
    everything = np.ones(len(cups), bool)
    if visibility.fraction(everything).mean() >= FOUND_AT:
        return None
    without = [visibility.fraction(np.arange(len(cups)) != i).mean() for i in range(len(cups))]
    if max(without) - visibility.fraction(everything).mean() > 0.1:
        return int(np.argmax(without))
    return int(np.argmin([np.hypot(c.x - spot[0], c.y - spot[1]) for c in cups]))


def same(a: Seen, b: Seen | None) -> bool:
    return b is not None and a.label == b.label and bool(np.linalg.norm(a.xy - b.xy) < 0.03)


def shrink(image: np.ndarray, factor: int = 3) -> np.ndarray:
    """Average blocks of pixels, down to the size the search network was trained on."""
    h, w, c = image.shape
    blocks = image.reshape(h // factor, factor, w // factor, factor, c)
    return blocks.mean(axis=(1, 3)).round().astype(np.uint8)
