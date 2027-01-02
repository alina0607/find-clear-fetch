"""What the hand can do with small things: look down on them, pick one up, lay it down, push one aside.

Picking up is left to a policy (`learning.pick_net.Learned` or the rule `learning.pick_env.Rule`); the rest
is planned. Everything runs the same in simulation and on the physical arm.
"""

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

from find_clear_fetch.learning.grasp_score import describe
from find_clear_fetch.learning.pick_env import OPEN, follow
from find_clear_fetch.perception.hand_camera import HandCamera, in_picture, snack_mask
from find_clear_fetch.perception.snacks import MIDDLE, USUAL_RADIUS, Snack, find_snacks, usual_size
from find_clear_fetch.sim.arm import FIXED_TIP_X, GRIPPER_CLOSED, REST, SHOULDER_X, Arm, Unreachable
from find_clear_fetch.sim.scene import Placement, build_model

from . import Robot
from .pick_real import RealPick

GAP = 0.028  # metres between the open fingers
HIGH = 0.055  # fingertips above the table while the hand travels
FINGER = 0.009  # half the breadth of a fingertip, and its thickness
TIP = 0.008  # half the width of the closed fingertips
SHAKES = 1  # more would hardly help
STUCK = 0.36  # share of that place that is snack; held ones fill 0.4 to 0.85, others in view at most 0.31
BETWEEN = 285, 380, 70, 145  # columns and rows of the hand's picture where the fingers hold something
AT_FINGERS = 250, 400, 30, 145  # the same with the inner sides of the fingers
HANGS = 20  # pixels by which a held snack can stick out of that
NEARER = 2.5  # times larger than on the table: so near to the camera that it hangs on a finger
BESIDE = 0.020  # metres from its place at which a snack still counts as laid
PIECE = 0.3  # share of a snack's usual size that is enough to see that something lies there
SOLID = 0.9  # share of its convex hull that a single snack fills
LOW, LIFTED = 0.02, 0.042  # metres; an attempt goes down below one and ends above the other
CRUMB = 0.0035  # metres, radius below which a piece is left alone; a snack on its edge has about 0.005
DOUBLE = 0.0105  # metres, radius above which it is probably two
ROOM = 0.022  # metres to the next snack that a grasp needs
MIN_CHANCE = 0.5  # of success, below which making room first is better than grasping
PUSH = 0.030  # metres that a snack is pushed aside
BEHIND = 0.004  # metres between the snack and the fingertips that come down to push it
GRIP = 0.032  # radians the jaw trails its goal when it holds something; closing freely it is 0.010 to 0.024
TRAVEL = 1.6  # radians per second in the air, before the pace slows it down
STEADY = 0.3  # seconds before the fingers go down
STILL, LONGEST_WAIT = 0.0015, 1.2  # radians that a joint may still turn in 0.1 s when a picture is taken; s
SAME_PLACE = 0.002  # metres; the lookups for the choice of the grasp are kept for places this close
SOMETHING = 0.035  # radians the jaw stays more open than when it closed on nothing
AROUND = np.radians(range(0, 360, 15))
Way = list[tuple[np.ndarray, float]]  # joint angles and lean


class Missed(Exception):
    """The fingers closed on nothing."""


class Lost(Exception):
    """The snack that was in the hand did not get to its place. The message is one of the three below."""


ON_THE_WAY, STUCK_ON, GONE = "on the way", "stuck to the fingers", "gone"
LIES = "lies there"
PICTURE = {LIES: "laid", STUCK_ON: "sticks", GONE: "gone"}
STICKS = "The snack sticks to my fingers. I shake it off."
NOT_THERE = "The snack is not where I put it. I shake my fingers."


@dataclass(frozen=True)
class Attempt:
    held: bool
    seconds: float
    decisions: int
    squeeze: float  # radians, the strongest during the attempt
    jaw: float


def at_fingers(pixel) -> bool:
    """Whether a held snack may show there. It can hang a little lower than the fingers."""
    left, right, _, bottom = AT_FINGERS
    return bool(left - HANGS < pixel[0] < right + HANGS and pixel[1] < bottom + HANGS)


def in_fingers(mask: np.ndarray, usual: float) -> bool:
    """Whether something hangs between the raised fingers or on one. `usual`: pixels of a snack below."""
    left, right, top, bottom = BETWEEN
    if (mask[top:bottom, left:right] > 0).mean() > STUCK:
        return True
    left, right, top, bottom = AT_FINGERS
    for shape in cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        u, v = shape[:, 0].mean(axis=0)
        size, around = cv2.contourArea(shape), cv2.contourArea(cv2.convexHull(shape))
        # A heap on the table can be as large, but it has notches.
        if left < u < right and top < v < bottom and size > max(NEARER * usual, SOLID * around):
            return True
    return False


def lies_at(mask: np.ndarray, pixel: np.ndarray, usual: float) -> bool:
    """Whether one snack lies on the table at `pixel`. On a finger it would be larger, or beside it."""
    for shape in cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        away = np.linalg.norm(shape[:, 0].mean(axis=0) - pixel)
        if away < 0.6 * np.sqrt(usual / np.pi) and 0.5 < cv2.contourArea(shape) / usual < 1.6:
            return True
    return False


def is_bare(mask: np.ndarray, pixel: np.ndarray, usual: float) -> bool:
    """Whether nothing that could be a snack lies on the table around `pixel`."""
    wide = BESIDE * np.sqrt(usual / np.pi) / USUAL_RADIUS
    for shape in cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        near = -cv2.pointPolygonTest(shape, (float(pixel[0]), float(pixel[1])), True) < wide
        if near and cv2.contourArea(shape) > PIECE * usual:
            return False
    return True


@dataclass
class Survey:
    """One look at a part of the table."""

    snacks: list[Snack]
    mask: np.ndarray  # pixels that hold snacks, a little enlarged
    camera: HandCamera
    hand: np.ndarray
    rot: np.ndarray
    holding: bool = False  # the fingers held a snack, which hides a part of the table

    def hides(self, spot: np.ndarray) -> bool:
        """Whether nobody can tell from this look what lies at `spot`."""
        pixel = self.camera.project(np.array([[*spot, MIDDLE]]), self.hand, self.rot)
        return not in_picture(pixel)[0] or (self.holding and at_fingers(pixel[0]))

    def without(self, snack: Snack) -> "Survey":
        """The same look after `snack` was taken away."""
        mask = self.mask.copy()
        cv2.circle(mask, tuple(int(p) for p in snack.pixel), round(self.wide(snack)), 0, -1)
        return replace(self, snacks=[s for s in self.snacks if s is not snack], mask=mask)

    def wide(self, snack: Snack) -> float:
        """Radius in the picture, a little enlarged."""
        rim = np.array([[*snack.spot, MIDDLE], [snack.x + 1.2 * snack.radius, snack.y, MIDDLE]])
        a, b = self.camera.project(rim, self.hand, self.rot)
        wide = float(np.linalg.norm(b - a))
        if not np.isfinite(wide):  # at the edge of the picture, beyond the lens formula
            wide = 1.2 * np.sqrt(usual_size(self.camera, self.hand, self.rot) / np.pi)
        return wide + 2

    def is_free(self, points: np.ndarray) -> bool:
        """Whether the fingers can come down at these points (x, y)."""
        spots = np.column_stack([points, np.full(len(points), MIDDLE)])
        pixels = self.camera.project(spots, self.hand, self.rot)
        seen = in_picture(pixels)
        column, row = pixels[seen].astype(int).T
        return seen.mean() > 0.6 and not self.mask[row, column].any()

    def sees(self, spot: np.ndarray) -> bool:
        return bool(in_picture(self.camera.project(np.array([[*spot, MIDDLE]]), self.hand, self.rot))[0])

    def with_room(self) -> list[Snack]:
        """Whole single snacks that the fingers can get around, the closest to the arm first."""
        fits = [s for s in self.snacks if CRUMB < s.radius < DOUBLE and self.distance_to_next(s) > ROOM]
        return sorted(fits, key=lambda s: np.hypot(s.x - SHOULDER_X, s.y))

    def whole(self) -> tuple[np.ndarray, np.ndarray]:
        """Places and radii of everything larger than a crumb."""
        big = [s for s in self.snacks if s.radius > CRUMB]
        return np.array([s.spot for s in big]).reshape(-1, 2), np.array([s.radius for s in big])

    def distance_to_next(self, snack: Snack) -> float:
        gaps = [
            np.linalg.norm(s.spot - snack.spot) - max(0, s.radius - 0.0075)
            for s in self.snacks
            if s is not snack
        ]
        return min(gaps, default=1.0)


@dataclass
class Grip:
    """What a lying snack needs: the jaw angle, and the grip's distances."""

    jaw: float
    width: float = field(init=False)

    def __post_init__(self):
        self.width = float(np.interp(self.jaw, [-0.05, 0.062], [0.012, 0.0195]))


def snack_arm(robot: Robot, camera: HandCamera, keep_off: Sequence[tuple[float, float, float, float]] = ()):
    """An arm that plans around tall things standing at (x, y, width, height), and knows its own camera."""
    ball = camera.place + camera.turn @ [0, 0, 0.012]
    things = {
        f"cup{i}": Placement("cup", x, y, 0, (w + 0.02, w + 0.02, h + 0.01))
        for i, (x, y, w, h) in enumerate(keep_off)
    }
    arm = Arm(robot, build_model(things, hand_camera=ball))
    arm.limits = arm.limits.copy()
    arm.limits[3] = [-1.55, 1.55]  # beyond this the camera's cable pulls
    arm.set_obstacles(things)
    arm.feels = True
    return arm


class SnackHand:
    def __init__(
        self,
        arm: Arm,
        camera: HandCamera,
        look: Callable[[], np.ndarray],
        note=print,
        eye=None,
        scorer=None,
        checks: bool = True,
    ):
        """`look` returns the newest picture of the hand camera.

        `eye`: a `SnackNet` that finds the snacks, otherwise they are found by colour.
        `scorer`: a `GraspScore` that chooses the grasps, otherwise the closest snack is taken, with the
        hand as upright as possible.
        `checks`: make sure that a snack is still there before and after laying it down. Without, the arm
        trusts that it was, and finds out at the next look at the table: a baseline to compare with.
        """
        self.checks = checks
        self.arm, self.camera, self.look, self.note = arm, camera, look, note
        self.find, self.mask = eye or find_snacks, eye.mask if eye else snack_mask
        self.scorer = scorer
        self.empty = GRIPPER_CLOSED
        self.speed = TRAVEL
        self.views: dict[tuple[float, float], np.ndarray] = {}
        self._hovers: dict[tuple, tuple[float, float] | None] = {}  # places the hand can get above
        self.pictures: list[tuple[str, np.ndarray]] = []  # the latest ones, for the record

    def get_ready(self) -> None:
        """Find out how far the empty jaw closes."""
        self.arm.set_gripper(OPEN, 0.6)
        self.arm.move_joints(REST, 1.0)
        self.arm.set_gripper(GRIPPER_CLOSED, 0.6)
        self.arm.step(0.4)
        self.empty = self.arm.robot.gripper()
        self.arm.set_gripper(0.0, 0.3)

    def cool_down(self) -> None:
        """Rest for a while if a motor has become warm. A simulated arm never does."""
        robot = self.arm.robot
        if hasattr(robot, "take_break") and robot.is_warm():
            self.note("My motors are warm. I take a break.")
            robot.take_break()
            self.arm.rest()

    # --- looking ---------------------------------------------------------------------------------

    def pose(self, joints: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Place and turn of the hand."""
        arm, d = self.arm, self.arm._scratch
        d.qpos[:] = arm.scene
        d.qpos[arm.grip_qadr] = arm.robot.gripper()
        d.qpos[arm.qadr] = arm.robot.joints() if joints is None else joints
        mujoco.mj_kinematics(arm.model, d)
        return d.xpos[arm.body].copy(), d.xmat[arm.body].reshape(3, 3).copy()

    def picture(self, name: str) -> np.ndarray:
        """The mean of four pictures, once the hand is still."""
        shots = [self.look() for _ in range(7)][3:]
        steady = np.mean(shots, axis=0).round().astype(np.uint8)
        self.pictures = [*self.pictures[-20:], (name, steady)]
        return steady

    def survey(self, middle: tuple[float, float], name: str = "table", holding: bool = False) -> Survey:
        """Look straight down on the table around `middle`, with open fingers, which hide less.

        `holding`: there is a snack between the fingers, so they stay closed."""
        if not holding:
            self.cool_down()
        if middle in self.views:
            self.go(self.views[middle])
        else:
            self.views[middle] = self._first_view(middle)
        if not holding:
            self.open_wide()
        self.wait_until_still()
        picture, (hand, rot) = self.picture(name), self.pose()
        snacks, mask = self.find(picture, self.camera, hand, rot)
        if holding:
            snacks = [s for s in snacks if not at_fingers(s.pixel)]
        return Survey(snacks, cv2.dilate(mask, np.ones((3, 3))), self.camera, hand, rot, holding)

    def wait_until_still(self) -> None:
        """A picture taken while the hand still swings shows the snacks in the wrong places."""
        before = self.arm.robot.joints()
        for _ in range(round(LONGEST_WAIT / 0.1)):
            self.arm.step(0.1)
            now = self.arm.robot.joints()
            if np.abs(now - before).max() < STILL:
                return
            before = now

    def _first_view(self, middle: tuple[float, float]) -> np.ndarray:
        for distance, down in ((0.25, 88), (0.24, 88), (0.23, 85), (0.24, 78), (0.22, 70)):
            poses = self._gazes(np.array([*middle, 0.01]), distance, np.radians(down))
            for q in sorted((q for q in poses if abs(q[4]) < 2.4), key=lambda q: abs(q[4])):
                with contextlib.suppress(Unreachable):
                    self.go(q)
                    return q
        raise Unreachable(f"no way to look at {middle}")

    def _gazes(self, target: np.ndarray, distance: float, down: float) -> Iterator[np.ndarray]:
        """Poses with the camera `distance` from the target, looking down by the angle `down`."""
        arm, base = self.arm, -np.arctan2(target[1], target[0] - SHOULDER_X)

        def off(q):
            hand, rot = self.pose(q)
            axes = rot @ self.camera.turn
            ahead = -axes[:, 2]
            miss = hand + rot @ self.camera.place + distance * ahead - target
            return [*(10 * miss), ahead[2] + np.sin(down), 0.7 * axes[2, 0]]

        low, high = arm.limits.T
        for roll in (0, 1.5, -1.5, 2.6, -2.6):
            for lift in (-1.2, -0.3):
                start = np.clip([base, lift, 0.8, 0.9, roll], low + 0.01, high - 0.01)
                found = least_squares(off, start, bounds=(low, high), max_nfev=60)
                self.pose(found.x)
                if found.cost < 1e-4 and not arm._collides(arm._scratch):
                    yield found.x

    # --- moving ----------------------------------------------------------------------------------

    def go(self, q: np.ndarray) -> None:
        """Straight to `q` if nothing is in the way, otherwise pull back, fold, turn and unfold."""
        now = self.arm.robot.commanded.copy()
        ways = [[now, q]]
        for back in (0.0, 0.3, 0.6, 0.9):  # radians at the shoulder, which also lifts the hand
            up = now - [0, back, 0, 0, 0]
            folded = [np.array([p[0], *REST[1:4], p[4]]) for p in (now, q)]
            ways.append([now, up, *folded, q])
        # After an attempt the hand may still touch the table; it is enough that pulling back frees it.
        way = next((w for w in ways if self._is_free(w[len(w) > 2 :])), None)
        if way is None:
            raise Unreachable("the way there is not free")
        for b in way[1:]:
            self.arm.move_joints(b, self.speed)

    def _is_free(self, way: list[np.ndarray]) -> bool:
        return all(self._is_clear(a, b) for a, b in zip(way, way[1:], strict=False))

    def _is_clear(self, a: np.ndarray, b: np.ndarray) -> bool:
        for s in np.linspace(0, 1, max(2, int(np.abs(b - a).max() / 0.05))):
            self.pose(a + (b - a) * s)
            if self.arm._collides(self.arm._scratch):
                return False
        return True

    def descent(self, xy: np.ndarray, yaw: float, tool: float) -> Way | None:
        """The way down to the table, or None: the hand leans as little as the fingers and the reach allow."""
        for z in (0.005, 0.007, 0.009):
            for lean in np.radians(range(0, 70, 5)):
                try:
                    low = self.arm.solve([*xy, z], yaw, tool, lean)
                except Unreachable:
                    continue
                if abs(low[4]) > 2.6:
                    break
                up = self._ascent(xy, z, yaw, tool, (low, lean))
                if len(up) >= 5:
                    return up[::-1]
        return None

    def _ascent(self, xy, z: float, yaw: float, tool: float, start: tuple[np.ndarray, float]) -> Way:
        way = [start]
        for height in np.arange(z + 0.008, HIGH + 0.005, 0.008):
            for more in np.radians([0, 3, 6, 10, 15, 20]):
                lean = way[-1][1] + more
                try:
                    q = self.arm.solve([*xy, height], yaw, tool, lean)
                except Unreachable:
                    continue
                if np.abs(q - way[-1][0]).max() < 0.35:
                    way.append((q, lean))
                    break
            else:
                break
        return way

    def lower(self, way: Way) -> Way:
        """Go down, the last part slowly, and stop at the first touch. Returns the way really taken."""
        arm = self.arm
        arm.follow(way[1:-2], 0.5)
        arm.step(0.25)
        taken, gaps = way[:-2], []
        for q, lean in way[-2:]:
            begin = arm.robot.commanded.copy()
            for share in (0.25, 0.5, 0.75, 1.0):
                arm.follow([(begin + share * (q - begin), lean)], 0.12)
                gaps.append(arm.height_error())
                if len(gaps) > 3 and gaps[-1] - np.median(gaps[:3]) > 0.0025:
                    return [*taken, (arm.robot.commanded.copy(), lean)]
            taken = [*taken, (q, lean)]
        return taken

    # --- picking up ------------------------------------------------------------------------------

    def grasps(self, survey: Survey, wanted: Callable[[Snack], bool]) -> Iterator[tuple[Snack, list[Way]]]:
        """Wanted snacks worth trying, the best first, each with ways down to it, also the best first."""
        if self.scorer is None:
            for snack in filter(wanted, survey.with_room()):
                yield snack, sorted(self._ways(snack, self._free(survey, snack)), key=strain)
            return
        spots, radii = survey.whole()
        found, seen = [], []
        for snack in survey.snacks:
            if CRUMB < snack.radius < DOUBLE and wanted(snack):
                i = int(np.linalg.norm(spots - snack.spot, axis=1).argmin())
                for way in self._above(snack.spot, self._free(survey, snack)):
                    found.append((snack, way[0]))
                    seen.append(describe(spots, radii, i, way))
        chances, headings = self.scorer.chances(seen), {}
        for k in np.argsort(-chances):
            if chances[k] > MIN_CHANCE:
                headings.setdefault(found[k][0], []).append(found[k][1])
        for snack, best in headings.items():  # finding the whole way down takes long, so only for the best
            ways = list(islice(self._ways(snack, best), 3))
            if ways:
                yield snack, ways

    def _free(self, survey: Survey, snack: Snack) -> list[float]:
        """Headings at which both open fingers have room beside the snack."""
        return [yaw for yaw in AROUND if survey.is_free(under_fingers(yaw, snack.spot, GAP, GAP / 2))]

    def _ways(self, snack: Snack, headings: list[float]) -> Iterator[Way]:
        ways = (self.descent(snack.spot, yaw, FIXED_TIP_X + GAP / 2) for yaw in headings)
        return (way for way in ways if way)

    def _above(self, spot: np.ndarray, headings) -> Iterator[tuple[float, float, float]]:
        """(heading, lean, wrist) of the open hand above a place, for the headings it can take there."""
        near = tuple(np.round(np.asarray(spot) / SAME_PLACE).astype(int).tolist())
        for yaw in headings:
            if (*near, yaw) not in self._hovers:
                self._hovers[*near, yaw] = self._hover_at(np.array(near) * SAME_PLACE, yaw)
            if found := self._hovers[*near, yaw]:
                yield yaw, *found

    def _hover_at(self, spot: np.ndarray, yaw: float) -> tuple[float, float] | None:
        """(lean, wrist) of the open hand above a place."""
        for lean in np.radians([0, 15, 30, 45]):
            with contextlib.suppress(Unreachable):
                q = self.arm.solve([*spot, 0.045], yaw, FIXED_TIP_X + GAP / 2, lean)
                return (float(lean), float(q[4])) if abs(q[4]) < 2.4 else None
        return None

    def hover(self, ways: list[Way]) -> bool:
        """Hold the open fingers above a snack, at the beginning of the first way that can be reached."""
        self.open_wide()
        return self._start_first(ways, STEADY) is not None

    def open_wide(self) -> None:
        if abs(self.arm.robot.commanded_gripper - OPEN) > 0.001:
            self.arm.set_gripper(OPEN, 0.3)

    def _start_first(self, ways: list[Way], wait: float) -> Way | None:
        """Go to the beginning of the first way that can be reached."""
        for way in ways:
            with contextlib.suppress(Unreachable):
                self.go(way[0][0])
                self.arm.tilt = way[0][1]
                self.arm.step(wait)
                return way
        return None

    def attempt(self, policy) -> tuple[Attempt, RealPick]:
        """Let the policy try to pick up what is below, then make sure by closing gently."""
        policy.reset()
        arm, began = self.arm, self.arm.robot.now()
        pick = RealPick(arm, self.camera, self.look, self.mask)
        seen, over, held, been_low, squeeze = pick.observe(), False, False, False, 0.0
        while not (over or held):
            seen, over = pick.step(policy(seen))
            been_low, squeeze = been_low or pick.goal[2] < LOW, max(squeeze, pick.squeeze)
            if over or (been_low and pick.jaw < 0.10 and pick.goal[2] > LIFTED):
                seconds = arm.robot.now() - began
                arm.step(0.4)
                held, been_low = self.close_gently(), False
                if not (held or over):  # it may try again, as in training
                    arm.set_gripper(pick.jaw, 0.3)
        return Attempt(held, seconds, pick.time, float(squeeze), arm.robot.gripper()), pick

    def close_gently(self) -> bool:
        """Close until something resists. Whether something is between the fingers."""
        robot, wanted = self.arm.robot, self.arm.robot.commanded_gripper
        while robot.gripper() - wanted < GRIP and wanted > GRIPPER_CLOSED:
            wanted -= 0.004
            self.arm.set_gripper(wanted, 0.06)
        return robot.gripper() > self.empty + SOMETHING

    def let_go(self, xy: np.ndarray, yaw: float, lean: float, grip: Grip) -> None:
        """Open just enough, rise straight, and open wide only above the neighbours."""
        arm = self.arm
        wide = arm.robot.gripper()
        arm.robot.commanded_gripper = wide
        arm.set_gripper(wide + 0.07, 0.5)
        tool = FIXED_TIP_X + grip.width / 2 + 0.0035
        with contextlib.suppress(Unreachable):  # both fingers equally far from the snack
            arm.follow([(arm.solve([*xy, 0.007], yaw, tool, lean), lean)], 0.4)
        arm.step(0.1)

    def put_back(self, pick: RealPick) -> None:
        """Lower what an attempt picked up onto the table right there."""
        arm, up = self.arm, []
        for z in np.arange(pick.goal[2], 0.007, -0.004):
            up.append(arm.robot.commanded.copy())
            q = follow(arm, up[-1], np.array([*pick.goal[:2], z]), pick.yaw)
            arm.follow([(q, arm.tilt)], 0.12)
        arm.step(0.2)
        wide = arm.robot.gripper()
        arm.robot.commanded_gripper = wide
        arm.set_gripper(wide + 0.07, 0.5)
        for q in up[::-1]:
            arm.follow([(q, arm.tilt)], 0.1)
        arm.set_gripper(OPEN, 0.4)

    # --- laying down and pushing -------------------------------------------------------------------

    def lay(self, xy: np.ndarray, others: np.ndarray, jaw: float) -> bool:
        """Lay the held snack down at `xy` without touching the `others`. False: there is no way.

        Raises `Lost` if it is no longer in the hand above its place, or does not lie there afterwards."""
        grip, ways = Grip(jaw), []
        for yaw in AROUND:
            points = under_fingers(yaw, xy, grip.width + 0.008, grip.width / 2 + 0.004)
            room = min((np.linalg.norm(points - o, axis=1).min() for o in others), default=1.0)
            way = self.descent(xy, yaw, FIXED_TIP_X + grip.width / 2) if room > 0.0095 else None
            if way:
                ways.append((strain(way) - 25 * min(room, 0.03), yaw, way))
        ways.sort(key=lambda w: w[0])
        way = self._start_first([w for _, _, w in ways], 0.3)
        if way is None:
            return False
        if self.checks and not self.close_gently():  # no time lost: a held one resists
            self.pictures = [*self.pictures[-20:], ("lost", self.look())]
            raise Lost(ON_THE_WAY)
        yaw = next(y for _, y, w in ways if w is way)
        taken = self.lower(way)
        self.arm.step(0.2)
        self.let_go(xy, yaw, taken[-1][1], grip)
        self.arm.follow(taken[:-1][::-1], 0.6)
        where = self.outcome(xy, others)
        for _ in range(SHAKES):
            if where == LIES:
                break
            # It was in the hand just before. If it is not on the table, it hangs where nobody sees it.
            self.note(STICKS if where == STUCK_ON else NOT_THERE)
            self.arm.follow(taken[1:], 0.8)
            self.shake()
            self.arm.follow(taken[:-1][::-1], 0.8)
            where = self.outcome(xy, others)
        self.open_wide()
        if self.checks and where != LIES:
            raise Lost(where)
        return True

    def outcome(self, spot: np.ndarray, others: np.ndarray) -> str:
        """LIES, STUCK_ON or GONE: what one picture from above tells about the snack just laid at `spot`.

        Crumbs on the fingertips are so near to the camera that they look like a snack, and `others` that lie
        on the table can be seen between the fingers. In doubt it lies there;
        the next look at the table shows."""
        self.arm.step(0.3)
        picture, (hand, rot) = self.look(), self.pose()
        where = self._judge(self.mask(picture).astype(np.uint8), spot, others, hand, rot)
        self.pictures = [*self.pictures[-20:], (PICTURE[where], picture)]
        return where

    def _judge(self, mask: np.ndarray, spot, others: np.ndarray, hand: np.ndarray, rot: np.ndarray) -> str:
        there = self.camera.project(np.array([[*spot, MIDDLE]]), hand, rot)[0]
        seen = bool(in_picture(there[None])[0])
        usual = usual_size(self.camera, hand, rot, there) if seen else 0.0
        self._leave_out(mask, others, hand, rot)
        if seen and lies_at(mask, there, usual):
            return LIES
        if in_fingers(mask, usual_size(self.camera, hand, rot)):
            return STUCK_ON
        alone = min((np.linalg.norm(o - spot) for o in others), default=1.0) > BESIDE + USUAL_RADIUS
        if self.checks and seen and alone and not at_fingers(there) and is_bare(mask, there, usual):
            return GONE
        return LIES

    def _leave_out(self, mask: np.ndarray, others: np.ndarray, hand: np.ndarray, rot: np.ndarray) -> None:
        for spot in others:
            pixel = self.camera.project(np.array([[*spot, MIDDLE]]), hand, rot)
            if in_picture(pixel)[0]:
                size = 1.6 * np.sqrt(usual_size(self.camera, hand, rot, pixel[0]) / np.pi)
                cv2.circle(mask, tuple(int(p) for p in pixel[0]), int(size), 0, -1)

    def shake(self) -> None:
        """Twist the hand and move the jaw a little, with the snack on the table, so that it comes off."""
        arm, wide = self.arm, self.arm.robot.commanded_gripper
        here = arm.robot.commanded.copy()
        for side in (1, -1, 1, -1):
            arm.move_joints(here + [0, 0, 0, 0, side * 0.12], 2.0)
            arm.set_gripper(wide + side * 0.03, 0.1)
        arm.move_joints(here, 2.0)
        arm.set_gripper(wide, 0.2)

    def push_apart(self, survey: Survey, area: tuple[float, float, float, float]) -> bool:
        """Push one outer snack out of a heap into free space inside `area` (x and y from, to)."""
        spots = np.array([s.spot for s in survey.snacks if s.radius > CRUMB]).reshape(-1, 2)
        self.arm.set_gripper(GRIPPER_CLOSED, 0.4)
        for _, start, end in self._best_pushes(survey, pushes(spots, area)):
            for yaw in np.radians(range(0, 360, 30)):
                stroke = self._stroke(start, end, yaw)
                if stroke is None:
                    continue
                way, path, up = stroke
                if self._start_first([way], 0.4) is None:
                    continue
                self.note("I push one snack aside to make room.")
                self.lower(way)
                self.arm.follow(path, 2.0)
                self.arm.step(0.2)
                self.arm.follow(up, 0.7)
                return True
        return False

    def _best_pushes(self, survey: Survey, found: list) -> list:
        """The ten pushes to try first: those that leave the snack where it is easiest to pick up."""
        if self.scorer is None or not found:
            return found[:10]
        spots, radii = survey.whole()
        seen = []
        for snack, start, end in found:
            i, after = int(np.linalg.norm(spots - snack, axis=1).argmin()), spots.copy()
            after[i] = snack + (end - start) * (1 - BEHIND / np.linalg.norm(end - start))
            ways = self._above(after[i], AROUND[::4])
            chances = self.scorer.chances([describe(after, radii, i, way) for way in ways])
            seen.append(max(chances, default=0.0))
        return [found[k] for k in np.argsort(-np.array(seen), kind="stable")[:10]]

    def _stroke(self, start: np.ndarray, end: np.ndarray, yaw: float) -> tuple[Way, Way, Way] | None:
        """The way down beside the snack, along the table, and up again."""
        tool = FIXED_TIP_X + 0.004
        way = self.descent(start, yaw, tool)
        if way is None:
            return None
        lean = way[-1][1]
        try:
            path = [
                (self.arm.solve([*(start + s * (end - start)), 0.007], yaw, tool, lean), lean)
                for s in np.linspace(0, 1, 9)[1:]
            ]
            up = [(self.arm.solve([*end, h], yaw, tool, lean), lean) for h in (0.02, 0.035, 0.05)]
        except Unreachable:
            return None
        poses = [way[-1][0], *(q for q, _ in path)]
        if max(np.abs(b - a).max() for a, b in zip(poses, poses[1:], strict=False)) > 0.25:
            return None
        return way, path, up


def strain(way: Way) -> float:
    """Leaning and twisting far makes the hand less exact."""
    return 2 * way[-1][1] + abs(way[0][0][4]) / 6


def under_fingers(yaw: float, xy: np.ndarray, gap: float, to_fixed: float) -> np.ndarray:
    """Points of the table under both open fingers. `to_fixed`: from `xy` to the finger that does not move."""
    along, across = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    thick = np.linspace(0, FINGER, 4)
    a = np.concatenate([-to_fixed - thick, gap - to_fixed + thick])
    b = np.linspace(-FINGER, FINGER, 5)
    return xy + (a[:, None, None] * along + b[None, :, None] * across).reshape(-1, 2)


def pushes(spots: np.ndarray, area) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(snack, where the fingertips start, where they stop), the pushes with the most space first."""
    found = []
    for i, spot in enumerate(spots):
        others = np.delete(spots, i, axis=0)
        if not len(others) or np.linalg.norm(others - spot, axis=1).min() > 0.026:
            continue
        for a in AROUND:
            ahead = np.array([np.cos(a), np.sin(a)])
            start, end = spot - ahead * (0.0075 + TIP + BEHIND), spot + ahead * PUSH
            if not (area[0] < end[0] < area[1] and area[2] < end[1] < area[3]):
                continue
            if np.linalg.norm(others - start, axis=1).min() < TIP + 0.0095:
                continue  # the tips would come down on a snack
            t = np.clip((others - start) @ ahead, 0, np.linalg.norm(end - start))
            beside = np.linalg.norm(others - start - np.outer(t, ahead), axis=1).min()
            room = np.linalg.norm(others - end, axis=1).min()
            if beside > 0.010 and room > 0.026:
                stop = end - ahead * (0.0075 + TIP)
                found.append((min(beside, 0.018) + 0.5 * min(room, 0.05), spot, start, stop))
    found.sort(key=lambda f: -f[0])
    return [f[1:] for f in found]
