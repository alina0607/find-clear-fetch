"""Practice ground for picking up one small, brittle snack from a pile, judged by what the hand camera sees.

Everything the policy observes also exists on the real arm: a patch of the hand camera's snack mask laid out
on the table, the height of the hand and the state of the gripper. What went wrong on the real arm is drawn
anew for every attempt: the camera is mounted slightly askew, so it is further off the higher the hand is; the
table is not exactly where it should be; commands arrive late; and snacks break when they are squeezed.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from find_clear_fetch.perception.hand_camera import USUAL, in_picture
from find_clear_fetch.sim.arm import FIXED_TIP_X, REST, SHOULDER_X, TIP_Z, Arm, Unreachable, opening_angle
from find_clear_fetch.sim.motors import InexactRobot, Motors
from find_clear_fetch.sim.scene import Placement, build_model
from find_clear_fetch.sim.snack_looks import SPECKS, Looks

SNACKS = 6
CELLS, CELL = 16, 0.004  # the patch is 64 mm wide
GAP = 0.028  # opening of the fingertips before the grasp
OPEN = opening_angle(GAP)
SHUT = -0.17
TOOL = np.array([FIXED_TIP_X + GAP / 2, 0, TIP_Z])  # middle between the open fingertips, in the hand's frame
SEEN_AT = 0.005  # height of a snack's middle
STEP = 0.1  # seconds between decisions
LIMIT = 70  # decisions per attempt
MOVE = np.array([0.006, 0.006, 0.012, 0.12, 0.03])  # largest change per decision: x, y, height, turn, jaw
LIFTED = 0.030
LOWEST, HIGHEST = 0.004, 0.065  # metres above the table that the fingertips are sent to
PRESSED = 0.008  # metres they may lag behind on the way down before they count as standing on something
GENTLE = 0.040  # radians the jaw may be sent ahead of where it is: limits the force; 0.066 broke off a corner
STRAIGHTEN = 0.05  # radians per decision
TURN = 0.25  # radians a joint turns at most per decision; a stretched arm would have to whip round
MASS = 0.05
WAITING = 0.04  # reward that every decision costs
ZERO = -0.01, 0.045  # radians the jaw reads too much; around real snacks it read 0.03 to 0.05 more than here
STATE = 20
ACTIONS = len(MOVE)


@dataclass(frozen=True)
class Difficulty:
    """Spread of the random disturbances; 1 is what the real arm showed."""

    near: float = 0.0015  # metres, error of the camera at the table
    askew: float = 0.12  # radians, error that grows with height; measured on the real arm
    table: float = 0.0015  # metres, error of the table's height
    motors: bool = True  # inexact, like the real ones
    looks: bool = True  # ragged outlines and shadows, as in real pictures
    crowd: int = SNACKS - 1  # most neighbours


class PickEnv:
    def __init__(self, seed: int = 0, difficulty: Difficulty | None = None):
        self.rng, self.hard = np.random.default_rng(seed), difficulty or Difficulty()
        self.aim = None  # may choose (snack, heading) from (spots, radii) instead of chance; None: no way
        places = {
            f"s{i}": Placement("bottle", 0.2, 0.05 * i, 0, (0.015, 0.015, 0.011)) for i in range(SNACKS)
        }
        self.model = build_model(places)
        self.model.opt.cone, self.model.opt.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 20
        self.model.opt.noslip_iterations = 4
        self.data = mujoco.MjData(self.model)
        self.robot = InexactRobot(self.model, self.data)
        self.arm = Arm(self.robot, build_model({}))
        self.geoms = np.array([self.model.geom(f"s{i}").id for i in range(SNACKS)])
        self.bodies = np.array([self.model.body(f"s{i}").id for i in range(SNACKS)])
        self.free = np.array([self.model.joint(f"s{i}").qposadr[0] for i in range(SNACKS)])
        self.arm_body = self.model.body("gripper").id
        self.jaws = {self.arm_body, self.model.body("moving_jaw_so101_v1").id}
        # Real snacks weigh about a gram, but bodies this light make the simulation blow up.
        self.model.body_mass[self.bodies] = MASS
        self.model.body_inertia[self.bodies] = MASS * 0.0085**2 / 3 * np.array([1, 1, 1.6])

    # --- one attempt -----------------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        while not self._try_scene():
            pass
        return self.observe()

    def _try_scene(self) -> bool:
        spots = self._scatter()
        self.robot.reset(REST, OPEN)
        q = self._above(spots)
        if q is None or abs(q[4]) > 2.4:
            return False
        self._disturb(q)
        for _ in range(40):
            self.robot.command()
        self.start = self._places()
        self.potential = self._potential()
        return True

    def _scatter(self) -> list[np.ndarray]:
        """Lay the snacks down, the first one with some others around it."""
        rng, m, d = self.rng, self.model, self.data
        mujoco.mj_resetData(m, d)
        radius, angle = rng.uniform(0.13, 0.42), rng.uniform(-1.4, 1.4)
        first = np.array([SHOULDER_X + radius * np.cos(angle), radius * np.sin(angle)])
        spots, crowd = [first], rng.integers(0, self.hard.crowd + 1)
        for _ in range(200):
            if len(spots) > crowd:
                break
            spot = first + rng.uniform(-0.06, 0.06, 2)
            # The rule-based planner pushes the closest ones apart first, so half the time there is some room.
            room = rng.choice([0.0165, 0.024])
            if min(np.linalg.norm(spot - s) for s in spots) > room:
                spots.append(spot)
        self.radius = rng.uniform(0.007, 0.0105, SNACKS)
        for i, spot in enumerate(spots if len(spots) > 1 else []):
            gap = min(np.linalg.norm(spot - s) for k, s in enumerate(spots) if k != i)
            self.radius[i] = np.clip(gap - 0.0085, 0.007, self.radius[i])  # so that they do not overlap
        self.looks = Looks.random(rng, SNACKS) if self.hard.looks else None
        half = rng.uniform(0.0045, 0.0065, SNACKS)
        for i in range(SNACKS):
            m.geom_size[self.geoms[i], :2] = self.radius[i], half[i]
            at = spots[i] if i < len(spots) else [0.6, 0.1 * i]
            d.qpos[self.free[i] : self.free[i] + 7] = [*at, half[i] + 0.001, 1, 0, 0, 0]
        m.geom_friction[self.geoms, 0] = rng.uniform(0.5, 1.0)
        self.count = len(spots)
        return spots

    def _above(self, spots: list[np.ndarray]) -> np.ndarray | None:
        """Choose where the attempt begins. The joints for it, or None if the arm cannot get there."""
        rng, first = self.rng, spots[0]
        # On the real arm the hand arrives up to 19 mm beside the snack.
        start = first + rng.normal(0, rng.choice([0.004, 0.011]), 2)
        self.yaw = rng.uniform(-np.pi, np.pi)
        self.goal = np.array([*start, rng.uniform(0.030, 0.06)])
        self.target = 0
        if self.aim:
            choice = self.aim(np.array(spots), self.radius[: len(spots)])
            if choice is None:
                return None
            self.target, self.yaw = choice
            self.goal[:2] += spots[self.target] - first
        leans = np.radians([0, 15, 30, 45])
        for lean in leans if rng.random() < 0.5 or self.aim else rng.permutation(leans):
            try:
                q = self.arm.solve(self.goal, self.yaw, TOOL[0], lean)
            except Unreachable:
                continue
            self.lean, self.wrist = float(lean), float(q[4])
            return q
        return None

    def _disturb(self, q: np.ndarray) -> None:
        """Begin at the joints `q`, with everything that is a little wrong on the real arm."""
        rng = self.rng
        self.zero = rng.uniform(*ZERO) if self.hard.motors else 0.0
        self.robot.reset(q, OPEN - self.zero)
        self.robot.equip(Motors.random(rng) if self.hard.motors else None)
        self.jaw, self.squeeze, self.before = OPEN, 0.0, 0.0
        self.near = rng.normal(0, self.hard.near, 2)
        self.askew = rng.normal(0, self.hard.askew, 2)
        self.table = rng.normal(0, self.hard.table)
        self.eye = USUAL.place + rng.normal(0, 0.004, 3)
        self.late = rng.random() < 0.5
        self.breaks_at = rng.uniform(0.05, 0.08)  # a real one lost a corner at 0.066
        self.last, self.time, self.broken, self.pushed = np.zeros(ACTIONS), 0, False, 0.0

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        action = np.clip(action, -1, 1)
        used = self.last if self.late and self.time else action
        self.last = action.copy()
        self._command(used * MOVE)
        self.time += 1
        if not self._sane():
            return np.zeros(CELLS * CELLS + STATE, np.float32), 0.0, True, dict(void=True, success=False)

        moved = np.linalg.norm(self._places()[:, :2] - self.start[:, :2], axis=1)
        held = self.held()
        others = [moved[i] for i in range(self.count) if i != held]
        pushed = float(np.sum(np.minimum(others, 0.03))) if others else 0.0
        potential = self._potential()
        reward = potential - self.potential - WAITING - 10 * (pushed - self.pushed)
        self.potential, self.pushed = potential, pushed
        done = self.time >= LIMIT
        success = False
        if self.broken:
            reward, done = reward - 4, True
        elif held is not None and self._places()[held, 2] > LIFTED:
            reward, done, success = reward + 5, True, True
        return (
            self.observe(),
            float(reward),
            done,
            dict(void=False, success=success, broken=self.broken, pushed=pushed),
        )

    def _command(self, change: np.ndarray) -> None:
        across, along = np.cos(self.yaw), np.sin(self.yaw)
        self.goal[0] += across * change[0] - along * change[1]
        self.goal[1] += along * change[0] + across * change[1]
        self.goal[2] = next_height(self.goal[2], change[2], self.tip()[2] - self.table)
        self.yaw += change[3]
        begin, jaw = self.robot.commanded.copy(), self.jaw
        self.jaw = next_jaw(jaw, change[4], self.reading())
        end = follow(self.arm, begin, self.goal + [0, 0, self.table], self.yaw)
        end = begin + np.clip(end - begin, -TURN, TURN)
        ticks = round(STEP / self.robot.period)
        self.before = self.squeeze
        for k in range(1, ticks + 1):
            grip = jaw + (self.jaw - jaw) * k / ticks - self.zero
            self.robot.command(begin + (end - begin) * k / ticks, grip)
            if self.touching() and self.robot.gripper() - self.robot.commanded_gripper > self.breaks_at:
                self.broken = True
        self.squeeze = self.reading() - self.jaw

    # --- what happens in the world ----------------------------------------------------------------

    def _sane(self) -> bool:
        return bool(np.isfinite(self.data.qvel).all() and np.abs(self.data.qvel).max() < 100)

    def _places(self) -> np.ndarray:
        return self.data.xpos[self.bodies].copy()

    def reading(self) -> float:
        """The jaw's angle as its motor tells it."""
        return self.robot.gripper() + self.zero

    def tip(self) -> np.ndarray:
        rot = self.data.xmat[self.arm_body].reshape(3, 3)
        return self.data.xpos[self.arm_body] + rot @ TOOL

    def touching(self) -> list[int]:
        """Snacks that both fingers touch."""
        touched = [set() for _ in range(SNACKS)]
        for a, b in self.data.contact.geom:
            for snack, other in ((a, b), (b, a)):
                k = np.flatnonzero(self.geoms == snack)
                body = self.model.geom_bodyid[other]
                if len(k) and body in self.jaws:
                    touched[k[0]].add(body)
        return [i for i, t in enumerate(touched) if len(t) == 2]

    def held(self) -> int | None:
        both = self.touching()
        return both[0] if both else None

    def _potential(self) -> float:
        """Guides learning: come close to a snack, go down around it, hold it, lift it."""
        places, tip = self._places()[: self.count], self.tip()
        away = np.linalg.norm(places[:, :2] - tip[:2], axis=1).min()
        value = -30 * min(away, 0.04)
        held = self.held()
        if held is not None:
            return value + 2 + 60 * min(places[held, 2] if held < self.count else 0, LIFTED)
        return value + (10 * (0.05 - max(tip[2], 0.006)) if away < 0.006 else 0)

    # --- what the robot knows ----------------------------------------------------------------------

    def observe(self) -> np.ndarray:
        rot, hand = self.data.xmat[self.arm_body].reshape(3, 3), self.data.xpos[self.arm_body]
        eye, tip = hand + rot @ self.eye, self.tip()
        ground = patch_on_table(tip, rot)
        # The robot believes in a perfect camera; the real one is off by this much on the table.
        error = turned(self.near + self.askew * max(tip[2], 0), rot)
        patch = np.zeros(CELLS * CELLS, np.float32)
        for i, (x, y, z) in enumerate(self._places()[: self.count]):
            grow = (eye[2] - SEEN_AT) / max(eye[2] - z, 0.02)  # what is closer to the camera looks larger
            offsets = ground[:, :2] - eye[:2] - (np.array([x, y]) - eye[:2]) * grow - error
            if self.looks:
                patch[self.looks.covers(i, offsets, self.radius[i], grow)] = 1
            else:
                patch[np.linalg.norm(offsets, axis=1) < self.radius[i] * grow] = 1
        if self.looks:
            if tip[2] < 0.02:
                patch[self.rng.random(len(patch)) < self.looks.holes] = 0
            patch[self.looks.hand_shadow(AROUND_TIP, tip[2])] = 1
            wrong = self.rng.random(len(patch)) < SPECKS
            patch[wrong] = 1 - patch[wrong]
        patch[~in_picture(USUAL.project(ground, hand, rot))] = 0
        behind = self.goal + [0, 0, self.table] - tip
        jaws = self.reading(), self.jaw, self.squeeze, self.before
        return np.concatenate([patch, hand_state(tip, rot, self.goal[2], behind, jaws, self.time, self.last)])


SIDE = (np.arange(CELLS) - (CELLS - 1) / 2) * CELL
AROUND_TIP = np.stack(np.meshgrid(SIDE, SIDE, indexing="ij"), axis=-1).reshape(-1, 2)


def turned(vector: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """From the hand's heading to the table's axes."""
    heading = np.arctan2(rot[1, 0], rot[0, 0])
    c, s = np.cos(heading), np.sin(heading)
    x, y = vector[..., 0], vector[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], axis=-1)


def into_hand(vector: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """From the table's axes to the hand's heading."""
    c, s = np.array([rot[0, 0], rot[1, 0]]) / np.hypot(rot[0, 0], rot[1, 0])
    return np.array([c * vector[0] + s * vector[1], c * vector[1] - s * vector[0]])


def patch_on_table(tip: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """World points of the patch's cells: rows along the jaws, columns across, centred on the fingertips."""
    return np.column_stack([tip[:2] + turned(AROUND_TIP, rot), np.full(len(AROUND_TIP), SEEN_AT)])


def next_height(goal: float, change: float, tip: float) -> float:
    """Where the fingertips are sent next, in metres above the table: never into what they stand on."""
    if tip - goal > PRESSED:
        change = max(change, 0.0)
    return float(np.clip(goal + change, LOWEST, HIGHEST))


def next_jaw(goal: float, change: float, jaw: float) -> float:
    """Where the jaw is sent next: never so far ahead that it squeezes hard."""
    return float(np.clip(max(goal + change, jaw - GENTLE), SHUT, OPEN + 0.02))


def hand_state(tip, rot, height: float, behind, jaws, time: int, last: np.ndarray) -> np.ndarray:
    """What the arm feels, scaled to about 1.

    `behind`: from the fingertips to their goal; `jaws`: angle, goal, squeeze now and one decision ago.
    """
    heading, aim = np.arctan2(rot[1, 0], rot[0, 0]), np.arctan2(tip[1], tip[0] - SHOULDER_X)
    angle, goal, squeeze, before = jaws
    state = [
        height / 0.05,
        behind[2] * 100,
        (np.hypot(tip[0] - SHOULDER_X, tip[1]) - 0.2) * 10,
        np.cos(heading - aim),
        np.sin(heading - aim),
        rot[2, 0],
        rot[2, 1],
        angle * 5,
        goal * 5,
        squeeze * 20,
        before * 20,
        time / LIMIT,
        float(angle > -0.09),
        *last,
        *(100 * into_hand(np.asarray(behind[:2]), rot)),
    ]
    return np.array(state, np.float32)


def follow(arm: Arm, joints: np.ndarray, point: np.ndarray, yaw: float, rounds: int = 4) -> np.ndarray:
    """Joint angles near `joints` with the fingertips at `point`, turned by `yaw`, as upright as possible."""
    d, m, q = arm._scratch, arm.model, joints.copy()
    d.qpos[:] = arm.scene
    d.qpos[arm.grip_qadr] = arm.robot.gripper()
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    stays = (
        None  # part of the lean that is left for later calls, so that the hand never swings upright at once
    )
    for _ in range(rounds):
        d.qpos[arm.qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        rot = d.xmat[arm.body].reshape(3, 3)
        tip = d.xpos[arm.body] + rot @ TOOL
        mujoco.mj_jac(m, d, jacp, jacr, tip, arm.body)
        turn = (yaw - np.arctan2(rot[1, 0], rot[0, 0]) + np.pi) % (2 * np.pi) - np.pi
        out = np.array([tip[0] - SHOULDER_X, tip[1], 0]) / max(np.hypot(tip[0] - SHOULDER_X, tip[1]), 1e-6)
        side = np.array([-out[1], out[0], 0])  # the arm can only lean about this axis
        lean = np.cross(rot[:, 2], [0, 0, 1]) @ side
        if stays is None:
            stays = lean - np.clip(lean, -STRAIGHTEN, STRAIGHTEN)
        jac = np.vstack([jacp, 0.006 * jacr[2:], 0.002 * side @ jacr])[:, arm.dadr]
        error = np.array([*(point - tip), 0.006 * turn, 0.002 * (lean - stays)])
        q = q + np.clip(_within(arm.limits - q[:, None], jac, error), -0.15, 0.15)
    return q


def _within(room: np.ndarray, jac: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Joint changes that correct `error`. A joint at its limit stops there and the others take over."""
    change, free = np.zeros(len(room)), np.ones(len(room), bool)
    for _ in range(len(room)):
        left, j = error - jac @ np.where(free, 0, change), jac[:, free]
        change[free] = j.T @ np.linalg.solve(j @ j.T + 1e-7 * np.eye(len(error)), left)
        over = free & ((change < room[:, 0]) | (change > room[:, 1]))
        if not over.any():
            break
        change[over] = np.clip(change, room[:, 0], room[:, 1])[over]
        free &= ~over
    return change


class Rule:
    """The hand-written way, on the same observations: centre the nearest snack, go down, close, lift."""

    def __init__(self, press: float = 0.030, close_enough: float = 0.0025, foresight: float = 0.5):
        """`foresight`: share of the way still to go that it counts as done when it corrects its aim."""
        self.press, self.close_enough, self.foresight = press, close_enough, foresight
        self.reset()

    def reset(self) -> None:
        self.phase, self.shut = "aim", 0

    def __call__(self, seen: np.ndarray) -> np.ndarray:
        patch, state = seen[: CELLS * CELLS].reshape(CELLS, CELLS) > 0.5, seen[CELLS * CELLS :]
        side = (np.arange(CELLS) - (CELLS - 1) / 2) * CELL
        height, squeeze = state[0] * 0.05, state[9] / 20
        go = np.zeros(ACTIONS)
        if self.phase in ("aim", "down"):
            off = nearest_middle(patch, side)
            if off is not None:
                go[:2] = 0.6 * (off - self.foresight * state[18:20] / 100) / MOVE[:2]
                if self.phase == "aim" and np.linalg.norm(off) < self.close_enough:
                    self.phase = "down"
            elif self.phase == "aim":
                self.phase = "down"
        if self.phase == "down":
            go[2] = -0.6
            if height < 0.0055:
                self.phase = "close"
        elif self.phase == "close":
            go[:3], go[4] = 0, -0.5
            self.shut += 1
            if (squeeze > self.press and self.shut > 2) or state[8] / 5 <= SHUT + 0.001:
                self.phase = "lift"
        if self.phase == "lift":
            go[:] = [0, 0, 0.8, 0, 0]
            if height > 0.02 and squeeze < self.press / 2:  # it slipped out: open and try again
                self.phase, self.shut = "open", 0
        if self.phase == "open":
            go[:] = [0, 0, 0, 0, 1]
            if state[8] / 5 >= OPEN - 0.001:
                self.phase = "aim"
        return np.clip(go, -1, 1)


def nearest_middle(patch: np.ndarray, side: np.ndarray) -> np.ndarray | None:
    """Middle of the spot closest to the fingers, estimated within a snack's width."""
    rows, columns = np.nonzero(patch)
    if len(rows) < 3:
        return None
    points = np.column_stack([side[rows], side[columns]])
    middle = points[np.argsort(np.linalg.norm(points, axis=1))[:3]].mean(axis=0)
    for _ in range(5):
        near = points[np.linalg.norm(points - middle, axis=1) < 0.009]
        if not len(near):
            break
        middle = near.mean(axis=0)
    return middle
