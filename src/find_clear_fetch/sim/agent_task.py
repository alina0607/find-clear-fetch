"""Run the agent in simulation, optionally with something going wrong, and judge the outcome from outside."""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from find_clear_fetch.agent import DELIVERY, FetchAgent, Report, planning_model
from find_clear_fetch.robot.sim import SimRobot
from find_clear_fetch.search.clutter import random_clutter
from find_clear_fetch.search.policies import POLICIES

from .arm import GRIPPER_CLOSED, REST, Arm
from .camera import Frame, SimCamera
from .desk import Desk
from .scene import build_model
from .trials import UPRIGHT

FAULTS = ("none", "slip", "nudge", "camera", "all")


class FaultyRobot(SimRobot):
    """The grip fails once for 0.4 s, some time after the jaws closed on something."""

    slip_after: float | None = None  # seconds after closing
    _closed_at: float | None = None

    def before_step(self) -> None:
        if self.slip_after is None:
            return
        if self.commanded_gripper > GRIPPER_CLOSED + 0.01 or self.gripper() < GRIPPER_CLOSED + 0.12:
            self._closed_at = None
            return
        self._closed_at = self._closed_at or self.now()
        elapsed = self.now() - self._closed_at
        if elapsed > self.slip_after:
            self.data.ctrl[self._grip_ctrl] = 1.0
        if elapsed > self.slip_after + 0.4:
            self.slip_after = None


class FaultyCamera(SimCamera):
    """Three pictures in a row go wrong: either black, or the previous one again."""

    bad_looks: range = range(0)
    black = True
    _count, _previous = 0, None

    def look(self) -> Frame:
        self._count += 1
        frame = super().look()
        if self._count - 1 in self.bad_looks:
            if self.black or self._previous is None:
                return Frame(frame.time, np.zeros_like(frame.image), [])
            return self._previous
        self._previous = frame
        return frame


@dataclass
class Outcome:
    seed: int
    fault: str
    recover: bool
    ok: bool  # the target really lies in the delivery zone
    claimed: bool  # the agent says so
    reason: str
    seconds: float
    recoveries: int
    toppled: int
    moves: int  # cups moved
    report: Report


class AgentTask:
    def __init__(
        self,
        seed: int,
        fault: str = "none",
        recover: bool = True,
        policy: str = "learned",
        make_recorder: Callable | None = None,
        desk: Desk | None = None,
        remembered: tuple[float, float] | None = None,
    ):
        """`desk` replaces the usual cups and mouse. `remembered` is where the target was seen last."""
        self.seed, self.fault = seed, fault
        desk = desk or mouse_desk(seed)
        self.clutter, self.target = desk.clutter, desk.target
        placements = desk.placements()
        self.names = list(placements)
        self.model = build_model(placements)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed + 40_000)
        self.camera = FaultyCamera(self.model, self.data, {n: p.kind for n, p in placements.items()}, seed)
        recorder = make_recorder(self) if make_recorder else None
        self.robot = FaultyRobot(self.model, self.data, lambda: self.on_step(recorder))
        self.robot.reset(REST, GRIPPER_CLOSED)
        self.agent = FetchAgent(
            Arm(self.robot, planning_model()),
            self.camera,
            policy_maker(policy),
            target=desk.target,
            recover=recover,
            remembered=remembered,
        )
        self.nudge_at = None
        if fault in ("slip", "all"):
            self.robot.slip_after = self.rng.uniform(0.6, 4.0)
        if fault in ("camera", "all"):
            start = int(self.rng.integers(1, 3))
            self.camera.bad_looks, self.camera.black = range(start, start + 3), bool(self.rng.random() < 0.5)
        if fault in ("nudge", "all"):
            self.nudge_at = self.rng.uniform(0.3, 1.5)  # seconds after the arm sets off

    def on_step(self, recorder) -> None:
        if recorder:
            recorder()
        if self.nudge_at is not None and self.agent.reaching_for is not None:
            self.nudge_at -= self.robot.period
            if self.nudge_at < 0:
                self.nudge_at = None
                self.nudge(self.agent.reaching_for)

    def nudge(self, xy: np.ndarray) -> None:
        """Somebody shifts the object that the arm is reaching for by 5 cm, to a free place."""
        at = {n: self.data.body(n).xpos[:2].copy() for n in self.names}
        name = min(at, key=lambda n: np.linalg.norm(at[n] - xy))
        a = self.model.joint(name).qposadr[0]
        for angle in self.rng.permutation(np.arange(12)) * np.pi / 6:
            new = at[name] + 0.05 * np.array([np.cos(angle), np.sin(angle)])
            clear = all(np.linalg.norm(new - p) > 0.095 for n, p in at.items() if n != name)
            if clear and 0.17 < np.hypot(*new) < 0.31:
                self.data.qpos[a : a + 2] = new
                return

    def run(self) -> Outcome:
        self.agent.arm.step(0.3)
        report = self.agent.run()
        self.camera.close()
        ok = bool(np.linalg.norm(self.data.body("target").xpos[:2] - DELIVERY) < 0.05)
        toppled = sum(self.data.body(n).xmat[8] < UPRIGHT for n in self.names if n.startswith("cup"))
        return Outcome(
            self.seed,
            self.fault,
            self.agent.recover,
            ok,
            report.ok,
            report.reason,
            float(self.data.time),
            report.recoveries,
            toppled,
            sum(kind == "clear" for _, kind, _ in report.events),
            report,
        )


def mouse_desk(seed: int) -> Desk:
    clutter = random_clutter(seed, strict=True)
    return Desk("mouse", clutter, clutter.target, {})


def policy_maker(name: str) -> Callable:
    if name == "learned":
        from find_clear_fetch.learning.policy import Learned  # keeps PyTorch optional

        return Learned
    return POLICIES[name]


def run_agent(seed: int, fault: str = "none", recover: bool = True, policy: str = "learned") -> Outcome:
    return AgentTask(seed, fault, recover, policy).run()
