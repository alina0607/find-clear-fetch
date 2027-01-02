"""Predict where the real arm was from nothing but its goals.

Each motor is a spring behind a delay: it ignores errors smaller than its slack, closes the rest at a certain
rate, and hangs below its goal by what the arm's weight pulls. Around it runs the correction of the program
itself, in the version that the run was made with. The real angles are only used for the first moment.

Motors with another gain are springs of another stiffness: twice the gain, half the slack, half the sag and
twice the rate. That is a guess from physics, to be tested on recordings; see `scripts/record_motors.py`.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from functools import cached_property

import mujoco
import numpy as np

from find_clear_fetch.robot import JOINTS
from find_clear_fetch.sim import motors
from find_clear_fetch.sim.arm import FIXED_TIP_X, TIP_Z
from find_clear_fetch.sim.scene import build_model

from .data import LENGTH, USUAL_GAIN, Window

TIP = np.array([FIXED_TIP_X, 0, TIP_Z])  # in the gripper's frame


@dataclass(frozen=True)
class Controller:
    """One version of the program's own correction. The numbers belong to the recordings made with it, so
    they stay as they are when `robot/correction.py` changes; a new version gets a new entry."""

    limit: float  # radians
    share: (
        float  # of the missing angle that is added for good: per command, or per second if it expects delay
    )
    at_once: float = 0.0
    delay: float = 0.0  # seconds
    trail: float = 0.0  # seconds; 0: expects the arm where it was told to be

    def lasting(self, step: float) -> float:
        return min(1.0, self.share * step) if self.trail else self.share


CONTROLLERS = {
    "simple, 7 degrees": Controller(np.radians(7), 0.05),
    "simple, 10 degrees": Controller(np.radians(10), 0.05),  # from git a806e7a on
    "expects delay": Controller(np.radians(10), 3.0, 0.4, 0.067, 0.093),  # from git e9ec291 on
}
AS_SENT = "as sent"  # the goals of the motors were recorded, so no correction has to be simulated


@dataclass(frozen=True)
class Parameters:
    """One value per joint. Each may have leading axes, to try many at once."""

    slack: np.ndarray  # radians
    delay: np.ndarray  # seconds from sending a goal until the motor begins to follow
    rate: np.ndarray  # per second
    weight: np.ndarray  # radians it always hangs off its goal
    yields: np.ndarray  # radians per newton metre that the arm's weight pulls at the joint

    @classmethod
    def in_use(cls) -> "Parameters":
        """Those that the simulation trains with. It reads an angle one command later than it is measured
        here, so its delays are longer by one period of the recordings they were fitted to."""
        return cls(motors.SLACK, motors.DELAY - 0.02 / 0.6, motors.RATE, motors.WEIGHT, motors.YIELD)

    @classmethod
    def from_dict(cls, raw: dict) -> "Parameters":
        return cls(**{f.name: np.array(raw[f.name], float) for f in fields(cls)})

    def as_dict(self) -> dict:
        return {k: np.round(v, 5).tolist() for k, v in asdict(self).items()}


class Body:
    """Weight and fingertips of the arm in any pose."""

    def __init__(self):
        self.model = build_model({})
        self.data = mujoco.MjData(self.model)
        self.at = np.array([self.model.joint(j).qposadr[0] for j in JOINTS])
        self.pull = np.array([self.model.joint(j).dofadr[0] for j in JOINTS])
        self.hand = self.model.body("gripper").id

    def fingertip(self, joints: np.ndarray) -> np.ndarray:
        out = []
        for q in joints:
            self.data.qpos[self.at] = q
            mujoco.mj_kinematics(self.model, self.data)
            out.append(self._point(TIP))
        return np.array(out)

    def torque(self, joints: np.ndarray, payload: float = 0.0, payload_at=(0, 0, 0)) -> np.ndarray:
        """Newton metres that hold the arm still, and `payload` kg in its hand with it."""
        out, slide = [], np.zeros((3, self.model.nv))
        for q in joints:
            self.data.qpos[self.at] = q
            mujoco.mj_forward(self.model, self.data)
            force = self.data.qfrc_bias[self.pull].copy()
            if payload:
                mujoco.mj_jac(self.model, self.data, slide, None, self._point(payload_at), self.hand)
                force += slide[2, self.pull] * payload * -self.model.opt.gravity[2]
            out.append(force)
        return np.array(out)

    def _point(self, place) -> np.ndarray:
        return self.data.xpos[self.hand] + self.data.xmat[self.hand].reshape(3, 3) @ np.asarray(place)


class Batch:
    """Windows with the same time steps, replayed together."""

    def __init__(self, windows: Sequence[Window], body: Body):
        self.windows, self.body, self.step = list(windows), body, windows[0].run.period
        if any(abs(w.run.period - self.step) > 1e-6 for w in windows):
            raise ValueError("windows with different periods cannot be replayed together")
        self.count = round(LENGTH / self.step)
        self.goal = np.stack([self._even(w, w.goal) for w in windows], 1)  # time, window, joint
        logged = [w.goal if w.sent is None else w.sent for w in windows]
        self.sent = np.stack([self._even(w, s) for w, s in zip(windows, logged, strict=True)], 1)
        pulls = [body.torque(w.goal, w.run.payload, w.run.payload_at) for w in windows]
        self.pull = np.stack([self._even(w, p) for w, p in zip(windows, pulls, strict=True)], 1)
        self.start = np.stack([w.real[0] for w in windows])
        self.stiffer = np.array([w.run.gain / USUAL_GAIN for w in windows])[:, None]
        # When each record was made, in steps, and which window it belongs to.
        self.window = np.concatenate([np.full(w.judged.sum(), i) for i, w in enumerate(windows)])
        self.when = np.concatenate([(w.time[w.judged] - w.time[0]) / self.step for w in windows])
        self.real = np.concatenate([w.real[w.judged] for w in windows])
        self.asked = np.concatenate([w.goal[w.judged] for w in windows])

    @cached_property
    def real_tip(self) -> np.ndarray:
        return self.body.fingertip(self.real)

    def _even(self, w: Window, values: np.ndarray) -> np.ndarray:
        times = w.time[0] + self.step * np.arange(self.count)
        return np.column_stack([np.interp(times, w.time, v) for v in values.T])

    def predict(self, p: Parameters, controller: str | None = None) -> np.ndarray:
        """Radians at the moments of the records. `controller` replaces the one the run was made with."""
        path = self._replay(p, controller)
        low = np.minimum(self.when.astype(int), self.count - 2)
        share = np.minimum(self.when - low, 1).reshape(-1, *(1,) * (path.ndim - 2))
        return path[low, ..., self.window, :] * (1 - share) + path[low + 1, ..., self.window, :] * share

    def _replay(self, p: Parameters, controller: str | None) -> np.ndarray:
        names = [controller or w.run.controller for w in self.windows]
        if AS_SENT in names and len(set(names)) > 1:
            raise ValueError("recorded and simulated corrections cannot be mixed")
        many = np.broadcast_shapes(*(v.shape for v in vars(p).values()))[:-1]
        slack, delay, rate, weight, yields = (
            np.broadcast_to(v, (*many, 5))[..., None, :]
            for v in (p.slack, p.delay, p.rate, p.weight, p.yields)
        )
        slack, rate = slack / self.stiffer, rate * self.stiffer
        hang = (weight + yields * self.pull.reshape(self.count, *(1,) * len(many), -1, 5)) / self.stiffer
        shape = (*many, len(self.windows), 5)
        late, closes = delay / self.step, 1 - np.exp(-rate * self.step)
        at = np.broadcast_to(self.start, shape).copy()
        logged = names[0] == AS_SENT
        corrects = None if logged else Corrections(names, at, self.step, hang[0])
        path = np.empty((self.count, *shape), np.float32)
        depth = int(late.max()) + 2  # only the latest goals are kept, in a ring
        sent = np.empty((depth, *shape))
        for i in range(self.count):
            path[i] = at  # the program measures right after it has sent, so before the goal has an effect
            sent[i % depth] = self.sent[i] if logged else self.goal[i] + corrects.value
            if corrects:
                corrects.update(self.goal[i], at)
            behind = np.broadcast_to(np.maximum(i - late, 0), shape)
            first = behind.astype(int)
            share = behind - first
            after = np.minimum(first + 1, i)
            arrived = _pick(sent, first % depth) * (1 - share) + _pick(sent, after % depth) * share
            off = arrived - hang[i] - at
            at = at + np.sign(off) * np.maximum(0, np.abs(off) - slack) * closes
        return path


def _pick(values: np.ndarray, which: np.ndarray) -> np.ndarray:
    return np.take_along_axis(values, which[None], axis=0)[0]


class Corrections:
    """`robot.correction.Correction` and its predecessor, for many windows at once."""

    def __init__(self, names: list[str], at: np.ndarray, step: float, hang: np.ndarray):
        used = [CONTROLLERS[n] for n in names]
        self.limit, self.at_once = (
            np.array([getattr(c, k) for c in used])[:, None] for k in ("limit", "at_once")
        )
        self.share = np.array([c.lasting(step) for c in used])[:, None]
        self.closer = np.array([1 - np.exp(-step / c.trail) if c.trail else 1.0 for c in used])[:, None]
        self.wait = np.array([round(c.delay / step) for c in used])
        self.goals, self.expected = [], at.copy()
        self.lasting = np.clip(np.broadcast_to(hang, at.shape), -self.limit, self.limit)
        self.value = self.lasting

    def update(self, goal: np.ndarray, at: np.ndarray) -> None:
        self.goals = [*self.goals, goal][-self.wait.max() - 1 :]
        which = np.maximum(len(self.goals) - 1 - self.wait, 0)
        late = np.stack(self.goals)[which, np.arange(len(which))]
        self.expected = self.expected + self.closer * (late - self.expected)
        missing = self.expected - at
        self.lasting = np.clip(self.lasting + self.share * missing, -self.limit, self.limit)
        self.value = np.clip(self.lasting + self.at_once * missing, -self.limit, self.limit)
