"""Simulated motors that follow their goals as inexactly as the real ones.

A small servo holds still until its goal is some way off, reacts late, and gives way under the arm's weight;
the control program makes up for that (`robot.correction`). The shoulder gives way the more, the further
the arm reaches out: 5 degrees more when it is stretched than when it is folded. The numbers were fitted to
commanded and measured angles recorded on the real arm. On recordings not used for the fit they nearly halve
the error of assuming that the arm is where it was told to be.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from find_clear_fetch.robot import JOINTS
from find_clear_fetch.robot.correction import Correction
from find_clear_fetch.robot.sim import SimRobot

# base, shoulder, elbow, wrist bend, wrist turn
SLACK = np.radians([0.70, 2.35, 1.80, 0.50, 0.41])
DELAY = np.array([0.077, 0.091, 0.087, 0.123, 0.090])  # seconds
RATE = np.array([9.7, 11.1, 13.6, 18.9, 10.8])  # per second
WEIGHT = np.radians([-0.22, 3.29, -3.22, 1.45, -0.20])
YIELD = np.radians([0, 7.7, 0, 0, 0])  # radians per newton metre that the arm's weight pulls at the joint
JAW_SLACK = 0.010, 0.016  # radians; with the delay it closes 0.017 to 0.021 behind, as measured
JAW_DELAY = 0.1


@dataclass(frozen=True)
class Motors:
    slack: np.ndarray
    delay: np.ndarray
    rate: np.ndarray
    weight: np.ndarray
    yields: np.ndarray
    jaw_slack: float
    slowness: float  # real seconds that pass in one simulated second

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Motors":
        """About as good as the real ones: every arm, pose and day is a little different."""
        return cls(
            slack=SLACK * rng.uniform(0.4, 1.3, 5),
            delay=DELAY * rng.uniform(0.7, 1.4, 5),
            rate=RATE * rng.uniform(0.7, 1.3, 5),
            weight=WEIGHT * rng.uniform(0.6, 1.4, 5) + np.radians(rng.normal(0, 0.3, 5)),
            yields=YIELD * rng.uniform(0.8, 1.6, 5),
            jaw_slack=float(rng.uniform(*JAW_SLACK)),
            slowness=float(rng.uniform(2.0, 2.5)),
        )


class InexactRobot(SimRobot):
    """Behaves like `SimRobot` until it is given `motors`."""

    motors: Motors | None = None

    def equip(self, motors: Motors | None) -> None:
        """Start with these motors at the present goal, as if the arm had been there for a while."""
        self.motors = motors
        if motors is None:
            return
        self._at, self._jaw_at = self.commanded.copy(), self.commanded_gripper - motors.jaw_slack
        self._pull = np.array([self.model.joint(j).dofadr[0] for j in JOINTS])
        step = self.period * motors.slowness
        self._behind = np.round([*(motors.delay / step), JAW_DELAY / step]).astype(int)
        self._goals = deque(maxlen=int(self._behind.max()) + 1)
        self._move = np.minimum(1, motors.rate * step)
        self._correction = Correction(self._at, step, self._weight())

    def _weight(self) -> np.ndarray:
        """Radians by which each joint would hang off its goal in this pose."""
        return self.motors.weight + self.motors.yields * self.data.qfrc_bias[self._pull]

    def before_step(self) -> None:
        if self.motors is None:
            return
        self._goals.append(np.append(self.commanded, self.commanded_gripper))
        newest = len(self._goals) - 1
        late = np.array([self._goals[max(0, newest - n)][j] for j, n in enumerate(self._behind)])
        off = late[:5] + self._correction.value - self._weight() - self._at
        self._at += np.sign(off) * np.maximum(0, np.abs(off) - self.motors.slack) * self._move
        self._correction.update(self.commanded, self._at)
        slack = self.motors.jaw_slack
        self._jaw_at = min(max(self._jaw_at, late[5] - slack), late[5] + slack)
        self.data.ctrl[self._ctrl], self.data.ctrl[self._grip_ctrl] = self._at, self._jaw_at
