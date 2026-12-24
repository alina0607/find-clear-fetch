"""Simulated motors that follow their goals as inexactly as the real ones.

A small servo holds still until its goal is some way off, reacts late, and gives way under the arm's weight;
the control program slowly makes up for that (`robot.so101`). The numbers were fitted to commanded and
measured angles recorded on the real arm. On recordings not used for the fit they halve the error of
assuming that the arm is where it was told to be.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from find_clear_fetch.robot.sim import SimRobot
from find_clear_fetch.robot.so101 import MOST_SAG, SAG_SHARE

COMMAND = 0.033  # seconds between two commands on the real arm at the pace used for snacks
# base, shoulder, elbow, wrist bend, wrist turn
SLACK = np.radians([1.45, 3.49, 2.26, 0.64, 0.35])
DELAY = np.array([0.060, 0.065, 0.116, 0.147, 0.095])  # seconds
RATE = np.array([11.0, 17.0, 32.0, 33.0, 11.0])  # per second
WEIGHT = np.radians([0.11, -2.96, -3.90, 0.29, -0.34])
JAW_SLACK = 0.010, 0.016  # radians; with the delay it closes 0.017 to 0.021 behind, as measured
JAW_DELAY = 0.1


@dataclass(frozen=True)
class Motors:
    slack: np.ndarray
    delay: np.ndarray
    rate: np.ndarray
    weight: np.ndarray
    jaw_slack: float
    slowness: float  # real seconds that pass in one simulated second

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Motors":
        """About as good as the real ones: every arm, pose and day is a little different."""
        return cls(
            slack=SLACK * rng.uniform(0.4, 1.3, 5),
            delay=DELAY * rng.uniform(0.7, 1.4, 5),
            rate=RATE * rng.uniform(0.7, 1.3, 5),
            weight=WEIGHT * rng.uniform(0.4, 1.3, 5) + np.radians(rng.normal(0, 0.3, 5)),
            jaw_slack=float(rng.uniform(*JAW_SLACK)),
            slowness=float(rng.uniform(1.7, 2.3)),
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
        self._sag = np.clip(motors.weight, -MOST_SAG, MOST_SAG)
        step = self.period * motors.slowness
        self._behind = np.round([*(motors.delay / step), JAW_DELAY / step]).astype(int)
        self._goals = deque(maxlen=int(self._behind.max()) + 1)
        self._move = np.minimum(1, motors.rate * step)
        self._make_up = SAG_SHARE * step / COMMAND

    def before_step(self) -> None:
        if self.motors is None:
            return
        self._goals.append(np.append(self.commanded, self.commanded_gripper))
        newest = len(self._goals) - 1
        late = np.array([self._goals[max(0, newest - n)][j] for j, n in enumerate(self._behind)])
        off = late[:5] + self._sag - self.motors.weight - self._at
        self._at += np.sign(off) * np.maximum(0, np.abs(off) - self.motors.slack) * self._move
        missing = self.commanded - self._at
        self._sag = np.clip(self._sag + self._make_up * missing, -MOST_SAG, MOST_SAG)
        slack = self.motors.jaw_slack
        self._jaw_at = min(max(self._jaw_at, late[5] - slack), late[5] + slack)
        self.data.ctrl[self._ctrl], self.data.ctrl[self._grip_ctrl] = self._at, self._jaw_at
