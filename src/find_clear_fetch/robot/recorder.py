"""The real arm, writing down everything that goes to its motors and comes back, 50 times per second."""

import csv
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import JOINTS, RobotFault
from .correction import Correction
from .so101 import CONTROL, So101Robot, set_gain, switch_on

OFTEN = {"load": "Present_Load", "current": "Present_Current"}  # as the motors give them, without a unit
RARELY = {"volts": "Present_Voltage", "celsius": "Present_Temperature"}  # once per second
FADE = 1.0  # seconds


class Fading(Correction):
    """Lets go of the correction little by little, so that the motors are seen as they are."""

    def __init__(self, before: Correction, step: float):
        super().__init__(before.expected, step)
        self._goals.extend(before._goals)
        self._all, self._left, self._less = before.value.copy(), 1.0, step / FADE
        self.value = self._all.copy()

    def update(self, goal: np.ndarray, measured: np.ndarray) -> None:
        super().update(goal, measured)  # still tells whether a joint is blocked
        self._left = max(0.0, self._left - self._less)
        self.value = self._all * self._left


class RecordingRobot(So101Robot):
    period = 0.01  # at a pace of 0.5 this is a command every 0.02 seconds

    def __init__(self, *args, **kwargs):
        self._table, self._about, self._sent_at, self._read_at = None, "", 0.0, 0.0
        self.gain = CONTROL["P_Coefficient"]  # used the next time the motors are switched on
        self._extra, self._slow, self._slow_at = {}, {}, -np.inf
        super().__init__(*args, **kwargs)

    @property
    def step(self) -> float:
        return self.period / self.pace

    def follow(self, about: str, goals: np.ndarray) -> None:
        self._about = about
        for goal in goals:
            self.command(goal)

    @contextmanager
    def uncorrected(self) -> Iterator[None]:
        """The goals go to the motors as they are, and the arm may sag."""
        self._correction = Fading(self._correction, self.step)
        try:
            yield
        finally:  # starts from nothing and grows slowly, so the arm does not jump
            expected = self._correction.expected
            self._correction = Correction(expected, self.step)

    @contextmanager
    def recording(self, path: Path) -> Iterator[None]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            self._table, begin = csv.writer(f, lineterminator="\n"), time.monotonic()
            kinds = ("goal", "sent", "real", *OFTEN, *RARELY)
            self._table.writerow(["time", "read_at", "part", *(f"{k}_{j}" for k in kinds for j in JOINTS)])
            self._begin = begin
            try:
                yield
            finally:
                self._table = None

    def command(self, joints: np.ndarray | None = None, gripper: float | None = None) -> None:
        sent = self._correction.value.copy()
        super().command(joints, gripper)
        if self._table is None:
            return
        angles = np.degrees([self.commanded, self.commanded + sent, self._measured]).round(3).ravel().tolist()
        raw = [v.get(j, "") for k in (OFTEN, RARELY) for n in k for v in [self._value(n)] for j in JOINTS]
        times = [f"{t - self._begin:.4f}" for t in (self._sent_at, self._read_at)]
        self._table.writerow([*times, self._about, *angles, *raw])

    def _value(self, name: str) -> dict:
        return self._extra.get(name) or self._slow.get(name) or {}

    def _send(self, joints: np.ndarray, gripper: float) -> None:
        super()._send(joints, gripper)
        self._sent_at = time.monotonic()

    def _read(self) -> tuple[np.ndarray, float]:
        found = super()._read()
        self._read_at = time.monotonic()
        if self._table is not None:
            self._extra = self._ask(lambda: self._registers(OFTEN))
            if self._read_at - self._slow_at >= 1:
                self._slow, self._slow_at = self._ask(lambda: self._registers(RARELY)), self._read_at
        return found

    def _registers(self, names: dict[str, str]) -> dict[str, dict]:
        bus = self.follower.bus
        return {k: bus.sync_read(register, normalize=False) for k, register in names.items()}

    def change_gain(self, gain: int) -> None:
        """Switch the motors off and on again. Only when the arm lies down."""
        self.gain = gain
        self.switch_off()
        self.switch_on_again()
        for name in JOINTS:
            found = self._ask(lambda n=name: self.follower.bus.read("P_Coefficient", n, normalize=False))
            if found != gain:
                raise RobotFault(f"{name} has a gain of {found} instead of {gain}")

    def _power(self) -> None:
        switch_on(self.follower.bus, time.sleep, self.gain)

    def release(self) -> None:
        """The motors remember their gain, so they get the usual one back, whatever happened before."""
        try:
            self.switch_off()
            set_gain(self.follower.bus, CONTROL["P_Coefficient"])
        except (ConnectionError, OSError, RuntimeError) as e:
            print(f"The usual gain could not be set: {e}. The other programs set it when they start.")
        finally:
            super().release()
