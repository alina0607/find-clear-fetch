"""An arm that exists only in memory, to try programs for the real one in no time.

It takes the place of LeRobot's follower below `So101Robot`, so switching on, gains, corrections and checks
are the real code. Its motors behave as `identify.replay` believes, which makes it a test of the programs and
of the fit, but no evidence about the real motors.
"""

import time
from collections import deque
from types import SimpleNamespace

import numpy as np

from find_clear_fetch.identify.data import IN_HAND, USUAL_GAIN
from find_clear_fetch.identify.replay import Body, Parameters

from . import JOINTS

TICK = 360 / 4096  # degrees
MIDDLE = 2048
CARRIED = np.radians(10)  # this close to where it lies, what it lies on carries part of its weight
STEADY = {"Present_Temperature": 35, "Present_Voltage": 121, "Present_Current": 0}
FINE = 0.005  # seconds per step of the motors


class Clock:
    """Stands in for the module `time`. Nobody has to wait."""

    def __init__(self):
        self.seconds = 0.0

    def monotonic(self) -> float:
        return self.seconds

    def sleep(self, seconds: float) -> None:
        self.seconds += seconds

    strftime = staticmethod(time.strftime)


class StandIn:
    """Follower and motor bus in one."""

    def __init__(self, clock: Clock, lying: np.ndarray, motors: Parameters, noise: float = 0.0):
        self.clock, self.p, self.body, self.bus = clock, motors, Body(), self
        self.motors = dict.fromkeys([*JOINTS, "gripper"])
        self.calibration = {n: SimpleNamespace(range_min=50, range_max=4045) for n in self.motors}
        self.at, self.jaw, self.on, self.payload = np.array(lying, float), 10.0, False, 0.0
        self.gains, self.rng, self.noise = (
            dict.fromkeys(self.motors, USUAL_GAIN),
            np.random.default_rng(0),
            noise,
        )
        self.goals, self.now = deque([(-1.0, self.at.copy())]), 0.0
        self.pull = self.body.torque(self.at[None])[0]
        self.lying = self.at.copy()

    # --- what LeRobot's follower does -----------------------------------------------------------

    def send_action(self, action: dict[str, float]) -> None:
        self._catch_up()
        self.goals.append((self.clock.seconds, np.radians([action[f"{j}.pos"] for j in JOINTS])))
        self.jaw = action["gripper.pos"]

    def get_observation(self) -> dict[str, float]:
        self._catch_up()
        seen = np.degrees(self.at + self.noise * self.rng.normal(size=5))
        seen = np.round(seen / TICK) * TICK
        return {f"{j}.pos": float(v) for j, v in zip(JOINTS, seen, strict=True)} | {"gripper.pos": self.jaw}

    # --- what its motor bus does ------------------------------------------------------------------

    def read(self, register: str, motor: str, normalize: bool = True) -> int:
        if register == "P_Coefficient":
            return self.gains[motor]
        return int(self.on) if register == "Torque_Enable" else STEADY[register]

    def write(self, register: str, motor: str, value: int, normalize: bool = True) -> None:
        if self.on:
            raise RuntimeError("settings can only be changed while the motors are off")
        if register == "P_Coefficient":
            self.gains[motor] = value

    def sync_read(self, register: str, normalize: bool = True) -> dict[str, int]:
        self._catch_up()
        if register in ("Present_Position", "Goal_Position"):
            angles = self.at if register == "Present_Position" else self.goals[-1][1]
            ticks = [round(float(v)) for v in MIDDLE + np.degrees(angles) / TICK]
            return dict(zip(self.motors, [*ticks, MIDDLE], strict=True))
        return {n: self._load(n) if register == "Present_Load" else STEADY[register] for n in self.motors}

    def sync_write(self, register: str, values: dict[str, int], normalize: bool = True) -> None:
        angles = np.radians([(values[j] - MIDDLE) * TICK for j in JOINTS])
        self.goals = deque([(self.clock.seconds - 1, angles)])

    def configure_motors(self) -> None: ...

    def set_operating_mode(self, mode: str) -> None: ...

    def enable_torque(self) -> None:
        self._catch_up()
        self.on = True

    def disable_torque(self, num_retry: int = 0) -> None:
        self._catch_up()
        self.on = False

    def disconnect(self, disable_torque: bool = True) -> None:
        self.on = self.on and not disable_torque

    # ------------------------------------------------------------------------------------------------

    def _load(self, name: str) -> int:
        return round(1000 * float(self.pull[JOINTS.index(name)])) if name in JOINTS else 0

    def _catch_up(self) -> None:
        gains = np.array([self.gains[j] for j in JOINTS]) / USUAL_GAIN
        slack, rate = self.p.slack / gains, self.p.rate * gains
        self.pull = self.body.torque(self.at[None], self.payload, IN_HAND)[0]
        carried = 1 - min(1.0, np.abs(self.at - self.lying).max() / CARRIED)
        hang = (self.p.weight + self.p.yields * self.pull) / gains * (1 - carried)
        while self.now + FINE <= self.clock.seconds:
            self.now += FINE
            if not self.on:
                continue
            arrived = np.array([self._goal(j, self.now - d) for j, d in enumerate(self.p.delay)])
            off = arrived - hang - self.at
            self.at = self.at + np.sign(off) * np.maximum(0, np.abs(off) - slack) * (1 - np.exp(-rate * FINE))
        while len(self.goals) > 1 and self.goals[1][0] < self.now - 1:
            self.goals.popleft()

    def _goal(self, joint: int, when: float) -> float:
        for sent, goal in reversed(self.goals):
            if sent <= when:
                return goal[joint]
        return self.goals[0][1][joint]
