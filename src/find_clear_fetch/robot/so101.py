"""The physical SO-101 follower arm, driven through LeRobot.

Not yet run on hardware. Before the first run, check each joint's direction and zero with small moves: LeRobot
puts zero in the middle of the calibrated range, and `SIGN` and `OFFSET` map that to the MuJoCo model.

Needs `pip install "lerobot[feetech]"` and a calibrated arm (`lerobot-calibrate --robot.type=so101_follower`).
"""

import time

import numpy as np

from . import JOINTS, RobotFault

SIGN = np.ones(5)
OFFSET = np.zeros(5)  # radians, added after the sign
GRIPPER_RANGE = (-0.17, 1.75)  # model angles at LeRobot's 0 (closed) and 100 (open)
MAX_STEP_DEG = 4.0  # per command; a larger jump means a planning mistake
MAX_LAG = 0.35  # radians a joint may trail its goal before we assume it is blocked
LAG_SECONDS = 0.5


def to_lerobot(joints: np.ndarray, gripper: float) -> dict[str, float]:
    degrees = np.degrees((joints - OFFSET) * SIGN)
    low, high = GRIPPER_RANGE
    action = {f"{name}.pos": float(v) for name, v in zip(JOINTS, degrees, strict=True)}
    action["gripper.pos"] = float(np.clip((gripper - low) / (high - low) * 100, 0, 100))
    return action


def from_lerobot(observation: dict[str, float]) -> tuple[np.ndarray, float]:
    joints = np.radians([observation[f"{name}.pos"] for name in JOINTS]) * SIGN + OFFSET
    low, high = GRIPPER_RANGE
    return joints, low + observation["gripper.pos"] / 100 * (high - low)


class So101Robot:
    period = 0.02

    def __init__(self, follower):
        """`follower` is a connected LeRobot SO101Follower, or anything with its two methods."""
        self.follower = follower
        self._start = self._next = time.monotonic()
        self._late_since: float | None = None
        self._measured, self._measured_gripper = self._read()
        self.commanded, self.commanded_gripper = self._measured.copy(), self._measured_gripper

    @classmethod
    def connect(cls, port: str, name: str = "follower") -> "So101Robot":
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        follower = SO101Follower(SO101FollowerConfig(port=port, id=name, use_degrees=True))
        follower.connect()
        return cls(follower)

    def command(self, joints: np.ndarray | None = None, gripper: float | None = None) -> None:
        if joints is not None:
            jump = np.degrees(np.abs(joints - self.commanded)).max()
            if jump > MAX_STEP_DEG:
                raise RobotFault(f"refused a jump of {jump:.0f} degrees in one step")
            self.commanded = np.array(joints, float)
        if gripper is not None:
            self.commanded_gripper = float(gripper)
        try:
            self.follower.send_action(to_lerobot(self.commanded, self.commanded_gripper))
        except (ConnectionError, OSError) as e:
            raise RobotFault(f"lost the arm: {e}") from e
        self._measured, self._measured_gripper = self._read()
        self._check_following()
        self._next = max(self._next + self.period, time.monotonic())
        time.sleep(max(0.0, self._next - time.monotonic()))

    def _read(self) -> tuple[np.ndarray, float]:
        try:
            return from_lerobot(self.follower.get_observation())
        except (ConnectionError, OSError) as e:
            raise RobotFault(f"lost the arm: {e}") from e

    def _check_following(self) -> None:
        """Hold still and report if a joint stays far from its goal, for example because it hit something."""
        lag = np.abs(self._measured - self.commanded)
        if lag.max() < MAX_LAG:
            self._late_since = None
            return
        self._late_since = self._late_since or time.monotonic()
        if time.monotonic() - self._late_since > LAG_SECONDS:
            self.follower.send_action(to_lerobot(self._measured, self._measured_gripper))
            raise RobotFault(f"{JOINTS[int(lag.argmax())]} is blocked")

    def joints(self) -> np.ndarray:
        return self._measured.copy()

    def gripper(self) -> float:
        return self._measured_gripper

    def now(self) -> float:
        return time.monotonic() - self._start
