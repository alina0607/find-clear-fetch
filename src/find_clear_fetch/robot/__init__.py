"""One small interface for moving an SO-101, with a simulated and a physical implementation."""

from typing import Protocol

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class RobotFault(Exception):
    """The arm cannot be trusted to carry on: lost connection, or a joint that does not follow."""


class Robot(Protocol):
    """Angles are in radians and follow the conventions of the MuJoCo model of the arm."""

    period: float  # seconds between commands
    commanded: np.ndarray  # last commanded joint angles
    commanded_gripper: float

    def command(self, joints: np.ndarray | None = None, gripper: float | None = None) -> None:
        """Set new goals and let one period pass."""

    def joints(self) -> np.ndarray:
        """Measured joint angles."""

    def gripper(self) -> float:
        """Measured gripper angle. It stays open when something is between the jaws."""

    def now(self) -> float:
        """Seconds since the start."""
