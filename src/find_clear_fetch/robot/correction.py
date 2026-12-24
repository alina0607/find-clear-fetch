"""Making up for motors that hang below their goal.

The motors are springs: under its own weight the arm hangs up to 5 degrees below its goal, 2 cm at the
fingertips. What is missing is added to the goal bit by bit, up to a limit so that nothing is pressed hard.

A joint on the move always trails its goal a little, and that is no sag. Taking it for sag made the stretched
arm shoot 17 to 25 mm too low after a quick movement, and it took seconds to come back. So a joint is only
compared with where it should be by now.
"""

from collections import deque

import numpy as np

# With 7 degrees the shoulder stayed up to 2.4 degrees too low beyond 34 cm: 8 to 15 mm at the fingertips.
MOST = np.radians(10)
BIT = 3.0  # share of the missing angle that is added per second, for good
AT_ONCE = 0.4  # share that is added only while it is missing; from about 1.2 the arm would shake
DELAY, TRAIL = 0.067, 0.093  # seconds until a motor reacts, and by which it trails its goal then


class Correction:
    def __init__(self, joints: np.ndarray, step: float, hang: np.ndarray | None = None):
        """`step`: seconds between two updates. `hang`: how far they hang down at the start."""
        self._lasting = np.zeros(len(joints)) if hang is None else np.clip(hang, -MOST, MOST)
        self._bit, self._closer = min(1.0, BIT * step), 1 - np.exp(-step / TRAIL)
        self._goals = deque(maxlen=round(DELAY / step) + 1)
        self.value = self._lasting.copy()  # radians to add to the goals
        self.restart(joints)

    def restart(self, joints: np.ndarray) -> None:
        """The arm stands still at `joints`."""
        self._goals.clear()
        self.expected = np.array(joints, float)  # where they should be by now

    def update(self, goal: np.ndarray, measured: np.ndarray) -> None:
        self._goals.append(np.array(goal, float))
        self.expected += self._closer * (self._goals[0] - self.expected)
        missing = self.expected - measured
        self._lasting = np.clip(self._lasting + self._bit * missing, -MOST, MOST)
        self.value = np.clip(self._lasting + AT_ONCE * missing, -MOST, MOST)
