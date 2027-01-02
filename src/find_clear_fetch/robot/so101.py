"""The physical SO-101 follower arm, driven through LeRobot.

The motors came with offsets and limits set at the factory, and these are used as
they are. LeRobot puts zero in the middle of each joint's range; `Mapping` turns that into the angles of the
MuJoCo model.

LeRobot's own `connect` is avoided. It switches the motors on while their stored target may be anything (it
was 0 on ours), so the arm could jump. Here every target is set to where the joint already is, and read back,
before the motors are switched on.
"""

import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from itertools import product
from typing import TYPE_CHECKING

import numpy as np

from . import JOINTS, RobotFault
from .correction import Correction

if TYPE_CHECKING:
    from lerobot.motors.motors_bus import SerialMotorsBus
    from lerobot.robots.so_follower import SO101Follower

GRIPPER_CLOSED_AT = -0.17  # model angle at LeRobot's 0, closed
STEPS_PER_TURN = 4096
MAX_STEP_DEG = 4.0  # per command; a larger jump means a planning mistake
MAX_LAG = 0.35  # radians a joint may be behind before we assume it is blocked
LAG_SECONDS = 0.5
USB_PATIENCE, USB_PAUSE = 30.0, 0.5  # seconds to wait for a lost connection, and between two tries
SLOW = 0.4  # share of the simulated speed
JUMPED = 3.0  # degrees a joint may move when the motors are switched on
JUMPED_STEPS = JUMPED / 360 * STEPS_PER_TURN
# Degrees Celsius at which a break starts and ends; seconds. The motors protect themselves at 70 degrees.
WARM, COOL, LONGEST_BREAK = 58, 50, 2400
HOT, VOLTS = 55, (11.0, 13.5)  # degrees Celsius; range for the 12 V supply
# The settings LeRobot uses for this arm. The second set keeps the gripper from burning out while it holds.
CONTROL = {"P_Coefficient": 16, "I_Coefficient": 0, "D_Coefficient": 32}
GRIPPER_PROTECTION = {"Max_Torque_Limit": 500, "Protection_Current": 250, "Overload_Torque": 25}


@dataclass(frozen=True)
class Mapping:
    """From LeRobot's angles to those of the model."""

    offset: np.ndarray = field(default_factory=lambda: np.zeros(5))  # radians to add, per joint
    gripper_span: float = 1.92  # radians between closed and fully open

    def to_lerobot(self, joints: np.ndarray, gripper: float) -> dict[str, float]:
        degrees = np.degrees(joints - self.offset)
        action = {f"{name}.pos": float(v) for name, v in zip(JOINTS, degrees, strict=True)}
        opened = (gripper - GRIPPER_CLOSED_AT) / self.gripper_span * 100
        return action | {"gripper.pos": float(np.clip(opened, 0, 100))}

    def from_lerobot(self, observation: dict[str, float]) -> tuple[np.ndarray, float]:
        joints = np.radians([observation[f"{name}.pos"] for name in JOINTS]) + self.offset
        return joints, GRIPPER_CLOSED_AT + observation["gripper.pos"] / 100 * self.gripper_span


def open_follower(port: str) -> "SO101Follower":
    """A LeRobot follower that can be read. Its motors stay off."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    follower = SO101Follower(SO101FollowerConfig(port=port, id="follower", use_degrees=True))
    follower.bus.connect()
    follower.bus.calibration = follower.bus.read_calibration()
    for name, c in follower.bus.calibration.items():
        if not 0 < c.range_max - c.range_min < STEPS_PER_TURN - 1:
            follower.bus.disconnect(disable_torque=False)
            raise RobotFault(f"{name} has no limits stored; it needs a calibration")
    return follower


def gripper_span(bus: "SerialMotorsBus") -> float:
    c = bus.calibration["gripper"]
    return (c.range_max - c.range_min) / STEPS_PER_TURN * 2 * np.pi


def switch_on(
    bus: "SerialMotorsBus",
    wait: Callable[[float], None] = time.sleep,
    gain: int = CONTROL["P_Coefficient"],
) -> None:
    """Make the motors hold the arm exactly where it is, or leave them off and say why.

    `gain` is the P coefficient of the arm's joints; the gripper keeps the usual one.
    """
    bus.disable_torque()
    _check_supply(bus)
    _configure(bus)
    set_gain(bus, gain)
    before = _position_within_limits(bus)
    try:
        _hold(bus, before, wait)
    except BaseException:  # also when the user stops the program
        bus.disable_torque(num_retry=5)
        raise


def _check_supply(bus: "SerialMotorsBus") -> None:
    for name in bus.motors:
        warm = bus.read("Present_Temperature", name, normalize=False)
        volts = bus.read("Present_Voltage", name, normalize=False) / 10
        if warm > HOT:
            raise RobotFault(f"{name} is too hot: {warm} degrees")
        if not VOLTS[0] <= volts <= VOLTS[1]:
            raise RobotFault(f"{name} gets {volts:.1f} volts instead of 12")


def _configure(bus: "SerialMotorsBus") -> None:
    bus.configure_motors()
    bus.set_operating_mode("position")
    for name, (register, value) in product(bus.motors, CONTROL.items()):
        bus.write(register, name, value, normalize=False)
    for register, value in GRIPPER_PROTECTION.items():
        bus.write(register, "gripper", value, normalize=False)


def set_gain(bus: "SerialMotorsBus", gain: int) -> None:
    """Only while the motors are off. They remember it, also without power."""
    for name in bus.motors:
        if name != "gripper":
            bus.write("P_Coefficient", name, gain, normalize=False)


def _position_within_limits(bus: "SerialMotorsBus") -> dict[str, int]:
    position = bus.sync_read("Present_Position", normalize=False)
    for name, steps in position.items():
        c = bus.calibration[name]
        if not c.range_min - JUMPED_STEPS <= steps <= c.range_max + JUMPED_STEPS:
            raise RobotFault(f"{name} is beyond its limits, please move it by hand")
    return position


def _hold(bus: "SerialMotorsBus", before: dict[str, int], wait: Callable[[float], None]) -> None:
    """Switch on with the present position as target, then watch for half a second that nothing moves."""
    bus.sync_write("Goal_Position", before, normalize=False)
    goals = bus.sync_read("Goal_Position", normalize=False)
    if any(abs(goals[n] - before[n]) > 2 for n in before):
        raise RobotFault("the motors did not accept their present position as target")
    bus.enable_torque()
    for _ in range(5):
        wait(0.1)
        after = bus.sync_read("Present_Position", normalize=False)
        moved = max(before, key=lambda n: abs(after[n] - before[n]))
        if abs(after[moved] - before[moved]) > JUMPED_STEPS:
            raise RobotFault(f"{moved} moved when the motors were switched on")


class So101Robot:
    period = 0.02

    def __init__(
        self,
        follower,
        mapping: Mapping | None = None,
        pace: float = 1.0,
        reopen: Callable[[], "SO101Follower"] | None = None,
    ):
        """`follower` is a LeRobot SO101Follower that is switched on, or anything with its two methods.

        `pace` slows everything down: at 0.5, each command takes twice as long as in the simulation.
        `reopen` connects again after the USB connection was lost.
        """
        self.follower, self.mapping, self.pace = follower, mapping or Mapping(), pace
        self.reopen, self._holds = reopen, True
        self.takes_breaks = True  # without this only the motors' own protection at 70 degrees is left
        self.refuses_jumps = True  # a jump means a mistake in the plan; without this it is carried out
        self._start = self._next = time.monotonic()
        self._late_since: float | None = None
        self.lie_down: Callable[[], None] | None = None  # how it gets to where it can lie without power
        self.may_move: Callable[[], bool] = lambda: True  # it holds still for as long as this says no
        self._measured, self._measured_gripper = self._read()
        self.commanded, self.commanded_gripper = self._measured.copy(), self._measured_gripper
        self._correction = Correction(self._measured, self.period / pace)

    @classmethod
    def connect(cls, port: str, offset: np.ndarray | None = None, pace: float = SLOW) -> "So101Robot":
        """Switches the motors on. The arm holds its position until the first command."""
        follower = open_follower(port)
        try:
            switch_on(follower.bus)
        except BaseException:
            follower.bus.disconnect(disable_torque=True)
            raise
        mapping = Mapping(np.zeros(5) if offset is None else offset, gripper_span(follower.bus))
        return cls(follower, mapping, pace, lambda: open_follower(port))

    def release(self) -> None:
        """Switch the motors off. The arm falls unless it rests on something or is held."""
        self.follower.bus.disconnect(disable_torque=True)

    def command(self, joints: np.ndarray | None = None, gripper: float | None = None) -> None:
        if joints is not None:
            jump = np.degrees(np.abs(joints - self.commanded)).max()
            if self.refuses_jumps and jump > MAX_STEP_DEG:
                raise RobotFault(f"refused a jump of {jump:.0f} degrees in one step")
            self.commanded = np.array(joints, float)
        if gripper is not None:
            self.commanded_gripper = float(gripper)
        while not self.may_move():
            time.sleep(0.1)
        self._send(self.commanded, self.commanded_gripper)
        self._measured, self._measured_gripper = self._read()
        self._correction.update(self.commanded, self._measured)
        self._check_following()
        self._next = max(self._next + self.period / self.pace, time.monotonic())
        time.sleep(max(0.0, self._next - time.monotonic()))

    def _send(self, joints: np.ndarray, gripper: float) -> None:
        action = self.mapping.to_lerobot(joints + self._correction.value, gripper)
        self._ask(lambda: self.follower.send_action(action))

    def _read(self) -> tuple[np.ndarray, float]:
        return self.mapping.from_lerobot(self._ask(lambda: self.follower.get_observation()))

    def _ask(self, question: Callable):
        """The answer of the arm. If the connection is lost, wait for it and ask again."""
        try:
            return question()
        except (ConnectionError, OSError) as e:
            self._reconnect(e)
        try:
            return question()
        except (ConnectionError, OSError) as e:
            raise RobotFault(f"lost the arm: {e}") from e

    def _reconnect(self, error: Exception) -> None:
        """A loose plug can come back within seconds. The motors hold the arm still meanwhile."""
        lost = time.monotonic()
        if self.reopen:
            with suppress(ConnectionError, OSError, RuntimeError):
                self.follower.bus.disconnect(disable_torque=False)
        while self.reopen and time.monotonic() - lost < USB_PATIENCE:
            time.sleep(USB_PAUSE)
            try:
                follower = self.reopen()
                on = all(follower.bus.read("Torque_Enable", n, normalize=False) for n in follower.bus.motors)
            except (ConnectionError, OSError, RuntimeError):  # not there yet, or not all motors answer yet
                continue
            self.follower, self._late_since = follower, None
            if self._holds and not on:
                raise RobotFault("the motors lost their power")
            print(
                f"The connection to the arm was lost for {time.monotonic() - lost:.0f} seconds.", flush=True
            )
            return
        raise RobotFault(f"lost the arm: {error}") from error

    def _check_following(self) -> None:
        """Hold still and report if a joint stays far from where it should be by now: it hit something.

        A quick joint trails its goal by more than that, which is normal."""
        lag = np.abs(self._measured - self._correction.expected)
        if lag.max() < MAX_LAG:
            self._late_since = None
            return
        self._late_since = self._late_since or time.monotonic()
        if time.monotonic() - self._late_since > LAG_SECONDS:
            self._send(self._measured, self._measured_gripper)
            raise RobotFault(f"{JOINTS[int(lag.argmax())]} is blocked")

    def accept(self) -> None:
        """Give up the last goal: the next movement starts from where the arm really is."""
        self._measured, self._measured_gripper = self._read()
        self.commanded, self._late_since = self._measured.copy(), None
        self._correction.restart(self._measured)

    def joints(self) -> np.ndarray:
        return self._measured.copy()

    def gripper(self) -> float:
        return self._measured_gripper

    def temperature(self) -> int:
        """Degrees Celsius of the warmest motor."""
        return self._ask(self._warmest)

    def _warmest(self) -> int:
        bus = self.follower.bus
        return max(bus.read("Present_Temperature", name, normalize=False) for name in bus.motors)

    def is_warm(self) -> bool:
        return self.takes_breaks and self.temperature() >= WARM

    def take_break(self) -> None:
        """Lie down and cool with the motors off: motors that hold the arm up stay warm."""
        if self.lie_down is None:
            return
        self.lie_down()
        self.switch_off()
        until = time.monotonic() + LONGEST_BREAK
        while self.temperature() > COOL and time.monotonic() < until:
            time.sleep(5)
        self.switch_on_again()

    def switch_off(self) -> None:
        """Only when the arm lies down or is held."""
        self._holds = False
        self.follower.bus.disable_torque(num_retry=5)

    def switch_on_again(self) -> None:
        self._power()
        self._holds = True
        self.accept()
        self._correction = Correction(self._measured, self.period / self.pace)

    def _power(self) -> None:
        switch_on(self.follower.bus)

    def now(self) -> float:
        return time.monotonic() - self._start
