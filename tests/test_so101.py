"""Switching the real arm on, tried on a stand-in that behaves like the motors do."""

from types import SimpleNamespace

import pytest

from find_clear_fetch.robot import RobotFault
from find_clear_fetch.robot.so101 import switch_on

NAMES = ("shoulder_pan", "gripper")


class FakeBus:
    """Motors that rush to their stored target as soon as they are on. The stored target is 0 at first."""

    def __init__(self, volts=123, warm=40, position=2500, deaf=False, sags=0):
        self.motors = dict.fromkeys(NAMES)
        self.calibration = {n: SimpleNamespace(range_min=700, range_max=3300) for n in NAMES}
        self.at, self.goal = dict.fromkeys(NAMES, position), dict.fromkeys(NAMES, 0)
        self.on, self.was_on, self.travelled = False, False, 0
        self.volts, self.warm, self.deaf, self.sags = volts, warm, deaf, sags

    def read(self, register, motor, normalize=True):
        assert normalize is False
        return {"Present_Temperature": self.warm, "Present_Voltage": self.volts}[register]

    def write(self, register, motor, value, normalize=True):
        assert not self.on

    def configure_motors(self):
        assert not self.on

    def set_operating_mode(self, mode):
        assert not self.on

    def sync_read(self, register, normalize=True):
        assert normalize is False
        return dict(self.at if register == "Present_Position" else self.goal)

    def sync_write(self, register, values, normalize=True):
        assert register == "Goal_Position" and normalize is False
        if not self.deaf:
            self.goal = dict(values)

    def enable_torque(self):
        self.on = self.was_on = True
        self.travelled = max(abs(self.goal[n] - self.at[n]) for n in NAMES)
        self.at = {n: g - self.sags for n, g in self.goal.items()}

    def disable_torque(self, num_retry=0):
        self.on = False


def test_the_arm_stays_where_it_is_when_switched_on():
    bus = FakeBus()
    switch_on(bus, wait=lambda s: None)
    assert bus.on and bus.travelled == 0


@pytest.mark.parametrize(
    ("trouble", "message"),
    [
        ({"warm": 70}, "too hot"),
        ({"volts": 74}, "volts"),
        ({"position": 100}, "beyond its limits"),
        ({"deaf": True}, "did not accept"),
    ],
)
def test_the_motors_stay_off_if_something_is_wrong(trouble, message):
    bus = FakeBus(**trouble)
    with pytest.raises(RobotFault, match=message):
        switch_on(bus, wait=lambda s: None)
    assert not bus.was_on


def test_the_motors_are_switched_off_again_if_the_arm_moves():
    bus = FakeBus(sags=100)
    with pytest.raises(RobotFault, match="moved when"):
        switch_on(bus, wait=lambda s: None)
    assert not bus.on
