import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("check_arm", Path("scripts/check_arm.py"))
check_arm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_arm)


class FakeBus:
    """Six motors, one of them silent, one turned by hand. Fails on any attempt to write."""

    def __init__(self):
        self.reads = 0

    def read(self, register, motor, normalize=True):
        assert normalize is False
        if motor == "wrist_flex":
            raise ConnectionError("no status packet")
        self.reads += 1
        moving = self.reads * 10 if motor == "elbow_flex" else 0
        return {"Present_Position": 2048 + moving, "Present_Voltage": 74, "Present_Temperature": 30}[register]

    def write(self, *_, **__):
        raise AssertionError("the check must never write to a motor")

    sync_write = enable_torque = disable_torque = write


def test_report_and_watch_only_read(capsys):
    bus = FakeBus()
    alive = check_arm.report(bus)
    assert len(alive) == 5 and "wrist_flex" not in alive
    assert "7.4" in capsys.readouterr().out
    turned = check_arm.watch(bus, alive, 0.3)
    assert turned["elbow_flex"] > check_arm.NOISE and turned["gripper"] == 0


def test_hot_motor_is_flagged(capsys, monkeypatch):
    monkeypatch.setattr(check_arm, "HOT", 20)
    check_arm.report(FakeBus())
    assert "HOT" in capsys.readouterr().out


if __name__ == "__main__":
    pytest.main([__file__])
