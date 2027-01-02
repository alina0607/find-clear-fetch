"""Recording on a stand-in for the arm. The program, the switching and the safety around it are real."""

import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from find_clear_fetch.identify import motions
from find_clear_fetch.identify.data import read_runs
from find_clear_fetch.robot import RobotFault
from find_clear_fetch.robot.real_desk import held_arm
from find_clear_fetch.robot.recorder import RecordingRobot
from find_clear_fetch.robot.so101 import MAX_STEP_DEG
from find_clear_fetch.sim.arm import Arm
from find_clear_fetch.sim.scene import build_model

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import record_motors as program  # noqa: E402

STEP = 0.02


@pytest.fixture
def short(monkeypatch):
    """A few seconds of each kind of movement."""
    monkeypatch.setattr(motions, "MIXED_SECONDS", 3.0)
    monkeypatch.setattr(program, "alone", lambda pose, step: list(motions.alone(pose, step))[4:6])


def run(rounds, folder, hang=None, before=lambda robot, stand_in: None):
    with ExitStack() as stack:
        stand_in = program.pretend(stack)
        robot = stack.enter_context(
            held_arm("nowhere", np.zeros(5), program.PACE, alone=True, kind=RecordingRobot)
        )
        before(robot, stand_in)
        arm = Arm(robot, build_model({}))
        hang = partial(hang, stand_in) if hang else lambda payload: None
        program.session(robot, arm, rounds, folder, hang, tell=lambda text: None)
    return stand_in


def test_a_session_records_every_round(short, tmp_path):
    hung = []

    def hang(stand_in, payload):
        hung.append((stand_in.on, payload))

    rounds = program.plan([12], [0.1])
    stand_in = run(rounds, tmp_path, hang)
    runs = read_runs(tmp_path)
    assert len(runs) == 4 * len(rounds) == 16
    assert {(r.gain, r.payload) for r in runs} == {(16, 0.0), (12, 0.0), (16, 0.1)}
    assert {r.name for r in runs if r.split == "fit"} == {"p16-0g-folded-alone", "p16-0g-stretched-alone"}
    assert hung == [(False, 0.1), (False, 0.0)]  # hands are only near it while the motors are off
    assert not stand_in.on and set(stand_in.gains.values()) == {16}
    assert np.abs(stand_in.at - program.LYING).max() < np.radians(6)


def test_the_motors_get_the_goals_as_they_are(short, tmp_path):
    run([program.Round(16)], tmp_path)
    for r in read_runs(tmp_path):
        later = r.time > 1.2
        np.testing.assert_allclose(r.sent[later], r.goal[later], atol=1e-4)
        np.testing.assert_allclose(np.diff(r.time), STEP, atol=1e-3)
    head = (tmp_path / "p16-0g-folded-alone.csv").read_text().splitlines()[0].split(",")
    assert {"read_at", "part", "load_elbow_flex", "current_elbow_flex", "volts_elbow_flex"} <= set(head)


def test_the_usual_gain_comes_back_after_a_fault(short, tmp_path, monkeypatch):
    def fail(self, about, goals):
        assert self.follower.gains["elbow_flex"] == 12 and self.follower.gains["gripper"] == 16
        raise RobotFault("elbow_flex is blocked")

    monkeypatch.setattr(RecordingRobot, "follow", fail)
    monkeypatch.setattr("find_clear_fetch.robot.real_desk.signal.pause", lambda: None)
    stand_in = run([program.Round(12)], tmp_path)
    assert not stand_in.on and set(stand_in.gains.values()) == {16}
    assert not (tmp_path / "manifest.json").exists()  # half a round is no recording


def test_a_gain_that_was_not_taken_is_noticed(short, tmp_path):
    def deaf(robot, stand_in):
        stand_in.write = lambda *args, **kwargs: None

    run([program.Round(12)], tmp_path, before=deaf)
    assert not list(tmp_path.glob("*.csv"))


@pytest.mark.parametrize(("gains", "payloads"), [([32], []), ([8], []), ([], [0.5]), ([], [0])])
def test_dangerous_wishes_are_refused(gains, payloads):
    with pytest.raises(SystemExit):
        program.plan(gains, payloads)


def test_the_movements_are_smooth_and_keep_away_from_the_table():
    for k, pose in enumerate(motions.POSES.values()):
        ways = [*motions.alone(pose, STEP), ("all", motions.together(pose, STEP, k))]
        for _, goals in ways:
            np.testing.assert_allclose(goals[-1], pose, atol=np.radians(0.5))
            assert np.degrees(np.abs(goals[0] - pose)).max() < MAX_STEP_DEG
            assert np.degrees(np.abs(np.diff(goals, axis=0))).max() < MAX_STEP_DEG
            assert (np.abs(goals - pose) <= motions.REACH + 1e-9).all()
    assert motions.check(motions.everything(STEP)[::10]) >= motions.SPACE
    low = np.array([0.0, 0.2, 0.3, 0.9, 0.0])
    assert motions.check(low[None]) < motions.SPACE


def test_every_round_has_its_own_name():
    names = [r.name for r in program.plan([12, 24], [0.05, 0.1])]
    assert len(set(names)) == len(names) == 6
