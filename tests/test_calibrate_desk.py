import sys

import numpy as np
import pytest

sys.path.insert(0, "scripts")
import calibrate_desk as c  # noqa: E402


@pytest.mark.parametrize(
    ("tip", "on_table", "says"),
    [
        ((0.25, 0.1, 0.01), True, None),
        ((0.25, 0.1, 0.12), True, "high"),
        ((0.25, 0.1, 0.12), False, None),
        ((0.25, 0.1, 0.02), False, "low"),
        ((0.25, 0.1, 0.35), False, "high_air"),
        ((0.05, 0.0, 0.01), True, "far"),
        ((-0.2, 0.1, 0.01), True, "far"),
        ((0.20, 0.0, 0.01), True, "same"),
    ],
)
def test_bad_poses_are_refused(tip, on_table, says):
    assert c.advice(np.array(tip), on_table, [np.array([0.22, 0.02, 0.01])]) == says


def test_both_languages_have_the_same_sentences():
    assert c.WORDS["en"].keys() == c.WORDS["zh"].keys()


class Tip:
    """The pose is the place of the fingertip, and the finger is hidden in the first one."""

    def __call__(self, pose):
        return pose

    def hidden(self, pose):
        return pose[2] == 0.3


def test_a_whole_round_without_a_keyboard(monkeypatch):
    """A person who first holds the tip too high, and moves on after hearing that a pose was saved."""
    table = [(0.2 + 0.1 * (i % 2), 0.08 * (i // 2) - 0.12, 0.0) for i in range(c.ON_TABLE)]
    wanted = [
        (0.25, 0.0, 0.3),
        (0.25, 0.0, 0.2),
        *table,
        *[(0.25, 0.08 * i - 0.1, 0.15) for i in range(c.IN_AIR)],
    ]
    now, at, heard, saved = [0.0], [0], [], []

    def voice(key, **_):
        heard.append(key)
        if key in ("hidden", "saved", "high"):
            at[0] += 1

    def read():
        now[0] += 0.05
        return np.array(wanted[min(at[0], len(wanted) - 1)])

    monkeypatch.setattr(c.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(c.hold_still, "__defaults__", (lambda: now[0],))
    taken = c.poses(read, Tip(), voice, saved.append)
    assert np.allclose(taken, wanted[2:])
    assert saved == list(range(c.ON_TABLE + c.IN_AIR))
    assert heard.count("hidden") == heard.count("high") == 1 and heard.count("saved") == len(taken)


@pytest.mark.parametrize(("roll", "hidden"), [(0, True), (-90, True), (90, False), (135, False)])
def test_the_camera_sees_the_tip_only_with_the_gripper_turned(roll, hidden):
    joints = np.array([0, 0.363, 0.034, 1.101, np.radians(roll)])
    assert c.Fingertip(c.planning_model()).hidden(joints) == hidden
