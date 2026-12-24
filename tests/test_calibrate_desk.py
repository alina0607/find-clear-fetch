import sys

import cv2
import numpy as np
import pytest

from find_clear_fetch.perception.align import moved, table_shift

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


def test_only_the_missing_poses_are_recorded_again(monkeypatch):
    known = {n: np.array([0.25, 0.1 * n, 0.0]) for n in range(c.ON_TABLE + c.IN_AIR) if n != 5}
    clock, saved = iter(np.arange(0, 100, 0.1)), []
    monkeypatch.setattr(c.hold_still, "__defaults__", (lambda: next(clock),))
    taken = c.poses(lambda: np.array([0.3, -0.1, 0.0]), Tip(), lambda *a, **k: None, saved.append, known)
    assert saved == [5] and np.allclose(taken[5], [0.3, -0.1, 0.0]) and np.allclose(taken[6], known[6])


def test_a_knocked_camera_is_noticed_from_the_table():
    rng = np.random.default_rng(3)
    noise = [cv2.GaussianBlur(rng.normal(0, 1, (720, 1280)).astype(np.float32), (0, 0), s) for s in (2, 5)]
    grain = sum(n / n.std() for n in noise)
    before = np.repeat(np.clip(150 + 25 * grain, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    knock = np.array([[1.01, 0.02, -45], [-0.01, 0.99, -8], [1e-5, 0, 1]])
    after = cv2.warpPerspective(before, knock, (1280, 720))
    cv2.rectangle(after, (560, 380), (680, 520), (255, 255, 255), -1)  # the arm stands somewhere else now
    shift = table_shift(before, after)
    for point in ([600, 430], [950, 450], [700, 600]):
        assert np.allclose(moved(shift, point), moved(knock, point), atol=0.5)
    assert table_shift(before, np.full_like(before, 128)) is None


@pytest.mark.parametrize(("roll", "hidden"), [(0, True), (-90, True), (90, False), (135, False)])
def test_the_camera_sees_the_tip_only_with_the_gripper_turned(roll, hidden):
    joints = np.array([0, 0.363, 0.034, 1.101, np.radians(roll)])
    assert c.Fingertip(c.planning_model()).hidden(joints) == hidden
