"""The arm holds still while somebody is within its reach, and only then."""

import time
from itertools import count
from threading import Event

import numpy as np
import pytest

from find_clear_fetch.perception.table_camera import Lens, on_table, sight
from find_clear_fetch.robot.guard import AGREE, Guard, too_close

SIZE = (720, 1280)


@pytest.fixture
def lens() -> Lens:
    """Stands 90 cm in front of the arm and looks at it, a little downwards."""
    up = np.array([-0.26, 0, 0.966]) / np.hypot(0.26, 0.966)
    axes = np.column_stack([[0, 1, 0], up, np.cross([0, 1, 0], up)])
    return Lens(np.array([0.90, 0.0, 0.28]), axes, 0.8, -0.14)


def block(left: int, top: int, right: int, bottom: int) -> np.ndarray:
    mask = np.zeros(SIZE, bool)
    mask[top:bottom, left:right] = True
    return mask


def around(lens: Lens, x: float, y: float, z: float, half: int) -> np.ndarray:
    column, row = lens.project(np.array([x, y, z]), *SIZE).round().astype(int)
    return block(column - half, max(0, row - half), column + half, row + half)


def test_a_cat_next_to_the_arm_stops_it_and_one_further_away_does_not(lens):
    assert too_close(lens, [("cat", around(lens, 0.30, 0.10, 0.0, 40))]) == "cat"
    assert too_close(lens, [("cat", around(lens, -0.60, 0.50, 0.0, 20))]) is None


def test_things_do_not_stop_it(lens):
    assert too_close(lens, [("cup", around(lens, 0.30, 0.10, 0.0, 40))]) is None
    assert too_close(lens, []) is None


def test_a_hand_held_up_in_the_air_stops_it(lens):
    hand = around(lens, 0.20, 0.10, 0.30, 30)
    column = np.nonzero(hand)[1].min()
    row = np.nonzero(hand)[0].mean().round().astype(int)
    arm = hand | block(column, row - 25, SIZE[1], row + 25)  # it comes in from the picture's edge
    assert too_close(lens, [("person", arm)]) == "person"


def test_people_further_back_in_the_room_do_not_matter(lens):
    assert too_close(lens, [("person", around(lens, 0.0, 0.0, 0.35, 45))]) is None


def test_somebody_beside_the_camera_does_not_matter(lens):
    assert too_close(lens, [("person", block(0, 480, 75, 720))]) is None


def test_the_line_of_sight_turns_steadily_up_to_the_corners(lens):
    ways = np.array([sight(lens, np.array([c, 719.0]), SIZE) for c in range(0, 1280, 8)])
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    assert np.linalg.norm(np.diff(ways, axis=0), axis=1).max() < 0.06  # steps of 8 pixels
    spot = np.array([0.25, 0.10])
    assert on_table(lens, lens.project(np.array([*spot, 0.0]), *SIZE), SIZE) == pytest.approx(spot, abs=1e-3)


def test_it_goes_on_only_after_several_free_pictures(lens):
    cat, there, told = around(lens, 0.30, 0.10, 0.0, 40), [], []
    guard = Guard(lambda: None, lambda _: there, lens, told.append)
    guard._thread = type("Alive", (), {"is_alive": lambda self: True})()
    picture = np.zeros((*SIZE, 3), np.uint8)
    assert not guard.may_move()  # nothing was seen yet
    guard.check(picture)
    assert guard.may_move()
    there.append(("cat", cat))
    guard.check(picture)
    assert not guard.may_move()
    assert told == ["I hold still: there is a cat next to me."]
    there.clear()
    for _ in range(AGREE - 1):
        guard.check(picture)
        assert not guard.may_move()
    guard.check(picture)
    assert guard.may_move()


def pictures():
    """A camera that works: no two of its pictures are alike."""
    numbers = count()
    return lambda: np.full((4, 4, 3), next(numbers) % 256, np.uint8)


def wait_until(true, seconds: float = 5.0) -> bool:
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        time.sleep(0.005)
    return true()


@pytest.mark.parametrize("fault", ["no picture", "always the same picture", "no answer"])
def test_a_camera_that_fails_stops_the_arm_until_it_works_again(lens, monkeypatch, fault):
    monkeypatch.setattr("find_clear_fetch.robot.guard.EVERY", 0.01)
    monkeypatch.setattr("find_clear_fetch.robot.guard.BLIND", 0.3)
    works, told, fresh = Event(), [], pictures()
    works.set()

    def peek():
        if works.is_set():
            return fresh()
        if fault == "no answer":
            works.wait(10)
        return np.zeros((4, 4, 3), np.uint8) if fault == "always the same picture" else None

    with Guard(peek, lambda _: [], lens, told.append) as guard:
        assert wait_until(guard.may_move)
        works.clear()
        assert wait_until(lambda: not guard.may_move())
        time.sleep(0.1)
        assert not guard.may_move()
        assert told == ["I hold still: I get no new pictures of the table."]
        works.set()
        assert wait_until(guard.may_move)


def test_a_guard_that_breaks_down_stops_the_arm(lens, monkeypatch):
    monkeypatch.setattr("find_clear_fetch.robot.guard.EVERY", 0.01)
    monkeypatch.setattr("threading.excepthook", lambda _: None)
    seen = []

    def find(_):
        seen.append(1)
        if len(seen) > 3:
            raise RuntimeError("broken")
        return []

    with Guard(pictures(), find, lens) as guard:
        guard._thread.join(timeout=5)
        assert not guard.may_move()
    assert guard.may_move()  # the watch is over, so the arm can lie down


def test_the_arm_waits_for_the_guard(monkeypatch):
    from find_clear_fetch.robot import so101
    from find_clear_fetch.robot.so101 import Mapping, So101Robot

    class Follower:
        sent = 0

        def send_action(self, action):
            self.sent += 1
            self.action = action

        def get_observation(self):
            return (
                self.action
                if self.sent
                else dict.fromkeys([f"{j}.pos" for j in (*so101.JOINTS, "gripper")], 0.0)
            )

    follower, answers = Follower(), iter([False, False, True])
    robot = So101Robot(follower, Mapping(np.zeros(5)))
    waited = []
    monkeypatch.setattr(time, "sleep", lambda s: waited.append((s, follower.sent)))
    robot.may_move = lambda: next(answers)
    robot.command(robot.joints())
    assert waited[:2] == [(0.1, 0), (0.1, 0)] and follower.sent == 1
