"""The hand camera must come back by itself after an interruption."""

import numpy as np
import pytest

from find_clear_fetch.robot import hand_view
from find_clear_fetch.robot.hand_view import HandView


class Capture:
    """Delivers `good` pictures and then nothing any more."""

    def __init__(self, good, size=(48, 64, 3)):
        self.good, self.size, self.released = good, size, False

    def isOpened(self):
        return True

    def read(self):
        hand_view.time.sleep(0.002)
        self.good -= 1
        return self.good >= 0, np.zeros(self.size, np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def cameras(monkeypatch):
    opened = []
    monkeypatch.setattr(hand_view, "LOST", 0.05)
    monkeypatch.setattr(hand_view.cv2, "VideoCapture", lambda index: opened.pop(0) if opened else Capture(0))
    return opened


def test_the_camera_is_opened_again_when_its_pictures_stop(cameras):
    first, other = Capture(5), Capture(10**6, size=(108, 192, 3))
    cameras += [first, other, Capture(10**6)]
    with HandView() as view:
        assert view.next(2.0).shape == (48, 64, 3)  # not the picture of the other camera
        assert first.released and other.released


def test_a_camera_that_stays_away_is_an_error(cameras):
    cameras.append(Capture(5))
    with HandView() as view, pytest.raises(RuntimeError, match="no pictures"):
        view.next(0.3)
