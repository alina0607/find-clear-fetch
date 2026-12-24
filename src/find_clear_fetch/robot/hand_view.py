"""The newest picture of the gripper's camera, without waiting for older ones."""

import threading
import time

import cv2
import numpy as np

PATIENCE = 1.0  # seconds without a new picture
WAKING = 8.0  # seconds that the first one may take


class HandView:
    def __init__(self, index: int = 0):
        self.capture = cv2.VideoCapture(index)
        if not self.capture.isOpened():
            raise RuntimeError(f"camera {index} does not open; is this program allowed to use the camera?")
        self.count, self.latest = 0, None
        self._over = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)

    def __enter__(self) -> "HandView":
        self._thread.start()
        self.next(WAKING)
        time.sleep(1.0)  # its brightness settles
        return self

    def __exit__(self, *_) -> None:
        self._over.set()
        self._thread.join(timeout=2)
        self.capture.release()

    def next(self, patience: float = PATIENCE) -> np.ndarray:
        """A picture whose exposure began after this call."""
        before, began = self.count, time.monotonic()
        while self.count < before + 2:
            if time.monotonic() - began > patience:
                raise RuntimeError("the hand camera sends no pictures any more")
            time.sleep(0.004)
        return self.latest

    def _read(self) -> None:
        while not self._over.is_set():
            good, picture = self.capture.read()
            if good:
                self.latest = picture
                self.count += 1
