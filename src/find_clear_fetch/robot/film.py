"""Keep pictures and joint angles of a run, to see afterwards what went wrong."""

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

EVERY = 0.2  # seconds


class Film:
    """Records in the background while the `with` block runs."""

    def __init__(self, webcam, robot, folder: Path):
        self.webcam, self.robot, self.folder = webcam, robot, folder
        self._over = threading.Event()
        self._thread = threading.Thread(target=self._record, daemon=True)

    def __enter__(self) -> "Film":
        self.folder.mkdir(parents=True, exist_ok=True)
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._over.set()
        self._thread.join(timeout=5)

    def _record(self) -> None:
        with (self.folder / "joints.jsonl").open("w") as log:
            while not self._over.wait(EVERY):
                now, picture = round(time.monotonic(), 2), self.webcam.peek()
                if picture is not None:
                    cv2.imwrite(str(self.folder / f"{now:.2f}.jpg"), picture)
                grip = self.robot.gripper(), self.robot.commanded_gripper
                line = {
                    "time": now,
                    "measured": np.degrees(self.robot.joints()).round(1).tolist(),
                    "commanded": np.degrees(self.robot.commanded).round(1).tolist(),
                    "gripper": [round(float(g), 3) for g in grip],
                }
                log.write(json.dumps(line) + "\n")
                log.flush()
