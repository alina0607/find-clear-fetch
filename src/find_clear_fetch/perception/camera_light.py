"""Keep the brightness of the table camera steady.

Left alone, the webcam exposes for the dark room behind the table until the table is plain white. Here the
exposure is chosen by how bright the table looks, and then stays fixed.
"""

import subprocess
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_suffix(".c")
PROGRAM = Path("data/arm/camera_light")
WHITE = 2800  # kelvin; suits warm lamps, under which the camera's own choice is far too orange
TIMES = (5, 400)  # shortest and longest exposure, in units of 0.1 ms
WANTED, NEAR = 175.0, 0.12  # brightness of the table (0 to 255), and the relative error that is fine
CURVE = 1.5  # the picture is not proportional to the light: this much more light is needed than it seems


def table_brightness(picture: np.ndarray) -> float:
    """Brightness of the area in front of the arm, ignoring what stands on it."""
    h, w = picture.shape[:2]
    return float(np.median(picture[int(0.55 * h) : int(0.85 * h), int(0.3 * w) : int(0.8 * w)].max(axis=2)))


def next_time(time: float, brightness: float) -> float:
    """A better exposure time, or the same one if the brightness is fine."""
    if abs(brightness / WANTED - 1) <= NEAR:
        return time
    factor = np.clip((WANTED / max(brightness, 1)) ** CURVE, 0.25, 4)
    return float(np.clip(time * factor, *TIMES))


class SteadyLight:
    """Exposure control of one USB camera, given by its vendor and product number."""

    def __init__(self, vendor: int, product: int):
        self.camera, self.time = (str(vendor), str(product)), 80.0
        if not PROGRAM.exists() or PROGRAM.stat().st_mtime < SOURCE.stat().st_mtime:
            PROGRAM.parent.mkdir(parents=True, exist_ok=True)
            frameworks = ["-framework", "IOKit", "-framework", "CoreFoundation"]
            subprocess.run(["clang", "-O1", "-o", str(PROGRAM), str(SOURCE), *frameworks], check=True)
        self._apply()

    def _apply(self) -> None:
        subprocess.run([str(PROGRAM), *self.camera, str(round(self.time)), str(WHITE)], check=True)

    def adjust(self, picture: np.ndarray) -> bool:
        """Change the exposure if this picture is too dark or too bright. Returns whether it did."""
        time = next_time(self.time, table_brightness(picture))
        if round(time) == round(self.time):
            return False
        self.time = time
        self._apply()
        return True
