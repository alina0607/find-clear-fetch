"""The physical table camera: pictures from a webcam, object outlines from RF-DETR.

It offers the agent the same things as the simulated camera: `believed`, where the camera stands, and `look`.
"""

import copy
import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np

from find_clear_fetch.sim.scene import CAMERA_EYE

from .camera_light import SteadyLight
from .pose import Camera

SMALL = (288, 480)  # height and width of the pictures the agent works with, as in the simulation
SHARPER = 3  # the detector gets a picture this many times larger
LOOKS_AT = (0.20, 0.0, 0.02)  # where the simulated camera points
# Focal length per metre of distance, so that things look as large as in the simulation (42 degrees high).
ZOOM = 0.5 / np.tan(np.radians(21)) / np.linalg.norm(np.subtract(CAMERA_EYE, LOOKS_AT))
ROUND = frozenset({"bottle", "cup"})
LIVING = frozenset({"person", "cat", "dog"})
KNOWN = frozenset({"cup", "bottle", "mouse", "remote", "banana", "teddy bear"})
MIN_PIXELS = 60
LAG = 20  # pictures until a change of the exposure shows
SAME_OBJECT = 0.7  # overlap above which two outlines are one object
TABLE_X, TABLE_Y = (0.04, 0.60), (-0.45, 0.45)  # metres from the arm; whatever stands elsewhere is ignored

Masks = list[tuple[str, np.ndarray]]


@dataclass(frozen=True)
class Frame:
    time: float
    image: np.ndarray
    masks: Masks


@dataclass(frozen=True)
class Lens:
    """How the camera sees and where it stands. Sizes are relative to the picture's height."""

    position: np.ndarray
    axes: np.ndarray
    focal: float
    bend: float = 0.0  # first radial distortion coefficient

    def project(self, points: np.ndarray, height: int, width: int) -> np.ndarray:
        """Pixel (column, row) of points in the world, in the picture as the camera delivers it."""
        x, y, z = np.moveaxis((np.asarray(points) - self.position) @ self.axes, -1, 0)
        x, y = x / -z, -y / -z
        out = 1 + self.bend * (x**2 + y**2)
        scale = self.focal * height
        return np.stack([width / 2 + scale * x * out, height / 2 + scale * y * out], axis=-1)

    def view(self) -> Camera:
        """The agent's camera: where the real one stands, but aimed and zoomed as in the simulation."""
        back = self.position - LOOKS_AT
        distance = np.linalg.norm(back)
        back = back / distance
        right = np.cross([0, 0, 1], back)
        right /= np.linalg.norm(right)
        axes = np.column_stack([right, np.cross(back, right), back])
        return Camera(self.position, axes, ZOOM * distance * SMALL[0], *SMALL)

    def straighten(self, picture: np.ndarray) -> np.ndarray:
        """What `view` would see, at the detector's size. Parts that the real camera misses are black."""
        view = self.view()
        size = {"focal": view.focal * SHARPER, "height": SMALL[0] * SHARPER, "width": SMALL[1] * SHARPER}
        points = self.position + replace(view, **size).rays()
        column, row = np.moveaxis(self.project(points, *picture.shape[:2]) - 0.5, -1, 0).astype(np.float32)
        return cv2.remap(picture, column, row, cv2.INTER_LINEAR)

    def as_dict(self) -> dict[str, Any]:
        place = {"position": self.position.tolist(), "axes": self.axes.tolist()}
        return place | {"focal": self.focal, "bend": self.bend}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Lens":
        return cls(np.array(raw["position"]), np.array(raw["axes"]), raw["focal"], raw["bend"])


def cameras(listing: str | None = None) -> list[dict[str, str]]:
    """The cameras of a Mac, in the order in which OpenCV numbers them: sorted by their fixed ID.

    The order in other programs, such as ffmpeg, changes.
    """
    if listing is None:
        command = ["system_profiler", "SPCameraDataType", "-json"]
        listing = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return sorted(json.loads(listing)["SPCameraDataType"], key=lambda c: c["spcamera_unique-id"])


def cameras_named(name: str, listing: str | None = None) -> list[int]:
    """Numbers of the cameras with this name, so that no other one is opened."""
    return [i for i, camera in enumerate(cameras(listing)) if camera["_name"].startswith(name)]


def usb_numbers(unique_id: str) -> tuple[int, int] | None:
    """Vendor and product number, which end the ID of a USB camera. None for a built-in one."""
    if not unique_id.startswith("0x"):
        return None
    return int(unique_id[-8:-4], 16), int(unique_id[-4:], 16)


class Webcam:
    """Newest picture of a USB camera, with the time it was taken. On a Mac its brightness is kept steady."""

    def __init__(self, index: int, size: tuple[int, int] = (1280, 720)):
        self.capture = cv2.VideoCapture(index)
        if not self.capture.isOpened():
            raise RuntimeError(f"camera {index} does not open; is this program allowed to use the camera?")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.last, self.time = None, 0.0
        self._busy = threading.Lock()  # `Film` reads pictures at the same time
        usb = usb_numbers(cameras()[index]["spcamera_unique-id"]) if sys.platform == "darwin" else None
        self.light = SteadyLight(*usb) if usb else None
        self.settle()

    def settle(self) -> None:
        """Wait until the brightness is right."""
        for _ in range(8):
            for _ in range(LAG):
                good, picture = self.capture.read()
            if not (good and self.light and self.light.adjust(picture)):
                return

    def __call__(self) -> tuple[float, np.ndarray | None]:
        with self._busy:
            for _ in range(5):  # a few older pictures may be waiting
                good, picture = self.capture.read()
        if not good:
            return self.time, self.last
        # Two pictures are never exactly alike, unless the camera has frozen.
        if self.last is None or not np.array_equal(picture, self.last):
            self.last, self.time = picture, time.monotonic()
        return self.time, picture

    def peek(self) -> np.ndarray | None:
        """The next picture, for a recording."""
        with self._busy:
            good, picture = self.capture.read()
        return picture if good else None

    def close(self) -> None:
        self.capture.release()


class Detector:
    """RF-DETR, limited to things the robot knows."""

    def __init__(self, size: str = "medium", threshold: float = 0.4):
        from .detector import class_name, load_model

        self.model, self.name, self.threshold = load_model(size), class_name, threshold
        self.known = KNOWN
        self._busy = threading.Lock()  # `Guard` uses the same model at the same time

    def unsure(self, threshold: float = 0.2) -> "Detector":
        """Finds bottles and cups that the detector is less sure of. Check them in another way."""
        other = copy.copy(self)
        other.threshold, other.known = threshold, ROUND
        return other

    def __call__(self, picture: np.ndarray) -> Masks:
        return without_doubles(self._everything(picture), self.known)

    def living(self, picture: np.ndarray) -> Masks:
        """People and animals in a picture as the camera delivers it."""
        found = self._everything(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
        return [(label, mask) for label, mask in found if label in LIVING]

    def _everything(self, picture: np.ndarray) -> Masks:
        from PIL import Image

        with self._busy:
            found = self.model.predict(Image.fromarray(picture), threshold=self.threshold)
        best_first = np.argsort(-found.confidence)
        return [(self.name(found.class_id[i]), found.mask[i]) for i in best_first]


def without_doubles(masks: Masks, known: frozenset[str] = KNOWN) -> Masks:
    """Drop unknown things, and outlines that mostly repeat an earlier one under another name."""
    kept: Masks = []
    for label, mask in masks:
        if label in known and all((mask & m).sum() < SAME_OBJECT * (mask | m).sum() for _, m in kept):
            kept.append((label, mask))
    return kept


def sight(lens: Lens, click: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Direction from the camera towards whatever appears at `click`."""
    height, width = size
    bent = (np.asarray(click, float) - [width / 2, height / 2]) / (lens.focal * height)
    # The lens squeezes the picture's corners. Beyond the turning point of that formula there is no answer, so
    # those pixels count as lying on it.
    farthest = min(3.0, np.sqrt(-1 / (3 * lens.bend))) if lens.bend < 0 else 3.0
    out = np.linspace(0, farthest, 600)
    length = max(np.linalg.norm(bent), 1e-9)
    straight = bent / length * np.interp(length, out * (1 + lens.bend * out**2), out)
    return lens.axes @ [straight[0], -straight[1], -1]


def on_table(lens: Lens, click: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Point of the table that appears at `click`."""
    ray = sight(lens, click, size)
    return (lens.position - ray * lens.position[2] / ray[2])[:2]


def on_the_table(mask: np.ndarray, camera: Camera) -> bool:
    """Whether the lowest point of an outline lies on the part of the table that the arm works on."""
    rows, columns = np.nonzero(mask)
    ray = camera.rays()[rows.max(), int(np.median(columns[rows == rows.max()]))]
    if ray[2] >= 0:
        return False
    x, y = (camera.position - ray * camera.position[2] / ray[2])[:2]
    return TABLE_X[0] < x < TABLE_X[1] and TABLE_Y[0] < y < TABLE_Y[1]


def neutral(picture: np.ndarray) -> np.ndarray:
    """Take the colour of the lamps out, so that amber bottles do not drown in orange light."""
    usual = picture.reshape(-1, picture.shape[-1]).mean(axis=0)
    return np.clip(picture * (usual.mean() / np.maximum(usual, 1)), 0, 255).astype(np.uint8)


class TableCamera:
    def __init__(
        self,
        grab: Callable[[], tuple[float, np.ndarray | None]],
        detect: Callable[[np.ndarray], Masks],
        lens: Lens,
    ):
        """`grab` gives the time and a picture as OpenCV does (blue first), such as `Webcam(0)`."""
        self.grab, self.detect, self.lens = grab, detect, lens
        self.unsure = detect.unsure() if isinstance(detect, Detector) else None
        _, picture = grab()
        if picture is None:
            raise RuntimeError("the camera sends no pictures")
        self.believed = lens.view()
        self.sharp: np.ndarray | None = None  # the last picture at the detector's size

    def look(self) -> Frame:
        taken, picture = self.grab()
        self.sharp = neutral(cv2.cvtColor(self.lens.straighten(picture), cv2.COLOR_BGR2RGB))
        small = cv2.resize(self.sharp, SMALL[::-1], interpolation=cv2.INTER_AREA)
        return Frame(taken, small, self.outlines(self.detect))

    def guesses(self) -> Masks:
        """What the detector is less sure of in the picture of the last `look`."""
        return self.outlines(self.unsure) if self.unsure else []

    def outlines(self, detect: Callable[[np.ndarray], Masks]) -> Masks:
        masks = []
        for label, mask in detect(self.sharp):
            shrunk = cv2.resize(mask.astype(np.float32), SMALL[::-1], interpolation=cv2.INTER_AREA) > 0.5
            if shrunk.sum() >= MIN_PIXELS and on_the_table(shrunk, self.believed):
                masks.append((label, shrunk))
        return masks
