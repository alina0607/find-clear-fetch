"""The physical table camera: pictures from a webcam, object outlines from RF-DETR.

It offers the agent the same things as the simulated camera: `believed`, where the camera stands, and `look`.
"""

import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .pose import Camera

SMALL = (288, 480)  # height and width of the pictures the agent works with, as in the simulation
SHARPER = 3  # the detector gets a picture this many times larger
KNOWN = ("cup", "bottle", "mouse", "remote", "banana", "teddy bear")
MIN_PIXELS = 60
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

    def straighten(self, picture: np.ndarray) -> np.ndarray:
        """Remove the bend, cut to the agent's shape, and bring it to the detector's size."""
        height, width = picture.shape[:2]
        scale = self.focal * height
        matrix = np.array([[scale, 0, width / 2 - 0.5], [0, scale, height / 2 - 0.5], [0, 0, 1]])
        if self.bend:
            picture = cv2.undistort(picture, matrix, np.array([self.bend, 0, 0, 0]))
        return cut(picture)

    def small_camera(self, height: int, width: int) -> Camera:
        """The camera that would take the agent's small pictures directly. Needs the original picture size."""
        kept = min(1.0, width / height * SMALL[0] / SMALL[1])  # share of the height left after cutting
        return Camera(self.position, self.axes, self.focal * SMALL[0] / kept, *SMALL)

    def as_dict(self) -> dict[str, Any]:
        place = {"position": self.position.tolist(), "axes": self.axes.tolist()}
        return place | {"focal": self.focal, "bend": self.bend}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Lens":
        return cls(np.array(raw["position"]), np.array(raw["axes"]), raw["focal"], raw["bend"])


def cut(picture: np.ndarray) -> np.ndarray:
    """The largest middle part with the agent's proportions, at the detector's size."""
    height, width = picture.shape[:2]
    shape = SMALL[1] / SMALL[0]
    h, w = min(height, round(width / shape)), min(width, round(height * shape))
    top, left = (height - h) // 2, (width - w) // 2
    size = (SMALL[1] * SHARPER, SMALL[0] * SHARPER)
    return cv2.resize(picture[top : top + h, left : left + w], size, interpolation=cv2.INTER_AREA)


def cameras_named(name: str, listing: str | None = None) -> list[int]:
    """Numbers under which OpenCV opens the cameras with this name on a Mac, so that no other one is opened.

    OpenCV sorts the cameras by their fixed ID. The order in other programs, such as ffmpeg, changes.
    """
    if listing is None:
        command = ["system_profiler", "SPCameraDataType", "-json"]
        listing = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    cameras = sorted(json.loads(listing)["SPCameraDataType"], key=lambda c: c["spcamera_unique-id"])
    return [i for i, camera in enumerate(cameras) if camera["_name"].startswith(name)]


class Webcam:
    """Newest picture of a USB camera, with the time it was taken."""

    def __init__(self, index: int, size: tuple[int, int] = (1280, 720)):
        self.capture = cv2.VideoCapture(index)
        if not self.capture.isOpened():
            raise RuntimeError(f"camera {index} does not open; is this program allowed to use the camera?")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.last, self.time = None, 0.0
        for _ in range(20):  # let it adjust to the light
            self.capture.read()

    def __call__(self) -> tuple[float, np.ndarray | None]:
        for _ in range(5):  # a few older pictures may be waiting
            good, picture = self.capture.read()
        if not good:
            return self.time, self.last
        # Two pictures are never exactly alike, unless the camera has frozen.
        if self.last is None or not np.array_equal(picture, self.last):
            self.last, self.time = picture, time.monotonic()
        return self.time, picture

    def close(self) -> None:
        self.capture.release()


class Detector:
    """RF-DETR, limited to things the robot knows."""

    def __init__(self, size: str = "medium", threshold: float = 0.5):
        from .detector import class_name, load_model

        self.model, self.name, self.threshold = load_model(size), class_name, threshold

    def __call__(self, picture: np.ndarray) -> Masks:
        from PIL import Image

        found = self.model.predict(Image.fromarray(picture), threshold=self.threshold)
        best_first = np.argsort(-found.confidence)
        return without_doubles([(self.name(found.class_id[i]), found.mask[i]) for i in best_first])


def without_doubles(masks: Masks) -> Masks:
    """Drop unknown things, and outlines that mostly repeat an earlier one under another name."""
    kept: Masks = []
    for label, mask in masks:
        if label in KNOWN and all((mask & m).sum() < SAME_OBJECT * (mask | m).sum() for _, m in kept):
            kept.append((label, mask))
    return kept


def on_the_table(mask: np.ndarray, camera: Camera) -> bool:
    """Whether the lowest point of an outline lies on the part of the table that the arm works on."""
    rows, columns = np.nonzero(mask)
    ray = camera.rays()[rows.max(), int(np.median(columns[rows == rows.max()]))]
    if ray[2] >= 0:
        return False
    x, y = (camera.position - ray * camera.position[2] / ray[2])[:2]
    return TABLE_X[0] < x < TABLE_X[1] and TABLE_Y[0] < y < TABLE_Y[1]


class TableCamera:
    def __init__(
        self,
        grab: Callable[[], tuple[float, np.ndarray | None]],
        detect: Callable[[np.ndarray], Masks],
        lens: Lens,
    ):
        """`grab` gives the time and a picture as OpenCV does (blue first), such as `Webcam(0)`."""
        self.grab, self.detect, self.lens = grab, detect, lens
        _, picture = grab()
        if picture is None:
            raise RuntimeError("the camera sends no pictures")
        self.believed = lens.small_camera(*picture.shape[:2])
        self.sharp: np.ndarray | None = None  # the last picture at the detector's size

    def look(self) -> Frame:
        taken, picture = self.grab()
        self.sharp = cv2.cvtColor(self.lens.straighten(picture), cv2.COLOR_BGR2RGB)
        small = cv2.resize(self.sharp, SMALL[::-1], interpolation=cv2.INTER_AREA)
        masks = []
        for label, mask in self.detect(self.sharp):
            shrunk = cv2.resize(mask.astype(np.float32), SMALL[::-1], interpolation=cv2.INTER_AREA) > 0.5
            if shrunk.sum() >= MIN_PIXELS and on_the_table(shrunk, self.believed):
                masks.append((label, shrunk))
        return Frame(taken, small, masks)
