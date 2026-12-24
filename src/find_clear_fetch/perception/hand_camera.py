"""The camera on the gripper: where things on the table appear in its picture, and which are snacks."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SETUP = Path("data/arm/hand_camera.json")
WIDTH, HEIGHT = 640, 480


@dataclass(frozen=True)
class HandCamera:
    """Place and direction are given in the frame of the gripper body; the camera looks along its own -z."""

    place: np.ndarray
    turn: np.ndarray  # 3x3, columns are the picture's right, up and towards the viewer
    focal: float  # pixels
    bend: float  # share by which straight lines bow
    middle: np.ndarray  # pixel (column, row)

    @classmethod
    def load(cls, path: Path = SETUP) -> "HandCamera":
        """The calibrated camera of this arm, or the usual values when there is none."""
        if not path.exists():
            return USUAL
        raw = json.loads(path.read_text())
        return cls(*(np.array(raw[k]) if isinstance(raw[k], list) else raw[k] for k in FIELDS))

    def save(self, path: Path = SETUP) -> None:
        raw = {k: v.tolist() if isinstance(v := getattr(self, k), np.ndarray) else v for k in FIELDS}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(raw, indent=1) + "\n")

    def project(self, points: np.ndarray, hand: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """Pixels (column, row) of world points, for the gripper body at `hand` turned by `rot`."""
        local = (np.atleast_2d(points) - hand - rot @ self.place) @ (rot @ self.turn)
        depth = np.where(local[:, 2] < -1e-4, -local[:, 2], np.nan)
        flat = np.column_stack([local[:, 0], -local[:, 1]]) / depth[:, None]
        aside = (flat**2).sum(axis=1)
        if self.bend < 0:  # beyond this angle the formula folds back into the picture
            aside = np.where(aside < -1 / (3 * self.bend), aside, np.nan)
        return flat * (1 + self.bend * aside)[:, None] * self.focal + self.middle

    def is_sure(self, pixel, hand: np.ndarray, rot: np.ndarray, height: float = 0.0) -> bool:
        """Whether `on_table` can be trusted there. In the outermost corners the lens bends too much."""
        back = self.project(np.array([[*self.on_table(pixel, hand, rot, height), height]]), hand, rot)[0]
        return bool(np.linalg.norm(back - pixel) < 2.0)  # False also if it is not a number

    def on_table(self, pixel, hand: np.ndarray, rot: np.ndarray, height: float = 0.0) -> np.ndarray:
        """Where (x, y) the thing at `pixel` is, if it is `height` above the table."""
        bent = (np.asarray(pixel, float) - self.middle) / self.focal
        flat = bent.copy()
        for _ in range(15):
            flat = bent / (1 + self.bend * (flat**2).sum())
        ray = rot @ self.turn @ [flat[0], -flat[1], -1.0]
        eye = hand + rot @ self.place
        return (eye + ray * (height - eye[2]) / ray[2])[:2]


USUAL = HandCamera(
    place=np.array([0.0055, 0.0625, -0.0156]),
    turn=np.array([[-0.9986, 0.0518, -0.008], [-0.0513, -0.9322, 0.3582], [0.0111, 0.3581, 0.9336]]),
    focal=500.1,
    bend=-0.29,
    middle=np.array([315.7, 238.9]),
)
FIELDS = ("place", "turn", "focal", "bend", "middle")


def in_picture(pixels: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return (pixels >= 0).all(axis=1) & (pixels[:, 0] < WIDTH) & (pixels[:, 1] < HEIGHT)


def snack_mask(picture: np.ndarray) -> np.ndarray:
    """Pixels that are dark and red-brown. A shadow is only dark: its red is less than twice its blue."""
    smooth = cv2.GaussianBlur(picture, (3, 3), 0).astype(int)
    blue, green, red = smooth[..., 0], smooth[..., 1], smooth[..., 2]
    mask = ((red < 150) & (green < 75) & (10 * red > 21 * (blue + 4))).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
