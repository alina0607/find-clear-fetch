"""Single snacks in a picture from the hand camera, and where they lie on the table."""

from dataclasses import dataclass

import cv2
import numpy as np

from .hand_camera import HEIGHT, WIDTH, HandCamera, snack_mask

MIDDLE = 0.005  # height of a snack's middle
SMALLEST = 250  # pixels, less is a crumb
APART = 18  # pixels between the middles of two snacks


@dataclass(frozen=True)
class Snack:
    x: float
    y: float
    radius: float
    pixel: tuple[float, float]

    @property
    def spot(self) -> np.ndarray:
        return np.array([self.x, self.y])


def find_snacks(
    picture: np.ndarray, camera: HandCamera, hand: np.ndarray, rot: np.ndarray, cut_off: bool = False
) -> tuple[list[Snack], np.ndarray]:
    """The snacks and the mask of their pixels. `cut_off` keeps heaps that reach over the picture's edge."""
    mask = snack_mask(picture)
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask)
    for k, (x, y, w, h, area) in enumerate(boxes):
        inside = x > 1 and y > 1 and x + w < WIDTH - 2 and y + h < HEIGHT - 2
        if k and (area < SMALLEST or not (inside or cut_off)):
            mask[labels == k] = 0
    found = []
    for u, v, r in _middles(mask):
        spot = camera.on_table((u, v), hand, rot, MIDDLE)
        radius = np.linalg.norm(camera.on_table((u + r, v), hand, rot, MIDDLE) - spot)
        found.append(Snack(*map(float, spot), float(radius), (u, v)))
    return found, mask


def _middles(mask: np.ndarray) -> list[tuple[float, float, float]]:
    """(column, row, radius) of every snack in pixels; touching ones are separated at their necks."""
    depth = cv2.GaussianBlur(cv2.distanceTransform(mask, cv2.DIST_L2, 5), (0, 0), 2)
    peaks = (depth == cv2.dilate(depth, np.ones((19, 19)))) & (depth > 8.5)
    rows, columns = np.nonzero(peaks)
    out: list[tuple[float, float, float]] = []
    for i in np.argsort(-depth[rows, columns]):
        u, v = float(columns[i]), float(rows[i])
        if all(np.hypot(u - a, v - b) > APART for a, b, _ in out):
            out.append((u, v, float(depth[rows[i], columns[i]])))
    return out
