"""Single snacks in a picture from the hand camera, and where they lie on the table."""

from dataclasses import dataclass

import cv2
import numpy as np

from .hand_camera import HEIGHT, WIDTH, HandCamera, snack_mask

MIDDLE = 0.005  # height of a snack's middle
SMALLEST = 250  # pixels, less is a crumb
APART = 18  # pixels between the middles of two snacks
USUAL_RADIUS = 0.0088  # metres, of a snack seen from above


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
    for u, v, r in middles(mask, usual_size(camera, hand, rot)):
        if not camera.is_sure((u, v), hand, rot, MIDDLE):
            continue
        spot = camera.on_table((u, v), hand, rot, MIDDLE)
        radius = np.linalg.norm(camera.on_table((u + r, v), hand, rot, MIDDLE) - spot)
        found.append(Snack(*map(float, spot), float(radius), (u, v)))
    return found, mask


def usual_size(
    camera: HandCamera,
    hand: np.ndarray,
    rot: np.ndarray,
    pixel: tuple[float, float] = (WIDTH / 2, HEIGHT / 2),
) -> float:
    """Pixels that one snack covers there in the picture."""
    middle = camera.on_table(pixel, hand, rot, MIDDLE)
    around = np.array([middle + USUAL_RADIUS * np.array(d) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))])
    rim = camera.project(np.column_stack([around, np.full(4, MIDDLE)]), hand, rot)
    size = float(np.pi * np.linalg.norm(rim[0] - rim[1]) * np.linalg.norm(rim[2] - rim[3]) / 4)
    if not np.isfinite(size):  # a part lies beyond what the lens formula covers
        return usual_size(camera, hand, rot)
    return size


def middles(mask: np.ndarray, usual: float) -> list[tuple[float, float, float]]:
    """(column, row, radius) of every snack in pixels. `usual`: pixels that one snack covers.

    Touching snacks are separated at their necks, or by size where no neck shows."""
    depth = cv2.GaussianBlur(cv2.distanceTransform(mask, cv2.DIST_L2, 5), (0, 0), 2)
    peaks = (depth == cv2.dilate(depth, np.ones((19, 19)))) & (depth > 7.5)
    number, labels = cv2.connectedComponents(mask)
    found: list[tuple[float, float, float]] = []
    for k in range(1, number):
        rows, columns = np.nonzero(peaks & (labels == k))
        single: list[tuple[float, float, float]] = []
        for i in np.argsort(-depth[rows, columns]):
            u, v = float(columns[i]), float(rows[i])
            if all(np.hypot(u - a, v - b) > APART for a, b, _ in single):
                single.append((u, v, float(depth[rows[i], columns[i]])))
        pixels = np.column_stack(np.nonzero(labels == k)[::-1]).astype(np.float32)
        # Two snacks on their edge cover little, but they are longer than a single one ever is.
        length = max(cv2.minAreaRect(pixels)[1]) / (2 * np.sqrt(usual / np.pi))
        likely = round(max(len(pixels) / usual, length)) if len(pixels) > usual / 2 else 0
        # Necks of a pair that overlaps lie too close together, so the size decides where the middles are.
        found += _split(pixels, likely) if likely > len(single) or likely == len(single) > 1 else single
    return found


def _split(pixels: np.ndarray, parts: int) -> list[tuple[float, float, float]]:
    cv2.setRNGSeed(0)
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
    _, part, middles = cv2.kmeans(pixels, parts, None, stop, 5, cv2.KMEANS_PP_CENTERS)
    radii = np.sqrt(np.bincount(part.ravel(), minlength=parts) / np.pi)
    return [(float(u), float(v), float(r)) for (u, v), r in zip(middles, radii, strict=True)]
