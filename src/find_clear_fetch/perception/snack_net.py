"""Snacks found by a fine-tuned RF-DETR instead of by a fixed colour.

The detector takes about a tenth of a second per picture, too long while the fingers move. It therefore
teaches a much faster helper from every overview: which colours the snacks have in this light, and which
everything else has.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .detector import pick_device
from .hand_camera import HEIGHT, WIDTH, HandCamera
from .snacks import MIDDLE, SMALLEST, Snack, middles, usual_size

WEIGHTS = Path("models/snack_net.pth")
SURE = 0.5
TOO_LARGE = 1.35  # times the size of one snack: the detector took touching snacks for one
SAME = 0.6  # share of the smaller outline that two outlines of one snack have in common

BINS = 32  # steps per colour channel
FADE = 0.5  # weight of the pictures before, compared with the newest
LIKELY = 0.9  # chance from which a pixel counts as snack: rather a little too small than with shadows


class SeenColours:
    """How often each colour was seen on snacks and elsewhere, learned from the detector's outlines."""

    def __init__(self):
        self.snack, self.rest = np.zeros((2, BINS**3))
        self.chance: np.ndarray | None = None  # per colour, None until something was learned

    def learn(self, picture: np.ndarray, mask: np.ndarray) -> None:
        if not mask.any():
            return
        mask, kernel = mask.astype(np.uint8), np.ones((7, 7), np.uint8)
        colour = _colour(picture)
        for counts, where in (("snack", mask > 0), ("rest", cv2.dilate(mask, kernel) == 0)):
            new = _spread(np.bincount(colour[where], minlength=BINS**3))
            setattr(self, counts, FADE * getattr(self, counts) + new / new.sum())
        self.chance = self.snack / (self.snack + self.rest + 1e-6)

    def mask(self, picture: np.ndarray) -> np.ndarray:
        found, kernel = (self.chance[_colour(picture)] > LIKELY).astype(np.uint8), np.ones((5, 5), np.uint8)
        return cv2.morphologyEx(cv2.morphologyEx(found, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)


def _colour(picture: np.ndarray) -> np.ndarray:
    """The number of each pixel's colour."""
    steps = cv2.GaussianBlur(picture, (3, 3), 0).astype(np.int32) * BINS // 256
    return (steps[..., 0] * BINS + steps[..., 1]) * BINS + steps[..., 2]


def _spread(counts: np.ndarray) -> np.ndarray:
    """Let each colour count a little for its neighbours, which were not seen by chance."""
    cube = np.pad(counts.reshape(BINS, BINS, BINS).astype(float), 1, mode="edge")
    for axis in range(3):
        cube = (np.roll(cube, 1, axis) + 2 * cube + np.roll(cube, -1, axis)) / 4
    return cube[1:-1, 1:-1, 1:-1].ravel()


class SnackNet:
    def __init__(self, weights: Path = WEIGHTS, resolution: int = 480, sure: float = SURE):
        from rfdetr import RFDETRSegNano  # slow to import

        self.model = RFDETRSegNano(
            pretrain_weights=str(weights), resolution=resolution, num_classes=1, device=pick_device()
        ).inference()
        self.sure, self.colours = sure, SeenColours()

    def outlines(self, picture: np.ndarray) -> np.ndarray:
        """One mask per snack in a picture (blue, green, red), the surest first."""
        rgb = Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
        found = self.model.predict(rgb, threshold=self.sure)
        if found.mask is None or not len(found):
            return np.zeros((0, HEIGHT, WIDTH), bool)
        return without_doubles(found.mask[np.argsort(-found.confidence)])

    def mask(self, picture: np.ndarray) -> np.ndarray:
        """All pixels that show snack, 0 or 1. Fast once the snacks were seen from above."""
        if self.colours.chance is not None:
            return self.colours.mask(picture)
        return self.outlines(picture).any(axis=0).astype(np.uint8)

    def __call__(
        self, picture: np.ndarray, camera: HandCamera, hand: np.ndarray, rot: np.ndarray
    ) -> tuple[list[Snack], np.ndarray]:
        """The snacks that are entirely in the picture, and the mask of their pixels."""
        every = self.outlines(picture)
        self.colours.learn(picture, every.any(axis=0))
        outlines = [o for o in every if o.sum() >= SMALLEST and not cut_off(o)]
        mask = np.any(outlines, axis=0) if outlines else np.zeros((HEIGHT, WIDTH), bool)
        sizes = [usual_size(camera, hand, rot, _middle(o)) for o in outlines]
        spots = [place for o, size in zip(outlines, sizes, strict=True) for place in single_snacks(o, size)]
        spots = [place for place in spots if camera.is_sure(place[:2], hand, rot, MIDDLE)]
        return [as_snack(place, camera, hand, rot) for place in spots], mask.astype(np.uint8)


def without_doubles(masks: np.ndarray) -> np.ndarray:
    """Leave out outlines that mostly show a snack already outlined."""
    kept: list[np.ndarray] = []
    for m in masks.astype(bool):
        if m.any() and all((m & k).sum() < SAME * min(m.sum(), k.sum()) for k in kept):
            kept.append(m)
    return np.array(kept).reshape(-1, *masks.shape[1:])


def cut_off(outline: np.ndarray) -> bool:
    """Whether the snack reaches over the picture's edge."""
    return bool(outline[:2].any() or outline[-2:].any() or outline[:, :2].any() or outline[:, -2:].any())


def single_snacks(outline: np.ndarray, usual: float) -> list[tuple[float, float, float]]:
    """(column, row, radius) in pixels of what an outline shows: one snack, or several if it is too large."""
    pixels = outline.sum()
    if pixels > TOO_LARGE * usual and (several := middles(outline.astype(np.uint8), usual)):
        return several
    return [(*_middle(outline), float(np.sqrt(pixels / np.pi)))]


def _middle(outline: np.ndarray) -> tuple[float, float]:
    rows, columns = np.nonzero(outline)
    return float(columns.mean()), float(rows.mean())


def as_snack(
    place: tuple[float, float, float], camera: HandCamera, hand: np.ndarray, rot: np.ndarray
) -> Snack:
    u, v, r = place
    spot = camera.on_table((u, v), hand, rot, MIDDLE)
    radius = np.linalg.norm(camera.on_table((u + r, v), hand, rot, MIDDLE) - spot)
    return Snack(float(spot[0]), float(spot[1]), float(radius), (u, v))
