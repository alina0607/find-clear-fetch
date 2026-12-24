"""Snacks found by a fine-tuned RF-DETR instead of by their colour."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .detector import pick_device
from .hand_camera import HEIGHT, WIDTH, HandCamera
from .snacks import MIDDLE, SMALLEST, Snack

WEIGHTS = Path("models/snack_net.pth")
SURE = 0.5
SAME = 0.6  # share of the smaller outline that two outlines of one snack have in common


class SnackNet:
    def __init__(self, weights: Path = WEIGHTS, resolution: int = 480, sure: float = SURE):
        from rfdetr import RFDETRSegNano  # slow to import

        self.model = RFDETRSegNano(
            pretrain_weights=str(weights), resolution=resolution, num_classes=1, device=pick_device()
        ).inference()
        self.sure = sure

    def outlines(self, picture: np.ndarray) -> np.ndarray:
        """One mask per snack in a picture (blue, green, red), the surest first."""
        rgb = Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
        found = self.model.predict(rgb, threshold=self.sure)
        if found.mask is None or not len(found):
            return np.zeros((0, HEIGHT, WIDTH), bool)
        return without_doubles(found.mask[np.argsort(-found.confidence)])

    def mask(self, picture: np.ndarray) -> np.ndarray:
        """All pixels that show snack, 0 or 1."""
        return self.outlines(picture).any(axis=0).astype(np.uint8)

    def __call__(
        self, picture: np.ndarray, camera: HandCamera, hand: np.ndarray, rot: np.ndarray
    ) -> tuple[list[Snack], np.ndarray]:
        """The snacks that are entirely in the picture, and the mask of their pixels."""
        outlines = [o for o in self.outlines(picture) if o.sum() >= SMALLEST and not cut_off(o)]
        mask = np.any(outlines, axis=0) if outlines else np.zeros((HEIGHT, WIDTH), bool)
        return [as_snack(o, camera, hand, rot) for o in outlines], mask.astype(np.uint8)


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


def as_snack(outline: np.ndarray, camera: HandCamera, hand: np.ndarray, rot: np.ndarray) -> Snack:
    rows, columns = np.nonzero(outline)
    u, v, r = float(columns.mean()), float(rows.mean()), float(np.sqrt(len(rows) / np.pi))
    spot = camera.on_table((u, v), hand, rot, MIDDLE)
    radius = np.linalg.norm(camera.on_table((u + r, v), hand, rot, MIDDLE) - spot)
    return Snack(float(spot[0]), float(spot[1]), float(radius), (u, v))
