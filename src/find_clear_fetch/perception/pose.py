"""Where objects stand on the table, from their outlines in one ordinary camera picture.

A colour camera gives no depth, but the table is flat and the camera's position is known, so an outline pins
an object down: we look for the cylinder (cup) or box (target) whose silhouette matches the mask best. The
masks can come from RF-DETR on real pictures or from the simulated camera; nothing here depends on which.
"""

from dataclasses import dataclass

import numpy as np

LYING_FLAT_ABOVE = 0.9  # below this, try the other ways a box can lie
FALLEN_BELOW = 0.94  # a cup whose outline fits an upright cylinder worse than this is not standing


@dataclass(frozen=True)
class Camera:
    """A pinhole camera: position, axes (right, up, backwards as columns), focal length and picture size."""

    position: np.ndarray
    axes: np.ndarray
    focal: float
    height: int
    width: int

    def rays(self) -> np.ndarray:
        """Viewing direction of every pixel in world coordinates, [row, column, 3]."""
        column = (np.arange(self.width) + 0.5 - self.width / 2) / self.focal
        row = (self.height / 2 - np.arange(self.height) - 0.5) / self.focal
        x, y = np.meshgrid(column, row)
        return np.stack([x, y, -np.ones_like(x)], axis=-1) @ self.axes.T


@dataclass(frozen=True)
class Seen:
    """One object found in a picture."""

    label: str
    x: float
    y: float
    yaw: float
    size: tuple[float, float, float]
    fit: float  # overlap between the mask and the fitted shape, 1 is perfect
    visible: float  # share of the fitted shape that the mask covers

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y])


def is_upright(thing: Seen) -> bool:
    """Whether something round stands, judged by how well a cylinder fits its outline."""
    return thing.fit >= FALLEN_BELOW


def cylinder_hits(origin: np.ndarray, rays: np.ndarray, x, y, radius, height) -> np.ndarray:
    """Which rays hit an upright cylinder standing on the table."""
    offset = origin[:2] - [x, y]
    a = (rays[..., :2] ** 2).sum(-1)
    b = rays[..., :2] @ offset
    root = np.sqrt(np.maximum(b**2 - a * (offset @ offset - radius**2), 0))
    near, far = (-b - root) / a, (-b + root) / a
    low = origin[2] + far * rays[..., 2]  # rays run downwards, so they are lowest where they leave
    high = origin[2] + near * rays[..., 2]
    return (root > 0) & (far > 0) & (np.minimum(low, high) < height) & (np.maximum(low, high) > 0)


def box_hits(origin: np.ndarray, rays: np.ndarray, x, y, yaw, size) -> np.ndarray:
    """Which rays hit a box lying on the table."""
    c, s = np.cos(yaw), np.sin(yaw)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    start = (origin - [x, y, size[2] / 2]) @ turn
    ray = rays @ turn
    ray = np.where(np.abs(ray) < 1e-9, 1e-9, ray)
    a, b = (-np.array(size) / 2 - start) / ray, (np.array(size) / 2 - start) / ray
    return np.minimum(a, b).max(-1) < np.maximum(a, b).min(-1)


def refine(score, start: np.ndarray, step: np.ndarray, rounds: int = 7) -> tuple[np.ndarray, float]:
    """Try each parameter up and down, keep improvements, and halve the steps when nothing helps."""
    best, value, step = start.copy(), score(start), step.copy()
    for _ in range(rounds):
        for _ in range(12):
            improved = False
            for i in range(len(best)):
                for sign in (1, -1):
                    trial = best.copy()
                    trial[i] += sign * step[i]
                    if (s := score(trial)) > value:
                        best, value, improved = trial, s, True
                        break
            if not improved:
                break
        step /= 2
    return best, value


CUP = (0.0345, 0.085)  # usual radius and height


def locate(camera: Camera, masks: list[tuple[str, np.ndarray]], sizes: dict[str, tuple]) -> list[Seen]:
    """Fit a shape to every mask.

    `sizes` gives the size of each kind of box, or the usual radius and height of something round. Labels that
    are not in it are cups.
    """
    rays, seen = camera.rays(), []
    for i, (label, mask) in enumerate(masks):
        if mask.sum() < 30:
            continue
        others, size = [m for j, (_, m) in enumerate(masks) if j != i], sizes.get(label, CUP)
        found = _fit(camera, rays, label, mask, others, size)
        if len(size) == 3 and found.fit < LYING_FLAT_ABOVE:
            # It may have landed on its side or on end.
            a, b, c = size
            tipped = [_fit(camera, rays, label, mask, others, s) for s in ((a, c, b), (b, c, a))]
            found = max([found, *tipped], key=lambda s: s.fit)
        seen.append(found)
    return seen


def _fit(camera, rays, label, mask, others, size) -> Seen:
    rows, columns = np.nonzero(mask)
    margin = 45
    window = np.s_[
        max(0, rows.min() - margin) : rows.max() + margin,
        max(0, columns.min() - margin) : columns.max() + margin,
    ]
    rays, inside = rays[window], mask[window]
    # Another object may cover part of this one, so its pixels say nothing either way.
    unknown = np.any([m[window] for m in others], axis=0) & ~inside if others else np.zeros_like(inside)
    eye = camera.position

    def overlap(hits) -> float:
        hits = hits & ~unknown
        return (hits & inside).sum() / max(1, (hits | inside).sum())

    # Start where the lowest pixel of the mask meets the table: the front edge of the object's foot.
    foot = camera.rays()[rows.max(), int(np.median(columns[rows >= rows.max() - 1]))]
    front = eye[:2] - foot[:2] * eye[2] / foot[2]
    away = foot[:2] / np.linalg.norm(foot[:2])
    if len(size) == 2:
        usual_radius, usual_height = size

        # Search over bearing, distance, and how wide and how high the cup looks. Changing the distance then
        # keeps the outline in place, and a preference for ordinary sizes settles it if the foot is covered.
        def cup(q):
            bearing, distance, wide, drop = q
            x, y = eye[:2] + distance * np.array([np.cos(bearing), np.sin(bearing)])
            return x, y, wide * distance, eye[2] - drop * distance

        def score(q):
            x, y, radius, height = cup(q)
            odd = ((radius - usual_radius) / 0.004) ** 2 + ((height - usual_height) / 0.012) ** 2
            return overlap(cylinder_hits(eye, rays, x, y, radius, height)) - 0.004 * odd

        nearest = np.linalg.norm(front - eye[:2]) + usual_radius
        bearing = np.arctan2(away[1], away[0])
        starts = [
            [bearing, d, usual_radius / d, (eye[2] - usual_height) / d]
            for d in nearest + np.array([0, 0.05, 0.1, 0.15])
        ]
        step = np.array([0.02, 0.02, 0.008, 0.016])
        q, _ = max((refine(score, np.array(s), step) for s in starts), key=lambda r: r[1])
        p = cup(q)
        hits = cylinder_hits(eye, rays, *p)
        x, y, yaw, size = p[0], p[1], 0.0, (2 * p[2], 2 * p[2], p[3])
    else:
        starts = [[*(front + away * size[1] / 2), a] for a in np.arange(8) * np.pi / 8]
        step = np.array([0.012, 0.012, 0.2])
        coarse = [
            refine(lambda p: overlap(box_hits(eye, rays, *p, size)), np.array(s), step, 3) for s in starts
        ]
        best = max(coarse, key=lambda r: r[1])[0]
        p, _ = refine(lambda p: overlap(box_hits(eye, rays, *p, size)), best, step / 4, 4)
        hits = box_hits(eye, rays, *p, size)
        x, y, yaw = p[0], p[1], (p[2] + np.pi / 2) % np.pi - np.pi / 2
    visible = (hits & inside).sum() / max(1, hits.sum())
    return Seen(label, float(x), float(y), float(yaw), tuple(map(float, size)), overlap(hits), float(visible))
