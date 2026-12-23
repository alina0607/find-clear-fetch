"""What the table camera can and cannot see, computed with ray casting instead of rendering."""

from dataclasses import dataclass

import numpy as np

from find_clear_fetch.sim.scene import CAMERA_EYE, OBJECTS


@dataclass(frozen=True)
class Cup:
    x: float
    y: float
    radius: float
    height: float


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float


def poses_to_array(poses: list[Pose]) -> np.ndarray:
    return np.array([[p.x, p.y, p.yaw] for p in poses])


def surface_samples(size, per_side: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points, outward normals and areas on the top and four sides of a box standing at the origin."""
    half = np.array(size) / 2
    ticks = (np.arange(per_side) + 0.5) / per_side * 2 - 1
    points, normals, areas = [], [], []
    for axis, sign in ((2, 1), (0, 1), (0, -1), (1, 1), (1, -1)):
        u, v = [i for i in range(3) if i != axis]
        a, b = (g.ravel() for g in np.meshgrid(ticks, ticks))
        p, n = np.zeros((a.size, 3)), np.zeros(3)
        p[:, axis], p[:, u], p[:, v] = sign * half[axis], a * half[u], b * half[v]
        p[:, 2] += half[2]
        n[axis] = sign
        points.append(p)
        normals.append(np.tile(n, (a.size, 1)))
        areas.append(np.full(a.size, 4 * half[u] * half[v] / a.size))
    return np.concatenate(points), np.concatenate(normals), np.concatenate(areas)


def cup_table(cups: list[Cup]) -> np.ndarray:
    """Cups as an array [cup, (x, y, radius, height)]."""
    return np.array([[c.x, c.y, c.radius, c.height] for c in cups]).reshape(-1, 4)


def blocked_by(points: np.ndarray, cups: np.ndarray, eye=CAMERA_EYE) -> np.ndarray:
    """Boolean array [pose, point, cup]: does the cup cut the straight line from each point to the camera?

    `cups` is [cup, 4], or [pose, cup, 4] when every pose comes with its own guess of the cups.
    """
    ray = np.asarray(eye, float) - points
    a = (ray[..., :2] ** 2).sum(-1)
    out = np.zeros((*points.shape[:-1], cups.shape[-2]), bool)
    for i in range(cups.shape[-2]):
        cup = np.broadcast_to(cups[..., i, :], (len(points), 4))[:, None]
        # Part of the segment (0 = point, 1 = camera) that lies inside the endless vertical cylinder ...
        offset = points[..., :2] - cup[..., :2]
        b = (offset * ray[..., :2]).sum(-1)
        disc = b**2 - a * ((offset**2).sum(-1) - cup[..., 2] ** 2)
        root = np.sqrt(np.maximum(disc, 0))
        enter, leave = np.maximum((-b - root) / a, 0), np.minimum((-b + root) / a, 1)
        # ... and below the rim. Every ray rises towards the camera, so the lowest point is where it enters.
        out[..., i] = (disc > 0) & (enter < leave) & (points[..., 2] + enter * ray[..., 2] < cup[..., 3])
    return out


class Visibility:
    """Visible share of the target for many candidate poses and any subset of the cups."""

    def __init__(
        self, poses: np.ndarray, cups: list[Cup] | np.ndarray, target: str = "mouse", per_side: int = 5
    ):
        local, normals, areas = surface_samples(OBJECTS[target].size, per_side)
        c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
        rot = np.zeros((len(poses), 3, 3))
        rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = c, -s, s, c, 1
        points = np.einsum("nij,kj->nki", rot, local)
        points[..., :2] += poses[:, None, :2]
        normals = np.einsum("nij,kj->nki", rot, normals)
        ray = np.asarray(CAMERA_EYE) - points
        distance = np.linalg.norm(ray, axis=-1)
        # Apparent size of each surface patch in the image.
        weight = areas * np.maximum(0, (normals * ray).sum(-1)) / distance**3
        self.weight = weight / weight.sum(axis=1, keepdims=True)
        self.blocked = blocked_by(points, cup_table(cups) if isinstance(cups, list) else cups)

    def fraction(self, present: np.ndarray) -> np.ndarray:
        """Visible share per pose when only the cups flagged in `present` are on the table."""
        return (self.weight * ~self.blocked[..., np.asarray(present, bool)].any(axis=-1)).sum(axis=1)


def overlaps_cup(poses: np.ndarray, cups, target: str = "mouse", gap: float = 0.008) -> np.ndarray:
    """Which poses would put the target inside, or closer than `gap` to, a cup. `cups` as in `Visibility`."""
    cups = cup_table(cups) if isinstance(cups, list) else cups
    half = np.array(OBJECTS[target].size[:2]) / 2
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    hit = np.zeros(len(poses), bool)
    for i in range(cups.shape[-2]):
        cup = np.broadcast_to(cups[..., i, :], (len(poses), 4))
        dx, dy = cup[:, 0] - poses[:, 0], cup[:, 1] - poses[:, 1]
        local = np.abs(np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1))
        hit |= np.linalg.norm(np.maximum(local - half, 0), axis=1) < cup[:, 2] + gap
    return hit
