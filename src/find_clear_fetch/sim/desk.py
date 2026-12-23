"""A desk with several objects, where cups were put in front of something that used to be in plain sight.

Used to ask whether remembering helps: the robot sees the desk once, the cups arrive, and only then somebody
asks for the hidden object. If it was also moved in the meantime, the memory is out of date.
"""

from dataclasses import dataclass

import numpy as np

from find_clear_fetch.search.clutter import Clutter, possible_poses, random_layout
from find_clear_fetch.search.geometry import Pose

from .scene import OBJECTS, Placement

THINGS = tuple(name for name, kind in OBJECTS.items() if not kind.is_round)


@dataclass(frozen=True)
class Desk:
    target: str
    clutter: Clutter
    earlier: Pose  # where the target lay when the robot last saw it
    others: dict[str, Pose]

    def placements(self) -> dict[str, Placement]:
        out = {"target": _box(self.target, self.clutter.target)}
        out |= {name: _box(name, pose) for name, pose in self.others.items()}
        for i, c in enumerate(self.clutter.cups):
            out[f"cup{i}"] = Placement("cup", c.x, c.y, size=(2 * c.radius, 2 * c.radius, c.height))
        return out


def _box(kind: str, pose: Pose) -> Placement:
    return Placement(kind, pose.x, pose.y, pose.yaw)


def random_desk(seed: int, moved: bool = False, target: str | None = None, others: int = 1) -> Desk:
    """`moved` puts the target somewhere else after the robot saw it."""
    rng = np.random.default_rng(seed + 50_000)
    target = target or str(rng.choice(THINGS))
    while True:
        cups, hidden = random_layout(rng, strict=True, target=target)
        clutter = Clutter(cups, Pose(*map(float, hidden[0])))
        earlier = clutter.target
        if moved:
            poses = possible_poses(rng, 50, cups, target)
            far = poses[np.hypot(poses[:, 0] - earlier.x, poses[:, 1] - earlier.y) > 0.1]
            if not len(far):
                continue
            earlier = Pose(*map(float, far[0]))
        placed, names = {}, [str(n) for n in rng.permutation([t for t in THINGS if t != target])[:others]]
        for name in names:
            for p in possible_poses(rng, 60, cups, name):
                if all(_apart(name, p, k, q) for k, q in [(target, clutter.target), *placed.items()]):
                    placed[name] = Pose(*map(float, p))
                    break
        if len(placed) == others:
            return Desk(target, clutter, earlier, placed)


def _apart(kind_a: str, a, kind_b: str, b: Pose, gap: float = 0.03) -> bool:
    """Whether two boxes keep a finger's width between them, judged by circles along their long axes."""

    def dots(kind, x, y, yaw):
        long, wide, _ = OBJECTS[kind].size
        steps = np.linspace(-1, 1, 5) * (long - wide) / 2
        return np.column_stack([x + steps * np.cos(yaw), y + steps * np.sin(yaw)]), wide / 2

    (p, r), (q, s) = dots(kind_a, *a), dots(kind_b, b.x, b.y, b.yaw)
    return bool(np.linalg.norm(p[:, None] - q[None], axis=-1).min() > r + s + gap)
