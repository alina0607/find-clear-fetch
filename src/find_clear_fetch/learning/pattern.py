"""Learn from finished examples where the next snacks of a pattern belong.

The idea is that of TarGF (Wu et al., NeurIPS 2022) and StructDiffusion (Liu et al., RSS 2023): a network
learns to pull disturbed examples back into shape. Followed from pure noise, this pull lays out a new pattern
for any number of snacks. Snacks that already lie on the table are given to the network as they are, so the
rest of the pattern adapts to them. Written from the papers; no code was taken from either project.

Positions are in units of `UNIT` around the centre of the pattern, x to the right and y up.
"""

from functools import cache
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

UNIT = 0.1  # metres
KINDS = ("circle", "heart", "square", "triangle", "smile")
COUNTS = range(8, 17)
FEWEST = {"smile": 11}
ROOM = 0.022  # metres between the middles of two snacks, the least the fingers need
TOLERATED = 0.008  # metres, root mean square, by which a good pattern may be off
SPREAD = 0.45  # typical size of a pattern in units
WILDEST, CALMEST = 3.0, 0.01  # noise in units


def along(corners: np.ndarray, n: int, start: float = 0.0) -> np.ndarray:
    """`n` points at even distances along a closed line."""
    closed = np.vstack([corners, corners[:1]])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    at = (np.arange(n) / n + start) % 1 * way[-1]
    return np.column_stack([np.interp(at, way, closed[:, i]) for i in range(2)])


def ideal(kind: str, n: int, start: float | None = None) -> np.ndarray:
    """The pattern by formula, about 0.15 m wide. `start` slides the snacks along the line, in snacks.

    Without it they start at a corner, unless two of them would then lie too close together.
    """
    start = (roomy_start(kind, n) if start is None else start) / n
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    ring = np.column_stack([np.cos(t), np.sin(t)])
    if kind == "circle":
        return along(0.72 * ring, n, start)
    if kind == "heart":
        y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        points = along(np.column_stack([16 * np.sin(t) ** 3, y + 2.5]) / 21, n, 0.5 + start)
    elif kind == "square":
        points = along(0.62 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]), n, start)
    elif kind == "triangle":
        points = along(0.97 * np.array([[0, 1], [-0.95, -0.65], [0.95, -0.65]]), n, start)
    elif kind == "smile":
        mouth = np.array([[-0.32, -0.2], [0.0, -0.36], [0.32, -0.2]])
        points = np.vstack(
            [along(0.78 * ring, n - 5, start * n / (n - 5)), [[-0.28, 0.25], [0.28, 0.25]], mouth]
        )
    else:
        raise ValueError(f"unknown pattern {kind!r}")
    return points - points.mean(axis=0)


@cache
def roomy_start(kind: str, n: int) -> float:
    gaps = {s: smallest_gap(ideal(kind, n, s)) for s in (np.arange(8) / 8).tolist()}
    return next((s for s, gap in gaps.items() if gap > ROOM + 0.004), max(gaps, key=gaps.get))


def counts(kind: str) -> list[int]:
    """How many snacks the pattern can have without two of them lying too close for the fingers."""
    return [n for n in COUNTS if n >= FEWEST.get(kind, 0) and smallest_gap(ideal(kind, n)) >= ROOM - 0.001]


def example(rng: np.random.Generator, kind: str, n: int, shake: float = 0.02) -> np.ndarray:
    """A pattern as a person might lay it: a little turned, larger or smaller, and not quite exact."""
    a, size = rng.normal(0, 0.06), rng.uniform(0.92, 1.05)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    points = size * ideal(kind, n, rng.random() if kind == "circle" else None) @ turn.T
    return points + rng.normal(0, 0.05, 2) + rng.normal(0, shake, points.shape)


class PatternNet(nn.Module):
    """Says where disturbed snacks belong. The order of the snacks makes no difference."""

    def __init__(self, width: int = 96, layers: int = 4):
        super().__init__()
        self.width, self.layers = width, layers
        self.point = nn.Linear(2 + 2 * 2 * 6 + 1, width)
        self.kind = nn.Embedding(len(KINDS), width)
        self.noise = nn.Sequential(nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width))
        self.count = nn.Linear(1, width)
        block = nn.TransformerEncoderLayer(
            width, 4, 2 * width, 0.0, "gelu", batch_first=True, norm_first=True
        )
        self.talk = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, seen, noise, kind, lying, there):
        """`seen` [B, N, 2] positions, `lying` which of them are on the table, `there` which exist at all."""
        level = torch.where(lying, 0.0, noise[:, None])[..., None]
        shrink = 1 / (level**2 + SPREAD**2).sqrt()
        x = seen * shrink
        waves = (x[..., None] * 2.0 ** torch.arange(6)).flatten(-2)
        inputs = torch.cat([x, waves.sin(), waves.cos(), lying[..., None].float()], -1)
        slow = noise.log()[:, None] / 4 * 2.0 ** torch.arange(8)
        many = there.sum(1, keepdim=True) / 12 - 1
        about = self.noise(torch.cat([slow.sin(), slow.cos()], -1)) + self.kind(kind) + self.count(many)
        hidden = self.talk(self.point(inputs) + about[:, None], src_key_padding_mask=~there)
        # The mixture of input and correction follows Karras et al., 2022.
        return SPREAD**2 * shrink**2 * seen + level * SPREAD * shrink * self.out(hidden)


def loss(net: PatternNet, clean, kind, there, rng: torch.Generator) -> torch.Tensor:
    """How far the net is from putting disturbed examples right. Some snacks are laid already, imprecisely."""
    noise = (torch.randn(len(clean), generator=rng) * 1.3 - 1.2).exp().clamp(CALMEST, WILDEST)
    share = torch.rand(len(clean), 1, generator=rng) * (torch.rand(len(clean), 1, generator=rng) < 0.7)
    lying = (torch.rand(clean.shape[:2], generator=rng) < share) & there
    slip = 0.08 * torch.rand(len(clean), 1, 1, generator=rng)
    level = torch.where(lying[..., None], slip, noise[:, None, None])
    guess = net(clean + level * torch.randn(clean.shape, generator=rng), noise, kind, lying, there)
    weight = (noise**2 + SPREAD**2) / (noise * SPREAD) ** 2
    wrong = ((guess - clean) ** 2).sum(-1) * (there & ~lying) * weight[:, None]
    return wrong.sum() / (there & ~lying).sum().clamp(min=1)


class PatternPlanner:
    """Lays out a pattern with the learned network."""

    def __init__(self, net: PatternNet):
        self.net = net.eval()

    @classmethod
    def load(cls, path: Path) -> "PatternPlanner":
        net = PatternNet()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return cls(net)

    @torch.no_grad()
    def __call__(self, kind: str, n: int, lying: np.ndarray, seed: int = 0, tries: int = 16, steps: int = 24):
        """Places [n - len(lying), 2] for the snacks still to be laid, around those that lie there already."""
        k = len(lying)
        if k >= n:
            return np.zeros((0, 2))
        rng = torch.Generator().manual_seed(seed)
        fixed = torch.as_tensor(np.asarray(lying), dtype=torch.float32).reshape(1, k, 2).expand(tries, k, 2)
        flags = (torch.arange(n) < k).expand(tries, n)
        there, kinds = torch.ones(tries, n, dtype=torch.bool), torch.full((tries,), KINDS.index(kind))
        power = torch.linspace(WILDEST ** (1 / 5), CALMEST ** (1 / 5), steps) ** 5
        x = torch.cat([fixed, power[0] * torch.randn(tries, n - k, 2, generator=rng)], 1)
        for now, after in zip(power, [*power[1:], torch.tensor(0.0)], strict=True):
            belongs = self.net(x, now.expand(tries), kinds, flags, there)
            x = torch.where(flags[..., None], x, belongs + (x - belongs) * after / now)
        layouts, pull = x.numpy().astype(float), self._pull(x, kinds, flags, there, rng)
        crowded = smallest_gaps(layouts, k) < ROOM / UNIT
        return layouts[np.where(crowded, np.inf, pull).argmin() if not crowded.all() else pull.argmin(), k:]

    def _pull(self, x, kinds, flags, there, rng) -> np.ndarray:
        """How strongly the network still wants to change each layout; odd ones are pulled most."""
        total = torch.zeros(len(x))
        for noise in (0.05, 0.05, 0.1, 0.1, 0.2, 0.2):
            shaken = x + noise * torch.randn(1, x.shape[1], 2, generator=rng)
            level = torch.full((len(x),), noise)
            belongs = self.net(torch.where(flags[..., None], x, shaken), level, kinds, flags, there)
            total += (((belongs - x) ** 2).sum(-1) * ~flags).sum(1) / noise**2
        return total.numpy()


def smallest_gaps(layouts: np.ndarray, k: int) -> np.ndarray:
    """For every layout the smallest distance of a new snack to any other; the first `k` lie there already."""
    gaps = np.linalg.norm(layouts[:, k:, None] - layouts[:, None], axis=-1)
    m = layouts.shape[1]
    gaps[:, np.arange(m - k), np.arange(k, m)] = np.inf
    return gaps.min(axis=(1, 2))


def fit(shape: np.ndarray, points: np.ndarray, rounds: int = 12) -> tuple[np.ndarray, np.ndarray, float]:
    """Turns, moves and slightly scales `shape` so that `points` lie on it.

    Returns the fitted shape, which of its places every point takes, and the root mean square distance.
    """
    placed = shape + (points.mean(axis=0) - shape.mean(axis=0) if len(points) == len(shape) else 0)
    for _ in range(rounds):
        cost = np.linalg.norm(points[:, None] - placed[None], axis=-1) ** 2
        _, takes = linear_sum_assignment(cost)
        if len(points) < 2:
            placed = placed + points.mean(axis=0) - placed[takes].mean(axis=0) if len(points) else placed
            break
        a, b = shape[takes], points
        ma, mb = a.mean(axis=0), b.mean(axis=0)
        u, s, vt = np.linalg.svd((b - mb).T @ (a - ma))
        flip = np.array([1, np.sign(np.linalg.det(u @ vt))])
        size = np.clip((s * flip).sum() / ((a - ma) ** 2).sum(), 0.85, 1.12)
        placed = size * (shape - ma) @ (u * flip @ vt).T + mb
    cost = np.linalg.norm(points[:, None] - placed[None], axis=-1)
    _, takes = linear_sum_assignment(cost**2)
    distance = cost[np.arange(len(points)), takes]
    return placed, takes, float(np.sqrt((distance**2).mean())) if len(points) else 0.0


def by_formula(kind: str, n: int, lying: np.ndarray) -> np.ndarray:
    """For comparison: knows the formula of every pattern and fits it to the snacks that lie there."""
    shapes = [ideal(kind, n)] + [ideal(kind, n, s) for s in np.arange(16) / 16]
    shapes = [s for s in shapes if smallest_gap(s) > ROOM + 0.004] or shapes[:1]
    placed, takes, _ = min((fit(s, lying) for s in shapes), key=lambda f: f[2])
    return np.delete(placed, takes, axis=0)


def by_example(examples: list[np.ndarray], n: int, lying: np.ndarray) -> np.ndarray:
    """For comparison: copies the example that suits the snacks lying there best, without any learning.

    Knows no more than the network. If no example has `n` snacks, one with a few more is used and thinned out.
    """
    size = min((len(e) for e in examples if len(e) >= n), default=None)
    if size is None:
        raise ValueError(f"no example has {n} snacks")
    placed, takes, _ = min((fit(e, lying) for e in examples if len(e) == size), key=lambda f: f[2])
    rest = np.delete(placed, takes, axis=0)
    while len(rest) > n - len(lying):
        everything = np.vstack([rest, lying])
        gaps = np.linalg.norm(rest[:, None] - everything[None], axis=-1)
        gaps[np.arange(len(rest)), np.arange(len(rest))] = np.inf
        rest = np.delete(rest, gaps.min(axis=1).argmin(), axis=0)
    return rest


def error(kind: str, points: np.ndarray) -> float:
    """Distance (metres, root mean square) of a finished pattern from the closest perfect one.

    Every even way of laying the snacks along the line counts as perfect.
    """
    return UNIT * min(fit(ideal(kind, len(points), s), points)[2] for s in np.arange(24) / 24)


def misfit(kind: str, count: int, lying: np.ndarray) -> int | None:
    """The snack that spoils the pattern most, or None if nothing has to be laid again.

    Two snacks nearly touch, there are too many, or all are there and the shape is off.
    """
    suspects = range(len(lying))
    if len(lying) > 1 and smallest_gap(lying) < ROOM - 0.004:
        gaps = np.linalg.norm(lying[:, None] - lying[None], axis=-1) + 9 * np.eye(len(lying))
        suspects = np.unravel_index(gaps.argmin(), gaps.shape)
    elif len(lying) < count or (len(lying) == count and error(kind, lying) < TOLERATED):
        return None
    if len(lying) > count + 1:
        middle = np.median(lying, axis=0)
        return int(max(suspects, key=lambda i: np.linalg.norm(lying[i] - middle)))
    shapes = [ideal(kind, count, s) for s in np.arange(8) / 8]

    def error_without(i: int) -> float:
        rest = np.delete(lying, i, axis=0)
        return min(fit(shape, rest)[2] for shape in shapes)

    return int(min(suspects, key=error_without))


def smallest_gap(points: np.ndarray) -> float:
    """Metres between the two closest snacks."""
    gaps = np.linalg.norm(points[:, None] - points[None], axis=-1)
    return float(UNIT * gaps[np.triu_indices(len(points), 1)].min())
