"""Errors of a prediction, and how sure they are.

Records that follow each other are alike, and so are windows of one run. So the 95% intervals come from a
bootstrap in two stages: runs are drawn with replacement, and then windows from each of them.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .replay import Batch

DRAWS = 1000


@dataclass(frozen=True)
class Errors:
    """Predicted minus measured, one row per record."""

    joints: np.ndarray  # degrees
    tip: np.ndarray  # millimetres
    span: np.ndarray  # degrees that each joint moved over in all these records

    @classmethod
    def of(cls, batch: Batch, predicted: np.ndarray) -> "Errors":
        tip = np.linalg.norm(batch.body.fingertip(predicted) - batch.real_tip, axis=1)
        return cls(np.degrees(predicted - batch.real), 1000 * tip, np.degrees(np.ptp(batch.real, axis=0)))

    def summary(self, rows: np.ndarray | slice = slice(None)) -> dict[str, np.ndarray]:
        e, tip = self.joints[rows], self.tip[rows]
        rms = np.sqrt((e**2).mean(0))
        return {
            "joint_mae_deg": np.abs(e).mean(0),
            "joint_rmse_deg": rms,
            "joint_p95_deg": np.percentile(np.abs(e), 95, axis=0),
            "joint_bias_deg": e.mean(0),
            "mae_deg": np.abs(e).mean(),
            "rmse_deg": np.sqrt((e**2).mean()),
            "rmse_percent_of_span": (100 * rms / self.span).mean(),
            "tip_median_mm": np.median(tip),
            "tip_p90_mm": np.percentile(tip, 90),
        }


class Draws:
    """The same random choices of runs and windows for everything that is compared."""

    def __init__(self, batch: Batch, draws: int = DRAWS, seed: int = 0):
        self.batch, self.draws, self.seed = batch, draws, seed

    @cached_property
    def rows(self) -> list[np.ndarray]:
        rng, runs = np.random.default_rng(self.seed), {}
        for i, w in enumerate(self.batch.windows):
            runs.setdefault(w.run.name, []).append(np.flatnonzero(self.batch.window == i))
        names = list(runs)
        return [
            np.concatenate(
                [
                    runs[n][k]
                    for n in rng.choice(names, len(names))
                    for k in rng.integers(len(runs[n]), size=len(runs[n]))
                ]
            )
            for _ in range(self.draws)
        ]

    def judge(self, errors: Errors) -> dict[str, dict]:
        """Each number with its 95% interval."""
        value, drawn = errors.summary(), [errors.summary(r) for r in self.rows]
        out = {}
        for k, v in value.items():
            low, high = np.percentile([d[k] for d in drawn], [2.5, 97.5], axis=0)
            out[k] = {"value": _plain(v), "low": _plain(low), "high": _plain(high)}
        return out

    def less(self, errors: Errors, than: Errors, key: str = "mae_deg") -> dict[str, float]:
        """By how many percent the error is smaller. Both are judged on the same draws."""
        drawn = [100 * (1 - errors.summary(r)[key] / than.summary(r)[key]) for r in self.rows]
        low, high = np.percentile(drawn, [2.5, 97.5])
        value = 100 * (1 - errors.summary()[key] / than.summary()[key])
        return {"value": _plain(value), "low": _plain(low), "high": _plain(high)}


def told_apart(batch: Batch, p, controllers: list[str]) -> dict[str, dict[str, int]]:
    """For each window, the version of the correction that explains it best. {true: {guessed: windows}}"""
    off = []
    for name in controllers:
        error = np.abs(batch.predict(p, name) - batch.real).mean(1)
        off.append(np.bincount(batch.window, error) / np.bincount(batch.window))
    counts = {}
    for w, best in zip(batch.windows, np.argmin(off, axis=0), strict=True):
        row = counts.setdefault(w.run.controller, dict.fromkeys(controllers, 0))
        row[controllers[best]] += 1
    return counts


def _plain(v):
    return np.round(v, 3).tolist()
