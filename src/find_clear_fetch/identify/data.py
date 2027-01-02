"""Recordings of the real arm, and how they are divided into fitting and testing.

A folder holds one CSV file per run and a `manifest.json` that says how each run was made. Angles in the files
are degrees in the convention of the MuJoCo model. `goal` is what the program asked for, `real` what the
motors measured, and `sent` what really went to the motors, where that was recorded.
"""

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from find_clear_fetch.robot import JOINTS

LENGTH = 30.0  # seconds per window
WARM_UP = 5.0  # seconds at its start that are not judged: what happened before the window is not known
LONGEST_GAP = 1.0  # seconds without a record
LONGEST_REST = 12.0  # seconds without a new goal; the motors may have been off
USUAL_GAIN = 16
IN_HAND = (0.0, 0.0, -0.06)  # metres in the gripper's frame where a payload hangs


@dataclass(frozen=True)
class Run:
    name: str
    split: str  # "fit" or "test"
    controller: str  # the program's own correction, see `replay.CONTROLLERS`
    time: np.ndarray
    goal: np.ndarray  # radians, as all angles in the program
    real: np.ndarray
    sent: np.ndarray | None = None
    period: float = 0.02 / 0.6  # seconds between two commands
    gain: int = USUAL_GAIN  # the motors' P coefficient
    payload: float = 0.0  # kg
    payload_at: tuple[float, float, float] = IN_HAND
    group: str = ""  # runs that are reported together


@dataclass(frozen=True)
class Window:
    run: Run = field(repr=False)
    time: np.ndarray
    goal: np.ndarray
    real: np.ndarray
    sent: np.ndarray | None

    @property
    def judged(self) -> np.ndarray:
        return self.time >= self.time[0] + WARM_UP


def columns(kind: str) -> list[str]:
    return [f"{kind}_{j}" for j in JOINTS]


def write_run(path: Path, time: np.ndarray, **angles: np.ndarray) -> None:
    """`angles`: goal, real and perhaps sent, in radians."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["time", *(c for kind in angles for c in columns(kind))])
        degrees = np.hstack([np.degrees(a) for a in angles.values()])
        for t, row in zip(time, degrees, strict=True):
            table.writerow([f"{t:.3f}", *(f"{v:.2f}".rstrip("0").rstrip(".") for v in row)])


def read_runs(folder: Path) -> list[Run]:
    runs = []
    for about in json.loads((folder / "manifest.json").read_text())["runs"]:
        with (folder / f"{about['name']}.csv").open() as f:
            rows = list(csv.DictReader(f))
        angles = {
            kind: np.radians([[float(r[c]) for c in columns(kind)] for r in rows])
            for kind in ("goal", "real", "sent")
            if rows and f"{kind}_{JOINTS[0]}" in rows[0]
        }
        if angles:
            runs.append(Run(time=np.array([float(r["time"]) for r in rows]), **angles, **about))
    return runs


def windows(run: Run) -> Iterator[Window]:
    """Pieces of equal length, without those where the arm took a break or the connection was lost."""
    new = np.r_[True, np.diff(run.time) > 1e-3]
    t, goal, real = run.time[new], run.goal[new], run.real[new]
    sent = None if run.sent is None else run.sent[new]
    for start in np.arange(t[0], t[-1] - LENGTH + 0.5, LENGTH):
        part = (t >= start) & (t < start + LENGTH)
        if part.sum() < 2 or np.diff(t[part]).max() > LONGEST_GAP:
            continue
        if _longest_rest(t[part], goal[part]) > LONGEST_REST:
            continue
        yield Window(run, t[part], goal[part], real[part], None if sent is None else sent[part])


def _longest_rest(time: np.ndarray, goal: np.ndarray) -> float:
    moves = np.flatnonzero(np.abs(np.diff(goal, axis=0)).max(axis=1) > 1e-4)
    return float(np.diff(np.r_[time[0], time[moves + 1], time[-1]]).max())
