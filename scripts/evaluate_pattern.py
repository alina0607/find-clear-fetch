"""Compare three ways of laying out a pattern on the same tasks: learned, copying an example, and by formula.

The learned one and the copying one know only the examples of `train_pattern.py`. The formula version knows
the exact shape and is the mark to reach, not a fair rival.

Usage: python scripts/evaluate_pattern.py --tasks 40
"""

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from find_clear_fetch.learning.pattern import (
    KINDS,
    ROOM,
    PatternPlanner,
    by_example,
    by_formula,
    counts,
    error,
    ideal,
    smallest_gap,
)
from train_pattern import examples

CASES = {  # how much of the pattern lies there already, how imprecisely, and how far one snack was knocked
    "empty table": (0.0, 0.0, 0.0),
    "half laid, 4 mm off": (0.5, 0.04, 0.0),
    "half laid, one knocked 20 mm": (0.5, 0.04, 0.2),
}
TOLERATED = 0.008  # metres
SEED = 8  # with seed 7 it was decided how the planner chooses among its proposals


def task(rng: np.random.Generator, kind: str, n: int, case: str) -> np.ndarray:
    """The snacks that lie on the table already."""
    share, slip, knock = CASES[case]
    lying = ideal(kind, n)[rng.permutation(n)[: round(share * n)]]
    lying = lying + rng.normal(0, slip / np.sqrt(2), lying.shape)
    if knock:
        a = rng.uniform(0, 2 * np.pi)
        lying[0] += knock * np.array([np.cos(a), np.sin(a)])
    return lying


def tasks(shown: list, count: int) -> Iterator[tuple[str, str, int, np.ndarray]]:
    for c, case in enumerate(CASES):
        for k, kind in enumerate(KINDS):
            most = max(len(e) for name, e in shown if name == kind)
            for n in (n for n in counts(kind) if n <= most):
                for i in range(1 if case == "empty table" else count):
                    yield case, kind, n, task(np.random.default_rng([SEED, c, k, n, i]), kind, n, case)


def measure(plan, kind: str, n: int, lying: np.ndarray) -> dict:
    began = time.time()
    result = np.vstack([lying, plan(kind, n, lying)])
    seconds, off, gap = time.time() - began, error(kind, result), smallest_gap(result)
    return {"good": off < TOLERATED and gap > ROOM - 0.004, "error": off, "gap": gap, "seconds": seconds}


def summary(rows: list[dict]) -> dict:
    mean = {k: float(np.mean([r[k] for r in rows])) for k in ("good", "error", "gap", "seconds")}
    return {
        "tasks": len(rows),
        "good": round(mean["good"], 3),
        "error_mm": round(1000 * mean["error"], 2),
        "smallest_gap_mm": round(1000 * mean["gap"], 1),
        "seconds": round(mean["seconds"], 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=int, default=40, help="for every pattern, number of snacks and case")
    p.add_argument("--net", type=Path, default=Path("models/pattern_net.pt"))
    p.add_argument("--out", type=Path, default=Path("results/pattern.json"))
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    shown = examples(400)
    ways = {
        "learned": PatternPlanner.load(a.net),
        "copies an example": lambda kind, n, lying: by_example([e for k, e in shown if k == kind], n, lying),
        "formula": by_formula,
    }
    groups = defaultdict(list)
    for case, kind, n, lying in tasks(shown, a.tasks):
        for way, plan in ways.items():
            groups[case, n % 2 == 0, way].append(measure(plan, kind, n, lying))
    table = []
    for (case, seen_count, way), rows in groups.items():
        about = {"case": case, "number_of_snacks_in_examples": seen_count, "way": way}
        table.append(about | summary(rows))
    for line in sorted(table, key=lambda t: (t["case"], t["number_of_snacks_in_examples"])):
        print(line, flush=True)
    a.out.write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
