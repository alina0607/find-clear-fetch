"""How many cups does each policy move before the target is recognisable? Geometry only, no arm.

Usage: python scripts/evaluate_search.py --scenes 1000
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from find_clear_fetch.search.clutter import random_clutter
from find_clear_fetch.search.policies import POLICIES, fewest_moves, moves_until_found


def run(seed: int) -> dict[str, int]:
    clutter = random_clutter(seed)
    moves = {name: moves_until_found(clutter, make(clutter.cups, seed)) for name, make in POLICIES.items()}
    return {**moves, "knows the answer": fewest_moves(clutter), "cups": len(clutter.cups)}


def interval(values: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval of the mean."""
    rng = np.random.default_rng(0)
    means = rng.choice(values, (2000, len(values))).mean(axis=1)
    return tuple(round(float(v), 2) for v in np.percentile(means, [2.5, 97.5]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, range(args.scenes), chunksize=10))
    table = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    cups = table.pop("cups")
    report = {"scenes": args.scenes, "mean_cups": float(cups.mean()), "policies": {}}
    for name, moves in table.items():
        report["policies"][name] = {
            "mean_moves": round(float(moves.mean()), 3),
            "ci95": interval(moves),
            "found_on_first_move": round(float((moves == 1).mean()), 3),
            "mean_moves_by_cups": {int(n): round(float(moves[cups == n].mean()), 2) for n in np.unique(cups)},
        }
        r = report["policies"][name]
        print(
            f"{name:17s} {r['mean_moves']:.2f} moves {r['ci95']}  first try {r['found_on_first_move']:.0%}"
            f"  by cups {r['mean_moves_by_cups']}"
        )
    for rule in ("nearest", "frontmost"):
        saved = table[rule] - table["belief"]
        report[f"belief_saves_vs_{rule}"] = {"mean": round(float(saved.mean()), 3), "ci95": interval(saved)}
        print(f"belief saves vs {rule}:", report[f"belief_saves_vs_{rule}"])
    Path("results").mkdir(exist_ok=True)
    Path("results/search.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
