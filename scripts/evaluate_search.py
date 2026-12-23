"""How many cups does each policy move before the target is recognisable? No arm involved.

Every policy sees the same scenes and the same wrongly measured cups. `--learned` adds the trained network,
which gets a rendered picture with random colours and light.

Usage: python scripts/evaluate_search.py --scenes 500 --learned
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from find_clear_fetch.search.clutter import misjudge, random_clutter
from find_clear_fetch.search.policies import POLICIES, fewest_moves, moves_until_found

ERRORS_MM = (0, 10, 20, 30)
SUITES = {"almost hidden": False, "fully hidden": True}
_renderer = None


def learned_moves(clutter, believed, seed: int) -> int:
    import torch

    from find_clear_fetch.learning.data import parked
    from find_clear_fetch.learning.policy import Learned
    from find_clear_fetch.learning.render import TableRenderer

    global _renderer
    torch.set_num_threads(1)
    _renderer = _renderer or TableRenderer()
    n = len(clutter.cups)

    def take_picture(present):
        look = np.random.default_rng(seed + 30_000)  # same colours, light and camera for the whole scene
        cups = parked(clutter.cups, [i for i in range(n) if i not in present], np.random.default_rng(seed))
        return _renderer.render(cups, clutter.target, look)

    return moves_until_found(clutter, Learned(believed), take_picture)


def run(job: tuple[bool, int, int, bool]) -> dict[str, int]:
    strict, error_mm, seed, learned = job
    clutter = random_clutter(seed, strict)
    sigma = error_mm / 1000
    believed = misjudge(clutter.cups, sigma, np.random.default_rng(seed + 7_000_000))
    row = {name: moves_until_found(clutter, make(believed, seed, sigma)) for name, make in POLICIES.items()}
    if learned:
        row["learned"] = learned_moves(clutter, believed, seed)
    return row | {"knows the answer": fewest_moves(clutter), "cups": len(clutter.cups)}


def interval(values: np.ndarray) -> list[float]:
    """95% bootstrap interval of the mean."""
    rng = np.random.default_rng(0)
    means = rng.choice(values, (2000, len(values))).mean(axis=1)
    return [round(float(v), 2) for v in np.percentile(means, [2.5, 97.5])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=500)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--learned", action="store_true")
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()

    seeds = range(args.first_seed, args.first_seed + args.scenes)
    groups = list(product(SUITES, ERRORS_MM))
    jobs = [(SUITES[suite], error, s, args.learned) for suite, error in groups for s in seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, jobs, chunksize=10))

    report = {"scenes": args.scenes, "first_seed": args.first_seed, "suites": {}}
    for k, (suite, error) in enumerate(groups):
        part = rows[k * args.scenes : (k + 1) * args.scenes]
        table = {name: np.array([r[name] for r in part]) for name in part[0] if name != "cups"}
        summary = {
            name: {
                "mean_moves": round(float(m.mean()), 3),
                "ci95": interval(m),
                "first_try": round(float((m == 1).mean()), 3),
            }
            for name, m in table.items()
        }
        print(f"\n{suite}, cup positions off by {error} mm")
        for name, r in summary.items():
            print(f"  {name:17s} {r['mean_moves']:.2f} {r['ci95']}  first try {r['first_try']:.0%}")
        if args.learned:
            saved = table["belief"] - table["learned"]
            difference = {"mean": round(float(saved.mean()), 3), "ci95": interval(saved)}
            summary["learned_saves_vs_belief"] = difference
            print("  learned saves vs belief:", difference)
        report["suites"].setdefault(suite, {})[error] = summary
    Path("results").mkdir(exist_ok=True)
    Path("results/search.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
