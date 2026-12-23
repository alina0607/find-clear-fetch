"""Search policies on the simulated arm, all on the same random tables.

Seeds start at 4000 because lower ones were used during development.

Usage: python scripts/evaluate_search_arm.py --scenes 100
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from find_clear_fetch.sim.search_task import run_search

POLICIES = ("frontmost", "belief", "learned")
FIRST_SEED = 4000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--strict", action="store_true", help="nothing of the target shows at the start")
    args = parser.parse_args()

    seeds = range(FIRST_SEED, FIRST_SEED + args.scenes)
    jobs = [(seed, p, None, args.strict) for seed in seeds for p in POLICIES]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_search, *zip(*jobs, strict=True)))

    report = {"scenes": args.scenes, "first_seed": FIRST_SEED, "policies": {}}
    for policy in POLICIES:
        rows = [r for r in results if r.policy == policy]
        good = [r for r in rows if r.ok]
        report["policies"][policy] = summary = {
            "success": len(good),
            "failures": dict(Counter(r.note.split(":")[0] for r in rows if not r.ok)),
            "failed_seeds": [r.seed for r in rows if not r.ok],
            "mean_moves_to_find": round(float(np.mean([r.moves for r in rows])), 2),
            "mean_extra_moves": round(float(np.mean([r.extra_moves for r in rows])), 2),
            "median_seconds": round(float(np.median([r.seconds for r in good])), 1),
            "mean_seconds": round(float(np.mean([r.seconds for r in good])), 1),
            "scenes_with_toppled_cup": sum(r.toppled > 0 for r in rows),
        }
        print(policy, summary)
    Path("results").mkdir(exist_ok=True)
    Path("results/search_arm.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
