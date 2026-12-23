"""Success rate of each skill, and of the full clear-and-fetch sequence, on random placements in simulation.

Usage: python scripts/evaluate_skills.py --trials 100
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import median

from find_clear_fetch.sim.fetch import run_fetch
from find_clear_fetch.sim.trials import grasp_trial, move_aside_trial

SKILLS = {
    "move cup": partial(move_aside_trial, kind="cup"),
    "grasp mouse": partial(grasp_trial, kind="mouse"),
    "grasp remote": partial(grasp_trial, kind="remote"),
    "full fetch": run_fetch,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    report = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for name, trial in SKILLS.items():
            results = list(pool.map(trial, range(args.trials)))
            good = sum(r.ok for r in results)
            failures = Counter(r.note.split(":")[0] for r in results if not r.ok)
            errors = [r.error_mm for r in results if r.ok and getattr(r, "error_mm", 0)]
            report[name] = {
                "trials": args.trials,
                "success": good,
                "failures": dict(failures),
                "median_error_mm": round(median(errors), 1) if errors else None,
                "failed_seeds": [r.seed for r in results if not r.ok],
            }
            if name == "full fetch":
                report[name]["median_visible_before"] = round(median(r.visible_before for r in results), 3)
                report[name]["median_visible_after"] = round(median(r.visible_after for r in results), 3)
            print(f"{name:13s} {good}/{args.trials}  failures: {dict(failures) or 'none'}")
    Path("results").mkdir(exist_ok=True)
    Path("results/skills.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
