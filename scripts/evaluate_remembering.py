"""Does remembering where an object was speed up the search on the arm?

The robot saw the target before cups were put in front of it. In half of the runs somebody also moved it
afterwards, so the memory is wrong. Seeds start at 9000 because lower ones were used during development.

Usage: python scripts/evaluate_remembering.py --scenes 60
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from find_clear_fetch.sim.agent_task import AgentTask
from find_clear_fetch.sim.desk import random_desk

FIRST_SEED = 9000


def run(job: tuple[int, bool, bool]):
    seed, moved, remember = job
    desk = random_desk(seed, moved)
    spot = (desk.earlier.x, desk.earlier.y) if remember else None
    return AgentTask(seed, desk=desk, remembered=spot).run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=60)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    seeds = range(FIRST_SEED, FIRST_SEED + args.scenes)
    groups = [(moved, remember) for moved in (False, True) for remember in (False, True)]
    with ProcessPoolExecutor(args.workers) as pool:
        outcomes = list(pool.map(run, [(s, *g) for g in groups for s in seeds]))
    report = {"scenes": args.scenes, "first_seed": FIRST_SEED}
    for k, (moved, remember) in enumerate(groups):
        rows = outcomes[k * args.scenes : (k + 1) * args.scenes]
        name = ("moved since" if moved else "still there") + (", with memory" if remember else ", no memory")
        report[name] = {
            "delivered": sum(o.ok for o in rows),
            "claimed_but_not_delivered": sum(o.claimed and not o.ok for o in rows),
            "mean_cups_moved": round(float(np.mean([o.moves for o in rows])), 2),
            "mean_seconds": round(float(np.mean([o.seconds for o in rows])), 1),
        }
        print(name, report[name])
    Path("results/remembering.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
