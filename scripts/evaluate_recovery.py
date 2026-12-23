"""Does the agent notice and repair failures? Same tables and faults, with and without its checks.

Every run uses only the camera and the gripper angle. Success is judged from outside, by the simulator.
Seeds start at 8000 because lower ones were used during development.

Usage: python scripts/evaluate_recovery.py --scenes 50
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from find_clear_fetch.sim.agent_task import FAULTS, run_agent

FIRST_SEED = 8000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=50)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    seeds = range(FIRST_SEED, FIRST_SEED + args.scenes)
    jobs = [(seed, fault, recover) for fault in FAULTS for recover in (True, False) for seed in seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        outcomes = list(pool.map(run_agent, *zip(*jobs, strict=True)))

    report = {"scenes": args.scenes, "first_seed": FIRST_SEED, "faults": {}}
    for fault in FAULTS:
        for recover in (True, False):
            rows = [o for o in outcomes if o.fault == fault and o.recover == recover]
            summary = {
                "delivered": sum(o.ok for o in rows),
                "claimed_but_not_delivered": sum(o.claimed and not o.ok for o in rows),
                "recoveries": sum(o.recoveries for o in rows),
                "mean_seconds": round(float(np.mean([o.seconds for o in rows])), 1),
                "scenes_with_toppled_cup": int(sum(o.toppled > 0 for o in rows)),
                "failures": dict(Counter(f"{o.seed}: {o.reason}" for o in rows if not o.ok)),
            }
            name = "with checks" if recover else "without checks"
            report["faults"].setdefault(fault, {})[name] = summary
            print(fault, name, summary)
    Path("results").mkdir(exist_ok=True)
    Path("results/recovery.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
