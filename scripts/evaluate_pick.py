"""Compare the learned picking policy with the hand-written rule on the same attempts, none used for training.

Usage: python scripts/evaluate_pick.py --attempts 400
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np
import torch

from find_clear_fetch.learning.pick_env import STEP, Difficulty, PickEnv, Rule
from find_clear_fetch.learning.pick_net import Learned

USUAL = Difficulty()
CASES = {
    "as measured on the real arm": USUAL,
    "twice the error": Difficulty(2 * USUAL.near, 2 * USUAL.askew, 2 * USUAL.table),
    "no error": Difficulty(0, 0, 0),
}


def run(job: tuple[str, str, int, int]) -> list[dict]:
    """Every attempt has its own seed, so both policies meet exactly the same scenes."""
    case, who, first, count = job
    mujoco.set_mju_user_warning(lambda text: None)
    torch.set_num_threads(1)
    env, results = PickEnv(0, CASES[case]), []
    policy = Rule() if who == "rule" else Learned.load(Path(who))
    for seed in range(first, first + count):
        env.rng = np.random.default_rng(seed)
        seen, done = env.reset(), False
        policy.reset()
        while not done:
            seen, _, done, info = env.step(policy(seen))
        results.append({"seed": seed, "seconds": env.time * STEP, "broken": False, "pushed": 0.0, **info})
    return results


def interval(hits: int, n: int) -> tuple[float, float]:
    """95% Wilson interval."""
    p, z = hits / n, 1.96
    middle, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attempts", type=int, default=400)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--net", type=Path, default=Path("models/pick_net.pt"))
    p.add_argument("--cases", nargs="*", default=list(CASES))
    p.add_argument("--out", type=Path, default=Path("results/pick.json"))
    a = p.parse_args()
    size = 20
    jobs = [
        (case, who, a.first_seed + i, min(size, a.attempts - i))
        for case in a.cases
        for who in ("rule", str(a.net))
        for i in range(0, a.attempts, size)
    ]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        parts = pool.map(run, jobs, chunksize=1)
    table = []
    for case in a.cases:
        for who in ("rule", str(a.net)):
            rows = [r for job, part in zip(jobs, parts, strict=True) if job[:2] == (case, who) for r in part]
            hits, n = sum(r["success"] for r in rows), len(rows)
            low, high = interval(hits, n)
            line = {
                "case": case,
                "policy": "rule" if who == "rule" else "learned",
                "attempts": n,
                "success": hits / n,
                "interval": [round(low, 3), round(high, 3)],
                "broken": float(np.mean([r["broken"] for r in rows])),
                "disturbed_neighbours": float(np.mean([r["pushed"] > 0.01 for r in rows])),
                "seconds": float(np.mean([r["seconds"] for r in rows if r["success"]] or [np.nan])),
                "simulation_failed": sum(r["void"] for r in rows),
            }
            table.append(line)
            print(line, flush=True)
    a.out.write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
