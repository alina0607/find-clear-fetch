"""How well the simulated arm copies a simulated person who changes their mind.

Every run has other snacks, another pattern and one of three changes, which comes while the arm is at work.

Usage: python scripts/evaluate_copy.py --runs 24 --out results/copy_person.json
"""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from find_clear_fetch.learning.grasp_score import SCORER, GraspScore
from find_clear_fetch.learning.pick_net import Learned
from find_clear_fetch.perception.hand_camera import HandCamera
from find_clear_fetch.robot.arranger import CENTRE, PATTERN_AREA, within
from find_clear_fetch.robot.copier import YOURS, Copier, differences
from find_clear_fetch.robot.snack_hand import SnackHand, snack_arm
from find_clear_fetch.sim.person import Person
from find_clear_fetch.sim.snack_table import SnackTable, scattered

CHANGES = ("moves one", "takes one away", "changes everything")
SAYS = {"moves one": "You moved", "takes one away": "You took", "changes everything": "You changed the whole"}
APART = 0.034  # metres between the snacks of the person


def pattern(rng: np.random.Generator, count: int, near: np.ndarray) -> np.ndarray:
    """Snacks anywhere on the person's side, away from each other and from `near`."""
    spots: list[np.ndarray] = []
    while len(spots) < count:
        spot = rng.uniform(-0.07, 0.07, 2)
        if all(np.linalg.norm(spot - s) > APART for s in [*spots, *near]):
            spots.append(spot)
    return np.array(spots)


def run(seed: int) -> dict:
    rng, change = np.random.default_rng(1000 + seed), CHANGES[seed % len(CHANGES)]
    count, camera, middle = int(rng.integers(4, 8)), HandCamera.load(), np.array(YOURS)
    away = np.array([0.42, 0.24])
    wanted = pattern(rng, count, np.zeros((0, 2)))
    beside = away + np.column_stack([np.zeros(count), 0.03 * np.arange(count)])
    table = SnackTable(np.vstack([scattered(14, seed), beside]), camera)
    person, said = Person(table, table.names[14:]), []
    person.lay(dict(enumerate(wanted + middle)))
    if change == "moves one":
        moves = {0: pattern(rng, 1, wanted)[0] + middle}
    elif change == "takes one away":
        moves = {0: away}
    else:
        moves = dict(enumerate(pattern(rng, count, np.zeros((0, 2))) + middle))
    when, taken, changed = int(rng.integers(1, count)), 0, False

    def step() -> None:
        nonlocal changed
        if taken >= when and not changed:
            changed = True
            person.lay(moves)
        person.step()

    def watch(report) -> None:
        nonlocal taken
        taken = sum(a.held for a in report.attempts)

    table.robot.on_step = step
    arm = snack_arm(table.robot, camera, [])
    hand = SnackHand(arm, camera, table.look, said.append, scorer=GraspScore.load(SCORER))
    copier = Copier(hand, Learned.load(Path("models/pick_net.pt")), note=said.append)
    copier.on_change = watch
    report = copier.copy()
    spots = table.spots()[:, :2]
    yours = np.array([s for s in spots[14:] if np.abs(s - middle).max() < 0.1]) - middle
    mine = np.array([s for s in spots if within(s, PATTERN_AREA)]).reshape(-1, 2) - CENTRE
    missing, extra = differences(yours, mine)
    off = np.linalg.norm(yours[:, None] - mine[None], axis=2).min(axis=1) if len(mine) else np.ones(1)
    reactions = [s for s in said if s.startswith("You ")][1:]
    return {
        "seed": seed,
        "change": change,
        "snacks": len(yours),
        "right": not len(missing) and not len(extra),
        "noticed": len(reactions) == 1 and reactions[0].startswith(SAYS[change]),
        "reactions": reactions,
        "worst_mm": round(1000 * float(off.max()), 1),
        "seconds": round(report.seconds),
        "reason": report.reason,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs", type=int, default=24)
    p.add_argument("--first", type=int, default=0, help="seed of the first run")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("results/copy_person.json"))
    args = p.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(run, range(args.first, args.first + args.runs), chunksize=1)
    for change in CHANGES:
        some = [r for r in rows if r["change"] == change]
        right, noticed = (sum(r[key] for r in some) for key in ("right", "noticed"))
        print(f"{change}: copy right {right} of {len(some)}, change named right and once {noticed}")
    for r in rows:
        if not (r["right"] and r["noticed"]):
            print(r)
    print("worst place, median:", np.median([r["worst_mm"] for r in rows if r["right"]]), "mm")
    args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
