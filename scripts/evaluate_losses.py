"""What noticing a lost snack at once is worth, on simulated tables where snacks get lost on purpose.

    .venv/bin/python scripts/evaluate_losses.py                 # a few minutes; results/losses.json

Each table is arranged twice, with the checks of `SnackHand` and without. Some of the snacks get lost in
one of two ways that the real arm showed:

- on the way: the snack falls out of the hand while the arm turns to the pattern;
- unseen on a finger: it hangs on a finger after the hand has opened, where the camera does not recognise it,
  and falls off when the arm turns back. Shaking the hand on the table takes it off.

How often that happens is chosen here, not measured. So the seconds are for these rates only.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from find_clear_fetch.learning.pattern import by_formula
from find_clear_fetch.learning.pick_env import Rule
from find_clear_fetch.perception.hand_camera import USUAL
from find_clear_fetch.robot.arranger import Arranger
from find_clear_fetch.robot.snack_hand import SnackHand, snack_arm
from find_clear_fetch.sim.snack_table import SnackTable, scattered

BETWEEN = np.array([0.20, -0.09])  # where a lost snack lands, between the pile and the pattern
AWAY = np.array([-0.30, 0.30])  # out of every picture, while it hangs unseen on a finger
FAR = 0.8  # radians of a turn from the pile to the pattern or back


class Careless(SnackHand):
    """Loses snacks. The same seed loses the same ones, whether or not the hand checks."""

    def __init__(self, table: SnackTable, rate: float, seed: int, checks: bool):
        arm = snack_arm(table.robot, USUAL)
        super().__init__(arm, USUAL, table.look, note=lambda text: None, checks=checks)
        self.table, self.rate, self.rng = table, rate, np.random.default_rng(seed)
        self.hangs: tuple[int, np.ndarray] | None = None
        self.lost = {"on the way": 0, "on a finger": 0}
        self.fate = ""

    def go(self, q):
        if abs(q[0] - self.arm.robot.commanded[0]) > FAR:
            held = [i for i, s in enumerate(self.table.spots()) if s[2] > 0.03]
            if self.hangs:
                self._drop(self.hangs[0])
                self.hangs = None
            elif held and self.fate == "on the way":
                self.lost[self.fate] += 1
                self.fate = ""
                self._drop(held[0])
        super().go(q)

    def lay(self, xy, others, jaw):
        luck = self.rng.random()
        self.fate = "on the way" if luck < self.rate else "on a finger" if luck < 2 * self.rate else ""
        return super().lay(xy, others, jaw)

    def let_go(self, xy, yaw, lean, grip):
        super().let_go(xy, yaw, lean, grip)
        if self.fate == "on a finger":
            self.lost[self.fate] += 1
            self.fate = ""
            i = int(np.linalg.norm(self.table.spots()[:, :2] - xy, axis=1).argmin())
            self.hangs = i, np.array(xy)
            self.table.put(i, AWAY)

    def shake(self):
        super().shake()
        if self.hangs:
            self.table.put(*self.hangs)
            self.hangs = None

    def _drop(self, i: int) -> None:
        self.table.put(i, BETWEEN + self.rng.uniform(-0.02, 0.02, 2))


def arrange(job: tuple[int, bool], rate: float, count: int) -> dict:
    seed, checks = job
    table = SnackTable(scattered(count + 6, seed), USUAL)
    hand = Careless(table, rate, seed, checks)
    report = Arranger(hand, Rule(), by_formula, note=hand.note).arrange("heart", count)
    return {
        "seed": seed,
        "checks": checks,
        "ok": report.ok,
        "seconds": round(report.seconds, 1),
        "lost": hand.lost,
        "noticed": report.lost,
        "reason": report.reason,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tables", type=int, default=20)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--rate", type=float, default=0.1, help="share of snacks lost in each of the two ways")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("results/losses.json"))
    args = p.parse_args()
    jobs = [(seed, checks) for seed in range(args.tables) for checks in (True, False)]
    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(partial(arrange, rate=args.rate, count=args.count), jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rate": args.rate, "count": args.count, "runs": runs}, indent=1) + "\n")
    for checks in (False, True):
        mine = [r for r in runs if r["checks"] == checks]
        lost = {k: sum(r["lost"][k] for r in mine) for k in mine[0]["lost"]}
        seconds = np.mean([r["seconds"] for r in mine])
        noticed = sum(len(r["noticed"]) for r in mine)
        name = "with" if checks else "without"
        finished = sum(r["ok"] for r in mine)
        print(f"{name:8}checks: {finished} of {len(mine)} finished, {seconds:.1f} s on average")
        print(f"{'':8}lost {lost}, had to fetch another one at once {noticed} times")
    saved = np.array([b["seconds"] - a["seconds"] for a, b in zip(runs[::2], runs[1::2], strict=True)])
    draws = np.random.default_rng(0).choice(saved, (10_000, len(saved))).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    print(f"The checks save {saved.mean():.1f} s per table (95% interval {low:.1f} to {high:.1f})")


if __name__ == "__main__":
    main()
