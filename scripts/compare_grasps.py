"""The rule and the learned policy pick up the same snack in turn, each going first every other time.

Usage: python scripts/compare_grasps.py --pairs 5          # in simulation, a rehearsal
       .venv-robot/bin/python scripts/compare_grasps.py --pairs 10 --port /dev/cu.usbmodem...
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from arrange_snacks import add_choices, physical, simulated, trained
from find_clear_fetch.learning.pick_env import Rule
from find_clear_fetch.learning.pick_net import Learned
from find_clear_fetch.perception.hand_camera import HandCamera
from find_clear_fetch.perception.snacks import Snack
from find_clear_fetch.robot.arranger import PILE, PILE_AREA
from find_clear_fetch.robot.snack_hand import OPEN, SnackHand, Survey, snack_arm

SAME = 0.03  # metres within which a snack is the one that was just laid back


def duel(hand: SnackHand, policies: dict, pairs: int, folder: Path, done) -> list[dict]:
    rows, used, pushes = [], [], 0
    hand.get_ready()
    while len(used) < pairs:
        pile = hand.survey(PILE, "pile")
        grasps = hand.grasps(pile, lambda s: all(np.linalg.norm(s.spot - u) > 0.012 for u in used))
        snack = next((s for s, ways in grasps if hand.hover(ways)), None)
        if snack is not None:
            used.append(snack.spot)
            order = list(policies)[:: 1 if len(used) % 2 else -1]
            for turn, who in enumerate(order):
                if turn and not again(hand, snack):
                    print(f"{who} gets no turn: the snack is out of reach now")
                    break
                row = {"pair": len(used), "policy": who, "first": turn == 0}
                rows.append(row | take_turn(hand, policies[who], folder / f"{len(used):02d}_{who}"))
                print(rows[-1], flush=True)
                done(rows)
        elif pushes < 8 and hand.push_apart(pile, PILE_AREA):
            pushes += 1
        else:
            print("No snack left that the fingers can get around.")
            break
    hand.arm.rest()
    return rows


def take_turn(hand: SnackHand, policy, record: Path) -> dict:
    attempt, pick = hand.attempt(policy)
    hand.picture(record.name)
    np.savez_compressed(record, **{k: np.array([t[k] for t in pick.trace]) for k in pick.trace[0]})
    if attempt.held:
        hand.put_back(pick)
    else:
        hand.arm.set_gripper(OPEN, 0.3)
    return vars(attempt)


def again(hand: SnackHand, snack: Snack) -> Survey | None:
    """Hover over the same snack once more."""
    pile = hand.survey(PILE, "pile")
    close = [s for s in pile.snacks if np.linalg.norm(s.spot - snack.spot) < SAME]
    if not close:
        return None
    same = min(close, key=lambda s: np.linalg.norm(s.spot - snack.spot))
    ways = next((ways for _, ways in hand.grasps(pile, lambda s: s is same)), None)
    return pile if ways and hand.hover(ways) else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--port", help="use the physical arm")
    p.add_argument("--hand-camera", type=int, default=0)
    p.add_argument("--pace", type=float, default=0.6)
    p.add_argument("--keep-off", nargs="*", default=[], help="tall things on the table: x,y,width,height")
    add_choices(p)
    p.add_argument("--net", type=Path, default=Path("models/pick_net.pt"))
    p.add_argument("--seed", type=int, default=0, help="which simulated table")
    p.add_argument("--out", type=Path, default=Path("results/runs/compare"))
    args = p.parse_args()
    args.count = args.pairs + 4
    args.out.mkdir(parents=True, exist_ok=True)
    camera = HandCamera.load()
    keep_off = [tuple(map(float, thing.split(","))) for thing in args.keep_off]
    rows: list[dict] = []
    with (physical if args.port else simulated)(args, camera) as (robot, look):
        nets = trained(args.eye, args.choose, args.port)
        hand = SnackHand(snack_arm(robot, camera, keep_off), camera, look, **nets)

        def done(so_far: list[dict]) -> None:
            rows[:] = so_far  # still there if the user stops the arm
            (args.out / "grasps.json").write_text(json.dumps(rows, indent=1) + "\n")
            for i, (name, picture) in enumerate(hand.pictures):
                cv2.imwrite(str(args.out / f"{len(rows):03d}_{i}_{name}.png"), picture)
            hand.pictures = []

        duel(hand, {"rule": Rule(), "learned": Learned.load(args.net)}, args.pairs, args.out, done)
    by_policy = defaultdict(list)
    for row in rows:
        by_policy[row["policy"]].append(row)
    for who, r in by_policy.items():
        held, seconds = sum(x["held"] for x in r), np.mean([x["seconds"] for x in r])
        squeeze = np.mean([x["squeeze"] for x in r])
        print(f"{who}: held {held} of {len(r)}, {seconds:.1f} s, strongest squeeze {squeeze:.3f} rad")


if __name__ == "__main__":
    main()
