"""Lay small snacks out as a pattern, with a learned grasp and a learned pattern.

Usage: python scripts/arrange_snacks.py --kind heart --count 12          # in simulation
       .venv-robot/bin/python scripts/arrange_snacks.py --kind heart --count 12 --port /dev/cu.usbmodem...
"""

import argparse
import json
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import cv2
import numpy as np

from find_clear_fetch.learning.grasp_score import SCORER, GraspScore
from find_clear_fetch.learning.pattern import KINDS, PatternPlanner, by_formula, counts, error, smallest_gap
from find_clear_fetch.learning.pick_env import Rule
from find_clear_fetch.learning.pick_net import Learned
from find_clear_fetch.perception.hand_camera import HandCamera
from find_clear_fetch.perception.snack_net import WEIGHTS, SnackNet
from find_clear_fetch.robot.arranger import Arranger, Report
from find_clear_fetch.robot.snack_hand import TRAVEL, SnackHand, snack_arm


@contextmanager
def simulated(args, camera: HandCamera) -> Iterator:
    from find_clear_fetch.sim.snack_table import SnackTable, scattered

    table = SnackTable(scattered(args.count + 4, args.seed), camera)
    yield table.robot, table.look


@contextmanager
def physical(args, camera: HandCamera) -> Iterator:
    from find_clear_fetch.perception.table_camera import Webcam
    from find_clear_fetch.robot.film import Film
    from find_clear_fetch.robot.hand_view import HandView
    from find_clear_fetch.robot.real_desk import Setup, held_arm

    setup = Setup.load()
    with (
        HandView(args.hand_camera) as view,
        held_arm(args.port, setup.offset, args.pace, alone=True) as robot,
    ):
        if not args.film_room:
            yield robot, view.next
            return
        with closing(Webcam(setup.camera)) as room, Film(room, robot, args.out):
            yield robot, view.next


def keep(folder: Path, hand: SnackHand, report: Report) -> None:
    """Leave a record that can be looked at while the arm works."""
    for i, (name, picture) in enumerate(hand.pictures):
        cv2.imwrite(str(folder / f"{len(report.attempts):02d}_{i}_{name}.png"), picture)
    hand.pictures = []
    (folder / "report.json").write_text(json.dumps(summary(report), indent=1) + "\n")


def summary(report: Report) -> dict:
    told = {"kind": report.kind, "count": report.count, "laid": len(report.lying), "pushes": report.pushes}
    told |= {"repairs": report.repairs, "ok": report.ok, "seconds": round(report.seconds, 1)}
    told |= {"attempts": [vars(a) for a in report.attempts], "reason": report.reason}
    told |= {"lost": report.lost}
    told |= {"landed_mm": [round(1000 * x, 1) for x in report.landed], "lying": report.lying.tolist()}
    if report.count and len(report.lying) == report.count:
        told |= {"error_mm": round(1000 * error(report.kind, report.lying[: report.count]), 1)}
        told |= {"smallest_gap_mm": round(1000 * smallest_gap(report.lying), 1)}
    return told


def add_choices(p: argparse.ArgumentParser) -> None:
    p.add_argument("--eye", default=str(WEIGHTS), help='finds the snacks: a trained net, or "colour"')
    p.add_argument("--choose", default=str(SCORER), help='chooses the grasps: a trained net, or "rule"')


def trained(eye: str, choose: str, port: str | None) -> dict:
    """The nets that a `SnackHand` finds snacks and chooses grasps with.

    The detector never saw the plain discs that a simulated camera shows, so without a port it is not used.
    """
    return dict(
        eye=None if eye == "colour" or not port else SnackNet(Path(eye)),
        scorer=None if choose == "rule" else GraspScore.load(Path(choose)),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--kind", choices=KINDS, default="heart")
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--port", help="use the physical arm")
    p.add_argument("--hand-camera", type=int, default=0)
    p.add_argument("--pace", type=float, default=0.6)
    p.add_argument("--travel", type=float, default=TRAVEL, help="radians per second in the air")
    p.add_argument("--film-room", action="store_true", help="keep what the table camera sees: the whole room")
    p.add_argument("--keep-off", nargs="*", default=[], help="tall things on the table: x,y,width,height")
    p.add_argument("--grasp", default="models/pick_net.pt", help='a trained net, or "rule"')
    p.add_argument("--pattern", default="models/pattern_net.pt", help='a trained net, or "formula"')
    add_choices(p)
    p.add_argument("--clear", action="store_true", help="first carry away what lies where the pattern goes")
    p.add_argument("--only-clear", action="store_true")
    p.add_argument("--most-misses", type=int, default=3)
    p.add_argument("--seed", type=int, default=0, help="which simulated table")
    p.add_argument("--out", type=Path, default=Path("results/runs/arrange"))
    args = p.parse_args()
    if args.count not in counts(args.kind):
        p.error(f"a {args.kind} can have {counts(args.kind)} snacks")
    args.out.mkdir(parents=True, exist_ok=True)
    camera = HandCamera.load()
    policy = Rule() if args.grasp == "rule" else Learned.load(Path(args.grasp))
    planner = by_formula if args.pattern == "formula" else PatternPlanner.load(Path(args.pattern))
    keep_off = [tuple(map(float, thing.split(","))) for thing in args.keep_off]
    with (physical if args.port else simulated)(args, camera) as (robot, look):
        nets = trained(args.eye, args.choose, args.port)
        hand = SnackHand(snack_arm(robot, camera, keep_off), camera, look, **nets)
        hand.speed = args.travel
        arranger = Arranger(hand, policy, planner)
        arranger.on_change = lambda report: keep(args.out, hand, report)
        if args.clear or args.only_clear:
            report = arranger.clear()
            if args.only_clear or report.reason != "done":
                print(f"Cleared: {report.reason}. Picked up {sum(a.held for a in report.attempts)} snacks.")
                return
        report = arranger.arrange(args.kind, args.count, args.most_misses)
    keep(args.out, hand, report)
    told = summary(report)
    held = np.array([a["held"] for a in told["attempts"]])
    print(f"{told['laid']} of {report.count} lie there: {report.reason}")
    print(f"{told['seconds']:.0f} seconds, {told['seconds'] / max(told['laid'], 1):.1f} per snack")
    print(f"Picked up {held.sum()} of {len(held)}.", {k: v for k, v in told.items() if k.endswith("_mm")})


if __name__ == "__main__":
    main()
