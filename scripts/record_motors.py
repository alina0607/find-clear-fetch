"""Record how the real motors follow, with different gains and weights in the hand.

    .venv-robot/bin/python scripts/record_motors.py --dry-run                     # no arm needed
    .venv-robot/bin/python scripts/record_motors.py --port /dev/cu.usbmodem...    # the real arm
    .venv/bin/python scripts/identify_motors.py fit --data results/motors/...     # then report

Each round has the same movements: every joint alone at two poses, then all together. The first round has the
usual gain and no weight. Only its movements of single joints are for the fit. All the rest is a test: of new
movements, of other gains, of weights, and at the end of the first round again, to see what warm motors
change.

Before you start
- Clear the table within half a metre of the arm, and fold the arm up. Nothing may hang from it.
- Weigh the payloads on a scale. They are fixed below the palm, 6 cm towards the fingertips, and must not
  swing. The program says when, and switches the motors off for it.
- Stay next to the arm with a hand near its power plug. Ctrl-C holds it still; once more, and it lies down.

The correction of the sag is off while it records, so the arm hangs lower than usual. The movements keep their
distance from the table for that. At the end the motors get their usual gain back.
"""

import argparse
import json
import time
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from find_clear_fetch.identify.data import IN_HAND
from find_clear_fetch.identify.motions import POSES, SPACE, alone, check, everything, together
from find_clear_fetch.identify.replay import AS_SENT, Parameters
from find_clear_fetch.perception.hand_camera import HandCamera
from find_clear_fetch.robot import RobotFault, recorder, so101
from find_clear_fetch.robot.real_desk import Setup, allowed, held_arm, is_folded
from find_clear_fetch.robot.recorder import RecordingRobot
from find_clear_fetch.robot.stand_in import Clock, StandIn
from find_clear_fetch.sim.arm import REST, Arm
from find_clear_fetch.sim.scene import build_model

USUAL = so101.CONTROL["P_Coefficient"]
SOFTEST, STIFFEST = 12, 24  # the maker's setting is 32, but LeRobot found that it shakes
HEAVIEST = 0.15  # kg
PACE, SPEED = 0.5, 1.0  # radians per second between the poses, before the pace halves it
LYING = REST + np.radians([0, -3, 4, 0, 0])  # where the simulated arm lies
STILL = 1.5  # seconds before a movement, while the correction fades and the arm settles


@dataclass(frozen=True)
class Round:
    gain: int
    payload: float = 0.0
    again: bool = False

    @property
    def group(self) -> str:
        return f"gain {self.gain}, {self.payload * 1000:.0f} g" + (", again" if self.again else "")

    @property
    def name(self) -> str:
        return f"p{self.gain}-{self.payload * 1000:.0f}g" + ("-again" if self.again else "")


def plan(gains: list[int], payloads: list[float]) -> list[Round]:
    """Everything without a weight first, so that weights are put on and off as seldom as possible."""
    if not all(SOFTEST <= g <= STIFFEST for g in gains):
        raise SystemExit(f"Gains must be between {SOFTEST} and {STIFFEST}.")
    if not all(0 < p <= HEAVIEST for p in payloads):
        raise SystemExit(f"Payloads are in kg, at most {HEAVIEST}.")
    rounds = [Round(USUAL), *(Round(g) for g in gains if g != USUAL)]
    return [*rounds, *(Round(USUAL, p) for p in sorted(payloads)), Round(USUAL, again=True)]


def record(robot: RecordingRobot, arm: Arm, what: Round, folder: Path) -> list[dict]:
    """One round. Returns its entries for the manifest."""
    about = []
    usual = {"controller": AS_SENT, "period": robot.step, "gain": what.gain, "payload": what.payload}
    usual |= {"payload_at": IN_HAND, "group": what.group}
    arm.move_joints(REST, SPEED)
    for k, (pose_name, pose) in enumerate(POSES.items()):
        parts = {"alone": alone(pose, robot.step), "together": [("all", together(pose, robot.step, k))]}
        for kind, ways in parts.items():
            arm.move_joints(pose, SPEED)
            name = f"{what.name}-{pose_name}-{kind}"
            with robot.uncorrected(), robot.recording(folder / f"{name}.csv"):
                robot.follow("still", np.tile(pose, (round(STILL / robot.step), 1)))
                for part, goals in ways:
                    robot.follow(part, goals)
            fits = kind == "alone" and what == Round(USUAL)
            about.append({"name": name, "split": "fit" if fits else "test", **usual})
            arm.step(1.0)
    arm.move_joints(REST, SPEED)
    return about


def session(robot: RecordingRobot, arm: Arm, rounds: list[Round], folder: Path, hang, tell=print) -> None:
    """`hang` puts a payload (kg) into the hand while the motors are off."""
    done, payload = [], 0.0
    try:
        for n, what in enumerate(rounds, 1):
            if robot.is_warm():
                tell("The motors are warm; the arm takes a break.")
                robot.take_break()
            tell(f"Round {n} of {len(rounds)}: {what.group}")
            robot.lie_down()
            if what.payload != payload:
                robot.switch_off()
                hang(what.payload)
                payload = what.payload
            robot.change_gain(what.gain)
            if not is_folded(robot.joints()):
                raise RobotFault("the arm is not folded up; please fold it by hand first")
            done += record(robot, arm, what, folder)
            (folder / "manifest.json").write_text(json.dumps({"runs": done}, indent=1) + "\n")
    finally:
        tell(f"{len(done)} recordings in {folder}")


def ask_for(payload: float) -> None:
    what = f"Fix {payload * 1000:.0f} g below the palm" if payload else "Take the weight out of the hand"
    while not allowed(f"The motors are off. {what}. They will be switched on again."):
        pass


def pretend(stack: ExitStack) -> StandIn:
    """Let everything below talk to a simulated arm, with a clock of its own."""
    clock = Clock()
    stand_in = StandIn(clock, LYING, Parameters.in_use(), noise=np.radians(0.03))
    stack.enter_context(patch.object(so101, "time", clock))
    stack.enter_context(patch.object(recorder, "time", clock))
    stack.enter_context(patch.object(so101, "open_follower", lambda port: stand_in))
    return stand_in


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--port")
    where.add_argument("--dry-run", action="store_true", help="a simulated arm, without waiting")
    parser.add_argument("--gains", type=int, nargs="*", default=[12, 24])
    parser.add_argument("--payloads", type=float, nargs="*", default=[0.05, 0.1], help="kg")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rounds = plan(args.gains, args.payloads)
    camera = HandCamera.load().place
    goals = everything(RecordingRobot.period / PACE)
    free = check(goals[::10], camera)
    if free < SPACE:
        raise SystemExit(f"The movements come as close as {free * 1000:.0f} mm to the table.")
    minutes = len(rounds) * len(goals) * RecordingRobot.period / PACE / 60
    print(f"{len(rounds)} rounds, about {minutes:.0f} minutes without breaks; {free * 100:.0f} cm stay free.")
    kind = "dry" if args.dry_run else "real"
    folder = args.out or Path("results/motors") / f"{time.strftime('%m%d-%H%M%S')}-{kind}"
    offset = np.zeros(5) if args.dry_run else Setup.load().offset
    if not args.dry_run and not allowed("The arm will switch on and move by itself."):
        raise SystemExit("Nothing was switched on.")
    with ExitStack() as stack:
        hang = ask_for
        if args.dry_run:
            stand_in = pretend(stack)
            hang = partial(setattr, stand_in, "payload")
        robot = stack.enter_context(held_arm(args.port, offset, PACE, alone=True, kind=RecordingRobot))
        session(robot, Arm(robot, build_model({}, hand_camera=camera)), rounds, folder, hang)


if __name__ == "__main__":
    main()
