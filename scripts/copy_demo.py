"""Film the simulated arm while it copies a person, notices that they change their mind, and remembers.

The person is simulated and types. The language model, the memory and the arm's own programs are real.

Usage: python scripts/copy_demo.py --out results/copy_demo.mp4
"""

import argparse
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from find_clear_fetch.assistant.brain import Brain, Qwen
from find_clear_fetch.assistant.helper import Helper
from find_clear_fetch.assistant.meaning import Meaning
from find_clear_fetch.assistant.memory import Memory
from find_clear_fetch.learning.grasp_score import SCORER, GraspScore
from find_clear_fetch.learning.pattern import KINDS, counts
from find_clear_fetch.learning.pick_net import Learned
from find_clear_fetch.perception.hand_camera import HandCamera
from find_clear_fetch.robot.copier import YOURS, Copier, differences
from find_clear_fetch.robot.snack_desk import SnackDesk
from find_clear_fetch.robot.snack_hand import SnackHand, snack_arm
from find_clear_fetch.sim.person import Person
from find_clear_fetch.sim.snack_table import SnackTable, scattered

FPS, SPEEDUP, SIZE = 20, 4, (720, 960)
READING = 2.5  # seconds of film for which a sentence of the person stands alone
# Metres around the middle of the person's side. The film looks at the arm: -x is up and y to the right.
BOW = np.array(
    [[-0.03, -0.065], [0.01, -0.045], [0.03, -0.015], [0.03, 0.015], [0.01, 0.045], [-0.03, 0.065]]
)
TREE = np.array([[-0.05, 0.0], [-0.01, -0.022], [-0.01, 0.022], [0.03, -0.045], [0.03, 0.0], [0.03, 0.045]])
OTHER_FACTS = (
    "Lily loves circles.",
    "The plumber comes on Friday.",
    "Becker next door likes squares.",
    "The wifi password is on the fridge.",
    "Dad is allergic to nuts.",
    "For birthdays we lay out a heart.",
)
CHANGE_AFTER = 3  # snacks that the arm has picked up when the person changes their mind


class Film:
    def __init__(self, table: SnackTable, video):
        self.table, self.video, self.lines, self.steps = table, video, ["", ""], 0
        self.renderer = mujoco.Renderer(table.model, *SIZE)
        self.eye = mujoco.MjvCamera()
        self.eye.lookat[:] = 0.20, 0.0, 0.02
        self.eye.distance, self.eye.azimuth, self.eye.elevation = 0.88, 180, -58
        self.every = round(SPEEDUP / FPS / table.model.opt.timestep)

    def step(self) -> None:
        if self.steps % self.every == 0:
            self.shoot()
        self.steps += 1

    def shoot(self) -> None:
        self.renderer.update_scene(self.table.data, self.eye)
        picture = self.renderer.render().copy()
        picture[-84:] = picture[-84:] // 4
        for line, y, colour in zip(self.lines, (-54, -20), ((255, 214, 120), (255, 255, 255)), strict=True):
            size = min(0.62, 0.62 * 92 / max(len(line), 1))
            place = (16, SIZE[0] + y)
            cv2.putText(picture, line, place, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)
        self.video.append_data(picture)

    def hold(self, seconds: float) -> None:
        for _ in range(round(seconds * FPS)):
            self.shoot()

    def person(self, text: str) -> None:
        print("Person:", text)
        self.lines = [f"You: {text}", ""]
        self.hold(READING)

    def robot(self, text: str) -> None:
        print("Robot: ", text)
        self.lines[1] = f"Robot: {' '.join(text.split())}"
        self.hold(1.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/copy_demo.mp4"))
    args = p.parse_args()

    model, camera = Qwen(), HandCamera.load()
    beside = np.array([[0.42, 0.24 + 0.03 * i] for i in range(len(BOW))])
    table = SnackTable(np.vstack([scattered(12, args.seed), beside]), camera)
    person, middle = Person(table, table.names[12:]), np.array(YOURS)
    taken, changed = 0, False
    with imageio.get_writer(args.out, fps=FPS, quality=7) as video:
        film = Film(table, video)

        def step() -> None:
            nonlocal changed
            if taken >= CHANGE_AFTER and not changed:
                changed = True
                person.lay(dict(enumerate(TREE + middle)))
            person.step()
            film.step()

        def watch(report) -> None:
            nonlocal taken
            taken = sum(a.held for a in report.attempts)

        table.robot.on_step = step
        arm = snack_arm(table.robot, camera, [])
        hand = SnackHand(arm, camera, table.look, film.robot, scorer=GraspScore.load(SCORER))
        copier = Copier(hand, Learned.load(Path("models/pick_net.pt")), note=film.robot)
        copier.on_change = watch
        memory = Memory(meaning=Meaning())
        brain = Brain(model, [], memory, patterns={k: counts(k) for k in KINDS}, copies=True)
        helper = Helper(brain, memory, SnackDesk(copier), film.robot)
        for fact in OTHER_FACTS:
            memory.told(helper.clock(), fact)

        def ask(request: str, wanted: str) -> None:
            film.person(request)
            decision = helper.hear(request)
            film.hold(READING)
            if decision.action != wanted:
                raise SystemExit(f"It chose {decision.action!r} instead of {wanted!r}.")

        person.lay(dict(enumerate(BOW + middle)))
        ask("Watch me and lay out the same.", "copy")
        show(table, TREE)
        ask("Remember this one. My grandma always makes it at Christmas.", "remember")
        person.lay(dict(enumerate(beside)))
        copier.clear()
        brain.history.clear()  # as on another day: only the memory is left
        ask("Make the one my granny does for the holidays.", "repeat")
        show(table, TREE)


def show(table: SnackTable, wanted: np.ndarray) -> None:
    """How well the copy fits what the person laid."""
    from find_clear_fetch.robot.arranger import CENTRE, PATTERN_AREA, within

    laid = np.array([s for s in table.spots()[:, :2] if within(s, PATTERN_AREA)]).reshape(-1, 2) - CENTRE
    missing, extra = differences(wanted, laid)
    off = np.linalg.norm(wanted[:, None] - laid[None], axis=2).min(axis=1) if len(laid) else np.array([1.0])
    print(f"   {len(missing)} missing, {len(extra)} too many, at most {1000 * off.max():.0f} mm off")


if __name__ == "__main__":
    main()
