"""The physical arm, from looking to fetching. Every movement needs a "yes", unless it works `--alone`.

    look           names and places of the objects the camera sees; the arm is not even connected
    hold           switches the motors on, turns the base 5 degrees each way, and switches them off
    rescue         stands a fallen bottle up again
    fetch mouse    finds and brings something, clearing cups out of the way if needed

Keep one hand near the power plug. Ctrl-C stops the arm where it is; it keeps holding until you support it.
With `--alone` nobody is asked, and it lies down by itself at the end. Only use it with a clear table.

Usage: .venv-robot/bin/python scripts/real_arm.py look
       .venv-robot/bin/python scripts/real_arm.py hold --port /dev/cu.usbmodem...
       .venv-robot/bin/python scripts/real_arm.py fetch mouse --port /dev/cu.usbmodem...
"""

import argparse
import time
from pathlib import Path

import numpy as np

from find_clear_fetch.robot.real_desk import Setup, allowed, held_arm
from find_clear_fetch.robot.so101 import SLOW, So101Robot

PICTURE = Path("results/desk.jpg")
RUNS = Path("results/runs")
RESCUE = "fallen bottle"


def look(size: str) -> None:
    from PIL import Image, ImageDraw

    from find_clear_fetch.perception.pose import locate
    from find_clear_fetch.perception.table_camera import SHARPER, Detector, TableCamera, Webcam
    from find_clear_fetch.robot.real_desk import SIZES, BySize, stands

    setup = Setup.load()
    webcam = Webcam(setup.camera)
    camera = TableCamera(webcam, Detector(size), setup.lens_now(webcam()[1]))
    seen = locate(camera.believed, BySize(camera).look().masks, SIZES)
    webcam.close()
    picture = Image.fromarray(camera.sharp)
    draw = ImageDraw.Draw(picture)
    believed = camera.believed
    for s in seen:
        point = np.array([[s.x, s.y, 0.0]]) - believed.position
        right, up, back = (point @ believed.axes)[0]
        column = (believed.width / 2 - believed.focal * right / back) * SHARPER
        row = (believed.height / 2 + believed.focal * up / back) * SHARPER
        draw.ellipse([column - 6, row - 6, column + 6, row + 6], fill="red")
        draw.text((column + 10, row - 6), s.label, fill="red", font_size=28)
        is_box = len(SIZES.get(s.label, ())) == 3
        note = "" if is_box or stands(s) else "   lying, or not straight"
        print(
            f"{s.label:12s} {s.x * 100:5.0f} cm forward {s.y * 100:5.0f} cm left  "
            f" {s.size[0] * 1000:3.0f} mm wide {s.size[2] * 1000:3.0f} mm high   fit {s.fit:.2f}{note}"
        )
    PICTURE.parent.mkdir(exist_ok=True)
    picture.save(PICTURE)
    print("Nothing found." if not seen else "", "Picture:", PICTURE)


def hold(robot: So101Robot) -> None:
    print("The motors hold the arm. Watch the base.")
    start, turn = robot.commanded.copy(), np.radians(5)
    for goal in (turn, -turn, 0.0):
        begin = robot.commanded[0]
        for share in np.linspace(0, 1, 50):
            robot.command(np.array([start[0] + share * goal + (1 - share) * (begin - start[0]), *start[1:]]))
        measured = np.degrees(robot.joints()[0] - start[0])
        print(f"asked for {np.degrees(goal):4.0f} degrees, measured {measured:5.1f}")
    print("The first of these turns should have gone to the arm's right, seen from behind the arm.")


def fetch(robot: So101Robot, thing: str, setup: Setup, size: str, alone: bool) -> None:
    from find_clear_fetch.perception.table_camera import Detector, TableCamera, Webcam
    from find_clear_fetch.robot.film import Film
    from find_clear_fetch.robot.guard import Guard
    from find_clear_fetch.robot.real_desk import RealDesk

    webcam = Webcam(setup.camera)
    try:
        detector = Detector(size)
        camera = TableCamera(webcam, detector, setup.lens_now(webcam()[1]))
        guard = Guard(webcam.peek, detector.living, camera.lens)
        allow = (lambda _: True) if alone else allowed
        folder = RUNS / time.strftime("%m%d-%H%M%S")
        with guard, Film(webcam, robot, folder):
            robot.may_move = guard.may_move
            desk = RealDesk(robot, camera, allow, tell=print)
            if thing == RESCUE:
                ok = allow("The arm will stand a fallen bottle up.") and desk.rescue()
                message = "I tried to stand the bottle up." if ok else "No bottle was stood up."
            else:
                ok, message = desk.fetch(thing)
        print("Recorded in", folder)
        print("Done:" if ok else "Not done:", message)
    finally:
        webcam.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=("look", "hold", "fetch", "rescue"))
    parser.add_argument("thing", nargs="?", default="mouse")
    parser.add_argument("--port")
    parser.add_argument("--pace", type=float, default=SLOW, help="share of the simulated speed")
    parser.add_argument("--alone", action="store_true", help="ask nobody, and lie down at the end")
    parser.add_argument("--size", default="medium", help="size of the detector")
    args = parser.parse_args()
    if args.what == "look":
        look(args.size)
        return
    if not args.port:
        parser.error("--port is needed")
    if args.what == "hold":
        with held_arm(args.port, np.zeros(5), args.pace, args.alone) as robot:
            hold(robot)
        return
    setup = Setup.load()
    with held_arm(args.port, setup.offset, args.pace, args.alone) as robot:
        fetch(robot, args.thing if args.what == "fetch" else RESCUE, setup, args.size, args.alone)


if __name__ == "__main__":
    main()
