"""Find out where the table camera stands. The motors stay off: you move the arm by hand.

1. Touch the table with the tip of the FIXED finger (the one that does not open) at 8 places spread over the
   area where objects will stand, then hold it 10 to 20 cm above the table at 4 places. A voice says what
   comes next, and the picture is taken by itself as soon as the arm is held still. The camera has to see it.
2. Click the tip in each picture.

Usage: .venv-robot/bin/python scripts/calibrate_desk.py --port /dev/cu.usbmodem... --camera 0 [--language zh]
       .venv-robot/bin/python scripts/calibrate_desk.py --again     # click the saved pictures again
"""

import argparse
import json
import shutil
import subprocess
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from find_clear_fetch.agent import planning_model
from find_clear_fetch.perception.align import moved, table_shift
from find_clear_fetch.perception.camera_fit import FEWEST, Fingertip, Fit, fit
from find_clear_fetch.robot.real_desk import Setup
from find_clear_fetch.robot.so101 import Mapping, open_follower

FOLDER = Path("data/arm/poses")
ON_TABLE, IN_AIR = FEWEST[0] + 1, FEWEST[1] + 1
GOOD_ERROR, GOOD_PIXELS = 0.008, 5.0  # metres, and pixels at 720 lines

# When a pose counts, in metres. The joint zeros are not known yet, so "on the table" has to be generous.
TOUCHING, AIR = 0.05, (0.08, 0.24)
AREA = (0.10, 0.42)  # distance from the arm
APART = 0.06  # from every earlier pose of the same kind
LIFTED = 0.008  # metres; a tip this far off the table according to all other poses did not touch it
KNOCKED = 5.0  # pixels at 720 lines that the camera may move between the poses in the air
STILL, STILL_FOR = 0.004, 1.5  # metres the tip may move, and for how many seconds
REPEAT = 7.0  # seconds before the same advice is given again

VOICES = {"en": "Samantha", "zh": "Flo (Chinese (Taiwan))"}
WORDS = {
    "en": {
        "table": "Number {n}. Touch the table with the fixed fingertip and hold still.",
        "air": "Number {n}. Lift the fingertip fifteen centimetres. Hold the wrist, not the tip.",
        "saved": "Good.",
        "high": "The fingertip is too high. Lower it to the table.",
        "high_air": "Too high. Lower it a little, without touching the table.",
        "low": "Too low. Lift it higher.",
        "hidden": "Turn the gripper by a quarter, until its own camera points at the base of the arm.",
        "far": "Move the fingertip to the area in front of the arm.",
        "same": "That is too close to an earlier place. Move it somewhere else.",
        "click": "All pictures are taken. Now click the tip of the fixed finger in each picture.",
    },
    "zh": {
        "table": "第{n}個。指尖碰到桌面，扶著不要動。",
        "air": "第{n}個。把指尖抬到離桌面十五公分，從手腕後面扶著，不要擋住指尖。",
        "saved": "好了，換下一個地方。",
        "high": "太高了，指尖要碰到桌面。",
        "high_air": "太高了，低一點，但不要碰到桌面。",
        "low": "太低了，指尖離桌面要再高一點，手不要放開。",
        "hidden": "指尖被擋住了。請把夾爪轉四分之一圈，讓夾爪上的鏡頭朝向手臂底座。",
        "far": "請把指尖移到手臂前面的桌面。",
        "same": "離剛才的位置太近，請換遠一點的地方。",
        "click": "全部拍完了。現在請在每張照片上，點那根手指的最尖端。",
    },
}


def advice(tip: np.ndarray, on_table: bool, earlier: list[np.ndarray]) -> str | None:
    """What is wrong with holding the fingertip here, as a key of WORDS, or None if the pose can be used."""
    if not AREA[0] <= np.hypot(tip[0], tip[1]) <= AREA[1] or tip[0] < 0:
        return "far"
    if on_table and tip[2] > TOUCHING:
        return "high"
    if not on_table and tip[2] < AIR[0]:
        return "low"
    if not on_table and tip[2] > AIR[1]:
        return "high_air"
    return "same" if any(np.linalg.norm(tip - e) < APART for e in earlier) else None


class Voice:
    """Says and prints what to do. The same advice is not repeated all the time."""

    def __init__(self, language: str):
        self.words, self.name = WORDS[language], VOICES[language]
        self.last, self.at = "", 0.0

    def __call__(self, key: str, **values: int) -> None:
        text = self.words[key].format(**values)
        if text == self.last and time.monotonic() - self.at < REPEAT:
            return
        print(text, flush=True)
        if shutil.which("say"):
            subprocess.run(["say", "-v", self.name, text], check=False)
        self.last, self.at = text, time.monotonic()


def hold_still(
    read: Callable[[], np.ndarray], tip: Fingertip, clock: Callable[[], float] = time.monotonic
) -> np.ndarray:
    """Wait until the fingertip has not moved for a while. Returns the joint angles."""
    seen: deque[tuple[float, np.ndarray]] = deque()
    while True:
        joints = read()
        now, here = clock(), tip(joints)
        seen.append((now, here))
        if any(np.linalg.norm(here - before) > STILL for _, before in seen):
            seen = deque([(now, here)])
        if now - seen[0][0] >= STILL_FOR:
            return joints


def poses(
    read: Callable[[], np.ndarray],
    tip: Fingertip,
    voice: Voice,
    save: Callable[[int], None],
    known: dict[int, np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Lead through all poses that are not `known`, calling `save` with the number of each one.

    Returns the joint angles of all poses.
    """
    taken = dict(known or {})
    while missing := [n for n in range(ON_TABLE + IN_AIR) if n not in taken]:
        n = missing[0]
        on_table = n < ON_TABLE
        voice("table" if on_table else "air", n=n + 1)
        earlier = [tip(q) for i, q in taken.items() if (i < ON_TABLE) == on_table]
        while True:
            joints = hold_still(read, tip)
            wrong = "hidden" if tip.hidden(joints) else advice(tip(joints), on_table, earlier)
            if wrong is None:
                break
            voice(wrong)
        save(n)
        if np.linalg.norm(tip(read()) - tip(joints)) > STILL:
            continue  # it moved while the picture was taken
        taken[n] = joints
        voice("saved")
    return [taken[n] for n in sorted(taken)]


def record(port: str, camera: int, language: str, redo: list[int]) -> None:
    """Take the pictures and store them with the joint angles. With `redo`, only those poses are new."""
    from find_clear_fetch.perception.table_camera import Webcam

    webcam, follower = Webcam(camera), open_follower(port)
    FOLDER.mkdir(parents=True, exist_ok=True)
    voice, known = Voice(language), {}
    if redo:
        old = json.loads((FOLDER / "poses.json").read_text())["joints"]
        known = {n: np.array(q) for n, q in enumerate(old) if q and n + 1 not in redo}
    write_joints([known[n].tolist() if n in known else None for n in range(ON_TABLE + IN_AIR)], camera)
    write_clicks({n: at for n, at in read_clicks().items() if n in known})

    def read() -> np.ndarray:
        time.sleep(0.02)
        now = follower.bus.sync_read("Present_Position", num_retry=2)
        return Mapping().from_lerobot({f"{n}.pos": v for n, v in now.items()})[0]

    def save(n: int) -> None:
        cv2.imwrite(str(FOLDER / f"{n:02d}.png"), webcam()[1])

    try:
        joints = [q.tolist() for q in poses(read, Fingertip(planning_model()), voice, save, known)]
    finally:
        follower.bus.disconnect(disable_torque=False)
        webcam.close()
    write_joints(joints, camera)
    voice("click")


def write_joints(joints: list[list[float] | None], camera: int) -> None:
    """Store the angles of all poses, None for those that are still to be recorded."""
    (FOLDER / "poses.json").write_text(json.dumps({"joints": joints, "camera": camera}) + "\n")


def read_clicks() -> dict[int, list[float]]:
    """Column and row of the fingertip in each picture that has been clicked."""
    path = FOLDER / "clicks.json"
    return {int(n): at for n, at in json.loads(path.read_text()).items()} if path.exists() else {}


def write_clicks(clicks: dict[int, list[float]]) -> None:
    (FOLDER / "clicks.json").write_text(json.dumps(clicks) + "\n")


def aligned(clicks: np.ndarray, pictures: list[Path]) -> np.ndarray:
    """The clicks as if the camera had always stood where it was for the last picture.

    A touched place lies on the table, so the movement of the table shows exactly where it went. For a tip in
    the air that only holds if the camera hardly moved.
    """
    images = [cv2.imread(str(p)) for p in pictures]
    out = []
    for n, (at, image) in enumerate(zip(clicks, images, strict=True)):
        shift = table_shift(image, images[-1])
        if shift is None:
            raise SystemExit(f"Picture {n + 1} does not show the same table. Record it again: --redo {n + 1}")
        out.append(moved(shift, at))
        distance = np.linalg.norm(out[-1] - at) * 720 / image.shape[0]
        if n >= ON_TABLE and distance > KNOCKED:
            raise SystemExit(f"The camera moved after pose {n + 1}. Record it again: --redo {n + 1}")
    return np.array(out)


def fit_touching(marks: np.ndarray, joints: np.ndarray, size: tuple[int, int]) -> tuple[Fit, np.ndarray]:
    """The fit, and the numbers of the poses in it. One pose that did not touch the table is left out."""
    tip, use = Fingertip(planning_model()), np.arange(len(joints))
    found = fit(marks, joints, use < ON_TABLE, size, tip)
    worst = int(np.abs(found.lifted).argmax())
    if abs(found.lifted[worst]) > LIFTED:
        print(f"Pose {worst + 1} was {found.lifted[worst] * 1000:.0f} mm off the table, so it is not used.")
        use = np.delete(use, worst)
        found = fit(marks[use], joints[use], use < ON_TABLE, size, tip)
    return found, use


def click(pictures: list[Path]) -> np.ndarray:
    """Show the pictures one by one and collect one click in each. Backspace goes back."""
    import tkinter

    from PIL import Image, ImageTk

    window, clicks = tkinter.Tk(), []
    first = Image.open(pictures[0])
    shrink = min(1.0, 0.85 * window.winfo_screenwidth() / first.width)
    canvas = tkinter.Canvas(window, width=first.width * shrink, height=first.height * shrink)
    canvas.pack()

    def show() -> None:
        if len(clicks) == len(pictures):
            window.quit()
            return
        image = Image.open(pictures[len(clicks)])
        image = image.resize((round(image.width * shrink), round(image.height * shrink)))
        window.photo = ImageTk.PhotoImage(image)
        canvas.create_image(0, 0, image=window.photo, anchor="nw")
        window.title(f"{len(clicks) + 1} of {len(pictures)}: click the tip of the fixed finger")

    def clicked(event) -> None:
        clicks.append((event.x / shrink, event.y / shrink))
        show()

    def back(_) -> None:
        if clicks:
            clicks.pop()
            show()

    canvas.bind("<Button-1>", clicked)
    window.bind("<BackSpace>", back)
    show()
    window.mainloop()
    window.destroy()
    if len(clicks) < len(pictures):
        raise SystemExit("Stopped before every picture was clicked. Nothing was saved.")
    return np.array(clicks)


def main() -> None:
    """Record the poses unless they are there already, collect the clicks, and save the result."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--port")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--language", choices=WORDS, default="en")
    parser.add_argument("--again", action="store_true", help="use the pictures and clicks that are there")
    parser.add_argument("--redo", type=int, nargs="+", default=[], help="record only these poses again")
    args = parser.parse_args()
    if not args.again:
        if not args.port:
            parser.error("--port is needed")
        record(args.port, args.camera, args.language, args.redo)

    raw = json.loads((FOLDER / "poses.json").read_text())
    if unfinished := [str(n + 1) for n, q in enumerate(raw["joints"]) if q is None]:
        raise SystemExit(f"Not finished. Go on with --redo {' '.join(unfinished)}")
    joints = np.array(raw["joints"])
    pictures = [FOLDER / f"{i:02d}.png" for i in range(len(joints))]
    size = cv2.imread(str(pictures[0])).shape[:2]
    clicks = read_clicks()
    if missing := [n for n in range(len(joints)) if n not in clicks]:
        new = click([pictures[n] for n in missing])
        clicks |= {n: at.tolist() for n, at in zip(missing, new, strict=True)}
        write_clicks(clicks)
    marks = aligned(np.array([clicks[n] for n in range(len(joints))]), pictures)
    found, used = fit_touching(marks, joints, size)

    error, pixels = float(np.median(found.errors)), float(np.median(found.pixels)) * 720 / size[0]
    print(f"Places on the table are off by {error * 1000:.0f} mm (median), clicks by {pixels:.1f} pixels.")
    print(
        "Each place:", np.round(found.errors * 1000), "mm. Each click:", np.round(found.pixels, 1), "pixels."
    )
    print("Camera at", np.round(found.lens.position, 2), "metres from the arm: forward, left, up.")
    print("Joint zeros corrected by", np.round(np.degrees(found.offset), 1), "degrees.")
    worst = int(used[found.pixels.argmax()])
    if error > GOOD_ERROR or pixels > GOOD_PIXELS:
        raise SystemExit(
            f"That is not good enough, so nothing was saved. Pose {worst + 1} fits worst. Record it"
            f" again with --redo {worst + 1}. If it stays bad, a joint may turn the wrong way."
        )
    Setup(found.lens, found.offset, raw["camera"], cv2.imread(str(pictures[-1]))).save()
    print("Saved.")


if __name__ == "__main__":
    main()
