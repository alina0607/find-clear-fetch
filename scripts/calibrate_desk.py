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
from find_clear_fetch.perception.camera_fit import FEWEST, Fingertip, fit
from find_clear_fetch.robot.real_desk import Setup
from find_clear_fetch.robot.so101 import Mapping, open_follower

FOLDER = Path("data/arm/poses")
ON_TABLE, IN_AIR = FEWEST[0], FEWEST[1] + 1
GOOD_ERROR, GOOD_PIXELS = 0.008, 5.0  # metres, and pixels at 720 lines

# When a pose counts, in metres. The joint zeros are not known yet, so "on the table" has to be generous.
TOUCHING, AIR = 0.05, (0.08, 0.24)
AREA = (0.10, 0.42)  # distance from the arm
APART = 0.06  # from every earlier pose of the same kind
STILL, STILL_FOR = 0.004, 1.5  # metres the tip may move, and for how many seconds
REPEAT = 7.0  # seconds before the same advice is given again

VOICES = {"en": "Samantha", "zh": "Flo (Chinese (Taiwan))"}
WORDS = {
    "en": {
        "table": "Number {n}. Touch the table with the fixed fingertip and hold still.",
        "air": "Number {n}. Hold the fingertip ten to twenty centimetres above the table, and hold still.",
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
        "air": "第{n}個。指尖停在桌面上方，大約一個手掌高，扶著不要動。",
        "saved": "好了，換下一個地方。",
        "high": "太高了，指尖要碰到桌面。",
        "high_air": "太高了，低一點，但不要碰到桌面。",
        "low": "太低了，再抬高一點。",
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
    read: Callable[[], np.ndarray], tip: Fingertip, voice: Voice, save: Callable[[int], None]
) -> list[np.ndarray]:
    """Lead through all poses, calling `save` with the number of each one. Returns their joint angles."""
    taken: list[np.ndarray] = []
    while (n := len(taken)) < ON_TABLE + IN_AIR:
        on_table = n < ON_TABLE
        voice("table" if on_table else "air", n=n + 1)
        earlier = [tip(q) for q in (taken if on_table else taken[ON_TABLE:])]
        while True:
            joints = hold_still(read, tip)
            wrong = "hidden" if tip.hidden(joints) else advice(tip(joints), on_table, earlier)
            if wrong is None:
                break
            voice(wrong)
        save(n)
        if np.linalg.norm(tip(read()) - tip(joints)) > STILL:
            continue  # it moved while the picture was taken
        taken.append(joints)
        voice("saved")
    return taken


def record(port: str, camera: int, language: str) -> None:
    """Take the pictures and store them with the joint angles."""
    from find_clear_fetch.perception.table_camera import Webcam

    webcam, follower = Webcam(camera), open_follower(port)
    FOLDER.mkdir(parents=True, exist_ok=True)
    voice = Voice(language)

    def read() -> np.ndarray:
        time.sleep(0.02)
        now = follower.bus.sync_read("Present_Position", num_retry=2)
        return Mapping().from_lerobot({f"{n}.pos": v for n, v in now.items()})[0]

    def save(n: int) -> None:
        cv2.imwrite(str(FOLDER / f"{n:02d}.png"), webcam()[1])

    try:
        joints = [q.tolist() for q in poses(read, Fingertip(planning_model()), voice, save)]
    finally:
        follower.bus.disconnect(disable_torque=False)
        webcam.close()
    (FOLDER / "poses.json").write_text(json.dumps({"joints": joints, "camera": camera}) + "\n")
    voice("click")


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
    parser.add_argument("--again", action="store_true")
    args = parser.parse_args()
    if not args.again:
        if not args.port:
            parser.error("--port is needed")
        record(args.port, args.camera, args.language)

    raw = json.loads((FOLDER / "poses.json").read_text())
    joints = np.array(raw["joints"])
    pictures = [FOLDER / f"{i:02d}.png" for i in range(len(joints))]
    size = cv2.imread(str(pictures[0])).shape[:2]
    touching = np.arange(len(joints)) < ON_TABLE
    found = fit(click(pictures), joints, touching, size, Fingertip(planning_model()))

    error, pixels = float(np.median(found.errors)), float(np.median(found.pixels)) * 720 / size[0]
    print(f"Places on the table are off by {error * 1000:.0f} mm (median), clicks by {pixels:.1f} pixels.")
    print("Camera at", np.round(found.lens.position, 2), "metres from the arm: forward, left, up.")
    print("Joint zeros corrected by", np.round(np.degrees(found.offset), 1), "degrees.")
    worst = int(found.pixels.argmax())
    if error > GOOD_ERROR or pixels > GOOD_PIXELS:
        raise SystemExit(
            f"That is not good enough, so nothing was saved. Pose {worst + 1} fits worst. Click again with"
            " --again, or record again. If it stays bad, a joint may turn the other way than in the model."
        )
    Setup(found.lens, found.offset, raw["camera"]).save()
    print("Saved.")


if __name__ == "__main__":
    main()
