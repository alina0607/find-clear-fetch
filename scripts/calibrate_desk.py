"""Find out where the table camera stands. The motors stay off: you move the arm by hand.

1. Hold the arm so that the tip of the FIXED finger (the one that does not open) touches the table, and press
   Enter. Do this at 8 places spread over the area where objects will stand. Then hold the tip 10 to 20 cm
   above the table at 4 more places. The camera has to see the tip each time.
2. Click the tip in each picture.

Usage: .venv-robot/bin/python scripts/calibrate_desk.py --port /dev/cu.usbmodem... --camera 0
       .venv-robot/bin/python scripts/calibrate_desk.py --again     # click the saved pictures again
"""

import argparse
import json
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


def record(port: str, camera: int) -> None:
    from find_clear_fetch.perception.table_camera import Webcam

    webcam, follower = Webcam(camera), open_follower(port)
    FOLDER.mkdir(parents=True, exist_ok=True)
    joints = []
    try:
        for i in range(ON_TABLE + IN_AIR):
            where = "touching the table" if i < ON_TABLE else "10 to 20 cm above the table"
            input(f"{i + 1} of {ON_TABLE + IN_AIR}: hold the fixed fingertip {where}, then press Enter. ")
            _, picture = webcam()
            now = follower.bus.sync_read("Present_Position", num_retry=2)
            angles, _ = Mapping().from_lerobot({f"{n}.pos": v for n, v in now.items()})
            joints.append(angles.tolist())
            cv2.imwrite(str(FOLDER / f"{i:02d}.png"), picture)
    finally:
        follower.bus.disconnect(disable_torque=False)
        webcam.close()
    (FOLDER / "poses.json").write_text(json.dumps({"joints": joints, "camera": camera}) + "\n")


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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--port")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--again", action="store_true")
    args = parser.parse_args()
    if not args.again:
        if not args.port:
            parser.error("--port is needed")
        record(args.port, args.camera)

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
