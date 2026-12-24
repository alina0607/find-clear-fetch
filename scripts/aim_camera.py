"""Live picture of the table camera, to aim and focus it by hand. Nothing moves.

Point the cross at the table about 20 cm in front of the arm, then turn the lens until the sharpness is as
high as it gets. The first and, after closing the window, the last picture are saved as data/arm/aimed.png.

Run it from a terminal that may use the camera; macOS asks the first time. The Mac's own camera stays off.
"""

import sys
import tkinter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

from find_clear_fetch.perception.table_camera import LAG, Webcam, cameras_named

KIT = "icspring"  # name of the cameras that came with the arm
FILE = Path("data/arm/aimed.png")
WIDE = 1280  # the other camera of the kit, for the gripper, only has small pictures
SHOWN = 0.75  # size of the window compared with the picture
CROSS, BAR = 25, (430, 44)  # pixels
RED = {"fill": "red", "width": 3}


def table_camera() -> Webcam:
    """The camera of the kit that has large pictures."""
    for number in cameras_named(KIT):
        webcam = Webcam(number)
        _, picture = webcam()
        if picture is not None and picture.shape[1] == WIDE:
            print(f"camera {number}", flush=True)
            return webcam
        webcam.close()
    sys.exit("The table camera is not plugged in.")


def sharpness(picture: np.ndarray) -> float:
    """Higher when edges in the middle of the picture are crisp."""
    h, w = picture.shape[:2]
    middle = cv2.cvtColor(picture[h // 4 : -h // 4, w // 4 : -w // 4], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(middle, cv2.CV_64F).var())


def show(webcam: Webcam) -> np.ndarray:
    """Show the camera until the window is closed. Returns the last picture."""
    window = tkinter.Tk()
    window.title("Aim and focus the camera, then close this window")
    window.attributes("-topmost", True)
    _, last = webcam()
    best, since_change = 0.0, 0
    height, width = (round(n * SHOWN) for n in last.shape[:2])
    canvas = tkinter.Canvas(window, width=width, height=height)
    canvas.pack()

    def refresh() -> None:
        nonlocal last, best, since_change
        _, last = webcam()
        since_change += 1
        if webcam.light and since_change > LAG // 5 and webcam.light.adjust(last):
            since_change = 0
        now = sharpness(last)
        best = max(best, now)
        small = cv2.resize(cv2.cvtColor(last, cv2.COLOR_BGR2RGB), (width, height))
        window.photo = ImageTk.PhotoImage(Image.fromarray(small))
        x, y = width / 2, height / 2
        canvas.delete("all")
        canvas.create_image(0, 0, image=window.photo, anchor="nw")
        canvas.create_line(x - CROSS, y, x + CROSS, y, **RED)
        canvas.create_line(x, y - CROSS, x, y + CROSS, **RED)
        canvas.create_rectangle(0, 0, *BAR, fill="black")
        text = f"sharpness {now:.0f}   best {best:.0f}"
        canvas.create_text(12, BAR[1] / 2, text=text, anchor="w", fill="white", font=("Helvetica", 24))
        window.after(1, refresh)

    refresh()
    window.mainloop()
    return last


def main() -> None:
    """Open the window, then save the last picture."""
    webcam = table_camera()
    FILE.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FILE), webcam()[1])
    try:
        picture = show(webcam)
    finally:
        webcam.close()
    cv2.imwrite(str(FILE), picture)
    print(f"saved {FILE}, sharpness {sharpness(picture):.0f}")


if __name__ == "__main__":
    main()
