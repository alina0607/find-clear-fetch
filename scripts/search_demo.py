"""Two policies on the same table, side by side, with a top view of where the target could still be.

Usage: python scripts/search_demo.py --seed 1000 --left frontmost --right belief
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from find_clear_fetch.search.policies import Belief
from find_clear_fetch.sim.scene import DEMO_CAMERA
from find_clear_fetch.sim.search_task import SearchTask

FPS, SPEEDUP, WIDTH, HEIGHT = 25, 4, 640, 480
TITLES = {
    "nearest": "Rule: nearest cup first",
    "frontmost": "Rule: cup closest to the camera first",
    "largest": "Rule: largest cup first",
    "belief": "Reasoning about hiding places",
}
MAP, SCALE, MAP_X, MAP_Y = (190, 150), 500, 0.05, 0.19


def draw_map(image: Image.Image, task: SearchTask, belief: Belief, found: bool) -> None:
    """Top view: orange dots are places the target could still be, circles are cups."""
    left, top = WIDTH - MAP[0] - 12, HEIGHT - MAP[1] - 12
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rectangle([left, top, left + MAP[0], top + MAP[1]], fill=(20, 24, 32, 215))

    def at(x, y):
        return left + (y + MAP_Y) * SCALE, top + (x - MAP_X) * SCALE

    if not found:
        for x, y, _ in belief.hiding_places(task.present)[:700]:
            u, v = at(x, y)
            draw.ellipse([u - 1.5, v - 1.5, u + 1.5, v + 1.5], fill=(255, 170, 60, 150))
    for i in task.present:
        (u, v), r = at(*task.cup_xy(i)), task.clutter.cups[i].radius * SCALE
        if left < u - r and u + r < left + MAP[0] and top < v - r and v + r < top + MAP[1]:
            draw.ellipse([u - r, v - r, u + r, v + r], outline=(235, 110, 95, 255), width=2)


def record(seed: int, policy: str) -> tuple[list[np.ndarray], object]:
    frames: list[np.ndarray] = []
    font, small = ImageFont.load_default(22), ImageFont.load_default(17)

    def make_recorder(task: SearchTask):
        renderer = mujoco.Renderer(task.model, HEIGHT, WIDTH)
        belief = Belief(task.clutter.cups, seed)
        every, count = round(SPEEDUP / FPS / task.model.opt.timestep), 0

        def on_step() -> None:
            nonlocal count
            count += 1
            if count % every:
                return
            renderer.update_scene(task.data, DEMO_CAMERA)
            image = Image.fromarray(renderer.render())
            draw_map(image, task, belief, task.result.found)
            draw = ImageDraw.Draw(image)
            status = "found" if task.result.found else "searching"
            draw.text((14, 10), TITLES[policy], fill="white", font=font)
            line = f"cups moved: {len(task.result.order)}   {status}   {task.data.time:.0f} s"
            draw.text((14, 40), line, fill=(255, 200, 120), font=small)
            frames.append(np.asarray(image))

        return on_step

    result = SearchTask(seed, policy, make_recorder=make_recorder).run()
    return frames, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--left", choices=TITLES, default="frontmost")
    parser.add_argument("--right", choices=TITLES, default="belief")
    parser.add_argument("--out", type=Path, default=Path("results/search_demo.mp4"))
    args = parser.parse_args()

    (a, left), (b, right) = record(args.seed, args.left), record(args.seed, args.right)
    length = max(len(a), len(b)) + FPS
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(args.out, fps=FPS, quality=8) as video:
        for k in range(length):  # the faster side holds its last frame
            video.append_data(np.hstack([a[min(k, len(a) - 1)], b[min(k, len(b) - 1)]]))
    print(left, right, f"saved {args.out} ({SPEEDUP}x speed)", sep="\n")


if __name__ == "__main__":
    main()
