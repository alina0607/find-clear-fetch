"""Two policies on the same table, side by side, with what each one is thinking.

The inset is the picture from the robot's own camera. For the learned policy, the glow shows where the network
expects the target and the numbers are its estimates that moving a cup uncovers it.

Usage: python scripts/search_demo.py --seed 1000 --left frontmost --right learned
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from find_clear_fetch.learning.policy import camera_model
from find_clear_fetch.learning.render import IMAGE_SIZE, project
from find_clear_fetch.sim.scene import CAMERA, DEMO_CAMERA
from find_clear_fetch.sim.search_task import SearchTask

FPS, SPEEDUP, WIDTH, HEIGHT = 25, 4, 640, 480
INSET = (272, 163)
TITLES = {
    "nearest": "Rule: nearest cup first",
    "frontmost": "Rule: cup closest to the camera first",
    "largest": "Rule: largest cup first",
    "belief": "Geometric planner",
    "learned": "Neural network, from the picture",
}


def draw_inset(image: Image.Image, task: SearchTask, camera_image: np.ndarray, small) -> None:
    inset = Image.fromarray(camera_image).resize(INSET)
    policy = task.policy
    thinking = hasattr(policy, "reveal") and not task.result.found
    if thinking:
        heat = np.sqrt(policy.where / policy.where.max())
        glow = Image.fromarray((heat * 200).astype(np.uint8)).resize(INSET, Image.BICUBIC)
        inset.paste(Image.new("RGB", INSET, (255, 150, 0)), mask=glow)
    draw = ImageDraw.Draw(inset)
    if thinking:
        scale = INSET[0] / IMAGE_SIZE[1]
        for i in task.present:
            cup = task.cups[i]
            u, v = project([cup.x, cup.y, cup.height + 0.02], camera_model()) * scale
            text = f"{policy.reveal[i]:.0%}"
            draw.text(
                (u, v), text, fill="white", font=small, anchor="ms", stroke_width=2, stroke_fill="black"
            )
    draw.rectangle([0, 0, INSET[0] - 1, INSET[1] - 1], outline="white")
    image.paste(inset, (WIDTH - INSET[0] - 10, HEIGHT - INSET[1] - 10))


def record(seed: int, policy: str, strict: bool) -> tuple[list[np.ndarray], object]:
    frames: list[np.ndarray] = []
    font, small = ImageFont.load_default(22), ImageFont.load_default(16)

    def make_recorder(task: SearchTask):
        renderer = mujoco.Renderer(task.model, HEIGHT, WIDTH)
        robot_eye = mujoco.Renderer(task.model, 288, 480)
        every, count = round(SPEEDUP / FPS / task.model.opt.timestep), 0

        def on_step() -> None:
            nonlocal count
            count += 1
            if count % every:
                return
            renderer.update_scene(task.data, DEMO_CAMERA)
            image = Image.fromarray(renderer.render())
            robot_eye.update_scene(task.data, CAMERA)
            draw_inset(image, task, robot_eye.render(), small)
            draw = ImageDraw.Draw(image)
            status = "found" if task.result.found else "searching"
            draw.text((14, 10), TITLES[policy], fill="white", font=font)
            line = f"cups moved: {len(task.result.order)}   {status}   {task.data.time:.0f} s"
            draw.text((14, 40), line, fill=(255, 200, 120), font=small)
            frames.append(np.asarray(image))

        return on_step

    result = SearchTask(seed, policy, make_recorder=make_recorder, strict=strict).run()
    return frames, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--left", choices=TITLES, default="frontmost")
    parser.add_argument("--right", choices=TITLES, default="learned")
    parser.add_argument("--strict", action="store_true", help="nothing of the target shows at the start")
    parser.add_argument("--out", type=Path, default=Path("results/search_demo.mp4"))
    args = parser.parse_args()

    a, left = record(args.seed, args.left, args.strict)
    b, right = record(args.seed, args.right, args.strict)
    length = max(len(a), len(b)) + FPS
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(args.out, fps=FPS, quality=8) as video:
        for k in range(length):  # the faster side holds its last frame
            video.append_data(np.hstack([a[min(k, len(a) - 1)], b[min(k, len(b) - 1)]]))
    print(left, right, f"saved {args.out} ({SPEEDUP}x speed)", sep="\n")


if __name__ == "__main__":
    main()
