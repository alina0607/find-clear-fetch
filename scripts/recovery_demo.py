"""The same table and the same faults, without and with the agent's checks, side by side.

Usage: python scripts/recovery_demo.py --seed 8000 --fault all
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from find_clear_fetch.sim.agent_task import FAULTS, AgentTask
from find_clear_fetch.sim.scene import DEMO_CAMERA

FPS, SPEEDUP, WIDTH, HEIGHT = 25, 4, 640, 480


def record(seed: int, fault: str, recover: bool) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    font, small = ImageFont.load_default(22), ImageFont.load_default(17)
    title = "Checks every step" if recover else "Assumes every step worked"

    def make_recorder(task: AgentTask):
        renderer = mujoco.Renderer(task.model, HEIGHT, WIDTH)
        every, count = round(SPEEDUP / FPS / task.model.opt.timestep), 0

        def on_step() -> None:
            nonlocal count
            count += 1
            if count % every:
                return
            renderer.update_scene(task.data, DEMO_CAMERA)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.text((14, 10), title, fill="white", font=font)
            draw.rectangle([0, HEIGHT - 90, WIDTH, HEIGHT], fill=(20, 20, 20))
            for k, (when, kind, text) in enumerate(task.agent.report.events[-3:]):
                colour = (255, 200, 120) if kind in ("missed", "dropped", "camera", "misplaced") else "white"
                draw.text((14, HEIGHT - 84 + 24 * k), f"{when:4.0f} s  {text}", fill=colour, font=small)
            frames.append(np.asarray(image))

        return on_step

    task = AgentTask(seed, fault, recover, make_recorder=make_recorder)
    outcome = task.run()
    print(title, "| delivered:", outcome.ok, "| says:", outcome.reason)
    image = Image.fromarray(frames[-1])
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, HEIGHT - 90, WIDTH, HEIGHT], fill=(20, 20, 20))
    draw.text((14, HEIGHT - 82), f'It says: "{outcome.reason}"', fill="white", font=small)
    verdict, colour = ("Delivered", (120, 230, 120)) if outcome.ok else ("Not delivered", (255, 110, 110))
    draw.text((14, HEIGHT - 48), verdict, fill=colour, font=font)
    return frames + [np.asarray(image)] * (2 * FPS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=8000)
    parser.add_argument("--fault", choices=FAULTS, default="all")
    parser.add_argument("--out", type=Path, default=Path("results/recovery_demo.mp4"))
    args = parser.parse_args()
    a, b = (record(args.seed, args.fault, recover) for recover in (False, True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(args.out, fps=FPS, quality=8) as video:
        for k in range(max(len(a), len(b)) + FPS):
            video.append_data(np.hstack([a[min(k, len(a) - 1)], b[min(k, len(b) - 1)]]))
    print(f"saved {args.out} ({SPEEDUP}x speed)")


if __name__ == "__main__":
    main()
