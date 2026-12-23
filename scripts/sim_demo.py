"""Record the clear-and-fetch sequence: demo view on the left, the robot's own camera on the right.

Usage: python scripts/sim_demo.py --seed 0 --out results/sim_demo.mp4
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from find_clear_fetch.sim.fetch import run_fetch
from find_clear_fetch.sim.scene import CAMERA, DEMO_CAMERA

FPS, SPEEDUP, SIZE = 25, 2, (480, 640)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", choices=["mouse", "remote"], default="mouse")
    parser.add_argument("--out", type=Path, default=Path("results/sim_demo.mp4"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with imageio.get_writer(args.out, fps=FPS, quality=8) as video:

        def make_recorder(model, data):
            renderer = mujoco.Renderer(model, *SIZE)
            every = round(SPEEDUP / FPS / model.opt.timestep)
            count = 0

            def record() -> None:
                nonlocal count
                if count % every == 0:
                    views = []
                    for camera in (DEMO_CAMERA, CAMERA):
                        renderer.update_scene(data, camera)
                        views.append(renderer.render().copy())
                    video.append_data(np.hstack(views))
                count += 1

            return record

        result = run_fetch(args.seed, args.target, make_recorder)
    print(f"{result.note}; target visible {result.visible_before:.0%} -> {result.visible_after:.0%}")
    print(f"saved {args.out} ({SPEEDUP}x speed)")


if __name__ == "__main__":
    main()
