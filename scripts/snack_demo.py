"""Film the simulated arm while it lays snacks out as a pattern, with the trained networks.

Usage: python scripts/snack_demo.py --kind heart --count 12 --out results/snack_demo.mp4
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco

from find_clear_fetch.learning.grasp_score import SCORER, GraspScore
from find_clear_fetch.learning.pattern import KINDS, PatternPlanner
from find_clear_fetch.learning.pick_net import Learned
from find_clear_fetch.perception.hand_camera import HandCamera
from find_clear_fetch.robot.arranger import Arranger
from find_clear_fetch.robot.snack_hand import SnackHand, snack_arm
from find_clear_fetch.sim.snack_table import SnackTable, scattered

FPS, SPEEDUP, SIZE = 20, 6, (480, 640)


def view() -> mujoco.MjvCamera:
    """From above on the far side of the table, with the pile and the pattern in the picture."""
    camera = mujoco.MjvCamera()
    camera.lookat[:] = 0.20, -0.11, 0.02
    camera.distance, camera.azimuth, camera.elevation = 0.62, 180, -58
    return camera


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=KINDS, default="heart")
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/snack_demo.mp4"))
    p.add_argument("--still", type=Path, help="also keep the last picture here")
    args = p.parse_args()

    camera = HandCamera.load()
    table = SnackTable(scattered(args.count + 4, args.seed), camera)
    renderer, eye = mujoco.Renderer(table.model, *SIZE), view()
    every, count = round(SPEEDUP / FPS / table.model.opt.timestep), 0
    with imageio.get_writer(args.out, fps=FPS, quality=7) as video:

        def record() -> None:
            nonlocal count
            if count % every == 0:
                renderer.update_scene(table.data, eye)
                video.append_data(renderer.render())
            count += 1

        table.robot.on_step = record
        hand = SnackHand(
            snack_arm(table.robot, camera, []), camera, table.look, scorer=GraspScore.load(SCORER)
        )
        policy = Learned.load(Path("models/pick_net.pt"))
        planner = PatternPlanner.load(Path("models/pattern_net.pt"))
        report = Arranger(hand, policy, planner).arrange(args.kind, args.count)
        for _ in range(2 * FPS):  # time to look at it
            renderer.update_scene(table.data, eye)
            video.append_data(renderer.render())
    if args.still:
        renderer.update_scene(table.data, eye)
        imageio.imwrite(args.still, renderer.render())
    print(
        f"{len(report.lying)} of {args.count} lie there: {report.reason}; {table.data.time:.0f} s simulated"
    )


if __name__ == "__main__":
    main()
