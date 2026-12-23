"""The full sequence with known object positions: clear the cup, check the view, fetch the target.

This is the scaffold that search policies plug into. Nothing here is learned, and the poses come straight from
the simulator rather than from the camera.
"""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from .arm import Arm, Unreachable
from .scene import CAMERA_EYE, OBJECTS, Placement, build_model, visible_fraction
from .trials import LIFTED, grasp_height

DROP_X, SIDE_Y = 0.22, 0.17


@dataclass
class FetchResult:
    seed: int
    ok: bool
    note: str
    visible_before: float
    visible_after: float


def hidden_scene(seed: int, target: str = "mouse") -> dict[str, Placement]:
    """A target near the arm with a cup standing on the line between it and the camera."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform([0.17, -0.05], [0.21, 0.05])
    to_camera = np.array(CAMERA_EYE[:2]) - xy
    cup = xy + to_camera / np.linalg.norm(to_camera) * rng.uniform(0.09, 0.11)
    # Roughly crosswise to the camera, so the cup covers most of it.
    yaw = rng.uniform(-0.4, 0.4)
    return {"target": Placement(target, *xy, yaw), "cup": Placement("cup", *cup)}


def run_fetch(
    seed: int,
    target: str = "mouse",
    make_recorder: Callable[[mujoco.MjModel, mujoco.MjData], Callable[[], None]] | None = None,
) -> FetchResult:
    scene = hidden_scene(seed, target)
    model = build_model(scene)
    data = mujoco.MjData(model)
    arm = Arm.in_sim(model, data, make_recorder(model, data) if make_recorder else None)
    cup_size, target_size = OBJECTS["cup"].size, OBJECTS[target].size
    side = 1 if scene["cup"].y >= 0 else -1

    arm.step(0.5)
    before = visible_fraction(model, data, "target")
    after = before
    try:
        arm.move_aside(
            data.body("cup").xpos, (DROP_X, side * SIDE_Y), width=cup_size[0], height=grasp_height("cup")
        )
        arm.rest()
        after = visible_fraction(model, data, "target")

        body = data.body("target")
        yaw = np.arctan2(body.xmat[3], body.xmat[0])
        arm.grasp(body.xpos, yaw + np.pi / 2, width=target_size[1], height=grasp_height(target))
        if body.xpos[2] - target_size[2] / 2 < LIFTED:
            return FetchResult(seed, False, "not lifted", before, after)
        goal = np.array([DROP_X, -side * SIDE_Y])
        arm.place(goal, np.pi / 2, width=target_size[1], height=grasp_height(target) + 0.004)
        arm.rest()
    except Unreachable as e:
        return FetchResult(seed, False, f"unreachable: {e}", before, after)
    missed = np.linalg.norm(body.xpos[:2] - goal) > 0.04
    return FetchResult(seed, not missed, "missed drop zone" if missed else "ok", before, after)
