"""A simulated table with snacks, seen through the hand camera."""

import cv2
import mujoco
import numpy as np

from find_clear_fetch.perception.hand_camera import HEIGHT, WIDTH, HandCamera
from find_clear_fetch.robot.sim import SimRobot

from .arm import GRIPPER_CLOSED, REST
from .scene import Placement, build_model

TABLE, SNACK = (166, 175, 208), (5, 12, 58)  # blue, green, red
RADIUS = 0.0078


class SnackTable:
    def __init__(self, spots: np.ndarray, camera: HandCamera):
        size = (2 * RADIUS, 2 * RADIUS, 0.011)
        self.names = [f"snack{i}" for i in range(len(spots))]
        places = {n: Placement("snack", x, y, 0, size) for n, (x, y) in zip(self.names, spots, strict=True)}
        self.model, self.camera = build_model(places), camera
        self.model.opt.cone, self.model.opt.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 20
        self.model.opt.noslip_iterations = 8
        self.data = mujoco.MjData(self.model)
        self.robot = SimRobot(self.model, self.data)
        self.robot.reset(REST, GRIPPER_CLOSED)

    def spots(self) -> np.ndarray:
        return np.array([self.data.body(n).xpos.copy() for n in self.names])

    def put(self, i: int, spot: np.ndarray) -> None:
        """Snack number `i` lies at this place now, as if it had fallen there."""
        a, v = self.model.joint(self.names[i]).qposadr[0], self.model.joint(self.names[i]).dofadr[0]
        self.data.qpos[a : a + 7] = [*spot, 0.0056, 1, 0, 0, 0]
        self.data.qvel[v : v + 6] = 0

    def look(self) -> np.ndarray:
        """What the hand camera shows: every snack as a dark disc."""
        hand = self.data.body("gripper")
        rot, picture = hand.xmat.reshape(3, 3), np.full((HEIGHT, WIDTH, 3), TABLE, np.uint8)
        t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        for x, y, z in self.spots():
            rim = np.column_stack([x + RADIUS * np.cos(t), y + RADIUS * np.sin(t), np.full(24, z)])
            pixels = self.camera.project(rim, hand.xpos, rot)
            if np.isfinite(pixels).all() and np.abs(pixels).max() < 3000:
                cv2.fillPoly(picture, [pixels.astype(np.int32)], SNACK)
        return picture


def scattered(count: int, seed: int = 0, room: float = 0.026) -> np.ndarray:
    """Places for snacks in front of the arm on its right side."""
    rng, spots = np.random.default_rng(seed), []
    for _ in range(20_000):
        spot = rng.uniform([0.09, -0.38], [0.24, -0.24])
        if all(np.linalg.norm(spot - s) > room for s in spots):
            spots.append(spot)
        if len(spots) == count:
            return np.array(spots)
    raise ValueError(f"no room for {count} snacks")
