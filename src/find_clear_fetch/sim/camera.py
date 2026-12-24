"""The simulated table camera. It hands out pictures and object masks, never positions.

It stands in for a real camera plus RF-DETR, with that detector's measured limits: the target gets a mask only
once half of it shows, mask edges are ragged, and the camera stands slightly off from where it should be.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from find_clear_fetch.perception.pose import Camera
from find_clear_fetch.search.clutter import FOUND_AT

from .scene import CAMERA

PICTURE_SIZE = (288, 480)  # height, width; three times what the search network sees
MIN_PIXELS = 60


@dataclass(frozen=True)
class Frame:
    time: float
    image: np.ndarray
    masks: list[tuple[str, np.ndarray]]


class SimCamera:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, kinds: dict[str, str], seed: int = 0):
        """`kinds` maps body names to the label a detector would give them."""
        self.model, self.data, self.kinds = model, data, kinds
        self.rng = np.random.default_rng(seed + 30_000)
        self.renderer = mujoco.Renderer(model, *PICTURE_SIZE)
        cam = model.camera(CAMERA)
        axes = np.zeros(9)
        mujoco.mju_quat2Mat(axes, cam.quat)
        height, width = PICTURE_SIZE
        focal = height / 2 / np.tan(np.radians(float(cam.fovy[0])) / 2)
        self.believed = Camera(cam.pos.copy(), axes.reshape(3, 3), focal, height, width)
        # Calibration is never perfect: 2 mm and 0.2 degrees per axis.
        model.cam_pos[cam.id] += self.rng.normal(0, 0.002, 3)
        turn, out, vector = np.zeros(4), np.zeros(4), np.radians(self.rng.normal(0, 0.2, 3))
        mujoco.mju_axisAngle2Quat(turn, vector / np.linalg.norm(vector), np.linalg.norm(vector))
        mujoco.mju_mulQuat(out, model.cam_quat[cam.id], turn)
        model.cam_quat[cam.id] = out
        mujoco.mj_forward(model, data)

    def look(self) -> Frame:
        self.renderer.update_scene(self.data, CAMERA)
        image = self.renderer.render().copy()
        ids = self._ids()
        masks = []
        for name, label in self.kinds.items():
            geom = self.model.geom(name).id
            mask = ids == geom
            if mask.sum() < MIN_PIXELS:
                continue
            if label != "cup" and mask.sum() < FOUND_AT * self._alone(geom):
                continue
            masks.append((label, self._ragged(mask)))
        return Frame(float(self.data.time), image, masks)

    def close(self) -> None:
        self.renderer.close()

    def _ids(self) -> np.ndarray:
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, CAMERA)
        seg = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        geoms = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        # A bottle's cap and label count as the bottle: the first shape of a body stands for all of it.
        first = self.model.body_geomadr[self.model.geom_bodyid]
        return np.where(geoms >= 0, first[geoms], -1)

    def _alone(self, geom: int) -> int:
        """Pixels the object would cover if nothing stood in front of it."""
        groups = self.model.geom_group.copy()
        try:
            self.model.geom_group[:] = 5
            self.model.geom_group[self.model.geom_bodyid == self.model.geom_bodyid[geom]] = 0
            return int((self._ids() == geom).sum())
        finally:
            self.model.geom_group[:] = groups

    def _ragged(self, mask: np.ndarray) -> np.ndarray:
        """Shift each stretch of the outline in or out by up to about a pixel."""
        padded = np.pad(mask, 1).astype(float)
        soft = sum(np.roll(padded, s, axis=a) for a in (0, 1) for s in (-1, 1)) / 4
        noise = self.rng.uniform(-0.5, 0.5, (mask.shape[0] // 8 + 2, mask.shape[1] // 8 + 2))
        noise = np.kron(noise, np.ones((8, 8)))[: padded.shape[0], : padded.shape[1]]
        return ((padded + soft) / 2 + 0.8 * noise > 0.5)[1:-1, 1:-1]
