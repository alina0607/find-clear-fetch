"""Fast pictures of cluttered tables from the robot's camera, without building a new model per scene."""

import mujoco
import numpy as np

from find_clear_fetch.search.clutter import CUP_COUNTS
from find_clear_fetch.search.geometry import Cup, Pose
from find_clear_fetch.sim.arm import JOINTS, REST
from find_clear_fetch.sim.scene import CAMERA, OBJECTS, Placement, build_model

IMAGE_SIZE = (96, 160)  # height, width
MAX_CUPS = max(CUP_COUNTS)
AWAY = (5.0, 5.0, -5.0)
ARM_COLOURS = [(1, 0.82, 0.12), (0.95, 0.95, 0.95), (0.15, 0.15, 0.15)]


class TableRenderer:
    def __init__(self, target: str = "mouse"):
        placements = {"target": Placement(target, 0.2, 0.0)}
        placements |= {f"cup{i}": Placement("cup", 0.3, 0.1 * i - 0.2) for i in range(MAX_CUPS)}
        self.model = m = build_model(placements)
        self.data = mujoco.MjData(m)
        self.renderer = mujoco.Renderer(m, *IMAGE_SIZE)
        self.half_height = OBJECTS[target].size[2] / 2
        self.joints = [m.joint(j).qposadr[0] for j in JOINTS]
        self.gripper = m.joint("gripper").qposadr[0]
        self.free = {name: m.joint(name).qposadr[0] for name in placements}
        self.cup_geoms = [m.geom(f"cup{i}").id for i in range(MAX_CUPS)]
        self.target_geom, self.table = m.geom("target").id, m.geom("table").id
        self.camera = m.camera(CAMERA).id
        # Printed parts are the light materials, motors the dark ones.
        self.printed = np.flatnonzero(m.mat_rgba[:, :3].max(axis=1) > 0.5)
        fields = ("geom_rgba", "mat_rgba", "light_pos", "light_diffuse", "cam_pos", "cam_quat")
        self.defaults = {f: getattr(m, f).copy() for f in fields}
        self.headlight = m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy()

    def _place(self, name: str, x: float, y: float, z: float, yaw: float = 0.0) -> None:
        a = self.free[name]
        self.data.qpos[a : a + 7] = [x, y, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def render(
        self, cups: list[Cup], target: Pose | None, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """One uint8 RGB image. With `rng`, colours, lights, camera and hand are randomised."""
        m, d = self.model, self.data
        for name, value in self.defaults.items():
            getattr(m, name)[:] = value
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = self.headlight
        d.qpos[self.joints], d.qpos[self.gripper] = REST, 0.0
        if target is None:
            self._place("target", *AWAY)
        else:
            self._place("target", target.x, target.y, self.half_height, target.yaw)
        for i, g in enumerate(self.cup_geoms):
            if i < len(cups):
                c = cups[i]
                m.geom_size[g, :2] = c.radius, c.height / 2
                m.geom_rbound[g] = np.hypot(c.radius, c.height / 2)
                self._place(f"cup{i}", c.x, c.y, c.height / 2)
            else:
                self._place(f"cup{i}", *AWAY)
        if rng is not None:
            self._randomise(rng)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        self.renderer.update_scene(d, self.camera)
        return self.renderer.render().copy()

    def _randomise(self, rng: np.random.Generator) -> None:
        m, d = self.model, self.data
        d.qpos[self.joints] += rng.normal(0, 0.01, len(self.joints))
        d.qpos[self.gripper] = rng.uniform(-0.17, 1.3)
        if rng.random() < 0.8:  # otherwise keep the default look
            shared = rng.uniform(0.05, 1, 3)
            for g in self.cup_geoms:
                m.geom_rgba[g, :3] = shared if rng.random() < 0.5 else rng.uniform(0.05, 1, 3)
            m.geom_rgba[self.target_geom, :3] = rng.uniform(0.03, 0.9) + rng.uniform(-0.03, 0.1, 3)
            m.geom_rgba[self.table, :3] = rng.uniform(0.25, 0.95) * rng.uniform(0.8, 1, 3)
            m.mat_rgba[self.printed, :3] = rng.choice(
                [[1, 0.82, 0.12], [0.95, 0.95, 0.95], [0.15, 0.15, 0.15]]
            )
        m.light_pos[:] += rng.normal(0, [0.3, 0.3, 0.2], m.light_pos.shape)
        m.light_diffuse[:] = rng.uniform(0.3, 0.8)
        m.vis.headlight.ambient[:] = rng.uniform(0.2, 0.5)
        m.vis.headlight.diffuse[:] = rng.uniform(0.2, 0.5)
        m.cam_pos[self.camera] += rng.normal(0, 0.003, 3)
        turn, out = np.zeros(4), np.zeros(4)
        axis = rng.normal(size=3)
        mujoco.mju_axisAngle2Quat(turn, axis / np.linalg.norm(axis), np.radians(rng.normal(0, 0.4)))
        mujoco.mju_mulQuat(out, m.cam_quat[self.camera], turn)
        m.cam_quat[self.camera] = out


def project(points: np.ndarray, model: mujoco.MjModel) -> np.ndarray:
    """Pixel (column, row) of world points [..., 3] in the nominal table camera."""
    cam = model.camera(CAMERA)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, cam.quat)
    local = (np.asarray(points, float) - cam.pos) @ rot.reshape(3, 3)
    height, width = IMAGE_SIZE
    focal = height / 2 / np.tan(np.radians(float(cam.fovy[0])) / 2)
    depth = -local[..., 2]
    column, row = focal * local[..., 0] / depth, -focal * local[..., 1] / depth
    return np.stack([width / 2 + column, height / 2 + row], axis=-1)
