"""Tabletop scenes: the SO-101 arm, a hidden target and clutter in front of it.

The arm base sits at the origin and reaches along +x. The camera stands on the far side of the table and looks
back at the arm, so an upright object hides whatever lies between it and the arm.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .bottles import AMBER, add_cap, add_label, draw_label

ARM_XML = Path(__file__).resolve().parents[3] / "third_party/robotstudio_so101/so101.xml"
CAMERA, DEMO_CAMERA = "table_cam", "demo_cam"
CAMERA_EYE = (0.72, 0.0, 0.27)


@dataclass(frozen=True)
class ObjectType:
    """Rough real-world size in metres and mass in kg."""

    size: tuple[float, float, float]  # full extent along x, y, z
    mass: float
    rgba: tuple[float, float, float, float]
    is_round: bool = False


OBJECTS = {
    "mouse": ObjectType((0.095, 0.058, 0.034), 0.09, (0.12, 0.12, 0.14, 1)),
    "remote": ObjectType((0.150, 0.042, 0.020), 0.10, (0.25, 0.25, 0.30, 1)),
    "banana": ObjectType((0.150, 0.036, 0.036), 0.12, (0.95, 0.80, 0.20, 1)),
    "teddy bear": ObjectType((0.080, 0.050, 0.060), 0.05, (0.55, 0.35, 0.20, 1)),
    "cup": ObjectType((0.076, 0.076, 0.095), 0.20, (0.85, 0.30, 0.25, 1), is_round=True),
    "bottle": ObjectType((0.050, 0.050, 0.090), 0.05, AMBER, is_round=True),
}


@dataclass(frozen=True)
class Placement:
    kind: str
    x: float
    y: float
    yaw: float = 0.0
    size: tuple[float, float, float] | None = None  # overrides the usual size of this kind
    printed: tuple[str, str, str, str] | None = None  # name, strength, small print and colour of a label


def build_model(placements: dict[str, Placement], hand_camera: np.ndarray | None = None) -> mujoco.MjModel:
    """Build a scene with one free body per placement, named by its key.

    `hand_camera` is the middle of the real camera in the gripper's frame. It is bigger than the one in the
    arm's model and once hit the forearm.
    """
    if not ARM_XML.exists():
        raise FileNotFoundError(f"{ARM_XML} is missing; run scripts/fetch_arm_model.py first")
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    spec.visual.headlight.ambient[:] = 0.35
    spec.visual.headlight.diffuse[:] = 0.4
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720

    if hand_camera is not None:
        gripper = next(b for b in spec.bodies if b.name == "gripper")
        ball = mujoco.mjtGeom.mjGEOM_SPHERE
        gripper.add_geom(name="real_camera", type=ball, size=[0.028, 0, 0], pos=hand_camera, mass=1e-4)

    world = spec.worldbody
    world.add_light(pos=[0.4, -0.5, 1.5], dir=[-0.1, 0.35, -1], diffuse=[0.6, 0.6, 0.6])
    world.add_geom(
        name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05], rgba=[0.80, 0.74, 0.66, 1]
    )
    _add_camera(world, CAMERA, eye=CAMERA_EYE, look_at=[0.20, 0.0, 0.02], fovy=42)
    _add_camera(world, DEMO_CAMERA, eye=[0.62, -0.58, 0.42], look_at=[0.16, 0.0, 0.07], fovy=42)

    for name, p in placements.items():
        kind = OBJECTS[p.kind]
        half = np.array(p.size or kind.size) / 2
        body = world.add_body(
            name=name, pos=[p.x, p.y, half[2] + 0.001], quat=[np.cos(p.yaw / 2), 0, 0, np.sin(p.yaw / 2)]
        )
        body.add_freejoint(name=name)
        shape = mujoco.mjtGeom.mjGEOM_CYLINDER if kind.is_round else mujoco.mjtGeom.mjGEOM_BOX
        size = [half[0], half[2], 0] if kind.is_round else half
        body.add_geom(
            name=name, type=shape, size=size, mass=kind.mass, rgba=kind.rgba, friction=[0.6, 0.005, 1e-4]
        )
        if p.kind == "bottle":
            body.geoms[0].condim = 6  # with rolling friction, or a fallen bottle would roll for ever
            body.geoms[0].friction = [0.6, 0.005, 0.0005]
        if p.printed:
            add_label(spec, body, name, half[0], 2 * half[2], draw_label(*p.printed))
            add_cap(body, name, half[0], 2 * half[2])
    return spec.compile()


def _add_camera(world, name, eye, look_at, fovy) -> None:
    back = np.subtract(eye, look_at)
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    world.add_camera(name=name, pos=eye, xyaxes=[*right, *np.cross(back, right)], fovy=fovy)


def visible_fraction(model: mujoco.MjModel, data: mujoco.MjData, name: str, size=(360, 640)) -> float:
    """Share of an object's silhouette in the table camera that nothing else covers."""
    target = model.geom(name).id
    options = mujoco.MjvOption()
    with mujoco.Renderer(model, *size) as renderer:
        renderer.enable_segmentation_rendering()

        def count() -> int:
            renderer.update_scene(data, CAMERA, options)
            seg = renderer.render()
            is_geom = seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
            return int(np.count_nonzero(is_geom & (seg[..., 0] == target)))

        seen = count()
        # Hide everything except the target to get its full silhouette.
        groups = model.geom_group.copy()
        try:
            model.geom_group[:] = 5
            model.geom_group[target] = 0
            alone = count()
        finally:
            model.geom_group[:] = groups
    return seen / alone if alone else 0.0
