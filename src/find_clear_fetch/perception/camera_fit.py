"""Find out where the table camera stands, by looking at the fingertip of the arm.

The arm is switched off and moved by hand. In each pose the camera takes a picture, the joint angles are read,
and the tip of the fixed finger is clicked in the picture afterwards. That ties the camera to the arm itself,
so nothing has to be measured with a ruler. In most poses the tip touches the table, which is flat, and this
shows by how much the zero of the shoulder, elbow and wrist is off. A few poses in the air settle how high and
how far away the camera is.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import least_squares

from find_clear_fetch.robot import JOINTS
from find_clear_fetch.sim.arm import FIXED_TIP_X, TIP_Z
from find_clear_fetch.sim.scene import CAMERA_EYE

from .table_camera import LOOKS_AT, Lens

CORRECTED = [1, 2, 3]  # shoulder lift, elbow and wrist; the table says nothing about the other two
FEWEST = 7, 3  # poses on the table and in the air
# How far off each thing usually is, used to weigh them against each other.
CLICK, TOUCH, ZERO, BEND = 1.5, 0.002, np.radians(3), 0.15  # pixels at 720 lines, metres, radians, none


FACING = 0.4  # how much of a direction may point at the camera before that part hides the fingertip


class Fingertip:
    """Where the tip of the fixed finger is, from the joint angles."""

    def __init__(self, model: mujoco.MjModel):
        self.model, self.data = model, mujoco.MjData(model)
        self.at = [model.joint(j).qposadr[0] for j in JOINTS]
        self.hand = model.body("gripper").id

    def __call__(self, joints: np.ndarray) -> np.ndarray:
        self.data.qpos[self.at] = joints
        mujoco.mj_kinematics(self.model, self.data)
        turn = self.data.xmat[self.hand].reshape(3, 3)
        return self.data.xpos[self.hand] + turn @ [FIXED_TIP_X, 0, TIP_Z]

    def hidden(self, joints: np.ndarray) -> bool:
        """Whether something is between the fingertip and a camera that stands opposite the arm."""
        self(joints)
        # Next to the fixed finger, the moving one is on the x side and the wrist camera on the y side.
        return bool(self.data.xmat[self.hand][:2].max() > FACING)


@dataclass(frozen=True)
class Fit:
    lens: Lens
    offset: np.ndarray  # radians to add to each joint
    pixels: (
        np.ndarray
    )  # distance between each click and where the mark should appear, in the picture's pixels
    heights: np.ndarray  # metres of each touched mark above the table; should be 0
    lifted: np.ndarray  # the same height, judged only by the other poses
    errors: np.ndarray  # metres between each mark and where the camera would place it without having used it


def fit(
    clicks: np.ndarray, joints: np.ndarray, touching: np.ndarray, size: tuple[int, int], tip: Fingertip
) -> Fit:
    """`clicks` are (column, row) of the tip in pictures of `size` (height, width), one per pose."""
    if touching.sum() < FEWEST[0] or (~touching).sum() < FEWEST[1]:
        raise ValueError(f"at least {FEWEST[0]} poses on the table and {FEWEST[1]} in the air are needed")
    everything = np.arange(len(clicks))
    best = _solve(clicks, joints, touching, size, tip, everything, _starts())
    errors, lifted = [], []
    for i in np.nonzero(touching)[0]:
        q = _solve(clicks, joints, touching, size, tip, np.delete(everything, i), [best])
        lens, offset = _unpack(q)
        here = tip(joints[i] + offset)
        errors.append(np.linalg.norm(on_table(lens, clicks[i], size) - here[:2]))
        lifted.append(here[2])
    lens, offset = _unpack(best)
    tips = np.array([tip(q + offset) for q in joints])
    pixels = np.linalg.norm(lens.project(tips, *size) - clicks, axis=1)
    return Fit(lens, offset, pixels, tips[touching, 2], np.array(lifted), np.array(errors))


def on_table(lens: Lens, click: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Point of the table that appears at `click`."""
    height, width = size
    bent = (np.asarray(click, float) - [width / 2, height / 2]) / (lens.focal * height)
    straight = bent.copy()
    for _ in range(20):
        straight = bent / (1 + lens.bend * (straight**2).sum())
    ray = lens.axes @ [straight[0], -straight[1], -1]
    return (lens.position - ray * lens.position[2] / ray[2])[:2]


def _starts() -> list[np.ndarray]:
    """Guesses around the place where the camera should stand, for narrow and wide lenses."""
    return [
        np.array([*(np.array(CAMERA_EYE) + shift), 0, 0, 0, np.log(focal), 0, 0, 0, 0])
        for shift in ([0, 0, 0], [0, 0.2, 0.1], [0, -0.2, 0.1])
        for focal in (0.8, 1.3)
    ]


def _unpack(q: np.ndarray) -> tuple[Lens, np.ndarray]:
    eye = q[:3]
    back = eye - LOOKS_AT
    back = back / np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    axes = np.column_stack([right, np.cross(back, right), back])
    turn, angle = np.zeros(9), np.linalg.norm(q[3:6])
    quat = np.array([1.0, 0, 0, 0])
    if angle > 1e-12:
        mujoco.mju_axisAngle2Quat(quat, q[3:6] / angle, angle)
    mujoco.mju_quat2Mat(turn, quat)
    offset = np.zeros(5)
    offset[CORRECTED] = q[8:11]
    return Lens(eye.copy(), axes @ turn.reshape(3, 3), float(np.exp(q[6])), float(q[7])), offset


def _solve(clicks, joints, touching, size, tip, use, starts) -> np.ndarray:
    pixel = CLICK * size[0] / 720

    def misfit(q):
        lens, offset = _unpack(q)
        tips = np.array([tip(joints[i] + offset) for i in use])
        clicked = (lens.project(tips, *size) - clicks[use]) / pixel
        return np.concatenate(
            [clicked.ravel(), tips[touching[use], 2] / TOUCH, offset[CORRECTED] / ZERO, [lens.bend / BEND]]
        )

    solutions = [least_squares(misfit, s, x_scale="jac", max_nfev=200) for s in starts]
    return min(solutions, key=lambda r: r.cost).x
