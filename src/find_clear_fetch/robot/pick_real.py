"""Picking up a snack with the physical arm, by the same policies and from the same view as in training."""

from collections.abc import Callable

import mujoco
import numpy as np

from find_clear_fetch.learning.pick_env import (
    ACTIONS,
    LIMIT,
    MOVE,
    OPEN,
    SHUT,
    STEP,
    TOOL,
    follow,
    hand_state,
    patch_on_table,
)
from find_clear_fetch.perception.hand_camera import HandCamera, in_picture, snack_mask
from find_clear_fetch.sim.arm import Arm

LOWEST = 0.004  # metres, lowest height the fingertips are sent to
PRESSED = 0.004  # metres the fingertips may lag behind before they count as pressing on the table


class RealPick:
    """One attempt, starting with open fingers above a snack. `look` returns the newest hand picture."""

    def __init__(self, arm: Arm, camera: HandCamera, look: Callable[[], np.ndarray]):
        self.arm, self.camera, self.look = arm, camera, look
        rot, tip = self._hand()
        self.goal, self.yaw = tip.copy(), float(np.arctan2(rot[1, 0], rot[0, 0]))
        self.jaw, self.squeeze, self.before = arm.robot.commanded_gripper, 0.0, 0.0
        self.last, self.time = np.zeros(ACTIONS), 0
        self.trace: list[dict] = []  # what it saw, did and felt, to compare with the simulation

    def _hand(self) -> tuple[np.ndarray, np.ndarray]:
        """Turn of the hand and place of the fingertips, from the measured joints."""
        d = self.arm._scratch
        d.qpos[:] = self.arm.scene
        d.qpos[self.arm.qadr] = self.arm.robot.joints()
        mujoco.mj_kinematics(self.arm.model, d)
        self.body = d.xpos[self.arm.body].copy()
        rot = d.xmat[self.arm.body].reshape(3, 3).copy()
        return rot, self.body + rot @ TOOL

    def observe(self) -> np.ndarray:
        picture = self.look()
        rot, tip = self._hand()
        jaws = self.arm.robot.gripper(), self.jaw, self.squeeze, self.before
        state = hand_state(tip, rot, self.goal[2], self.goal - tip, jaws, self.time, self.last)
        seen = np.concatenate([read_patch(picture, self.camera, self.body, rot, tip), state])
        self.trace.append({"seen": seen, "tip": tip, "goal": self.goal.copy(), "yaw": self.yaw})
        return seen

    def step(self, action: np.ndarray) -> tuple[np.ndarray, bool]:
        """Carry out one decision. The second result says whether time is up."""
        action = np.clip(action, -1, 1)
        change = action * MOVE
        across, along = np.cos(self.yaw), np.sin(self.yaw)
        _, tip = self._hand()
        if tip[2] - self.goal[2] > PRESSED:
            change[2] = max(change[2], 0.0)  # it already stands on something
        self.goal[0] += across * change[0] - along * change[1]
        self.goal[1] += along * change[0] + across * change[1]
        self.goal[2] = np.clip(self.goal[2] + change[2], LOWEST, 0.065)
        self.yaw += change[3]
        self.jaw = float(np.clip(self.jaw + change[4], SHUT, OPEN + 0.02))
        robot = self.arm.robot
        begin, jaw = robot.commanded.copy(), robot.commanded_gripper
        end = follow(self.arm, begin, self.goal, self.yaw)
        ticks = max(1, round(STEP / robot.period))
        self.before = self.squeeze
        for k in range(1, ticks + 1):
            robot.command(begin + (end - begin) * k / ticks, jaw + (self.jaw - jaw) * k / ticks)
        self.squeeze = robot.gripper() - robot.commanded_gripper
        self.last, self.time = action.copy(), self.time + 1
        return self.observe(), self.time >= LIMIT


def read_patch(picture, camera: HandCamera, hand, rot, tip) -> np.ndarray:
    """The part of the picture's snack mask around the fingertips, laid out on the table."""
    pixels = camera.project(patch_on_table(tip, rot), hand, rot)
    seen, patch = in_picture(pixels), np.zeros(len(pixels), np.float32)
    column, row = np.nan_to_num(pixels[seen]).astype(int).T
    patch[seen] = snack_mask(picture)[row, column]
    return patch
