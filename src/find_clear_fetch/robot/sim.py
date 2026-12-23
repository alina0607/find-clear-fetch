"""The arm in MuJoCo."""

from collections.abc import Callable

import mujoco
import numpy as np

from . import JOINTS


class SimRobot:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, on_step: Callable[[], None] | None = None):
        self.model, self.data, self.on_step = model, data, on_step
        self.period = model.opt.timestep
        self._q = np.array([model.joint(j).qposadr[0] for j in JOINTS])
        self._ctrl = np.array([model.actuator(j).id for j in JOINTS])
        self._grip_q, self._grip_ctrl = model.joint("gripper").qposadr[0], model.actuator("gripper").id

    def reset(self, joints: np.ndarray, gripper: float) -> None:
        self.data.qpos[self._q] = joints
        self.commanded, self.commanded_gripper = np.array(joints, float), gripper
        self.data.ctrl[self._ctrl], self.data.ctrl[self._grip_ctrl] = joints, gripper
        mujoco.mj_forward(self.model, self.data)

    def command(self, joints: np.ndarray | None = None, gripper: float | None = None) -> None:
        if joints is not None:
            self.commanded = np.array(joints, float)
        if gripper is not None:
            self.commanded_gripper = float(gripper)
        self.data.ctrl[self._ctrl] = self.commanded
        self.data.ctrl[self._grip_ctrl] = self.commanded_gripper
        self.before_step()
        mujoco.mj_step(self.model, self.data)
        if self.on_step:
            self.on_step()

    def before_step(self) -> None:
        """Hook for injected faults."""

    def joints(self) -> np.ndarray:
        return self.data.qpos[self._q].copy()

    def gripper(self) -> float:
        return float(self.data.qpos[self._grip_q])

    def now(self) -> float:
        return float(self.data.time)
