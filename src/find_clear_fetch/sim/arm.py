"""Joint control, inverse kinematics and the skills we need: grasp, place and move aside."""

from collections.abc import Callable

import mujoco
import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
REST = np.array([0.0, -1.7, 1.2, 0.6, 0.0])  # folded up, fingertips 18 cm above the table

# Fingertip geometry in the gripper frame: fingers point along -z and close along x.
FIXED_TIP_X, TIP_Z = -0.008, -0.102
GRIPPER_CLOSED = -0.17

SHOULDER_X = 0.0388
HOVER = 0.13  # fingertip height that clears a cup while travelling
TILTS = np.radians([0, 10, 20, 30, 40, 50, 60, 70])


class Unreachable(Exception):
    """No joint configuration puts the fingertips at the requested pose."""


class Arm:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        on_step: Callable[[], None] | None = None,
    ):
        self.model, self.data, self.on_step = model, data, on_step
        self.qadr = np.array([model.joint(j).qposadr[0] for j in JOINTS])
        self.dadr = np.array([model.joint(j).dofadr[0] for j in JOINTS])
        self.limits = np.array([model.joint(j).range for j in JOINTS])
        self.ctrl = np.array([model.actuator(j).id for j in JOINTS])
        self.grip_ctrl = model.actuator("gripper").id
        self.body = model.body("gripper").id
        self._scratch = mujoco.MjData(model)
        self.reset()

    def reset(self) -> None:
        self.data.qpos[self.qadr] = REST
        self.data.ctrl[self.ctrl] = REST
        self.data.ctrl[self.grip_ctrl] = GRIPPER_CLOSED
        mujoco.mj_forward(self.model, self.data)

    # --- low level -------------------------------------------------------------------------------

    def step(self, seconds: float) -> None:
        for _ in range(round(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
            if self.on_step:
                self.on_step()

    def solve(self, point, yaw: float, tool_x: float, tilt: float = 0.0) -> np.ndarray:
        """Joint angles that put a fingertip-level tool point at `point`.

        `yaw` is the direction the jaws close along and `tool_x` is where the tool point lies between them.
        `tilt` leans the fingers outwards from vertical, away from the base.
        """
        point = np.asarray(point, float)
        # The fingers can only lean within the arm's own plane, and that plane contains the wrist axis rather
        # than the tool point, so the plane's heading is refined a few times.
        heading, goal = 0.0, _rotation([0, 0, 1], yaw)
        for _ in range(5):
            wrist = point - goal @ [tool_x, 0, 0]
            heading = np.arctan2(wrist[1], wrist[0] - SHOULDER_X)
            lean = _rotation([-np.sin(heading), np.cos(heading), 0], -tilt)
            goal = lean @ _rotation([0, 0, 1], yaw)
        tool = np.array([tool_x, 0, TIP_Z])
        d = self._scratch
        for roll in (0.0, 1.5, -1.5):
            d.qpos[self.qadr] = [-heading, -0.3, 0.6, 1.2 - tilt, roll]
            best, stalled = np.inf, 0
            for _ in range(80):
                mujoco.mj_kinematics(self.model, d)
                mujoco.mj_comPos(self.model, d)
                rot = d.xmat[self.body].reshape(3, 3)
                tip = d.xpos[self.body] + rot @ tool
                turn = 0.5 * np.cross(rot, goal, axis=0).sum(axis=1)
                if np.trace(rot.T @ goal) < 0 and np.linalg.norm(turn) < 0.1:
                    turn = turn + 0.3 * goal[:, 2]  # leave the 180 degree saddle point
                error = np.concatenate([point - tip, 0.15 * turn])
                if np.linalg.norm(error[:3]) < 5e-4 and np.linalg.norm(turn) < 5e-3:
                    return d.qpos[self.qadr].copy()
                size = np.linalg.norm(error)
                stalled = 0 if size < 0.98 * best else stalled + 1
                best = min(best, size)
                if stalled > 12:
                    break
                jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
                mujoco.mj_jac(self.model, d, jacp, jacr, tip, self.body)
                jac = np.vstack([jacp[:, self.dadr], 0.15 * jacr[:, self.dadr]])
                dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * np.eye(6), error)
                q = d.qpos[self.qadr] + np.clip(dq, -0.4, 0.4)
                d.qpos[self.qadr] = np.clip(q, self.limits[:, 0], self.limits[:, 1])
        raise Unreachable(f"point {np.round(point, 3)} yaw {yaw:.2f} tilt {tilt:.2f}")

    def least_tilt(self, point, yaw: float, tool_x: float) -> float:
        """Smallest outward lean that makes `point` reachable. The wrist cannot stay vertical when raised."""
        for tilt in TILTS:
            try:
                self.solve(point, yaw, tool_x, tilt)
                return tilt
            except Unreachable:
                continue
        raise Unreachable(f"point {np.round(point, 3)} yaw {yaw:.2f} at any tilt")

    def move_joints(self, goal: np.ndarray, speed: float = 1.5) -> None:
        """Smoothly ramp the commanded joint angles; `speed` is in rad/s."""
        start = self.data.ctrl[self.ctrl].copy()
        n = max(20, round(np.abs(goal - start).max() / speed / self.model.opt.timestep))
        for s in np.linspace(0, 1, n):
            self.data.ctrl[self.ctrl] = start + (goal - start) * s * s * (3 - 2 * s)
            self.step(self.model.opt.timestep)

    def move_line(self, start, end, yaw: float, tool_x: float, speed: float = 0.10) -> None:
        """Move the fingertips along a straight line at `speed` m/s."""
        for q, seconds in self.plan_line(start, end, yaw, tool_x, speed):
            begin = self.data.ctrl[self.ctrl].copy()
            steps = max(1, round(seconds / self.model.opt.timestep))
            for k in range(1, steps + 1):
                self.data.ctrl[self.ctrl] = begin + (q - begin) * k / steps
                self.step(self.model.opt.timestep)

    def plan_line(self, start, end, yaw, tool_x, speed=0.10) -> list[tuple[np.ndarray, float]]:
        start, end = np.asarray(start, float), np.asarray(end, float)
        length = np.linalg.norm(end - start)
        n = max(1, int(np.ceil(length / 0.01)))
        tilts = np.linspace(self.least_tilt(start, yaw, tool_x), self.least_tilt(end, yaw, tool_x), n + 1)
        return [
            (self.solve(start + (end - start) * k / n, yaw, tool_x, tilts[k]), length / speed / n)
            for k in range(1, n + 1)
        ]

    def hover_over(self, xy, yaw: float, tool_x: float) -> None:
        """Fold up, turn towards `xy`, then reach out above it, so nothing on the table is swept away."""
        point = [*xy, HOVER]
        goal = self.solve(point, yaw, tool_x, self.least_tilt(point, yaw, tool_x))
        folded = self.data.ctrl[self.ctrl].copy()
        folded[1:4] = REST[1:4]
        self.move_joints(folded)
        self.move_joints(np.array([goal[0], *REST[1:4], goal[4]]))
        self.move_joints(goal)

    def set_gripper(self, angle: float, seconds: float = 0.5) -> None:
        start = self.data.ctrl[self.grip_ctrl]
        n = round(seconds / self.model.opt.timestep)
        for s in np.linspace(0, 1, n):
            self.data.ctrl[self.grip_ctrl] = start + (angle - start) * s
            self.step(self.model.opt.timestep)

    def rest(self) -> None:
        self.move_joints(REST)
        self.step(0.3)

    # --- skills ----------------------------------------------------------------------------------

    def grasp(self, center, close_along: float, width: float, height: float) -> None:
        """Close on an object of `width` along `close_along` (radians), then lift it to HOVER."""
        center = np.asarray(center[:2], float)
        # The fixed jaw stops 6 mm from the object; the moving jaw closes the rest of the way.
        tool_x = FIXED_TIP_X + 0.006 + width / 2
        yaw = self._best_yaw([*center, height], close_along, tool_x)
        self.set_gripper(opening_angle(width + 0.030))
        self.hover_over(center, yaw, tool_x)
        self.move_line([*center, HOVER], [*center, height], yaw, tool_x)
        self.set_gripper(GRIPPER_CLOSED, seconds=0.8)
        self.step(0.2)
        self.move_line([*center, height], [*center, HOVER], yaw, tool_x)

    def place(self, xy, yaw: float, width: float, height: float) -> None:
        """Carry the held object to `xy`, lower the fingertips to `height` and let go."""
        xy = np.asarray(xy[:2], float)
        tool_x = FIXED_TIP_X + width / 2
        yaw = self._best_yaw([*xy, height], yaw, tool_x)
        self.hover_over(xy, yaw, tool_x)
        self.move_line([*xy, HOVER], [*xy, height], yaw, tool_x)
        self.set_gripper(opening_angle(width + 0.030))
        self.move_line([*xy, height], [*xy, HOVER], yaw, tool_x)

    def move_aside(self, center, goal, width: float, height: float) -> None:
        """Pick up an upright round object and stand it at `goal`.

        Pushing is not an option for cups: the SO-101 fingers widen towards the palm, so a vertical finger
        meets the rim first and tips the cup over.
        """
        center, goal = np.asarray(center[:2], float), np.asarray(goal[:2], float)
        self.grasp(center, _tangent(center), width, height)
        self.place(goal, _tangent(goal), width, height)

    def _best_yaw(self, point, yaw: float, tool_x: float) -> float:
        """The jaws may face either way round; pick the reachable one with the smaller wrist roll."""
        options = []
        for candidate in (yaw, yaw + np.pi):
            try:
                q = self.solve(point, candidate, tool_x, self.least_tilt(point, candidate, tool_x))
                options.append((abs(q[4]), candidate))
            except Unreachable:
                continue
        if not options:
            raise Unreachable(f"no wrist roll reaches {np.round(point, 3)}")
        return min(options)[1]


def _tangent(xy) -> float:
    """Direction across the arm's reach; closing the jaws this way needs the least wrist roll."""
    return float(np.arctan2(xy[1], xy[0] - SHOULDER_X) + np.pi / 2)


def _rotation(axis, angle: float) -> np.ndarray:
    quat, mat = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quat, np.asarray(axis, float), angle)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def opening_angle(gap: float) -> float:
    """Gripper joint angle for a fingertip gap in metres (measured on the SO-101 model)."""
    return float(np.interp(gap, [0.016, 0.039, 0.061, 0.085, 0.102], [0.0, 0.3, 0.6, 1.0, 1.5]))
