"""Inverse kinematics, collision-free paths and the skills we need: grasp, place and move aside.

Plans are made in a MuJoCo model and carried out through the `Robot` interface, simulated or physical. In
`Arm.in_sim` the planner reads exact object positions from the simulation. The agent instead gives it a model
of its own that holds only what the camera has shown.
"""

import copy
from collections.abc import Callable, Iterable

import mujoco
import numpy as np

from find_clear_fetch.robot import JOINTS, Robot
from find_clear_fetch.robot.sim import SimRobot

REST = np.array([0.0, -1.7, 1.2, 0.6, 0.0])  # folded up, fingertips 18 cm above the table

# Fingertip geometry in the gripper frame: fingers point along -z and close along x.
FIXED_TIP_X, TIP_Z = -0.008, -0.102
GRIPPER_CLOSED = -0.17

SHOULDER_X = 0.0388
HOVER = 0.13  # fingertip height that clears a 10 cm cup with an empty hand
CARRY = 0.17  # fingertip height that lets a carried cup clear another cup
SAFETY = 0.003  # obstacles are planned around as if they were this much larger
TOUCH_FROM, TOUCH_BELOW = 0.03, 0.015  # metres above and below the planned height where a foot may touch
TOUCH_SPEED = 0.02  # metres per second
TOUCHED = 0.003  # metres that the fingertips stay behind once something stands on the table
TILTS = np.radians([0, 10, 20, 30, 40, 50, 60, 70])


class Unreachable(Exception):
    """No joint configuration puts the fingertips at the requested pose."""


class Arm:
    def __init__(self, robot: Robot, plan_model: mujoco.MjModel, world: mujoco.MjData | None = None):
        """`world` is where the planner reads object poses from; without it, set them in `self.scene`."""
        self.robot, self.world = robot, world
        self.model = model = plan_model
        self.scene = np.array(plan_model.qpos0) if world is None else world.qpos
        self.tilt = 0.0  # current outward lean of the fingers
        self.feels = False  # lower things until they touch the table, instead of trusting their height
        self.qadr = np.array([model.joint(j).qposadr[0] for j in JOINTS])
        self.dadr = np.array([model.joint(j).dofadr[0] for j in JOINTS])
        self.limits = np.array([model.joint(j).range for j in JOINTS])
        self.grip_qadr = model.joint("gripper").qposadr[0]
        self.body = model.body("gripper").id
        # Obstacles are inflated in the planning model; these are their real sizes.
        self.sizes = model.geom_size.copy()
        self._scratch = mujoco.MjData(model)
        self._table = model.geom("table").id
        self._obstacle = np.zeros(model.ngeom, bool)
        self._obstacle[self._table] = True
        hand = {self.body, model.body("camera_mount").id, model.body("moving_jaw_so101_v1").id}
        # 1 = forearm and base, 2 = hand, 0 = everything that is not the arm
        self._part = np.array([0] * model.nbody)
        for i in range(model.nbody):
            if model.body(model.body_rootid[i]).name == "base":
                self._part[i] = 2 if i in hand else 1

    @classmethod
    def in_sim(
        cls, model: mujoco.MjModel, data: mujoco.MjData, on_step: Callable[[], None] | None = None
    ) -> "Arm":
        """An arm at rest in a simulation, planning with the simulation's exact object positions."""
        robot = SimRobot(model, data, on_step)
        robot.reset(REST, GRIPPER_CLOSED)
        return cls(robot, copy.copy(model), data)

    # --- low level -------------------------------------------------------------------------------

    def step(self, seconds: float) -> None:
        for _ in range(round(seconds / self.robot.period)):
            self.robot.command()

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
        d.qpos[:] = self.scene
        d.qpos[self.grip_qadr] = self.robot.gripper()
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
                    if self._collides(d):
                        break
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

    def set_obstacles(self, names: Iterable[str]) -> None:
        """Round objects the hand has to avoid besides the table. Only list what the robot knows about."""
        self._obstacle[:] = False
        self._obstacle[self._table] = True
        self.model.geom_size[:] = self.sizes
        for name in names:
            g = self.model.geom(name).id
            self._obstacle[g] = True
            self.model.geom_size[g, :2] += SAFETY

    def _collides(self, d: mujoco.MjData) -> bool:
        """Whether the hand touches the rest of the arm, or any part of the arm touches an obstacle."""
        mujoco.mj_collision(self.model, d)
        if not d.ncon:
            return False
        geoms = d.contact.geom
        parts = self._part[self.model.geom_bodyid[geoms]]
        blocked = self._obstacle[geoms]
        hits_itself = parts.prod(axis=1) == 2
        hits_obstacle = blocked.any(axis=1) & (parts.max(axis=1) > 0) & (d.contact.dist < 0)
        return bool((hits_itself | hits_obstacle).any())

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
        start = self.robot.commanded.copy()
        steps = max(20, int(np.ceil(np.abs(goal - start).max() / speed / self.robot.period)))
        for s in np.linspace(0, 1, steps + 1):
            self.robot.command(start + (goal - start) * s * s * (3 - 2 * s))

    def move_line(self, start, end, yaw: float, tool_x: float, speed: float = 0.10) -> None:
        """Move the fingertips along a straight line at `speed` m/s, continuing from the current lean."""
        path = self.plan_line(start, end, yaw, tool_x, self.tilt)
        self.follow(path, np.linalg.norm(np.subtract(end, start)) / speed)

    def follow(self, path: list[tuple[np.ndarray, float]], seconds: float) -> None:
        """Run through planned joint angles at an even pace."""
        steps = max(1, round(seconds / len(path) / self.robot.period))
        for q, tilt in path:
            begin = self.robot.commanded.copy()
            for k in range(1, steps + 1):
                self.robot.command(begin + (q - begin) * k / steps)
            self.tilt = tilt

    def lower(self, path, seconds: float, end, yaw: float, tool_x: float) -> list[tuple[np.ndarray, float]]:
        """Follow `path` down, the last part slowly and further if needed, until something touches the table.

        Returns the way that was really taken.
        """
        end = np.asarray(end, float)
        fast = max(1, len(path) - round(TOUCH_FROM / 0.01))
        self.follow(path[:fast], seconds * fast / len(path))
        self.step(0.6)
        tilt = path[-1][1]
        deeper = self._deeper(end, yaw, tool_x, tilt)
        slow, taken, gaps = [*path[fast:], *deeper], path[:fast], []
        for q, tilt in slow:
            begin = self.robot.commanded.copy()
            for share in (0.25, 0.5, 0.75, 1.0):
                self.follow([(begin + share * (q - begin), tilt)], 0.0025 / TOUCH_SPEED)
                gaps.append(self.height_error())
                if len(gaps) > 3 and gaps[-1] - np.median(gaps[:3]) > TOUCHED:
                    return [*taken, (self.robot.commanded.copy(), tilt)]
            taken.append((q, tilt))
        return taken

    def _deeper(self, end: np.ndarray, yaw: float, tool_x: float, tilt: float) -> list:
        """The way on below `end`, as far as the arm can reach. Giving up here would drop what it holds."""
        for below in np.arange(TOUCH_BELOW, 0, -0.0025):
            try:
                return self.plan_line(end, end - [0, 0, below], yaw, tool_x, tilt)
            except Unreachable:
                continue
        return []

    def height_error(self) -> float:
        """How much higher the fingertips are than they were told to be."""
        d, heights = self._scratch, []
        for q in (self.robot.joints(), self.robot.commanded):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.model, d)
            heights.append(
                d.xpos[self.body][2] + d.xmat[self.body].reshape(3, 3)[2] @ [FIXED_TIP_X, 0, TIP_Z]
            )
        return float(heights[0] - heights[1])

    def plan_line(self, start, end, yaw: float, tool_x: float, tilt: float) -> list[tuple[np.ndarray, float]]:
        """Joint angles and lean every centimetre. It drifts towards the least lean the end needs."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        n = max(1, int(np.ceil(np.linalg.norm(end - start) / 0.01)))
        final, path = self.least_tilt(end, yaw, tool_x), []
        for k in range(1, n + 1):
            wanted = tilt + (final - tilt) / (n - k + 1)
            for offset in np.radians([0, 5, -5, 10, -10]):
                try:
                    q = self.solve(start + (end - start) * k / n, yaw, tool_x, max(0.0, wanted + offset))
                except Unreachable:
                    continue
                tilt = max(0.0, wanted + offset)
                path.append((q, tilt))
                break
            else:
                raise Unreachable(f"line from {np.round(start, 3)} to {np.round(end, 3)} yaw {yaw:.2f}")
        return path

    def hover_over(self, xy, yaw: float, tool_x: float, height: float = HOVER) -> None:
        """Fold up, turn towards `xy`, then reach out above it, so nothing on the table is swept away."""
        point = [*xy, height]
        self.tilt = self.least_tilt(point, yaw, tool_x)
        goal = self.solve(point, yaw, tool_x, self.tilt)
        folded = self.robot.commanded.copy()
        folded[1:4] = REST[1:4]
        self.move_joints(folded)
        self.move_joints(np.array([goal[0], *REST[1:4], goal[4]]))
        self.move_joints(goal)

    def set_gripper(self, angle: float, seconds: float = 0.5) -> None:
        start = self.robot.commanded_gripper
        for s in np.linspace(0, 1, round(seconds / self.robot.period)):
            self.robot.command(gripper=start + (angle - start) * s)

    def is_holding(self) -> bool:
        """Closed jaws that stop early have something between them. The real servo reports the same angle."""
        return self.robot.gripper() > GRIPPER_CLOSED + 0.12

    def rest(self) -> None:
        self.move_joints(REST)
        self.step(0.3)

    # --- skills ----------------------------------------------------------------------------------

    def grasp(
        self,
        center,
        close_along: float,
        width: float,
        height: float,
        margin: float = 0.030,
        both_ways: bool = True,
        clearance: float = 0.006,
    ) -> None:
        """Close on an object of `width` along `close_along` (radians), then lift it clear.

        `margin` is the extra jaw opening. `both_ways` allows the hand to be turned round by 180 degrees.
        `clearance` is the gap between the fixed jaw and the object; the moving jaw closes the rest.
        """
        center = np.asarray(center[:2], float)
        tool_x = FIXED_TIP_X + clearance + width / 2
        self.set_gripper(opening_angle(width + margin))
        yaw, travel = self._best_yaw([*center, height], close_along, tool_x, both_ways)
        self.hover_over(center, yaw, tool_x)
        self.move_line([*center, HOVER], [*center, height], yaw, tool_x)
        self.set_gripper(GRIPPER_CLOSED, seconds=0.8)
        self.step(0.2)
        self.move_line([*center, height], [*center, travel], yaw, tool_x)

    def place(
        self, xy, yaw: float, width: float, height: float, still_holding: Callable[[], bool] | None = None
    ) -> bool:
        """Carry the held object to `xy`, lower the fingertips to `height` and let go.

        With `still_holding`, stop before lowering and return False if the object was lost on the way.
        """
        xy = np.asarray(xy[:2], float)
        tool_x = FIXED_TIP_X + width / 2
        yaw, travel = self._best_yaw([*xy, height], yaw, tool_x)
        self.hover_over(xy, yaw, tool_x, travel)
        path = self.plan_line([*xy, travel], [*xy, height], yaw, tool_x, self.tilt)
        seconds = (travel - height) / 0.10
        if still_holding and not still_holding():
            return False
        if self.feels:
            path = self.lower(path, seconds, [*xy, height], yaw, tool_x)
        else:
            self.follow(path, seconds)
        if still_holding and not still_holding():
            self.follow(path[::-1], seconds)
            return False
        self.set_gripper(opening_angle(width + 0.016))
        self.follow(path[::-1], seconds)  # the way in is known to be free
        return True

    def move_aside(self, center, goal, width: float, height: float, close_along: float | None = None) -> None:
        """Pick up an upright round object and stand it at `goal`.

        `close_along` fixes the grasp direction when neighbours restrict it. Pushing is not an option for
        cups: the SO-101 fingers widen towards the palm, so a vertical finger meets the rim first and tips
        the cup over.
        """
        if close_along is None:
            self.grasp(center, tangent(center), width, height)
        else:
            self.grasp(center, close_along, width, height, margin=0.016, both_ways=False)
        self.place(goal, tangent(goal), width, height)

    def _best_yaw(self, point, yaw: float, tool_x: float, both_ways: bool = True) -> tuple[float, float]:
        """Hand orientation and travel height: the highest travel first, then the smallest wrist roll.

        Close to the base the arm cannot reach CARRY height, so it falls back to HOVER there.
        """
        options = []
        xy = point[:2]
        for candidate in (yaw, yaw + np.pi) if both_ways else (yaw,):
            for travel in (CARRY, HOVER):
                try:
                    lean = self.least_tilt([*xy, HOVER], candidate, tool_x)
                    q, lean = self.plan_line([*xy, HOVER], point, candidate, tool_x, lean)[-1]
                    self.plan_line(point, [*xy, travel], candidate, tool_x, lean)
                    lean = self.least_tilt([*xy, travel], candidate, tool_x)
                    self.plan_line([*xy, travel], point, candidate, tool_x, lean)
                except Unreachable:
                    continue
                options.append((-travel, abs(q[4]), candidate))
                break
        if not options:
            raise Unreachable(f"no wrist roll reaches {np.round(point, 3)}")
        travel, _, best = min(options)
        return best, -travel


def tangent(xy) -> float:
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
