from types import SimpleNamespace

import numpy as np
import pytest

from find_clear_fetch.perception.pose import FALLEN_BELOW, Camera, box_hits, cylinder_hits, locate
from find_clear_fetch.robot import JOINTS, RobotFault, so101
from find_clear_fetch.sim.arm import Arm
from find_clear_fetch.sim.scene import ARM_XML

needs_arm = pytest.mark.skipif(not ARM_XML.exists(), reason="run scripts/fetch_arm_model.py first")
MOUSE = (0.095, 0.058, 0.034)


@pytest.fixture
def camera():
    """Looks back at the robot from 72 cm away and 27 cm up, like the table camera."""
    eye = np.array([0.72, 0.0, 0.27])
    back = eye - [0.20, 0.0, 0.02]
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    axes = np.column_stack([right, np.cross(back, right), back])
    return Camera(eye, axes, 375.0, 288, 480)


def test_cup_position_from_its_outline(camera):
    mask = cylinder_hits(camera.position, camera.rays(), 0.25, 0.06, 0.036, 0.09)
    cup = locate(camera, [("cup", mask)], {})[0]
    assert cup.xy == pytest.approx([0.25, 0.06], abs=0.006)
    assert cup.fit > FALLEN_BELOW


def test_covered_foot_does_not_fool_the_distance(camera):
    front = cylinder_hits(camera.position, camera.rays(), 0.30, 0.0, 0.036, 0.075)
    behind = cylinder_hits(camera.position, camera.rays(), 0.20, 0.03, 0.036, 0.09) & ~front
    cups = locate(camera, [("cup", front), ("cup", behind)], {})
    assert cups[1].xy == pytest.approx([0.20, 0.03], abs=0.03)


@pytest.mark.parametrize("size", [MOUSE, (0.058, 0.034, 0.095)])
def test_target_pose_lying_flat_or_on_end(camera, size):
    mask = box_hits(camera.position, camera.rays(), 0.2, -0.05, 0.5, size)
    mouse = locate(camera, [("mouse", mask)], {"mouse": MOUSE})[0]
    assert mouse.xy == pytest.approx([0.2, -0.05], abs=0.008)
    assert mouse.size == pytest.approx(size)
    assert np.sin(mouse.yaw - 0.5) == pytest.approx(0, abs=0.12)


class FakeFollower:
    """Stands in for LeRobot's driver: joints jump to their goal unless `stuck`."""

    def __init__(self):
        self.state = {f"{j}.pos": 0.0 for j in JOINTS} | {"gripper.pos": 0.0}
        self.stuck, self.unplugged = False, False

    def get_observation(self):
        if self.unplugged:
            raise ConnectionError("no status packet")
        return dict(self.state)

    def send_action(self, action):
        if not self.stuck:
            self.state = dict(action)
        return action


@pytest.fixture
def fake(monkeypatch):
    clock = iter(np.arange(0, 10000, 0.02))
    monkeypatch.setattr(so101.time, "monotonic", lambda: float(next(clock)))
    monkeypatch.setattr(so101.time, "sleep", lambda s: None)
    return FakeFollower()


def test_units_survive_the_round_trip():
    joints, gripper = np.array([0.1, -1.7, 1.2, 0.6, -0.4]), 0.5
    mapping = so101.Mapping(np.array([0, 0.05, -0.02, 0, 0]), 2.3)
    back, back_gripper = mapping.from_lerobot(mapping.to_lerobot(joints, gripper))
    assert back == pytest.approx(joints)
    assert back_gripper == pytest.approx(gripper)


def test_real_arm_refuses_a_sudden_jump(fake):
    with pytest.raises(RobotFault, match="refused"):
        so101.So101Robot(fake).command(np.full(5, 0.5))


def test_real_arm_can_be_told_not_to_refuse(fake):
    robot = so101.So101Robot(fake)
    robot.refuses_jumps = False
    robot.command(np.full(5, 0.1))
    assert robot.joints() == pytest.approx(np.full(5, 0.1), abs=0.02)


def test_real_arm_can_do_without_breaks(fake):
    robot = so101.So101Robot(fake)
    fake.bus = SimpleNamespace(motors=JOINTS, read=lambda *a, **_: so101.WARM)
    assert robot.is_warm()
    robot.takes_breaks = False
    assert not robot.is_warm()


def test_real_arm_stops_when_blocked(fake):
    robot = so101.So101Robot(fake)
    fake.stuck = True
    with pytest.raises(RobotFault, match="blocked"):
        for k in range(1, 60):
            robot.command(np.array([min(0.05 * k, 1.0), 0, 0, 0, 0]))


def test_a_quick_joint_is_not_taken_for_a_blocked_one(fake):
    class Slow(FakeFollower):
        """Motors as slow as the real ones."""

        late = [0.0] * 8

        def send_action(self, action):
            self.late = [*self.late[1:], action["wrist_roll.pos"]]
            super().send_action(action | {"wrist_roll.pos": self.late[0]})

    robot = so101.So101Robot(Slow())
    furthest = 0.0
    for goal in np.linspace(0, 2.5, 48):  # 2.7 radians per second
        robot.command(np.array([0, 0, 0, 0, goal]))
        furthest = max(furthest, goal - robot.joints()[4])
    assert furthest > so101.MAX_LAG


def test_real_arm_reports_a_lost_connection(fake):
    robot = so101.So101Robot(fake)
    fake.unplugged = True
    with pytest.raises(RobotFault, match="lost the arm"):
        robot.command()


def test_no_quick_movement_is_refused(fake):
    """Rounding made some short movements a little too quick, and the arm stopped in the middle of a task."""
    for far in np.arange(0.3, 1.0, 0.007):
        arm = object.__new__(Arm)
        arm.robot = so101.So101Robot(FakeFollower())
        arm.move_joints(np.array([far, 0, 0, 0, 0]), 2.2)
        assert arm.robot.commanded[0] == pytest.approx(far)


class LooseCable:
    """An arm that is gone after some commands. A new connection works at the third try."""

    def __init__(self, fake, on=True):
        self.fake, self.tries = fake, 0
        fake.bus = SimpleNamespace(
            motors=JOINTS, read=lambda *a, **_: int(on), disconnect=lambda disable_torque: None
        )

    def reopen(self):
        self.tries += 1
        if self.tries < 3:
            raise (ConnectionError if self.tries == 1 else RuntimeError)("not there yet")
        self.fake.unplugged = False
        return self.fake


def test_real_arm_goes_on_after_a_short_interruption(fake):
    cable = LooseCable(fake)
    robot = so101.So101Robot(fake, reopen=cable.reopen)
    robot.command(np.full(5, 0.02))
    fake.unplugged = True
    robot.command(np.full(5, 0.04))
    assert cable.tries == 3 and robot.joints() == pytest.approx(np.full(5, 0.04), abs=0.02)


def test_real_arm_does_not_go_on_without_power(fake):
    robot = so101.So101Robot(fake, reopen=LooseCable(fake, on=False).reopen)
    fake.unplugged = True
    with pytest.raises(RobotFault, match="power"):
        robot.command()


@needs_arm
@pytest.mark.parametrize("fault", ["none", "slip", "nudge", "camera"])
def test_agent_delivers_despite(fault):
    from find_clear_fetch.sim.agent_task import run_agent

    outcome = run_agent(1, fault, policy="frontmost")
    assert outcome.ok, outcome.reason


@needs_arm
def test_agent_gives_up_when_the_camera_dies():
    from find_clear_fetch.sim.agent_task import AgentTask

    task = AgentTask(1, policy="frontmost")
    task.camera.bad_looks = range(1, 1000)
    outcome = task.run()
    assert not outcome.ok
    assert not outcome.claimed
    assert "camera" in outcome.reason
