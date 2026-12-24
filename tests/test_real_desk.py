"""The programs for the real arm, run from end to end with a simulated arm and camera."""

import json
import threading
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from find_clear_fetch.perception.align import knocked
from find_clear_fetch.perception.pose import Seen
from find_clear_fetch.perception.table_camera import SMALL, Lens, TableCamera
from find_clear_fetch.robot import JOINTS, RobotFault, so101
from find_clear_fetch.robot.film import Film
from find_clear_fetch.robot.real_desk import (
    DELIVERY,
    RealDesk,
    Setup,
    held_arm,
    is_folded,
    lie_down_alone,
    stands,
)
from find_clear_fetch.robot.sim import SimRobot
from find_clear_fetch.robot.so101 import Mapping, So101Robot
from find_clear_fetch.sim.arm import GRIPPER_CLOSED, REST
from find_clear_fetch.sim.scene import ARM_XML, CAMERA, Placement, build_model

pytestmark = pytest.mark.skipif(not ARM_XML.exists(), reason="run scripts/fetch_arm_model.py first")
SIZE = (720, 1280)
THINGS = {"mouse": Placement("mouse", 0.22, 0.03, 0.4), "cup0": Placement("cup", 0.30, 0.04)}


class SimFollower:
    """Speaks LeRobot's language: degrees around the middle of each joint, and an opening in percent."""

    def __init__(self, model, data, wrong: np.ndarray):
        self.sim, self.wrong = SimRobot(model, data), wrong
        self.sim.reset(REST, GRIPPER_CLOSED)

    def send_action(self, action):
        joints = np.radians([action[f"{j}.pos"] for j in JOINTS]) + self.wrong
        gripper = GRIPPER_CLOSED + action["gripper.pos"] / 100 * 1.92
        for _ in range(round(So101Robot.period / self.sim.period)):
            self.sim.command(joints, gripper)

    def get_observation(self):
        out = dict(zip([f"{j}.pos" for j in JOINTS], np.degrees(self.sim.joints() - self.wrong), strict=True))
        return out | {"gripper.pos": (self.sim.gripper() - GRIPPER_CLOSED) / 1.92 * 100}


class SimWebcam:
    def __init__(self, model, data, things):
        self.things = things
        self.model, self.data, self.renderer = model, data, mujoco.Renderer(model, *SIZE)
        self.count = 0

    def __call__(self):
        self.renderer.update_scene(self.data, CAMERA)
        self.count += 1
        return float(self.count), self.renderer.render()[..., ::-1].copy()

    def outlines(self, sharp):
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, CAMERA)
        seg = self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        found = []
        for name, thing in self.things.items():
            mask = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (seg[..., 0] == self.model.geom(name).id)
            if mask.any():
                found.append((thing.kind, self.lens.straighten(mask.astype(np.uint8) * 255) > 127))
        return found


@pytest.fixture
def desk(monkeypatch, request):
    monkeypatch.setattr(so101.time, "sleep", lambda s: None)
    things = getattr(request, "param", THINGS)
    model = build_model(things)
    data = mujoco.MjData(model)
    wrong = np.array([0, 0.04, -0.03, 0.02, 0])
    robot = So101Robot(SimFollower(model, data, wrong), Mapping(wrong), pace=0.4)
    webcam, cam, axes = SimWebcam(model, data, things), model.camera(CAMERA), np.zeros(9)
    mujoco.mju_quat2Mat(axes, cam.quat)
    lens = Lens(cam.pos.copy(), axes.reshape(3, 3), 0.5 / np.tan(np.radians(float(cam.fovy[0])) / 2))
    webcam.lens = lens
    yield RealDesk(robot, TableCamera(webcam, webcam.outlines, lens), allow=lambda _: True), data
    webcam.renderer.close()


def test_it_sees_and_fetches_through_the_real_programs(desk):
    real, data = desk
    assert real.camera.believed.height == SMALL[0]
    seen = {name: (x, y) for name, x, y in real.look()}
    assert seen["mouse"] == pytest.approx((0.22, 0.03), abs=0.01)
    ok, message = real.fetch("mouse")
    assert ok, message
    assert data.body("mouse").xpos[:2] == pytest.approx(DELIVERY, abs=0.04)


@pytest.mark.parametrize("desk", [{"bottle": Placement("bottle", 0.25, 0.0)}], indirect=True)
def test_a_bottle_comes_standing(desk):
    real, data = desk
    ok, message = real.fetch("bottle")
    assert ok, message
    assert data.body("bottle").xpos[:2] == pytest.approx(DELIVERY, abs=0.04)
    assert data.body("bottle").xmat[8] > 0.95


@pytest.mark.parametrize("desk", [{"bottle": Placement("bottle", 0.25, -0.05)} | THINGS], indirect=True)
def test_a_bottle_called_a_cup_is_still_a_bottle(desk):
    real, _ = desk
    outlines = real.camera.camera.detect
    real.camera.camera.detect = lambda p: [("cup" if n == "bottle" else n, m) for n, m in outlines(p)]
    assert sorted(name for name, _, _ in real.look()) == ["bottle", "cup", "mouse"]


@pytest.mark.parametrize(
    ("label", "wide", "high", "fit", "standing"),
    [
        ("bottle", 0.040, 0.093, 0.93, True),  # as the first real one was measured
        ("bottle", 0.040, 0.054, 0.88, False),  # lying, pointing at the camera
        ("bottle", 0.090, 0.024, 0.95, False),
        ("bottle", 0.040, 0.093, 0.80, False),
        ("cup", 0.080, 0.085, 0.93, False),
        ("cup", 0.080, 0.085, 0.95, True),
    ],
)
def test_standing_and_lying_things_are_told_apart(label, wide, high, fit, standing):
    assert stands(Seen(label, 0.2, 0.0, 0.0, (wide, wide, high), fit, 1.0)) == standing


def test_nothing_moves_without_permission(desk):
    real, _ = desk
    real.allow = lambda _: False
    before = real.robot.joints()
    assert real.fetch("mouse") == (False, "I was not allowed to move")
    assert not real.fetch("elephant")[0]
    assert real.robot.joints() == pytest.approx(before)


def test_an_unfolded_arm_is_refused(desk):
    real, _ = desk
    assert is_folded(np.array([0.8, -1.71, 1.69, 1.1, 0.0]))  # as our arm lies when it is switched off
    real.robot._measured = np.array([0, 0, 0, 0, 0.0])
    with pytest.raises(RobotFault, match="fold"):
        RealDesk(real.robot, real.camera, allow=lambda _: True)


def test_the_setup_survives_saving(tmp_path):
    setup = Setup(Lens(np.ones(3), np.eye(3), 0.9, -0.1), np.arange(5) / 100, 1)
    setup.save(tmp_path / "desk.json")
    back = Setup.load(tmp_path / "desk.json")
    assert back.camera == 1 and back.lens.bend == -0.1 and back.offset == pytest.approx(setup.offset)


def test_a_knocked_camera_is_corrected_from_the_table():
    rng, size = np.random.default_rng(2), (720, 1280)
    wood = cv2.GaussianBlur(rng.normal(0, 1, (1400, 2000)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=2)
    wood = np.clip(170 + 25 * wood / wood.std(), 0, 255)  # one pixel per millimetre, the grain runs sideways
    for left in (430, 1000, 1500):
        wood[:, left : left + 4] = 60  # the seam and the ends of the table
    up = np.array([-0.26, 0, 0.966]) / np.hypot(0.26, 0.966)
    axes = np.column_stack([[0, 1, 0], up, np.cross([0, 1, 0], up)])
    before = Lens(np.array([0.90, 0.0, 0.28]), axes, 0.8, -0.14)
    turn = Rotation.from_euler("xyz", [0.6, -0.8, 6], degrees=True).as_matrix()
    after = Lens(before.position + [0.01, -0.012, 0.006], turn @ axes, 0.8, -0.14)

    def picture(lens: Lens) -> np.ndarray:
        row, column = np.mgrid[: size[0], : size[1]].astype(float)
        bent = np.stack([column + 0.5 - size[1] / 2, row + 0.5 - size[0] / 2]) / (lens.focal * size[0])
        flat = bent.copy()
        for _ in range(20):
            flat = bent / (1 + lens.bend * (flat**2).sum(axis=0))
        ray = np.stack([flat[0], -flat[1], -np.ones(size)], -1) @ lens.axes.T
        spot = lens.position - ray * (lens.position[2] / np.minimum(ray[..., 2], -1e-3))[..., None]
        at = (spot[..., 1] * 1000 + 1000).astype(np.float32), (spot[..., 0] * 1000 + 200).astype(np.float32)
        seen = cv2.remap(wood, *at, cv2.INTER_LINEAR, borderValue=40)
        return np.repeat(seen.astype(np.uint8)[..., None], 3, axis=2)

    old, new = picture(before), picture(after)
    cv2.rectangle(new, (560, 380), (680, 480), (255, 255, 255), -1)  # the arm stands somewhere else now
    found = knocked(before, old, new)
    x, y = np.meshgrid(np.linspace(0.1, 0.45, 5), np.linspace(-0.2, 0.2, 5))
    spots = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    assert np.abs(before.project(spots, *size) - after.project(spots, *size)).max() > 60
    assert np.abs(found.project(spots, *size) - after.project(spots, *size)).max() < 1.5
    assert found.position == pytest.approx(after.position, abs=0.01)
    assert knocked(before, old, np.full_like(old, 128)) is None


def test_alone_it_lies_down_where_it_lay_and_only_then_switches_off(desk, monkeypatch):
    robot = desk[0].robot
    lying, off = robot.joints(), []
    monkeypatch.setattr(robot, "release", lambda: off.append(robot.joints()), raising=False)
    monkeypatch.setattr(So101Robot, "connect", lambda *_: robot)
    with held_arm("port", np.zeros(5), alone=True):
        desk[0].arm.move_joints(np.array([0.4, -0.9, 0.9, 0.9, 0.5]))
        raise RobotFault("shoulder_pan is blocked")
    assert len(off) == 1 and off[0] == pytest.approx(lying, abs=0.06)


def test_a_break_is_taken_lying_down_and_without_power(desk, monkeypatch):
    robot, events, degrees = desk[0].robot, [], iter([58, 53, so101.COOL])
    lying = robot.joints()
    robot.follower.bus = SimpleNamespace(disable_torque=lambda num_retry: events.append(robot.joints()))
    monkeypatch.setattr(robot, "temperature", lambda: next(degrees), raising=False)
    monkeypatch.setattr(so101, "switch_on", lambda bus: events.append("on"))
    monkeypatch.setattr(robot, "release", lambda: None, raising=False)
    monkeypatch.setattr(So101Robot, "connect", lambda *_: robot)
    with held_arm("port", np.zeros(5), alone=True):
        desk[0].arm.move_joints(np.array([0.4, -0.9, 0.9, 0.9, 0.5]))
        robot.take_break()
    assert events[0] == pytest.approx(lying, abs=0.06) and events[1:] == ["on"]
    assert next(degrees, None) is None


def test_after_a_stop_it_holds_still_until_told_to_lie_down(desk):
    robot, order = desk[0].robot, []
    lying = robot.joints()
    desk[0].arm.move_joints(np.array([0.4, -0.9, 0.9, 0.9, 0.5]))

    def wait():
        order.append(robot.joints())
        raise KeyboardInterrupt

    here = robot.joints()
    lie_down_alone(robot, lying, stopped=True, wait=wait)
    assert len(order) == 1 and order[0] == pytest.approx(here, abs=0.01)
    assert robot.joints() == pytest.approx(lying, abs=0.06)


def test_a_run_is_recorded(tmp_path, desk):
    class Camera:
        def peek(self):
            return np.zeros((4, 4, 3), np.uint8)

    with Film(Camera(), desk[0].robot, tmp_path / "run"):
        threading.Event().wait(0.7)
    lines = (tmp_path / "run" / "joints.jsonl").read_text().splitlines()
    assert len(lines) >= 2 and len(json.loads(lines[0])["measured"]) == 5
    assert len(list((tmp_path / "run").glob("*.jpg"))) >= 2
