"""The programs for the real arm, run from end to end with a simulated arm and camera."""

import cv2
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from find_clear_fetch.perception.align import knocked
from find_clear_fetch.perception.table_camera import SMALL, Lens, TableCamera
from find_clear_fetch.robot import JOINTS, RobotFault, so101
from find_clear_fetch.robot.real_desk import RealDesk, Setup, is_folded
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
    assert data.body("mouse").xpos[:2] == pytest.approx([0.13, -0.28], abs=0.04)


@pytest.mark.parametrize("desk", [{"bottle": Placement("bottle", 0.25, 0.0)}], indirect=True)
def test_a_bottle_comes_standing(desk):
    real, data = desk
    ok, message = real.fetch("bottle")
    assert ok, message
    assert data.body("bottle").xpos[:2] == pytest.approx([0.13, -0.28], abs=0.04)
    assert data.body("bottle").xmat[8] > 0.95


@pytest.mark.parametrize("desk", [{"bottle": Placement("bottle", 0.25, -0.05)} | THINGS], indirect=True)
def test_a_bottle_called_a_cup_is_still_a_bottle(desk):
    real, _ = desk
    outlines = real.camera.camera.detect
    real.camera.camera.detect = lambda p: [("cup" if n == "bottle" else n, m) for n, m in outlines(p)]
    assert sorted(name for name, _, _ in real.look()) == ["bottle", "cup", "mouse"]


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
    x, y = np.meshgrid(np.linspace(0.1, 0.45, 5), np.linspace(-0.2, 0.2, 5))
    spots, size = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]), (720, 1280)
    up = np.array([-0.26, 0, 0.966]) / np.hypot(0.26, 0.966)
    axes = np.column_stack([[0, 1, 0], up, np.cross([0, 1, 0], up)])
    before = Lens(np.array([0.90, 0.0, 0.28]), axes, 0.8, -0.14)
    turn = Rotation.from_euler("xyz", [0.6, -0.8, 1.5], degrees=True).as_matrix()
    after = Lens(before.position + [0.01, -0.008, 0.006], turn @ axes, 0.8, -0.14)
    seen_before, seen_after = before.project(spots, *size), after.project(spots, *size)
    shift, _ = cv2.findHomography(seen_before, seen_after)
    found = knocked(before, shift, size)
    assert np.abs(seen_before - seen_after).max() > 10
    assert np.abs(found.project(spots, *size) - seen_after).max() < 1.5
    assert found.position == pytest.approx(after.position, abs=0.01)
