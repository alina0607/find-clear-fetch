import json

import cv2
import mujoco
import numpy as np
import pytest

from find_clear_fetch.agent import planning_model
from find_clear_fetch.perception.camera_fit import Fingertip, _unpack, fit, on_table
from find_clear_fetch.perception.camera_light import NEAR, WANTED, next_time
from find_clear_fetch.perception.pose import cylinder_hits, locate
from find_clear_fetch.perception.table_camera import (
    SMALL,
    Lens,
    TableCamera,
    cameras_named,
    usb_numbers,
    without_doubles,
)
from find_clear_fetch.robot.sim import SimRobot
from find_clear_fetch.sim.arm import FIXED_TIP_X, GRIPPER_CLOSED, REST, Arm, tangent
from find_clear_fetch.sim.scene import ARM_XML

needs_arm = pytest.mark.skipif(not ARM_XML.exists(), reason="run scripts/fetch_arm_model.py first")
SIZE = (720, 1280)
TOUCHES = [(0.16, -0.12), (0.16, 0.12), (0.22, 0.0), (0.24, -0.18), (0.24, 0.18), (0.32, -0.1), (0.32, 0.1)]
SPOTS = [(x, y, 0.0) for x, y in [*TOUCHES, (0.28, 0.0)]]
SPOTS += [(0.18, 0.08, 0.15), (0.2, -0.1, 0.1), (0.28, 0.05, 0.12), (0.26, -0.05, 0.18)]


def lens(changes: dict[int, float] | None = None) -> Lens:
    q = np.array([0.70, 0.05, 0.30, 0.03, -0.02, 0.01, np.log(0.9), -0.08, 0, 0, 0])
    for i, value in (changes or {}).items():
        q[i] = value
    return _unpack(q)[0]


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {0: 0.99, 1: 0.07, 2: 0.36, 3: 0.25, 6: np.log(0.82), 7: -0.17},
        {0: 0.70, 1: -0.1, 5: 0.1, 6: np.log(0.75)},
    ],
    ids=["usual", "far away and aimed too high", "oblique, turned and wide"],
)
def test_a_real_picture_leads_to_the_right_place_on_the_table(changes):
    """Draw a cup as a bending wide-angle webcam would see it, and let the whole chain find it again."""
    camera, (height, width) = lens(changes), SIZE
    column, row = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    bent = np.stack([column - width / 2, row - height / 2], -1) / (camera.focal * height)
    straight = bent.copy()
    for _ in range(20):
        straight = bent / (1 + camera.bend * (straight**2).sum(-1, keepdims=True))
    rays = np.stack([straight[..., 0], -straight[..., 1], -np.ones(SIZE)], -1) @ camera.axes.T
    cup = cylinder_hits(camera.position, rays, 0.25, 0.08, 0.036, 0.09)
    picture = np.where(cup[..., None], 255, 0).astype(np.uint8).repeat(3, axis=2)

    table = TableCamera(lambda: (1.0, picture), lambda sharp: [("cup", sharp[..., 0] > 127)], camera)
    frame = table.look()
    assert frame.image.shape == (*SMALL, 3) and frame.time == 1.0
    seen = locate(table.believed, frame.masks, {})[0]
    assert seen.xy == pytest.approx([0.25, 0.08], abs=0.006)


def test_things_off_the_table_and_doubles_are_ignored():
    mask = np.zeros((864, 1440), bool)
    mask[100:160, 600:700] = True  # on the horizon, far behind the arm
    table = TableCamera(lambda: (1.0, np.zeros((*SIZE, 3), np.uint8)), lambda _: [("cup", mask)], lens())
    assert table.look().masks == []
    kept = without_doubles([("cup", mask), ("bottle", mask), ("person", ~mask)])
    assert [label for label, _ in kept] == ["cup"]


def test_cv2_bends_the_same_way():
    camera, matrix = lens(), np.array([[648.0, 0, 640], [0, 648.0, 360], [0, 0, 1]])
    points = np.array(SPOTS)
    local = (points - camera.position) @ camera.axes * [1, -1, -1]
    pixels = cv2.projectPoints(local, np.zeros(3), np.zeros(3), matrix, np.array([camera.bend, 0, 0, 0]))[0]
    assert camera.project(points, *SIZE) == pytest.approx(pixels[:, 0], abs=0.01)


def poses(camera: Lens, wrong: np.ndarray, rng, touch: float, click: float):
    """Clicks and joint angles as they would come from an arm whose joint zeros are off by `wrong`."""
    model = planning_model()
    robot = SimRobot(model, mujoco.MjData(model))
    robot.reset(REST, GRIPPER_CLOSED)
    arm, tip = Arm(robot, model), Fingertip(model)
    arm._obstacle[:] = False  # touching the table is the point here
    clicks, joints = [], []
    for spot in np.array(SPOTS):
        yaw = tangent(spot)
        q = arm.solve(spot, yaw, FIXED_TIP_X, arm.least_tilt(spot, yaw, FIXED_TIP_X))
        joints.append(q - wrong + rng.normal(0, touch / 0.2, 5))  # play in the joints
        clicks.append(camera.project(spot, *SIZE) + rng.normal(0, click, 2))
    return np.array(clicks), np.array(joints), np.array(SPOTS)[:, 2] == 0, tip


@needs_arm
def test_looking_at_the_fingertip_finds_the_camera_and_the_joint_zeros():
    camera, wrong = lens(), np.array([0, 0.05, -0.04, 0.03, 0])
    clicks, joints, touching, tip = poses(camera, wrong, np.random.default_rng(3), touch=0.0005, click=1.0)
    found = fit(clicks, joints, touching, SIZE, tip)
    assert found.lens.position == pytest.approx(camera.position, abs=0.015)
    assert np.degrees(np.abs(found.offset - wrong)).max() < 1.0
    for x, y in ((0.2, 0.05), (0.28, -0.08)):
        click = camera.project(np.array([x, y, 0.0]), *SIZE)
        assert on_table(found.lens, click, SIZE) == pytest.approx([x, y], abs=0.006)


@needs_arm
def test_a_finger_that_did_not_touch_the_table_is_found(monkeypatch):
    spots = np.array(SPOTS)
    lifted = int(np.nonzero(spots[:, 2] == 0)[0][3])
    spots[lifted, 2] = 0.012
    monkeypatch.setitem(globals(), "SPOTS", spots)
    wrong = np.array([0, 0.05, -0.04, 0.03, 0])
    clicks, joints, touching, tip = poses(lens(), wrong, np.random.default_rng(3), touch=0.0005, click=1.0)
    touching[lifted] = True  # that is what the person was asked to do
    found = fit(clicks, joints, touching, SIZE, tip)
    worst = np.abs(found.lifted).argmax()
    assert np.nonzero(touching)[0][worst] == lifted and found.lifted[worst] > 0.008


def test_only_cameras_with_the_right_name_are_opened():
    ids = {
        "0x14": "icspring camera",
        "6C70": "MacBook Pro Camera",
        "0x13": "icspring camera",
        "0x01": "Phone",
    }
    cameras = [{"_name": name, "spcamera_unique-id": i} for i, name in ids.items()]
    listing = json.dumps({"SPCameraDataType": cameras})
    assert cameras_named("icspring", listing) == [1, 2]
    assert cameras_named("Other", listing) == []


def test_the_usb_numbers_are_read_from_the_id():
    assert usb_numbers("0x14000032e69221") == (0x32E6, 0x9221)
    assert usb_numbers("6C707041-05AC-0011-0002-000000000001") is None


@pytest.mark.parametrize("light", [0.3, 1.0, 6.0])
def test_the_exposure_settles_on_a_well_lit_table(light):
    time, seen = 80.0, []
    for _ in range(8):
        seen.append(min(255.0, 255 * (light * time / 200) ** (1 / 2.2)))
        time = next_time(time, seen[-1])
    assert abs(seen[-1] / WANTED - 1) <= NEAR
