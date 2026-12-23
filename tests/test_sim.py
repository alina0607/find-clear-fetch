import mujoco
import numpy as np
import pytest

from find_clear_fetch.sim.arm import TIP_Z, Arm, Unreachable
from find_clear_fetch.sim.fetch import hidden_scene, run_fetch
from find_clear_fetch.sim.scene import ARM_XML, Placement, build_model, visible_fraction
from find_clear_fetch.sim.trials import grasp_trial, move_aside_trial

pytestmark = pytest.mark.skipif(not ARM_XML.exists(), reason="run scripts/fetch_arm_model.py first")


@pytest.fixture
def arm():
    model = build_model({"mouse": Placement("mouse", 0.5, 0.4)})
    return Arm.in_sim(model, mujoco.MjData(model))


@pytest.mark.parametrize("yaw", [0.0, 0.8, np.pi / 2])
def test_ik_reaches_the_requested_pose(arm, yaw):
    point = np.array([0.24, 0.06, 0.03])
    data = mujoco.MjData(arm.model)
    data.qpos[arm.qadr] = arm.solve(point, yaw, tool_x=0.018)
    mujoco.mj_forward(arm.model, data)
    rot = data.xmat[arm.body].reshape(3, 3)
    tip = data.xpos[arm.body] + rot @ [0.018, 0, TIP_Z]
    assert tip == pytest.approx(point, abs=1e-3)
    assert rot[:, 0] == pytest.approx([np.cos(yaw), np.sin(yaw), 0], abs=1e-2)
    assert rot[:, 2] == pytest.approx([0, 0, 1], abs=1e-2)


def test_ik_rejects_points_out_of_reach(arm):
    with pytest.raises(Unreachable):
        arm.least_tilt([0.70, 0.0, 0.03], 0.0, 0.018)


def test_cup_hides_the_target():
    scene = hidden_scene(0)
    for placements, low, high in ((scene, 0.0, 0.2), ({"target": scene["target"]}, 0.95, 1.0)):
        model = build_model(placements)
        data = mujoco.MjData(model)
        Arm.in_sim(model, data)
        assert low <= visible_fraction(model, data, "target") <= high


@pytest.mark.parametrize("kind", ["mouse", "remote"])
def test_grasp(kind):
    assert grasp_trial(0, kind).ok


def test_move_aside():
    assert move_aside_trial(0).ok


def test_full_fetch():
    result = run_fetch(0)
    assert result.ok, result.note
    assert result.visible_after > result.visible_before
