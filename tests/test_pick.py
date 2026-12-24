"""Picking up snacks: the practice environment, the hand-written rule and the learning step."""

import cv2
import mujoco
import numpy as np
import pytest
import torch

from find_clear_fetch.learning.pick_env import (
    ACTIONS,
    CELL,
    CELLS,
    GENTLE,
    OPEN,
    SNACKS,
    STATE,
    TOOL,
    Difficulty,
    PickEnv,
    Rule,
    follow,
    next_height,
    next_jaw,
)
from find_clear_fetch.learning.pick_net import Learned, PickNet, advantages, improve
from find_clear_fetch.perception.hand_camera import HEIGHT, USUAL, WIDTH, HandCamera, snack_mask
from find_clear_fetch.robot.pick_real import RealPick
from find_clear_fetch.sim.snack_looks import Looks


@pytest.fixture(scope="module")
def env():
    return PickEnv(0, Difficulty(0, 0, 0, crowd=0, motors=False, looks=False))


def test_same_seed_gives_the_same_attempt(env):
    env.rng = np.random.default_rng(5)
    first = env.reset()
    env.rng = np.random.default_rng(5)
    assert np.array_equal(first, env.reset())
    assert first.shape == (CELLS * CELLS + STATE,)


def test_patch_shows_the_snack_where_it_lies(env):
    env.rng = np.random.default_rng(1)
    patch = env.reset()[: CELLS * CELLS].reshape(CELLS, CELLS)
    rows, columns = np.nonzero(patch)
    seen = (np.array([np.median(rows), np.median(columns)]) - (CELLS - 1) / 2) * CELL
    away = env._places()[0, :2] - env.tip()[:2]
    heading = env.data.xmat[env.arm_body].reshape(3, 3)[:2, 0]
    truth = np.array([heading @ away, -heading[1] * away[0] + heading[0] * away[1]])
    assert np.linalg.norm(seen - truth) < 0.008


def test_rule_picks_up_single_snacks(env):
    wins = 0
    for seed in range(10):
        env.rng = np.random.default_rng(seed)
        seen, rule, done = env.reset(), Rule(), False
        while not done:
            seen, _, done, info = env.step(rule(seen))
        assert not info["void"]
        wins += info["success"]
    assert wins >= 6


def test_squeezing_hard_breaks_the_snack(env, monkeypatch):
    monkeypatch.setattr("find_clear_fetch.learning.pick_env.GENTLE", 1.0)  # without the limit
    broken = 0
    for seed in range(5):
        env.rng = np.random.default_rng(seed)
        seen, rule, done = env.reset(), Rule(press=0.2), False
        while not done:
            seen, _, done, info = env.step(rule(seen))
        broken += info["broken"]
    assert broken >= 3


def test_standing_still_never_succeeds(env):
    env.rng = np.random.default_rng(2)
    env.reset()
    done, total = False, 0.0
    while not done:
        _, reward, done, info = env.step(np.zeros(ACTIONS))
        total += reward
    assert not info["success"] and total < 0
    assert env.jaw == pytest.approx(OPEN)


def test_advantages_of_a_finished_attempt():
    rewards, values = np.array([[0.0], [1.0]]), np.array([[0.5], [0.5]])
    gain = advantages(rewards, values, np.array([[0.0], [1.0]]), np.array([9.0]), discount=1.0, trust=1.0)
    assert gain[:, 0] == pytest.approx([0.5, 0.5])  # the value after the end plays no part


def test_learning_step_prefers_the_better_action():
    torch.manual_seed(0)
    net = PickNet()
    seen = torch.zeros(512, CELLS * CELLS + STATE)
    chances, value = net(seen)
    actions = chances.sample()
    gain = actions[:, 0].clone()  # the further the first action goes, the better
    batch = (seen, actions, chances.log_prob(actions).sum(-1).detach(), gain, value.detach() + gain)
    before = net.actor(seen[:1])[0, 0].item()
    for _ in range(3):
        improve(net, torch.optim.Adam(net.parameters(), 1e-3), batch)
    assert net.actor(seen[:1])[0, 0].item() > before + 0.02


def test_saved_policy_acts_the_same(tmp_path):
    net = PickNet()
    torch.save(net.state_dict(), tmp_path / "net.pt")
    seen = np.random.default_rng(0).normal(size=CELLS * CELLS + STATE)
    action = Learned.load(tmp_path / "net.pt")(seen)
    assert np.allclose(action, Learned(net)(seen))
    assert np.abs(action).max() <= 1


def painted(env, camera):
    """A picture as the hand camera would take it: red-brown spots on light wood."""
    rot, hand = env.data.xmat[env.arm_body].reshape(3, 3), env.data.xpos[env.arm_body]
    picture = np.full((HEIGHT, WIDTH, 3), (166, 175, 208), np.uint8)
    turns = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for (x, y, z), r in zip(env._places()[: env.count], env.radius[: env.count], strict=True):
        rim = np.column_stack([x + r * np.cos(turns), y + r * np.sin(turns), np.full(24, z)])
        pixels = camera.project(rim, hand, rot)
        if np.isfinite(pixels).all():
            cv2.fillPoly(picture, [pixels.astype(np.int32)], (5, 12, 58))
    return picture


def test_the_physical_side_sees_what_the_policy_was_trained_on(env):
    for seed in range(5):
        env.rng = np.random.default_rng(seed)
        trained_on = env.reset()
        env.eye = USUAL.place
        real = RealPick(env.arm, USUAL, lambda: painted(env, USUAL)).observe()
        patch, state = np.split(real - trained_on, [CELLS * CELLS])
        assert np.abs(patch).sum() < 20  # single wrong cells are part of the training
        assert np.abs(state).max() < 0.35


def test_rule_picks_up_through_the_physical_side(env):
    wins = 0
    for seed in range(6):
        env.rng = np.random.default_rng(seed)
        env.reset()
        attempt, rule, over = RealPick(env.arm, USUAL, lambda: painted(env, USUAL)), Rule(), False
        seen = attempt.observe()
        while not over:
            seen, over = attempt.step(rule(seen))
        wins += env._places()[0, 2] > 0.02
    assert wins >= 4


def test_camera_survives_saving(tmp_path):
    USUAL.save(tmp_path / "camera.json")
    camera = HandCamera.load(tmp_path / "camera.json")
    points = np.array([[0.0, 0.0, -0.1], [0.01, 0.02, -0.12]])
    a, b = (c.project(points, np.zeros(3), np.eye(3)) for c in (USUAL, camera))
    assert np.allclose(a, b, atol=0.1)


def test_shadows_are_not_snacks():
    picture = np.full((HEIGHT, WIDTH, 3), (166, 175, 208), np.uint8)
    picture[100:200, 100:200] = (54, 60, 96)  # a shadow, measured in a real picture
    picture[300:340, 300:340] = (1, 9, 54)  # a snack in the shade
    mask = snack_mask(picture)
    assert not mask[100:200, 100:200].any()
    assert mask[305:335, 305:335].all()


def test_following_a_path_works_everywhere_the_arm_practises(env):
    for seed in range(40):
        env.rng = np.random.default_rng(seed)
        env.reset()
        joints, goal = env.robot.joints(), env.goal.copy()
        for _ in range(8):
            goal[2] -= 0.005
            before, joints = joints, follow(env.arm, joints, goal, env.yaw)
            assert np.abs(joints - before).max() < 0.35, seed  # no sudden swings
            d = env.arm._scratch
            d.qpos[env.arm.qadr] = joints
            mujoco.mj_kinematics(env.arm.model, d)
            tip = d.xpos[env.arm.body] + d.xmat[env.arm.body].reshape(3, 3) @ TOOL
            assert np.linalg.norm(tip - goal) < 0.002, seed
        low, high = env.arm.limits.T
        assert ((joints >= low - 1e-9) & (joints <= high + 1e-9)).all()


@pytest.fixture(scope="module")
def inexact():
    return PickEnv(0, Difficulty(0, 0, 0, crowd=0))


def test_closing_on_nothing_lags_like_the_real_jaw(inexact):
    env = inexact
    for seed in range(5):
        env.rng = np.random.default_rng(seed)
        env.reset()
        slack = env.robot.motors.jaw_slack
        assert env.robot.gripper() == pytest.approx(OPEN - slack, abs=0.004)
        for _ in range(6):  # still high above the snack
            env.step(np.array([0, 0, 0, 0, -0.4]))
        assert not env.touching()
        assert 0.8 * slack < env.squeeze < slack + 0.02  # measured on the real arm: 0.015 to 0.022


def test_fingertips_stay_behind_like_the_real_ones(inexact):
    """Measured on the real arm: some millimetres while it moves and when it rests."""
    env, moving, resting = inexact, [], []
    for seed in range(12):
        env.rng = np.random.default_rng(seed)
        env.reset()
        for _ in range(4):
            env.step(np.array([0.8, 0.3, -0.6, 0, 0]))
        moving.append(np.linalg.norm(env.tip() - env.goal))
        for _ in range(8):
            env.step(np.zeros(ACTIONS))
        resting.append(np.linalg.norm(env.tip() - env.goal))
    assert 0.003 < np.mean(moving) < 0.02
    assert 0.001 < np.mean(resting) < 0.008


def test_simulated_pictures_are_as_messy_as_real_ones():
    env, extra = PickEnv(0, Difficulty(0, 0, 0, crowd=0)), []
    for seed in range(30):
        env.rng = np.random.default_rng(seed)
        env.reset()
        env.looks = None
        clean = env.observe()[: CELLS * CELLS].sum()
        env.looks = Looks.random(np.random.default_rng(seed), SNACKS)
        extra.append(env.observe()[: CELLS * CELLS].sum() - clean)
    assert min(extra) < 5  # sometimes there is nothing but the snack
    assert max(extra) > 30  # sometimes a shadow is larger than the snack


def test_nobody_presses_on_what_the_fingers_stand_on():
    assert next_height(0.020, -0.006, tip=0.021) == pytest.approx(0.014)
    assert next_height(0.004, -0.006, tip=0.016) == 0.004
    assert next_height(0.010, -0.006, tip=0.019) == 0.010  # something is in the way
    assert next_height(0.010, 0.006, tip=0.019) == pytest.approx(0.016)  # up is always possible


def test_the_jaw_never_squeezes_hard():
    assert next_jaw(0.10, -0.03, jaw=0.11) == pytest.approx(0.07)  # closing freely
    assert next_jaw(0.07, -0.03, jaw=0.10) == pytest.approx(0.10 - GENTLE)  # something is between the fingers
    assert next_jaw(0.06, 0.03, jaw=0.10) == pytest.approx(0.09)  # opening is always possible
