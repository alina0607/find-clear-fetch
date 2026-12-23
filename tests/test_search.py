import mujoco
import numpy as np
import pytest

from find_clear_fetch.search.clutter import FOUND_AT, HIDDEN_AT, Clutter, random_clutter, visible_share
from find_clear_fetch.search.geometry import Cup, Pose, Visibility, overlaps_cup, poses_to_array
from find_clear_fetch.search.policies import POLICIES, Belief, View, fewest_moves, moves_until_found
from find_clear_fetch.sim.scene import ARM_XML

needs_arm = pytest.mark.skipif(not ARM_XML.exists(), reason="run scripts/fetch_arm_model.py first")


def test_cup_hides_what_is_behind_it_only():
    cup = Cup(0.28, 0.0, 0.038, 0.095)
    poses = poses_to_array([Pose(0.19, 0.0, np.pi / 2), Pose(0.40, 0.0, np.pi / 2), Pose(0.19, 0.15, 0.0)])
    visible = Visibility(poses, [cup]).fraction([True])
    assert visible[0] < 0.2
    assert visible[1:] == pytest.approx([1, 1])
    assert Visibility(poses, [cup]).fraction([False]) == pytest.approx([1, 1, 1])


def test_overlap_respects_rotation():
    cups = [Cup(0.25, 0.0, 0.03, 0.08)]
    side_on, end_on = Pose(0.25, 0.075, 0.0), Pose(0.25, 0.075, np.pi / 2)
    assert overlaps_cup(poses_to_array([side_on, end_on]), cups).tolist() == [False, True]


@pytest.mark.parametrize("seed", range(5))
def test_scenes_start_hidden_and_every_policy_finishes(seed):
    clutter = random_clutter(seed)
    n = len(clutter.cups)
    assert visible_share(clutter, np.ones(n, bool)) < HIDDEN_AT
    for make in POLICIES.values():
        moves = moves_until_found(clutter, make(clutter.cups, seed))
        assert fewest_moves(clutter) <= moves <= n


@pytest.mark.parametrize("seed", range(5))
def test_strict_scenes_show_nothing(seed):
    clutter = random_clutter(seed, strict=True)
    assert visible_share(clutter, np.ones(len(clutter.cups), bool)) == 0


@pytest.mark.parametrize("sigma", [0.0, 0.02])
def test_belief_predicts_its_own_performance(sigma):
    """Moves for targets and cups drawn from an independent belief must match what the plan expects."""
    expected, actual = [], []
    for seed in range(40):
        cups = random_clutter(seed).cups
        view = View(tuple(range(len(cups))), 0.0)
        belief, other = Belief(cups, seed, sigma), Belief(cups, seed + 500, sigma)
        belief.choose(view)
        expected.append(belief.expected_moves)
        other.observe(view)
        for k in np.flatnonzero(other.alive)[:10]:
            world = Clutter([Cup(*c) for c in other.guesses[k]], Pose(*other.poses[k]))
            actual.append(moves_until_found(world, Belief(cups, seed, sigma, samples=4000)))
    assert np.mean(actual) == pytest.approx(np.mean(expected), abs=0.12)


@needs_arm
def test_ray_casting_agrees_with_the_rendered_image():
    from find_clear_fetch.sim.scene import visible_fraction
    from find_clear_fetch.sim.search_task import SearchTask

    for seed in range(6):
        task = SearchTask(seed, "nearest")
        mujoco.mj_forward(task.model, task.data)
        clutter = task.clutter
        cast = Visibility(poses_to_array([clutter.target]), clutter.cups).fraction(np.ones(len(clutter.cups)))
        assert cast[0] == pytest.approx(visible_fraction(task.model, task.data, "target"), abs=0.1)
        assert cast[0] < FOUND_AT


@needs_arm
def test_search_with_the_arm():
    from find_clear_fetch.sim.search_task import run_search

    result = run_search(1000)
    assert result.ok, result.note
    assert result.toppled == 0


@needs_arm
def test_learned_policy_beats_the_best_rule():
    pytest.importorskip("torch")
    from find_clear_fetch.learning.policy import WEIGHTS, Learned
    from find_clear_fetch.learning.render import TableRenderer

    if not WEIGHTS.exists():
        pytest.skip("run scripts/train_search.py first")
    renderer, learned, rule = TableRenderer(), [], []
    for seed in range(5000, 5040):
        clutter = random_clutter(seed, strict=True)

        def picture(present, clutter=clutter):
            return renderer.render([clutter.cups[i] for i in present], clutter.target)

        learned.append(moves_until_found(clutter, Learned(clutter.cups), picture))
        rule.append(moves_until_found(clutter, POLICIES["frontmost"](clutter.cups)))
    assert np.mean(learned) < np.mean(rule) - 0.3
