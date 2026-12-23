import mujoco
import numpy as np
import pytest

from find_clear_fetch.search.clutter import FOUND_AT, Clutter, is_found, random_clutter
from find_clear_fetch.search.geometry import Cup, Pose, Visibility, overlaps_cup, poses_to_array
from find_clear_fetch.search.policies import POLICIES, Belief, fewest_moves, moves_until_found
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
    assert not is_found(clutter, np.ones(n, bool))
    for make in POLICIES.values():
        moves = moves_until_found(clutter, make(clutter.cups, seed))
        assert fewest_moves(clutter) <= moves <= n


def test_belief_predicts_its_own_performance():
    """Moves on targets drawn independently of the belief must match what the plan expects."""
    expected, actual = [], []
    for seed in range(30):
        cups = random_clutter(seed).cups
        everything = tuple(range(len(cups)))
        belief = Belief(cups, seed)
        expected.append(belief.plan(everything)[0] / belief.hidden(everything).mean())
        targets = Belief(cups, seed + 500).hiding_places(everything)[:20]
        actual += [moves_until_found(Clutter(cups, Pose(*t)), belief) for t in targets]
    assert np.mean(actual) == pytest.approx(np.mean(expected), abs=0.1)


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
