import numpy as np
import pytest
import torch

from find_clear_fetch.learning.pattern import (
    KINDS,
    ROOM,
    PatternNet,
    PatternPlanner,
    by_example,
    by_formula,
    counts,
    error,
    example,
    fit,
    ideal,
    loss,
    smallest_gap,
)


@pytest.mark.parametrize("kind", KINDS)
def test_every_pattern_leaves_room_for_the_fingers(kind):
    for n in counts(kind):
        assert len(ideal(kind, n)) == n
        assert smallest_gap(ideal(kind, n)) >= ROOM - 0.001
        assert np.abs(ideal(kind, n)).max() < 1.1  # within reach


@pytest.mark.parametrize("kind", KINDS)
def test_perfect_patterns_have_no_error_wherever_they_lie(kind):
    n = counts(kind)[-1]
    turn = np.array([[np.cos(0.1), -np.sin(0.1)], [np.sin(0.1), np.cos(0.1)]])
    points = ideal(kind, n)[np.random.default_rng(0).permutation(n)] @ turn.T + [0.1, -0.05]
    assert error(kind, points) < 0.0015
    points[0] += 0.3
    assert error(kind, points) > 0.004


def test_formula_completes_a_pattern_that_was_begun():
    whole = ideal("heart", 12) + [0.1, 0.0]
    rest = by_formula("heart", 12, whole[:7])
    assert len(rest) == 5
    assert error("heart", np.vstack([whole[:7], rest])) < 0.001


def test_an_example_with_more_snacks_is_thinned_out():
    shown = [example(np.random.default_rng(i), "circle", 10) for i in range(3)]
    assert len(by_example(shown, 9, np.zeros((0, 2)))) == 9
    assert len(by_example(shown, 9, shown[0][:4])) == 5
    with pytest.raises(ValueError):
        by_example(shown, 11, np.zeros((0, 2)))


def test_fit_says_which_place_every_snack_takes():
    shape = ideal("square", 8)
    _, takes, off = fit(shape, shape[[3, 1, 6]] + 0.02)
    assert takes.tolist() == [3, 1, 6]
    assert off < 1e-6


def test_the_order_of_the_snacks_and_empty_places_make_no_difference():
    torch.manual_seed(0)
    net = PatternNet().eval()
    seen, noise, kind = torch.randn(1, 9, 2), torch.tensor([0.5]), torch.tensor([1])
    lying, there = torch.zeros(1, 9, dtype=torch.bool), torch.ones(1, 9, dtype=torch.bool)
    lying[0, 2] = True
    order = torch.randperm(9)
    usual = net(seen, noise, kind, lying, there)
    assert torch.allclose(
        usual[:, order], net(seen[:, order], noise, kind, lying[:, order], there), atol=1e-5
    )
    longer = torch.cat([seen, 5 * torch.ones(1, 3, 2)], 1)
    none = torch.zeros(1, 3, dtype=torch.bool)
    padded = net(longer, noise, kind, torch.cat([lying, none], 1), torch.cat([there, none], 1))
    assert torch.allclose(usual, padded[:, :9], atol=1e-5)


def test_planner_leaves_lying_snacks_alone_and_repeats_itself():
    torch.manual_seed(0)
    plan, lying = PatternPlanner(PatternNet()), ideal("circle", 8)[:3]
    places = plan("circle", 8, lying, steps=4, tries=3)
    assert places.shape == (5, 2) and np.isfinite(places).all()
    np.testing.assert_allclose(places, plan("circle", 8, lying, steps=4, tries=3))
    assert plan("circle", 3, lying).shape == (0, 2)


def test_training_makes_the_net_better():
    torch.manual_seed(0)
    rng, net = np.random.default_rng(0), PatternNet(width=32, layers=1)
    clean = torch.tensor(np.stack([example(rng, "circle", 8) for _ in range(64)]), dtype=torch.float32)
    kind, there = torch.zeros(64, dtype=torch.long), torch.ones(64, 8, dtype=torch.bool)

    def wrong() -> float:
        with torch.no_grad():
            return loss(net, clean, kind, there, torch.Generator().manual_seed(5)).item()

    before, draw = wrong(), torch.Generator().manual_seed(1)
    optimiser = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(400):
        optimiser.zero_grad()
        loss(net, clean, kind, there, draw).backward()
        optimiser.step()
    assert wrong() < 0.7 * before
