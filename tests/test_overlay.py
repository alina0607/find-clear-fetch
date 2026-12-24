"""Snacks must be counted once although the views of them do not lie exactly over each other."""

import numpy as np

from find_clear_fetch.perception.overlay import aligned, together

SNACKS = np.array(
    [[0.145, -0.336], [0.076, -0.352], [0.183, -0.266], [0.256, -0.265], [0.137, -0.364], [0.283, -0.33]]
    + [[0.297, -0.28], [0.139, -0.244], [0.119, -0.305], [0.187, -0.389], [0.23, -0.351], [0.224, -0.209]]
)  # as found in a picture of the table


def moved(spots, degrees, shift):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    middle = spots.mean(axis=0)
    return (spots - middle) @ np.array([[c, s], [-s, c]]) + middle + shift


def test_a_turned_view_is_laid_over_the_other():
    seen = moved(SNACKS[3:], 5, (0.012, -0.010))
    assert np.linalg.norm(aligned(seen, SNACKS) - SNACKS[3:], axis=1).max() < 0.002


def test_every_snack_counts_once():
    rng = np.random.default_rng(0)
    for degrees in (-6, 0, 6):
        views = [
            moved(SNACKS[4:], degrees, (0.01, 0.01)),
            SNACKS[:10],
            moved(SNACKS[:5], -degrees, (-0.008, 0.012)),
        ]
        views = [v + rng.normal(0, 0.001, v.shape) for v in views]
        assert len(together(views)) == len(SNACKS)


def test_nothing_and_single_snacks():
    nothing = np.zeros((0, 2))
    assert len(together([nothing, nothing])) == 0
    assert len(together([SNACKS[:1], nothing, SNACKS[:1] + 0.005])) == 1
    assert len(together([SNACKS[:1], SNACKS[1:2]])) == 2
