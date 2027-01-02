"""Find the motor parameters that explain the recordings best.

The joints do not influence each other in this model, so all five are searched at the same time. The search is
the cross-entropy method: try many, keep the best, try again around them.
"""

from collections.abc import Collection

import numpy as np

from .replay import Batch, Parameters

# lowest and highest value tried
BOUNDS = {
    "slack": (0.0, np.radians(5)),
    "delay": (0.0, 0.25),
    "rate": (2.0, 60.0),
    "weight": (-np.radians(6), np.radians(6)),
    "yields": (0.0, np.radians(30)),
}
WITHOUT = {"slack": 0.0, "delay": 0.0, "rate": 1e3, "weight": 0.0, "yields": 0.0}  # what switches each off
MOST = np.radians(6)  # one bad moment counts no more than this
TIMID = 2e-4  # keeps a yield that the recordings say nothing about at 0: no weight pulls at the base
TRIES, BEST, ROUNDS = 64, 20, 30
WIDER = 1.5  # than the best ones are spread, or the search closes in too early
STARTS = 2  # one search alone sometimes ends beside the best place


def loss(batch: Batch, p: Parameters, weights: np.ndarray | None = None) -> np.ndarray:
    """Mean absolute error in radians, per try and joint. `weights`: how often each window counts."""
    off = np.minimum(np.abs(batch.predict(p) - batch.real.reshape(-1, *(1,) * (p.slack.ndim - 1), 5)), MOST)
    return off.mean(0) if weights is None else np.average(off, axis=0, weights=weights[batch.window])


def fit(
    batch: Batch,
    seed: int = 0,
    leave_out: Collection[str] = (),
    weights: np.ndarray | None = None,
    rounds: int = ROUNDS,
) -> Parameters:
    """`leave_out`: names of parameters that are switched off."""
    found = [_search(batch, [seed, k], leave_out, weights, rounds) for k in range(STARTS)]
    values, scores = (np.stack(v) for v in zip(*found, strict=True))
    return Parameters(*values[scores.argmin(0), :, np.arange(5)].T)


def _search(batch, seed, leave_out, weights, rounds) -> tuple[np.ndarray, np.ndarray]:
    """The best values (parameter, joint) and how good they are."""
    rng, names = np.random.default_rng(seed), list(BOUNDS)
    low, high = (np.array([BOUNDS[n][k] for n in names])[:, None] for k in (0, 1))
    off = np.array([WITHOUT[n] for n in names])[:, None]
    out = [names.index(n) for n in leave_out]
    tries = rng.uniform(low, high, (2 * TRIES, len(names), 5))
    best, score = np.empty((0, len(names), 5)), np.empty((0, 5))
    for _ in range(rounds):
        tries[:, out] = off[out]
        p = Parameters(*np.moveaxis(tries, 1, 0))
        best = np.concatenate([best, tries])
        score = np.concatenate([score, loss(batch, p, weights) + TIMID * p.yields])
        order = np.argsort(score, axis=0)[:BEST]
        best = np.take_along_axis(best, order[:, None], axis=0)
        score = np.take_along_axis(score, order, axis=0)
        # Random mixtures of how the best ones differ: they keep the directions in which two parameters
        # make up for each other, as a slow motor and a late one do.
        mixed = np.einsum("tkj,knj->tnj", rng.normal(size=(TRIES, BEST, 5)), best - best.mean(0))
        nearby = 0.002 * (high - low) * rng.normal(size=mixed.shape)
        tries = np.clip(best.mean(0) + WIDER * mixed / np.sqrt(BEST) + nearby, low, high)
    return best[0], score[0]
