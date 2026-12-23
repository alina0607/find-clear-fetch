"""Labelled training pictures: what the camera sees, and which cup is hiding the target."""

from dataclasses import replace

import numpy as np

from find_clear_fetch.search.clutter import FOUND_AT, PARKING, random_layout
from find_clear_fetch.search.geometry import Pose, Visibility

from .render import MAX_CUPS, TableRenderer

# Evaluation scenes use small seeds, so training and validation stay far away from them.
TRAIN_SEED, VAL_SEED = 10_000_000, 5_000_000
TARGETS_PER_LAYOUT = 2


def parked(cups: list, removed: list[int], rng: np.random.Generator) -> list:
    """The same cups with the removed ones standing on random parking spots."""
    spots = rng.permutation(len(PARKING))
    out = list(cups)
    for i, s in zip(removed, spots, strict=False):
        out[i] = replace(cups[i], x=PARKING[s][0], y=PARKING[s][1])
    return out


def layout_samples(renderer: TableRenderer, seed: int, strict: bool) -> list[dict]:
    """Pictures of one layout, before or after some cups were moved, always with the target still hidden."""
    rng = np.random.default_rng(seed)
    cups, hidden = random_layout(rng, strict)
    n, samples = len(cups), []
    for pose in hidden[:TARGETS_PER_LAYOUT]:
        visibility = Visibility(pose[None], cups)
        present = np.ones(n, bool)
        if rng.random() < 0.4:  # a later stage of the search
            for _ in range(5):
                trial = rng.random(n) < rng.uniform(0.3, 0.9)
                if visibility.fraction(trial)[0] < FOUND_AT:
                    present = trial
                    break
        reveals = np.zeros(n, bool)
        for i in np.flatnonzero(present):
            without = present.copy()
            without[i] = False
            reveals[i] = visibility.fraction(without)[0] >= FOUND_AT
        on_table = parked(cups, list(np.flatnonzero(~present)), rng)
        xy = np.zeros((MAX_CUPS, 2), np.float32)
        xy[:n] = [[c.x, c.y] for c in on_table]
        samples.append(
            {
                "image": renderer.render(on_table, Pose(*pose), rng),
                "cup_xy": xy,
                "present": np.pad(present, (0, MAX_CUPS - n)),
                "reveals": np.pad(reveals, (0, MAX_CUPS - n)),
                "target_xy": pose[:2].astype(np.float32),
                "visible": np.float32(visibility.fraction(present)[0]),
            }
        )
    return samples


_renderer: TableRenderer | None = None


def layout_batch(seeds: range, strict: bool = False) -> dict[str, np.ndarray]:
    """Worker entry point: samples of several layouts, stacked."""
    global _renderer
    _renderer = _renderer or TableRenderer()
    rows = [s for seed in seeds for s in layout_samples(_renderer, seed, strict)]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}
