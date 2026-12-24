"""What the colour threshold makes of snacks in real pictures: ragged outlines, shadows that pass for snack,
holes where light is reflected, and the dark band that the hand itself throws on the table."""

from dataclasses import dataclass

import numpy as np

SPECKS = 0.01  # share of cells that are simply wrong


@dataclass(frozen=True)
class Looks:
    bumps: np.ndarray  # [snack, 4] size and direction of the second and third harmonic of the outline
    blur: float  # metres by which everything looks larger
    shadow: np.ndarray  # [2] from a snack to the middle of its shadow, metres on the table
    band: tuple[float, float, float, float] | None  # hand's shadow: direction, start, half width, height
    holes: float  # share of a snack's cells that go missing close to the table

    @classmethod
    def random(cls, rng: np.random.Generator, snacks: int) -> "Looks":
        toward = rng.uniform(-np.pi, np.pi)
        length = rng.uniform(0.004, 0.012) if rng.random() < 0.5 else 0.0
        band = None
        if rng.random() < 0.35:
            band = (
                rng.uniform(-np.pi, np.pi),
                rng.uniform(0.004, 0.02),
                rng.uniform(0.004, 0.011),
                rng.uniform(0.02, 0.07),
            )
        return cls(
            bumps=np.column_stack(
                [np.abs(rng.normal(0, 0.12, (snacks, 2))), rng.uniform(-np.pi, np.pi, (snacks, 2))]
            ),
            blur=float(rng.uniform(0, 0.0015)),
            shadow=length * np.array([np.cos(toward), np.sin(toward)]),
            band=band,
            holes=float(rng.choice([0.0, rng.uniform(0, 0.3)])),
        )

    def covers(self, i: int, offsets: np.ndarray, radius: float, grow: float) -> np.ndarray:
        """Which points, given relative to snack `i`, look like snack."""
        a, b, first, second = self.bumps[i]
        hits = np.zeros(len(offsets), bool)
        for shift, size in (
            ((np.zeros(2), 1.0), (self.shadow, 0.8)) if self.shadow.any() else ((np.zeros(2), 1.0),)
        ):
            to = offsets - shift
            angle = np.arctan2(to[:, 1], to[:, 0])
            rim = 1 + a * np.cos(2 * (angle - first)) + b * np.cos(3 * (angle - second))
            hits |= np.linalg.norm(to, axis=1) < (radius + self.blur) * grow * size * rim
        return hits

    def hand_shadow(self, around_tip: np.ndarray, height: float) -> np.ndarray:
        """`around_tip`: points on the table relative to the fingertips, in the hand's heading."""
        if self.band is None or height > self.band[3]:
            return np.zeros(len(around_tip), bool)
        direction, start, half, _ = self.band
        along = around_tip @ [np.cos(direction), np.sin(direction)]
        across = around_tip @ [-np.sin(direction), np.cos(direction)]
        return (along > start) & (np.abs(across) < half)
