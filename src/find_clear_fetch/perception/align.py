"""Find how far a camera was knocked between two pictures of the same table, from the grain of the wood."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .table_camera import Lens, on_table

# The table in the picture, as shares of its width and height. A few points beside it do no harm.
TABLE = np.array([[0.34, 0.53], [0.79, 0.53], [0.96, 0.78], [0.53, 0.89], [0.30, 0.80]])
FEWEST_POINTS = 60
HORIZON = 0.45  # share of the picture's height above which only the room is seen
STILL = 1.0  # pixels
FEWEST_SIDEWAYS = 40  # of the points that also show movement along the grain
NUDGE, TILT = 0.05, 0.10  # metres and radians that a knock may move a camera
BLOCK = {"winSize": (25, 25), "maxLevel": 2, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}

WIDE = BLOCK | {"winSize": (41, 41), "maxLevel": 3}


def _grain(picture: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(4, (16, 9)).apply(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))


def _rough_shift(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Median movement of the few points that look alike in both pictures, wherever they are."""
    sift = cv2.SIFT_create(3000)
    (points, looks), (others, their_looks) = (sift.detectAndCompute(p, None) for p in (old, new))
    if looks is None or their_looks is None or len(others) < 2:
        return np.zeros(2)
    pairs = cv2.BFMatcher().knnMatch(looks, their_looks, k=2)
    moves = [
        np.subtract(others[a.trainIdx].pt, points[a.queryIdx].pt)
        for a, b in pairs
        if a.distance < 0.7 * b.distance
    ]
    return np.median(moves, axis=0) if moves else np.zeros(2)


def table_shift(before: np.ndarray, after: np.ndarray) -> np.ndarray | None:
    """Homography that takes a point of the table from the picture `before` to the picture `after`.

    None if too little of the table looks the same.
    """
    old, new = _grain(before), _grain(after)
    table = np.zeros(old.shape, np.uint8)
    cv2.fillPoly(table, [np.round(TABLE * old.shape[::-1]).astype(np.int32)], 255)
    start = cv2.goodFeaturesToTrack(old, 1500, 0.002, 5, mask=table)
    if start is None:
        return None
    guess = (start + _rough_shift(old, new)).astype(np.float32)
    end, found, _ = cv2.calcOpticalFlowPyrLK(old, new, start, guess, **BLOCK)
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(new, old, end, start.copy(), **BLOCK)
    good = (found & found_back).astype(bool)[:, 0] & (np.linalg.norm(back - start, axis=2)[:, 0] < 0.7)
    if good.sum() < FEWEST_POINTS:
        return None
    shift, used = cv2.findHomography(
        start[good], end[good], cv2.RANSAC, 1.5, maxIters=5000, confidence=0.9999
    )
    return shift if shift is not None and used.sum() >= FEWEST_POINTS else None


def moved(shift: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Where a point (column, row) of the table went."""
    x, y, scale = shift @ [*point, 1]
    return np.array([x, y]) / scale


def knocked(lens: Lens, before: np.ndarray, after: np.ndarray) -> Lens | None:
    """Where the camera stands after a knock, from a picture of the table before and one after it.

    The grain of the wood runs sideways, so most points show only how far they moved across it; the seam and
    the corners show the rest. Each point therefore counts only in the directions in which it is sharp.
    None if too little of the table can be followed.
    """
    size = before.shape[:2]
    old, new = (cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in (before, after))
    table = np.zeros(size, np.uint8)
    cv2.fillPoly(table, [np.round(TABLE * size[::-1]).astype(np.int32)], 255)
    start = cv2.goodFeaturesToTrack(old, 1500, 0.001, 5, mask=table)
    if start is None:
        return None
    sharp = _sharpness(old, start[:, 0])
    spots = np.array([[*on_table(lens, p, size), 0] for p in start[:, 0]])
    guess = start + _rough_shift(_grain(before), _grain(after))

    def stands(q: np.ndarray) -> Lens:
        turn = Rotation.from_rotvec(q[3:]).as_matrix()
        return Lens(lens.position + q[:3], turn @ lens.axes, lens.focal, lens.bend)

    q = np.zeros(6)
    for round_ in range(6):  # each answer says better where to look for the points
        search = WIDE if round_ < 3 else BLOCK
        end, back, found = _follow(old, new, start, guess, search)
        good = found & (np.linalg.norm(back - start[:, 0], axis=1) < 1)
        if good.sum() < FEWEST_POINTS:
            return None

        def off(q: np.ndarray, good=good, end=end) -> np.ndarray:
            return np.einsum("nij,nj->ni", sharp[good], stands(q).project(spots[good], *size) - end[good])

        def misfit(q: np.ndarray, off=off) -> np.ndarray:
            return np.concatenate([off(q).ravel(), q[:3] / NUDGE, q[3:] / TILT])

        scale = [NUDGE] * 3 + [TILT] * 3
        q = least_squares(misfit, q, loss="cauchy", f_scale=0.7, x_scale=scale).x
        guess = stands(q).project(spots, *size)[:, None]
    fits = np.linalg.norm(off(q), axis=1) < 1.5
    sideways = (sharp[good][:, 0, 0] > 0.5) & fits
    return stands(q) if fits.mean() > 0.6 and sideways.sum() >= FEWEST_SIDEWAYS else None


def has_not_moved(before: np.ndarray, after: np.ndarray) -> bool:
    """Whether the room above the table is in the same place in both pictures."""
    horizon = round(HORIZON * before.shape[0])
    old, new = (cv2.cvtColor(p[:horizon], cv2.COLOR_BGR2GRAY) for p in (before, after))
    start = cv2.goodFeaturesToTrack(old, 500, 0.01, 10)
    if start is None:
        return False
    end, back, found = _follow(old, new, start, start, WIDE)
    good = found & (np.linalg.norm(back - start[:, 0], axis=1) < 1)
    moves = np.linalg.norm(end - start[:, 0], axis=1)[good]
    return bool(len(moves) >= FEWEST_POINTS and np.percentile(moves, 70) < STILL)


def _sharpness(picture: np.ndarray, points: np.ndarray) -> np.ndarray:
    """For each point a matrix that keeps the directions in which its surroundings have contrast."""
    x, y = (cv2.Scharr(picture.astype(np.float32), cv2.CV_32F, *d) for d in ((1, 0), (0, 1)))
    column, row = points.astype(int).T
    xx, xy, yy = (cv2.GaussianBlur(a, (0, 0), 6)[row, column] for a in (x * x, x * y, y * y))
    strength, direction = np.linalg.eigh(np.stack([np.stack([xx, xy], -1), np.stack([xy, yy], -1)], -2))
    usual = np.median(strength[:, 1])
    weight = np.where(strength > 0.5 * usual, np.sqrt(strength / (strength + usual)), 0)
    return np.einsum("nij,nj,nkj->nik", direction, weight, direction)


def _follow(old, new, start, guess, search) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    end, found, _ = cv2.calcOpticalFlowPyrLK(old, new, start, guess.astype(np.float32), **search)
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(new, old, end, start.copy(), **search)
    return end[:, 0], back[:, 0], (found & found_back).astype(bool)[:, 0]
