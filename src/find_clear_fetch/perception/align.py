"""Find how far a camera was knocked between two pictures of the same table, from the grain of the wood."""

import cv2
import numpy as np

# The table in the picture, as shares of its width and height. A few points beside it do no harm.
TABLE = np.array([[0.34, 0.53], [0.79, 0.53], [0.96, 0.78], [0.53, 0.89], [0.30, 0.80]])
FEWEST_POINTS = 60
BLOCK = {"winSize": (25, 25), "maxLevel": 2, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}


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
