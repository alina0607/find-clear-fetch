"""Compare the colour rule with the fine-tuned RF-DETR on real pictures that neither was made with.

    .venv/bin/python scripts/evaluate_snacks.py

The middles of the snacks were marked by eye (results/snack_labels.json), before either result was seen. The
pictures "improving" then served to improve the training pictures; those of "test" were taken afterwards.
The pictures stay on this computer. Each is also shown in other light and with snacks of another colour.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from find_clear_fetch.perception.hand_camera import HEIGHT, USUAL, WIDTH, snack_mask
from find_clear_fetch.perception.snack_net import WEIGHTS, SnackNet
from find_clear_fetch.perception.snacks import find_snacks

LABELS = Path("results/snack_labels.json")
RUNS = Path("results/runs")
NEAR = 13  # pixels from the marked middle; a snack is about 30 across
BORDER = 24  # pixels at the edge, where snacks are cut off and were not marked
# Where the hand is when it looks at the pile. Both ways need it to know how large a snack looks.
HAND = np.array([0.1265, -0.2120, 0.2379])
TURN = np.array([[-0.9340, 0.2996, -0.1946], [-0.3569, -0.8075, 0.4697], [-0.0164, 0.5082, 0.8611]])


def darker(picture):
    return (picture * 0.55).astype(np.uint8)


def brighter(picture):
    return np.clip(picture * 1.35, 0, 255).astype(np.uint8)


def warmer(picture):
    return np.clip(picture * np.array([0.75, 0.95, 1.15]), 0, 255).astype(np.uint8)


def green_snacks(picture):
    """The same picture with green snacks in place of brown ones."""
    where = cv2.GaussianBlur(cv2.dilate(snack_mask(picture), np.ones((3, 3))).astype(np.float32), (5, 5), 0)
    light = picture.max(axis=-1, keepdims=True).astype(np.float32)
    green = np.clip(light * np.array([0.5, 1.7, 0.8]), 0, 255)
    return (picture + where[..., None] * (green - picture)).astype(np.uint8)


SHOWN = {
    "as it was": lambda p: p,
    "darker": darker,
    "brighter": brighter,
    "warmer light": warmer,
    "green snacks": green_snacks,
}


def compare(found: np.ndarray, marked: np.ndarray, hidden: list) -> tuple[int, int, int]:
    """(right, too many, missed). Finds at the edge or on half-hidden snacks count for nothing."""
    pairs = []
    if len(found) and len(marked):
        far = np.linalg.norm(found[:, None] - marked[None], axis=-1)
        rows, columns = linear_sum_assignment(np.minimum(far, 2 * NEAR))
        pairs = [r for r, c in zip(rows, columns, strict=True) if far[r, c] < NEAR]
    extra = [f for i, f in enumerate(found) if i not in pairs]
    extra = [f for f in extra if BORDER < f[0] < WIDTH - BORDER and f[1] < HEIGHT - BORDER]
    extra = [f for f in extra if not any(np.linalg.norm(f - np.array(h)) < 30 for h in hidden)]
    return len(pairs), len(extra), len(marked) - len(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--set", choices=["test", "improving"], default="test", help="see above")
    parser.add_argument("--resolution", type=int, default=480)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    labels = json.loads(LABELS.read_text())[args.set]
    net = SnackNet(args.weights, args.resolution)
    ways = {"colour rule": lambda p: find_snacks(p, USUAL, HAND, TURN)[0], "RF-DETR": None}
    ways["RF-DETR"] = lambda p: net(p, USUAL, HAND, TURN)[0]
    results = {}
    for shown, change in SHOWN.items():
        for way, find in ways.items():
            totals, seconds = np.zeros(3, int), []
            for name, marks in labels["pictures"].items():
                picture = change(cv2.imread(str(RUNS / name)))
                began = time.perf_counter()
                found = np.array([s.pixel for s in find(picture)]).reshape(-1, 2)
                seconds.append(time.perf_counter() - began)
                hidden = labels["hidden"].get(name, [])
                totals += compare(found, np.array(marks).reshape(-1, 2), hidden)
            right, extra, missed = map(int, totals)
            f1 = 2 * right / (2 * right + extra + missed)
            ms = 1000 * float(np.median(seconds))
            results[f"{shown}, {way}"] = dict(right=right, extra=extra, missed=missed, f1=f1, ms=ms)
            print(f"{shown:13} {way:12} right {right:3} too many {extra:3} missed {missed:3}  F1 {f1:.1%}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
