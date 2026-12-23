"""Render labelled pictures for the learned search policy.

Usage: python scripts/make_training_data.py --layouts 30000
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from find_clear_fetch.learning.data import TRAIN_SEED, VAL_SEED, layout_batch
from find_clear_fetch.search.policies import SLIVER

CHUNK = 50
STRICT_OFFSET = 1_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts", type=int, default=30_000)
    parser.add_argument("--strict-layouts", type=int, default=15_000, help="nothing of the target shows")
    parser.add_argument("--val-layouts", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("data/search"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sets = (
        ("val", VAL_SEED, args.val_layouts, False),
        ("val_strict", VAL_SEED + STRICT_OFFSET, args.val_layouts, True),
        ("train", TRAIN_SEED, args.layouts, False),
        ("train_strict", TRAIN_SEED + STRICT_OFFSET, args.strict_layouts, True),
    )
    with ProcessPoolExecutor(args.workers) as pool:
        for name, first, count, strict in sets:
            if (args.out / f"{name}.npz").exists():
                print(f"{name}: keeping the existing file")
                continue
            jobs = [range(s, min(s + CHUNK, first + count)) for s in range(first, first + count, CHUNK)]
            parts = list(pool.map(partial(layout_batch, strict=strict), jobs))
            data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            np.savez(args.out / f"{name}.npz", **data)
            peeking = (data["visible"] >= SLIVER).mean()
            enough = data["reveals"].any(axis=1).mean()
            print(f"{name}: {len(data['image'])} pictures", end=", ")
            print(f"target peeking out {peeking:.0%}, one more cup is enough {enough:.0%}", flush=True)


if __name__ == "__main__":
    main()
