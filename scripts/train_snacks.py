"""Fine-tune RF-DETR to find and outline snacks, on pictures made from cut-outs of real ones.

    .venv/bin/python scripts/train_snacks.py data     # make the pictures
    .venv/bin/python scripts/train_snacks.py train

The pictures of the last real runs are kept out of both, for scripts/evaluate_snacks.py.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from find_clear_fetch.learning.snack_pictures import cleared, compose, cut_out, outlines
from find_clear_fetch.perception.hand_camera import HEIGHT, WIDTH

RUNS = Path("results/runs")
DATA = Path("data/snacks")
TEST = "clear-new", "compare-new", "compare-new2"  # never used for training
CHECK = (
    "heart-5b",
    "heart-5c",
    "compare-fixed",
)  # their snacks and tables only appear in the validation pictures
PARTS = 8


def real_pictures(split: str) -> list[Path]:
    """The hand camera's overview pictures of the real runs in this split."""

    def belongs(run: str) -> bool:
        if run.startswith("sim-") or run in TEST:
            return False
        return (run in CHECK) == (split == "valid")

    views = [*RUNS.glob("*/*_pile*.png"), *RUNS.glob("*/*_pattern*.png")]
    return sorted(p for p in views if belongs(p.parent.name))


def make(split: str, part: int, count: int) -> list[tuple[str, list[dict]]]:
    rng = np.random.default_rng([part, split == "valid"])
    pictures = [cv2.imread(str(p)) for p in real_pictures(split)]
    snacks = [s for p in pictures for s in cut_out(p)]
    tables = [cleared(p) for p in pictures[part::PARTS]]
    made = []
    for i in range(count):
        picture, owner = compose(rng, tables, snacks)
        name = f"{part}_{i:05d}.jpg"
        cv2.imwrite(str(DATA / split / name), picture, [cv2.IMWRITE_JPEG_QUALITY, 92])
        made.append((name, outlines(owner)))
    return made


def make_data(sizes: dict[str, int]) -> None:
    for split, count in sizes.items():
        (DATA / split).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(4) as pool:
            parts = pool.map(make, [split] * PARTS, range(PARTS), [count // PARTS] * PARTS)
            made = [m for part in parts for m in part]
        images = [dict(id=i, file_name=name, width=WIDTH, height=HEIGHT) for i, (name, _) in enumerate(made)]
        labels = [dict(a, image_id=i, category_id=0) for i, (_, found) in enumerate(made) for a in found]
        labels = [dict(a, id=n) for n, a in enumerate(labels)]
        coco = dict(images=images, annotations=labels, categories=[dict(id=0, name="snack")])
        (DATA / split / "_annotations.coco.json").write_text(json.dumps(coco))
        real = len(real_pictures(split))
        print(f"{split}: {len(images)} pictures, {len(labels)} snacks, from {real} real ones")


def train(epochs: int, resolution: int, batch: int, out: Path, start: Path | None = None) -> None:
    from rfdetr import RFDETRSegNano  # slow to import

    weights = {"pretrain_weights": str(start), "num_classes": 1} if start else {}
    RFDETRSegNano(resolution=resolution, **weights).train(
        dataset_dir=str(DATA),
        output_dir=str(out),
        epochs=epochs,
        batch_size=batch,
        grad_accum_steps=max(1, 8 // batch),
        multi_scale=False,
        lr_scheduler="cosine",
        tensorboard=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["data", "train"])
    parser.add_argument("--pictures", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--resolution", type=int, default=480)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/runs/snacks-rfdetr"))
    parser.add_argument("--start-from", type=Path, help="continue from these weights, not from COCO's")
    args = parser.parse_args()
    if args.step == "data":
        make_data({"train": args.pictures, "valid": args.pictures // 10})
    else:
        train(args.epochs, args.resolution, args.batch, args.out, args.start_from)


if __name__ == "__main__":
    main()
