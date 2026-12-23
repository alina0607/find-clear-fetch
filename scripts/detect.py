"""Detect tabletop objects in photos and save annotated copies.

Usage:
    python scripts/detect.py photos/ --out results/
    python scripts/detect.py photos/desk.jpg --size nano --threshold 0.4
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from find_clear_fetch.perception.detector import (
    MODELS,
    annotate,
    class_name,
    load_image,
    load_model,
    pick_device,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("source", type=Path, help="image file or folder of images")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--size", choices=MODELS, default="medium")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if args.source.is_dir():
        paths = sorted(p for p in args.source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    else:
        paths = [args.source]
    if not paths:
        parser.error(f"no .jpg/.jpeg/.png images in {args.source}")

    args.out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.size)
    print(f"model={args.size} device={pick_device()} images={len(paths)}")

    report = {}
    for path in paths:
        image = load_image(path)
        start = time.perf_counter()
        found = model.predict(image, threshold=args.threshold)
        ms = (time.perf_counter() - start) * 1000
        annotate(image, found).save(args.out / f"{path.stem}_{args.size}.jpg")
        report[path.name] = [
            {
                "name": class_name(c),
                "confidence": round(float(s), 3),
                "box": [round(float(v), 1) for v in box],
                "mask_area_px": int(np.count_nonzero(mask)),
            }
            for c, s, box, mask in zip(found.class_id, found.confidence, found.xyxy, found.mask, strict=True)
        ]
        summary = ", ".join(f"{o['name']} {o['confidence']:.0%}" for o in report[path.name])
        print(f"{path.name}: {ms:.0f} ms | {summary or 'nothing found'}")

    (args.out / f"report_{args.size}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
