"""How well does the detector still recognise an object when part of it is covered?

Takes objects the model finds when uncovered, hides the left part of each behind a grey block,
and asks again. This is a synthetic stand-in for real clutter.
"""

import json
import random
from pathlib import Path

from PIL import ImageDraw

from find_clear_fetch.perception.detector import class_name, load_image, load_model
from find_clear_fetch.perception.metrics import iou

DATA = Path("data/coco_sample")
TARGETS = ["remote", "mouse", "teddy bear", "cup", "bottle"]
HIDDEN = (0.25, 0.5, 0.75)
PER_CLASS, THRESHOLD, MIN_AREA = 10, 0.5, 1500


def main() -> None:
    labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    model = load_model("medium")

    def found(image, name, boxes) -> bool:
        det = model.predict(image, threshold=THRESHOLD)
        return any(
            class_name(c) == name and max(iou(b, x) for x in boxes) >= 0.5
            for c, b in zip(det.class_id, det.xyxy, strict=True)
        )

    random.seed(0)
    report = {}
    for target in TARGETS:
        counts = {"n": 0, **{str(h): 0 for h in HIDDEN}}
        pool = [
            (n, o["box"])
            for n, objs in labels.items()
            for o in objs
            if o["name"] == target and o["area"] >= MIN_AREA
        ]
        random.shuffle(pool)
        for name, (x, y, w, h) in pool:
            if counts["n"] >= PER_CLASS:
                break
            image = load_image(DATA / "images" / name)
            full = [x, y, x + w, y + h]
            if not found(image, target, [full]):
                continue
            counts["n"] += 1
            for hidden in HIDDEN:
                covered, cut = image.copy(), x + w * hidden
                ImageDraw.Draw(covered).rectangle([x, y, cut, y + h], fill=(120, 120, 120))
                counts[str(hidden)] += found(covered, target, [full, [cut, y, x + w, y + h]])
        report[target] = counts
        print(
            f"{target:11s} n={counts['n']}  " + "  ".join(f"{h:.0%} hidden: {counts[str(h)]}" for h in HIDDEN)
        )
    Path("results").mkdir(exist_ok=True)
    Path("results/occlusion.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
