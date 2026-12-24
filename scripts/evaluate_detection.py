"""Score pretrained RF-DETR-Seg on labelled COCO photos of tabletop objects.

Recall    = share of real objects that were found (IoU >= 0.5, right class).
Precision = share of the model's answers that were right.
Objects smaller than 1500 px are ignored: they are far smaller than anything on our table.

Usage: python scripts/evaluate_detection.py [nano small medium]
"""

import json
import statistics
import sys
import time
from pathlib import Path

from find_clear_fetch.perception.detector import class_name, load_image, load_model
from find_clear_fetch.perception.metrics import iou

DATA = Path("data/coco_sample")
TARGETS = ["bottle", "cup", "bowl", "remote", "mouse", "apple", "teddy bear", "scissors", "book"]
MIN_AREA, THRESHOLD, WARMUP = 1500, 0.5, 5


def box_area(box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def score_image(detections, objects, stats) -> None:
    truth = [
        {
            **o,
            "used": False,
            "xyxy": [o["box"][0], o["box"][1], o["box"][0] + o["box"][2], o["box"][1] + o["box"][3]],
        }
        for o in objects
        if o["name"] in stats
    ]
    for i in (-detections.confidence).argsort():
        name, box = class_name(detections.class_id[i]), detections.xyxy[i]
        if name not in stats:
            continue
        candidates = [(iou(box, g["xyxy"]), g) for g in truth if g["name"] == name and not g["used"]]
        overlap, match = max(candidates, key=lambda c: c[0], default=(0.0, None))
        if overlap >= 0.5:
            match["used"] = True
            if match["area"] >= MIN_AREA:
                stats[name]["answers"] += 1
                stats[name]["right"] += 1
        elif box_area(box) >= MIN_AREA:
            stats[name]["answers"] += 1
    for g in truth:
        if g["area"] >= MIN_AREA:
            stats[g["name"]]["real"] += 1
            stats[g["name"]]["found"] += g["used"]


def main() -> None:
    labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    images = {name: load_image(DATA / "images" / name) for name in labels}
    report = {}
    for size in sys.argv[1:] or ["nano", "small", "medium"]:
        model = load_model(size)
        for image in list(images.values())[:WARMUP]:
            model.predict(image, threshold=THRESHOLD)
        stats = {t: {"real": 0, "found": 0, "answers": 0, "right": 0} for t in TARGETS}
        times = []
        for name, image in images.items():
            start = time.perf_counter()
            detections = model.predict(image, threshold=THRESHOLD)
            times.append((time.perf_counter() - start) * 1000)
            score_image(detections, labels[name], stats)

        total = {k: sum(s[k] for s in stats.values()) for k in ("real", "found", "answers", "right")}
        recall, precision = total["found"] / total["real"], total["right"] / max(1, total["answers"])
        median = statistics.median(times)
        report[size] = {"recall": recall, "precision": precision, "median_ms": median, "per_class": stats}
        print(f"\n{size}: recall {recall:.1%} precision {precision:.1%} median {median:.0f} ms")
        for t, s in stats.items():
            print(
                f"  {t:11s} recall {s['found']:3d}/{s['real']:3d} = {s['found'] / max(1, s['real']):4.0%}"
                f"   precision {s['right'] / max(1, s['answers']):4.0%}"
            )
    Path("results").mkdir(exist_ok=True)
    Path("results/evaluation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
