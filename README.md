# Find It, Clear It, Fetch It

A robot arm that looks for an object hidden in clutter, decides what to push aside, and brings the object back.

The project targets the low-cost SO-101 arm: learn and measure in MuJoCo first, then transfer to the real arm.

## Status

- [x] Object detection with pretrained RF-DETR segmentation, benchmarked on labelled photos
- [ ] MuJoCo tabletop with the SO-101 arm
- [ ] Rule-based search baseline
- [ ] Learned search policy, compared with the baseline on identical scenes
- [ ] Real arm

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12
uv pip install -e ".[perception,video,dev]"
.venv/bin/pytest
```

## Perception

```bash
.venv/bin/python scripts/detect.py photos/ --out results/
```

### Which objects can we rely on?

173 COCO val2017 photos containing tabletop objects, RF-DETR-Seg pretrained on COCO, no fine-tuning,
IoU >= 0.5, confidence >= 0.5, Apple M5:

| Model | Recall | Precision | Median latency |
|---|---|---|---|
| nano | 65.7% | 84.7% | 75 ms |
| small | 67.0% | 87.6% | 88 ms |
| **medium** | **69.1%** | **86.2%** | 115 ms |

Recall of `medium` when part of the object is hidden, out of 10 objects per class that were found uncovered:

| Object | 25% hidden | 50% hidden | 75% hidden |
|---|---|---|---|
| mouse | 10 | 10 | 3 |
| teddy bear | 8 | 8 | 2 |
| remote | 8 | 7 | 3 |
| cup | 9 | 6 | 2 |
| bottle | 6 | 2 | 0 |

Mouse, teddy bear and remote are therefore the search targets; cups and bottles act as clutter. Detection
collapses once most of an object is covered, which is why the arm has to clear the view instead of only looking.

Limits: the hidden part is a synthetic grey block on the left side, the sample is small, and the photos are not of
the real workspace.

Reproduce:

```bash
.venv/bin/python scripts/fetch_coco_sample.py      # 173 photos, 25 MB
.venv/bin/python scripts/evaluate_detection.py
.venv/bin/python scripts/evaluate_occlusion.py
```
