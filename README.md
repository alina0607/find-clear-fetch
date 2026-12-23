# Find It, Clear It, Fetch It

A robot arm that looks for an object hidden in clutter, decides what to move aside, and brings the object back.

The project targets the low-cost SO-101 arm: learn and measure in MuJoCo first, then transfer to the real arm.

## Status

- [x] Object detection with pretrained RF-DETR segmentation, benchmarked on labelled photos
- [x] MuJoCo tabletop with the SO-101 arm: grasp, place, and move clutter aside
- [x] Search among several cups: simple rules, and planning over possible hiding places
- [ ] Learned search policy, compared with these baselines on identical scenes
- [ ] Real arm

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12
uv pip install -e ".[perception,video,dev]"
.venv/bin/python scripts/fetch_arm_model.py   # SO-101 model, 18 MB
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

## Simulation

A target sits behind a cup, out of sight of the table camera. The arm moves the cup away, picks up the target and
puts it down on the free side of the table.

```bash
.venv/bin/python scripts/sim_demo.py --seed 0        # writes results/sim_demo.mp4
.venv/bin/python scripts/evaluate_skills.py          # 100 random scenes per row
```

| Task | Success | Criterion |
|---|---|---|
| Grasp mouse | 100/100 | held 1 s after lifting |
| Grasp remote | 100/100 | held 1 s after lifting |
| Move cup aside | 98/100 | upright, within 2 cm of the goal |
| Full clear-and-fetch | 100/100 | target within 4 cm of the drop point |

**These numbers describe the motion only.** Object poses come from the simulator, not from the camera, the order of
actions is fixed, and nothing is learned yet. Objects are simple boxes and cylinders, so real grasps will be harder.

### Design notes

- **Cups are lifted, not pushed.** The SO-101 fingers widen towards the palm, so a vertical finger meets the rim
  first and tips the cup over (0/40 successful pushes). The cup tilts while it is carried, so it has to be empty.
- **The fingers lean outwards when raised.** The wrist cannot stay vertical at travel height, so the planner
  picks the smallest lean that reaches.
- **The wrist camera limits close grasps.** Near the base its mount can hit the shoulder. Every planned pose is
  checked for self-collision, which fixed all five failures of the first version (95/100).
- **Collision checks use the simulator itself.** Every waypoint is tested against the known cups, enlarged by 3 mm.
  A target that has not been seen yet is never part of the check.
- **Look again after every move.** A cup that slipped is searched around again instead of being assumed parked.
- **Fold, turn, extend.** The arm folds up before turning, so it does not sweep objects off the table.

## Search

Three to five cups of random size stand at random positions, and the target is somewhere the camera cannot recognise
it (less than half visible, the limit measured above). Which cup should move first?

```bash
.venv/bin/python scripts/search_demo.py --seed 1008   # writes results/search_demo.mp4
.venv/bin/python scripts/evaluate_search.py           # 1000 scenes, geometry only
.venv/bin/python scripts/evaluate_search_arm.py       # 100 scenes with the simulated arm
```

| Policy | Cups moved until found (1000 scenes, 95% CI) | Right on first try |
|---|---|---|
| Nearest to the arm first | 2.99 (2.93-3.05) | 5% |
| Random | 2.46 (2.39-2.53) | 26% |
| Largest first | 2.38 (2.30-2.44) | 28% |
| Closest to the camera first | 1.83 (1.77-1.89) | 45% |
| **Planning over hiding places** | **1.30 (1.27-1.34)** | **75%** |
| Lower bound: already knows the answer | 1.01 (1.00-1.02) | 99% |

With the arm, on 100 scenes that were not used during development:

| Policy | Target delivered | Mean time | Scenes with a toppled cup |
|---|---|---|---|
| Nearest to the arm first | 97/100 | 59 s | 5 |
| Closest to the camera first | 98/100 | 42 s | 6 |
| **Planning over hiding places** | **98/100** | **34 s** | **2** |

The planner samples target poses that fit between the cups, casts rays to the camera to see which of them are
hidden, and picks the order of cups with the fewest expected moves. After each look it drops the poses that would
have been visible. It is not learned.

Assumptions that favour the planner: it is given exact cup positions and sizes, and targets really are spread
evenly over the hidden poses. All remaining failures are targets that the hand cannot reach between the cups.

## Credits

SO-101 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0).
Benchmark photos from [COCO](https://cocodataset.org).
