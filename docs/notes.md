# Working notes

What somebody needs to know to continue this project, and which test scenes are used up.

## Snacks (2026-12-24)

- At first the arm was driven step by step from a chat, then by a rule, and now by two trained networks. `talk.py --snacks`
  runs without any outside help.
- Order in which the simulation was made realistic, each step from recordings of the arm: play, delay and sag of the joints
  (`sim/motors.py`); the jaw's play; outlines and shadows (`sim/snack_looks.py`); longer reach; the rule for going down
  (`next_height`); an askew camera. `scripts/compare_grasps.py` saves such recordings as `.npz`.
- `models/pick_net.pt` belongs to 256 patch cells and 20 state numbers. Changing `hand_state` means training again.
- Training went on in steps from earlier networks (`--start-from`) while the simulation changed. A single run from the
  start with the final settings has not been made.
- Seeds 5000-5799 of `evaluate_pick.py` are used up as tests; 7000-7759 were used to choose the network.
  For the network now, 8000-8239 were used to compare and 9000-9399 are used up as test. The first 400 were
  drawn with at most 36 cm of reach, as the code was at commit 181739d.
- Snacks that touch are pushed apart first.
- Two motors reached 59 degrees before the arm learned to rest.
- The arm took the delay of its motors for sag and overshot by up to 5 degrees at the shoulder. `robot/correction.py` now
  compares each joint with where it should be by now; the simulated arm uses the same code. In the last rounds the real
  fingertips were 6 mm (rule) and 8 mm (network) above their goal while going down, against 4 to 8 mm in simulation.
- The simulated shoulder sags more the further the arm reaches (`YIELD` in `sim/motors.py`), fitted to recorded angles. When
  stretched the real one still hangs about half a degree more.
- The cameras give no pictures while the Mac's lid is closed and the screen is locked. `caffeinate -d` keeps the screen on.
- `compare_grasps.py` is not quite fair: a snack out of reach after the first turn, held or
  missed, gives the second no turn. A fairer test would put the same snack back in the same place.
- Lowered slowly onto the empty table and given time, the real fingers settle within about 3 mm of their goal and touch down
  about 2 mm higher than in simulation at 36 cm reach (three places measured, then the run stopped itself). So the lag above
  is mostly a matter of speed, not of a wrong table height.
- Chocolate gets soft and sticks to the fingers; `SnackHand.shake` helps. Wiping the fingers helps more.
- Pictures and films stay on the Mac in `results/runs/`. The complete run is `results/runs/talk`.
- Some snacks were crushed on the first evening. Crumbs on the table are ignored by size.
- `models/pick_net.pt` is now the network trained on simulation and real records together (`scripts/cotrain_pick.py`), and
  `models/grasp_score.pt` was trained with it: a new picking network needs a new score. Seeds 10000-10399 of
  `evaluate_pick.py` and 50000-50999 of `train_grasp_score.py` are used up as tests. Since these, the simulated jaw also
  reads up to 0.045 radians wrong and snacks are up to 10.5 mm in radius, so older simulated results do not compare.
- `results/snack_labels.json`: "improving" was used to improve the training pictures and to choose the splitting, "test" was
  marked before the detector was tried on it, but had been scored twice when the splitting was added. The marks in heaps
  are best judgement. A first version of the comparison gave the colour rule a wrong camera height, which made it look worse
  (59% instead of 63.5%).
- `train_snacks.py train` needs `pytorch_lightning`, which this project's environments lack. The environment of the warehouse
  project was used. The published weights have half precision (67 MB); the scores are the same as with full precision.
- The camera shows a snack on the finger much larger than one on the table. `in_fingers` uses that, because one that hung on
  the fixed finger once went unnoticed and was carried around.

## The arm

Hiwonder LeRobot SO-ARM101, Advanced Kit, delivered assembled: a follower (with the gripper) and a leader (with the
handle). Both power supplies are labelled 12 V, 5 A. According to shop pages, the kit's motors are HX-30HM (12 V) and
HX-10HM (9 to 12.6 V). Nobody has read the labels on the motors themselves yet.

Order of work, one arm at a time, follower first:

1. Read the model on a motor label. If it is neither HX-30HM nor HX-10HM, stop and find out its voltage before power.
2. Fix the arm to the table, clear the space around it, connect USB, then power. Unplug at once if anything smells, gets
   hot or makes odd noises.
3. `scripts/check_arm.py` reads voltage, temperature and angle of every motor and moves nothing.
4. `scripts/check_range.py`: turn every joint by hand and compare it with the limits set at the factory. **Do not run
   `lerobot-calibrate`, `lerobot-teleoperate` or `lerobot-setup-motors`.** The first two switch the motors on while
   connecting (lerobot 0.7.1), and the stored target of every motor was 0, so the arm might jump. The last rewrites ids.
5. Put the camera across the table, looking back at the arm: about 70 cm away and 27 cm up, as in the simulation. The
   search was trained for that view. Run `scripts/calibrate_desk.py`; the motors stay off.
6. `scripts/real_arm.py look`: are names and places right? The arm is not connected.
7. `scripts/real_arm.py hold`: the first time the motors are switched on. The base turns 5 degrees each way.
8. `scripts/real_arm.py fetch mouse`, at 40% of the simulated speed.

A person has to be next to the arm and agree before any command that moves it.

## Other computers

- Simulation, training, detector and tests run on macOS, and an earlier version passed its tests on Windows 11 with an RTX
  3080 (Python 3.12, torch 2.14.1+cu130). The language model and the voice use MLX and need an Apple computer: port
  `Qwen` in `assistant/brain.py` and `Voice` in `assistant/voice.py` for others.
- Known working versions: Python 3.12, lerobot 0.7.1, mujoco 4.2.0, rfdetr 1.13.2, torch 2.16.0 (2.15.0 beside lerobot).
- Not in git, and how to get it back: `third_party/` (`scripts/fetch_arm_model.py`), `data/coco_sample`
  (`scripts/fetch_coco_sample.py`), `data/search` (`scripts/make_training_data.py`, only needed to train again).

## Rules this project keeps

- Tests are written and committed before they are run, and never tuned on. The first run stays the reported result.
  Later repeats are described as such.
- These seeds have been used and cannot serve as a new final test: 0-59, 100-114, 200-219, 300-319, 1000-1014, 3000-3499,
  4000-4099, 6000-6049, 7000-7049, 8000-8199, 9000-9059, 10000-10059. For picking snacks see above.
- Voice is English only.
- The warehouse project (ARMBench, RF-DETR training) is separate and not part of this repository.
- Pictures of the real table stay on the computer and are not part of this repository.

## Simulated and real motors (2027-01-01)

- `scripts/pack_motor_logs.py` made `benchmarks/motors` from the joint records in `results/runs`: angles and times only. The
  runs with the newest correction are the test. Nothing may be fitted to them or chosen by them from now on.
- `scripts/identify_motors.py fit`, `report` and `check`. CI runs `check` against `benchmarks/motors/limits.json`.
- The fitted motors in `models/motors.json` are **not** used for training yet. `sim/motors.py` keeps the numbers that
  `pick_net.pt` was trained with; changing them means training again.
- The old recordings have 4 records per second. That is too few to tell a late motor from a slow one: without the delay the
  fitted model is as good as with it. `scripts/record_motors.py` records 50 per second, with movements made for this.
- `record_motors.py` has run only on a simulated arm so far (`--dry-run`). That gains and payloads change the motors as
  springs would is a guess until it has run on the real one.
