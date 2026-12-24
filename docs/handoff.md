# Moving to another computer

Written on 2026-12-23, for whoever continues this project on a second computer (an RTX 3080 PC with 32 GB RAM; whether
it runs Windows or Linux, and how much graphics memory it has, must be checked there: probably 8 GB).

## Where the project stands

- Everything in the README works in simulation, on an Apple M5 with 32 GB. The real arm has made its first movements; see
  "First evening with the real arm" below.
- Films of the simulation: `docs/films/`.
- The trained search network is in `models/search_net.pt`. RF-DETR uses its public weights, downloaded on first use.
- Not in git, and how to get it back: `third_party/` (`scripts/fetch_arm_model.py`), `data/coco_sample`
  (`scripts/fetch_coco_sample.py`), `data/search` (`scripts/make_training_data.py`, only needed to train again).

## Decided on 2026-12-23: the Mac controls the arm

Option 1 below was chosen. It needs one computer only, no port of the language model or the voice, and keeps the model
that the numbers in the README belong to. An adapter for the USB plug has been found. The split (option 3) is the fallback.

Checked on the PC (Windows 11, RTX 3080 Laptop with 8 GB, 32 GB RAM), without code changes:

- All 85 tests pass, with Python 3.12, torch 2.14.1+cu130, mujoco 4.2.0 and rfdetr 1.14.0.
- RF-DETR medium runs on the graphics card: median 18 ms per picture on 40 COCO photos, 0.9 GB. This was a quick
  look, not a benchmark.
- `.venv-robot` installs with lerobot 0.7.1. Reading its source confirmed that `scripts/check_arm.py` writes nothing to
  the motors.
- Not tried there: the language model, the voice and the arm.

Two CH343 serial devices were plugged into the PC, probably the two arms. No motor was read there.

First readings on the Mac, later the same day, through a USB hub with both arms and both cameras connected:

- All six motors of both arms answer `check_arm.py`: 12.2 to 12.4 V, 39 to 41 degrees Celsius, motors switched off.
- The motors report the STS3215 family (model 777) and are set to accept up to 14 V, which fits the 12 V supplies. The
  printed labels have still not been read.
- Both arms came with offsets and joint limits already set. A copy is in `data/arm/factory_settings.json` on the Mac, not
  in git. Keep it before running `lerobot-calibrate`, which overwrites them.
- The follower's stored limits are right: turned by hand, five joints reached both ends within 4 degrees and the wrist
  flex within 10. The wrist roll has no end stops and was only turned. The leader has not been compared.
- The follower is on the port ending in 8071, the leader on the one ending in 9551. Neither has been moved by a command.

The programs for the real arm were written after that and first run from end to end with a simulated arm and camera:
`perception/table_camera.py` (webcam and RF-DETR),
`perception/camera_fit.py` (where the camera stands), `robot/so101.py` (switching on without a jump),
`robot/real_desk.py`, `scripts/calibrate_desk.py`, `scripts/real_arm.py`, and `scripts/talk.py --port`. Everything runs in
`.venv-robot`. Not written yet:

## First evening with the real arm (2026-12-23)

 Single runs, not a success rate:

`Guard` makes the arm hold still while somebody is within its reach. It was added after a recording showed the arm moving
next to a person. People further back in the room do not stop it. It relies on the detector, so it is no safety device.

With `--alone` nobody is asked for permission, and the arm lies down by itself at the end.

## Second evening: snacks (2026-12-24)

The README has the results. What is not in there:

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

## The options that were compared

The arm needs one computer that reads its motors and cameras and runs the models. The options:

1. **Mac with a USB-C hub.** No code changes. The Mac has only USB-C ports, and no adapter was at hand.
2. **The RTX 3080 PC.** The supplied USB cable probably fits directly. The language model and the voice have to be ported.
3. **Split.** The PC controls the arm and runs the detector; the Mac runs the language model and the voice, reached over
   the home network. Needs a small server; keep it on the local network only.

Look at the PC before choosing: system, graphics memory, free disk space, USB ports.

| Part | On a PC with an NVIDIA card |
|---|---|
| Simulation, search, tests | Tests pass on Windows; the demos and evaluations were not run |
| `perception/detector.py` | Works; install with `uv pip install --torch-backend=auto` to get a CUDA build of torch |
| `scripts/check_arm.py`, `robot/so101.py` | Use LeRobot; on Windows the port is called COM3 or similar |
| `assistant/brain.py`, class `Qwen` | **Apple only (MLX).** Port `__call__(messages)` and `see(picture, question)` |
| `assistant/voice.py`, class `Voice` | **Apple only (MLX).** Port `transcribe` and `synthesize` |

On the Mac, Qwen3.5-9B in 4 bits (`mlx-community/Qwen3.5-9B-MLX-4bit`) needs about 6.6 GB for text and pictures together.
With RF-DETR and speech recognition beside it, 8 GB of graphics memory is tight: consider a smaller Qwen, or keeping part
of the model or the voice in normal memory. the numbers in the README belong to the model on the Mac.

Known obstacle on Windows: `Voice.transcribe` opens a temporary file twice, which Windows refuses.
Known working versions: Python 3.12, lerobot 0.7.1, mujoco 4.2.0, rfdetr 1.13.2, torch 2.16.0 (2.15.0 beside lerobot).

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

## Rules this project keeps

- Tests are written and committed before they are run, and never tuned on. The first run stays the reported result.
  Later repeats are described as such.
- These seeds have been used and cannot serve as a new final test: 0-59, 100-114, 200-219, 300-319, 1000-1014, 3000-3499,
  4000-4099, 6000-6049, 7000-7049, 8000-8199, 9000-9059, 10000-10059. For picking snacks see above.
- The language model listens, reads and quotes. The code checks each quote against the label and makes the decision.
- Voice is English only.
- The warehouse project (ARMBench, RF-DETR training) is separate and not part of this repository.

