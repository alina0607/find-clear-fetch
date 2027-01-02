# All experiments in detail

The [README](../README.md) tells the story in short. Here are the methods, all results as they were first measured, the
commands to repeat them, and what they do not show. The first four sections are the groundwork, in simulation: an arm that
searches for a hidden object. The snack project builds on it.

## Laying snacks out as a pattern

The arm picks small chocolate snacks (about 17 mm wide) from a pile one by one and lays them out as a heart, circle,
square, triangle or smile. Four networks trained here do the work; the camera sits on the gripper.

| Step | How |
|---|---|
| Understand "Lay out a heart for me, please" | Qwen3.5 9B chooses pattern and number, code checks both |
| **Find the snacks** | **RF-DETR segmentation, fine-tuned on made-up pictures** |
| **Choose which one to take, and how** | **grasp-quality network, trained on 20,000 simulated attempts** |
| **Pick it up** | **policy network, trained by reinforcement learning in simulation and on records of the real arm** |
| **Decide where the missing ones go** | **denoising network that sees what lies there already** |
| Move there, lay it down, look again | planned motion; a snack that spoils the pattern is laid again |

**Picking up.** Ten times per second the network gets a 64 mm patch of what the camera sees below the fingers, plus the
height, the jaw and how far the motors trail behind. It answers with a small movement in x, y, height, turn and jaw. It
first copies a hand-written rule and then improves by PPO in MuJoCo. The rule stays as the baseline.

**From simulation to the real arm.** The first network picked up nearly everything in simulation and almost nothing on
the table. Each real attempt was therefore recorded, compared with the simulated ones, and what differed was put into the
simulation: play, delay and sag of the motors, more sag the further the arm reaches, a jaw that trails behind, ragged
outlines and shadows, the longer reach, and a camera that sits slightly askew.

An earlier network, up to 42 cm away. Simulated attempts it had never seen, the same 400 per table for every way:

| Simulated table | Way | Picked up (95% interval) | Snack crushed | Time |
|---|---|---|---|---|
| Errors as measured on the real arm | rule | 77% (73-81) | 6.3% | 3.1 s |
| | network before | 81% (77-84) | 4.0% | 2.0 s |
| | **that network** | **83% (79-87)** | **4.3%** | **2.1 s** |
| Twice these errors | rule | 54% (49-59) | 5.5% | 3.3 s |
| | network before | 67% (62-71) | 2.8% | 2.3 s |
| | **that network** | **71% (66-75)** | **3.0%** | **2.3 s** |

It beats the rule clearly. Its lead over the network before is small and may be chance. The network in use now came later
([below](#what-was-learned-next)).

The network before was tested in an earlier, less exact simulation, so these numbers cannot be compared with those above.
It was chosen on other attempts. After its first test the reach was widened to 42 cm, because the real pile lies that far
out:

| Simulated table | Way | Picked up (95% interval) | Snack crushed | Time |
|---|---|---|---|---|
| Up to 36 cm away, errors as measured on the real arm | rule | 82% (77-85) | 4.5% | 3.4 s |
| | **learned** | **90% (87-93)** | **1.0%** | **2.2 s** |
| Up to 42 cm away, the same errors | rule | 74% (69-78) | 5.5% | 3.2 s |
| | **learned** | **79% (75-83)** | **1.3%** | **2.2 s** |
| Up to 42 cm away, twice these errors | rule | 53% (48-57) | 4.0% | 3.5 s |
| | **learned** | **67% (62-71)** | **2.3%** | **2.4 s** |
| Up to 42 cm away, no errors | rule | 81% (77-85) | 6.0% | 3.1 s |
| | learned | 88% (84-90) | 0.8% | 1.9 s |

The network is worth most when things are inexact. How much force crushes a snack was estimated from the real arm's
records, and simulated snacks weigh 50 g, more than real ones, to keep the physics stable.

How much the realistic simulation matters: networks trained before these changes were tried in the simulation of the last
table, 60 attempts each. One trained with exact motors picked up 1 of 60, one trained with only the jaw's play 41 of 60.

**Arranging.** The network learned from 400 examples of each pattern to turn random places into fitting ones. It is told
which snacks lie there already, so that a snack that landed a little off is made up for by the rest. The idea follows
StructDiffusion and TarGF; the code is new. The examples were not laid by people: a formula drew them and random errors
were added.

Good means less than 8 mm off (root mean square) and enough room between the snacks. Lying snacks are 4 mm off:

| Task | Learned | Copies the best example | Knows the formula |
|---|---|---|---|
| Half laid, a number of snacks it has seen (264) | 98.9% | 98.5% | 99.2% |
| Half laid, a number it has never seen (204) | **97.5%** | 36.8% | 98.5% |
| The same, and one was knocked 20 mm away (204) | **88.2%** | 21.1% | 97.1% |

So the network does more than remember: it lays patterns with numbers of snacks that no example had. For shapes with a known
formula, the formula is still better; the network only needs examples.

**Wishes.** 21 of 30 typed wishes led to the right pattern or a fitting answer (24 before the last changes of the prompt, which
made it answer more lively and better in short dialogues). It takes "Valentine's Day" for a heart, but
refuses "an O" or "a wheel", mostly offering the circle instead. The wording of the prompt was changed while looking at 20 of
these 30, so new sentences may do worse: of the 10 written afterwards, 5 were right.

**On the real arm.** Typed: "Could you lay out a heart for me with twelve snacks, please?" The arm cleared an earlier
pattern away, laid a heart of 12 and said so, without help, in 33 minutes with three breaks for warm motors. One snack
stuck to the fingers and was shaken off, one was laid again. This complete run was done once. Before it, one heart had been
finished with stops in which the program was improved (8 mm off, at least 26 mm between the snacks). None of the tries
before that ended in a good heart.

All this was done with the network before. In the complete run and the last four recorded parts before it, it held the snack
in 53 of 57 picks. All four misses were in the crowded pile. The rule was not run on these snacks, so this number says
nothing about which way is better.

| Both ways in turn on the snacks left over, 31 to 42 cm away | Rule | Learned |
|---|---|---|
| First round | 6 of 6 | 4 of 8 |
| Second round, sag of the stretched arm corrected | 4 of 5 | 5 of 8 |

That did not show the advantage seen in simulation. Six earlier rounds with less trained networks were lost more clearly: 12
of 26 against the rule's 18 of 25. A seventh was broken off after one pick each (rule held, network missed).

The recordings then showed a fault that hurt both ways: after a quick movement the arm took the normal delay of its motors
for sag, and the stretched arm shot 17 to 25 mm too low. With that corrected (`robot/correction.py`) it stayed within about
7 mm in a test above the table and settled within a second or so. The network was trained further in a simulation with the
same correction, and both ways took turns again, 20 times, 28 to 41 cm away. The one that goes first changes every time:

| Both ways in turn, fault corrected, the earlier network | Rule | Learned |
|---|---|---|
| All picks | 13 of 18 | **15 of 18** |
| Only the 16 times that both could try the snack | 11 of 16 | **15 of 16** |
| Only the first try at each snack | 7 of 10 | 7 of 10 |
| Time of a successful pick (median) | 5.8 s | **4.0 s** |

**The network is faster and, in these few picks, no longer behind the rule on the real arm. That it picks up more is not
proven.** The second row flatters it: two of its misses, and two of the rule's successes, do not count there because the
snack was out of reach afterwards.
Which helped more, the correction or the training, was not measured. The network squeezes harder than the rule (0.047 against
0.034 radians); no snack was crushed, but there were more crumbs on the table afterwards.

### What was learned next

The hand-written parts that still decided most were replaced one by one: first a limit for the squeeze, then the choice of
the grasp, the picking network once more, and the finding of the snacks. All numbers are in `results/snacks.json` and
`results/choices.json`.

**A limit for the squeeze.** The fingers are never told to close more than 0.04 radians beyond where the jaw stops. In 240
simulated picks no snack was crushed any more (6 before), and 218 instead of 212 were held.

**Choosing the grasp.** The rule took the nearest snack that the fingers can get around. A small network now predicts from a
map of the surroundings, the reach and the angle of the hand how likely a grasp is to work, and the best one is taken. The
idea is that of Dex-Net. It also decides which snack of a heap is pushed aside.

| Choice of the grasp, picking network the same for both | Rule | Learned |
|---|---|---|
| 1,000 simulated tables it had never seen | 89.1% | **92.8%** |
| Real arm, first round, picking network before | 5 of 6, 12.1 s | **7 of 7, 5.3 s** |
| Real arm, second round, picking network now | 2 of 5, 19.9 s | **6 of 6, 7.2 s** |

On the real arm that is 13 of 13 against 7 of 11, still few picks. The two did not get the same snacks: to leave out the
doubtful ones is the point of the network.

**Records of the real arm in the training.** With the squeeze limited, the real arm often held a snack and hesitated to lift
it. More variation in the simulation did not cure that. Mixing recorded moments of successful real picks into the training
did: in recordings kept aside, the network goes on to lift in 69% of such moments instead of 32%.

| Picking network | Before | Now |
|---|---|---|
| 400 simulated attempts, a harder simulation than above (the rule: 75.5%) | 89.0% | 88.5% |
| Real arm, in turn | 5 of 6, 14.2 s | 5 of 5, **6.4 s** |

So it is faster on the real arm and as good as before in simulation. Whether it picks up more is not known.

**Only copying the rule.** The first stage of the training alone, without any practice, on the same 400 simulated attempts:

| Way | Picked up (95% interval) | Time |
|---|---|---|
| The rule itself | 75.5% (71-80) | 2.9 s |
| Copy of 600 demonstrations (29,280 steps) | 75.3% (71-79) | 3.1 s |
| Copy of 4,000 demonstrations (194,740 steps) | 78.3% (74-82) | 3.0 s |
| Copied, then practised with PPO | 89.0% | |
| Network in use: the same, trained further with real records | 88.5% (85-91) | 2.2 s |

The demonstrations come from a program, with noise added so that they also show how to recover. This is behaviour cloning from
a scripted expert. It says nothing about demonstrations by people, which were not collected. The copies were tested on
scenes that had been used as a test for the other networks before; they were not tuned on them. `results/copying.json`

**Finding the snacks.** RF-DETR was fine-tuned on 4,000 made-up pictures: single snacks cut out of real pictures and pasted
at random onto pictures of the table, in many colours and lights ("Cut, Paste and Learn"). Outlines too large for one snack
are divided by their shape. F1 score on real pictures, their snacks marked by eye:

| Real pictures | Colour rule | RF-DETR |
|---|---|---|
| 8 new ones, 112 snacks | 63.5% | **100%** |
| The same, made darker / brighter / warmer | 51% / 68% / 97% | **100% / 100% / 100%** |
| The same with green snacks | 0% | **95%** |
| 12 older ones, 186 snacks, used for improving | 95.0% | **98.9%** |

The camera's colours had shifted since the older pictures, which the fixed rule did not survive. The new pictures were not
used for training or tuning, but all show the same table within half an hour, so 100% says little about other tables. The
detector takes about 0.13 s per picture, too long while the fingers move. From every overview it therefore teaches a simple
colour model what these snacks look like in this light, and that takes 1 ms.

**Hearts on 2026-12-24, with all of this.** Four tries in a row. The first stopped after 3 of 12 snacks, the second could not
clear the table, the third laid 4 of 12 and then found no snack within reach any more. In between, the area it takes snacks
from was widened and a check for snacks that stick to a finger was added. The fourth cleared 4 snacks away and laid a heart of
8 in 7 minutes: 8 of 8 held at the first try, 7.3 mm off (root mean square), at least 43 mm from one to the next.

**Faster.** Seconds for a heart of 8 on the real arm, without clearing the table. Each row is a single run.

| | Heart of 8 | Per snack |
|---|---|---|
| Before | about 270 s | 34 s |
| Quicker travel in the air, one view of the pattern instead of two when all lies as expected | 171 s | 21 s |
| One look at the pile for up to three snacks, on a spoken request | 180 s, with one miss and one snack laid again | 23 s |
| Higher speed, pictures only when the hand is still, corners of the picture left out | **128 s**, 8 of 8 at the first try | **16 s** |

Between these runs others were stopped, by the arm's own checks or by hand, and each showed a mistake: normal delay of a quick
joint taken for a blocked one, a snack in the corner of a picture placed in the middle of the pattern, neighbours in the pile
taken for a snack stuck to the fingers, and a camera that went silent when the laptop's screen was locked.

**Heart of 12, spoken.** 12 of 12 in 319 s, or 27 s per snack, with one snack cleared away first. All 17 grasps held at
the first try. Three snacks lay out of place and were laid again, and two did not come to lie where they should; at the end the
shape was 7.6 mm off (root mean square) and the two closest snacks lay 22 mm apart, so they nearly touched. For this take
two checks were switched off by hand: the breaks for warm motors and the refusal of sudden jumps. Both are on by default.

The six tries before it on the same afternoon ended early:

| Laid | Why it ended | What changed |
|---|---|---|
| 0 | stopped by hand; it had announced "twelve hearts" | what it says is compared with what it will do |
| 0 | the program broke off: a snack at the edge of the picture had no size | such snacks get the usual size |
| 5 | the USB plug was loose | another socket; after a short interruption the arm now waits and goes on (tested without the arm) |
| 3 | a rounding error made a short movement 2% faster than allowed | rounded the other way |
| 9 | stopped by hand: a cable swept snacks away | cable moved |
| 0 | it could not clear a snack at the edge of the picture | it looks again from above the snack |

### How it corrects itself

The *rules when* something is laid again are written by hand. *Where* it goes is decided by the pattern network. After every
snack the arm lifts the hand and takes a picture. If all snacks lie within 12 mm of where they should, one picture is enough.
Otherwise it takes a second one from another side, because the fingers hide a part of each. Then:

| The picture shows | What the arm does |
|---|---|
| Fewer snacks than were laid (one jumped away, or was pushed out) | Counts only what lies there and fetches another one from the pile |
| Two snacks less than 18 mm apart, middle to middle | Takes the one of the two without which the others fit the pattern better, and lays it again |
| One snack too many | Takes away the one without which the others fit best |
| All there, but more than 8 mm off (root mean square) | Lays the snack again that spoils the shape most |
| All there, at least 18 mm apart, at most 8 mm off | Done. Only now does it say so |

- The network does not go back to the first plan. It sees where the snacks really lie and shifts the missing places to fit them.
- If snacks keep landing off to the same side, 30% of the last error is taken into account next time, 5 mm at most.
- Above the place, before going down, the jaw makes sure that it still holds something. If not, the arm gets another snack.
- After letting go, one picture tells whether the snack lies there, sticks to the fingers, or is not to be seen. In the last
  two cases the hand is shaken on the table, once at most, and looks again. Crumbs are told apart by their size.
- A missed snack is tried again; one missed twice is left alone.
- After five snacks laid again it stops and says that the pattern did not become neat, instead of going on for ever.

What happened in the heart of 12, from its records and pictures:

| Snack | What the picture showed | Correction |
|---|---|---|
| 5th | touched its neighbour | picked up and laid again |
| 12th, twice | no snack at its place; the nearest one lay 4 cm away | another one fetched, both times |
| after the 12th | the shape was off | one snack moved along the line |
| after that | still off | one more moved: 7.6 mm, done |

So it laid three snacks again and replaced two. The pictures do not show where those two went; the person filming saw snacks
jump away.

**Noticing a loss at once.** The two lost snacks of that evening were noticed only at the next look at the whole pattern. In an
earlier run the room's camera shows what happened to two others: they hung on one finger after the hand had opened, where the
hand's camera did not recognise them, and fell off when the arm turned back. The jaw had felt them all the way. So there are
two checks now, one for each way to lose a snack:

- *Jaw.* In 121 recorded carries it held the snack at -0.049 radians or wider; closed on nothing it reads about -0.133. In 88
  of them it would not have had to move for the check, and on average the check would have taken 0.03 seconds.
- *Picture.* It is the one that was taken anyway. Tried on real pictures of the pattern, from the usual viewpoint and with the
  trained detector: an empty place was recognised in 97 of 97 cases, a snack at most 10 mm off was called missing in 1 of 1104.

On 20 simulated tables with a heart of 8, where one snack in ten falls out on the way and one in ten hangs unseen on a finger:

| | Finished | Mean time |
|---|---|---|
| Without the checks | 17 of 20 | 132 s |
| With them | 19 of 20 | 115 s |

They save 17 s per table (95% interval 7 to 29). If nothing gets lost they cost 0.4 s. The rates were chosen, not measured, and
**the checks have not run on the real arm yet**. They also do not say why a snack falls.

```bash
.venv/bin/python scripts/evaluate_losses.py
```

### From simulation to the real arm: what stood in the way

| Obstacle | How it showed | What was done | Left over |
|---|---|---|---|
| Motors react after 0.07 s and trail behind by 0.09 s | the arm took the delay for sag and shot 17 to 25 mm too low | each joint is compared with where it should be by now | about 6 to 8 mm too high while going down |
| Joints with play, a jaw that trails behind | a network trained with exact motors picked up 1 of 60 in the realistic simulation | play, delay and sag measured on the arm and put into the simulation | |
| Sag that grows with the reach, up to 5 degrees | fingertips 2 cm too low | fitted to recorded angles, and corrected while moving | half a degree when stretched |
| No force sensor | crumbs, crushed snacks on the first evening | force felt through the trailing jaw; the squeeze has a limit | crumbs |
| Camera slightly askew, lens bent at the edges | snacks at the edge placed in the middle of the pattern | camera measured on the arm; corners of the picture not trusted | two blind corners outside the pattern |
| Other light than on the day before | F1 of the colour rule 63.5% | detector trained on made-up pictures in many lights | shown on one table only |
| Views of the same table shifted by up to 2 cm | wrong counts, neighbours laid twice | views laid over each other by the pattern of the snacks | |
| The network hesitated to lift a snack it held | many slow picks | recorded real picks mixed into the training: 69% instead of 32% go on to lift | |
| Snacks that stick, roll and jump; simulated ones are smooth discs | good steps, bad pattern | the checks above, after every snack | the simulation still lacks this |
| Warm motors, a loose plug, a cable on the table | stops in the middle | breaks, waiting for the connection, cable moved away | |

The last two rows matter most to me: **no simulation contained them.** What made the arm finish was looking
again after each step, not a better simulation.

**Memory.** Nine invented facts were told by a synthetic voice ("Please remember that Emma likes hearts made of ten snacks"),
one of them corrected later, then ten wishes. With the memory 10 of 10 led to the right pattern, with an empty one 3 of 10. The
test was written before it was run and ran once; the sentences are few and simple, and no arm was moved.
`scripts/evaluate_snack_memory.py`, `results/snack_memory.json`

**By voice.** `scripts/try_voice.py` shows wishes to read aloud, what was heard and what the arm would do. Five wishes
spoken by a synthetic voice were all understood. One real person has given spoken orders to the arm. Whole sentences were
understood well enough to act on, but the short answer "Twelve" was missed or heard as "Twelfth". Now shorter and quieter
sounds count as speech, and a number that was not said is asked for or replaced by a usual one, never guessed.

```bash
.venv/bin/python scripts/talk.py --snacks                      # typed wish, simulated table
.venv/bin/python scripts/talk.py --snacks --voice              # spoken wish
.venv/bin/python scripts/try_voice.py                          # is my voice understood? moves nothing
.venv/bin/python scripts/arrange_snacks.py --kind heart        # without the language model
.venv/bin/python scripts/train_pick.py                         # reinforcement learning, on the processor
.venv/bin/python scripts/train_pattern.py
.venv/bin/python scripts/train_grasp_score.py collect          # then: train, compare
.venv/bin/python scripts/cotrain_pick.py --net ... --out ...   # simulation and real records together
.venv/bin/python scripts/train_snacks.py data                  # then: train (needs pytorch_lightning)
.venv/bin/python scripts/evaluate_snacks.py                    # needs the real pictures, which are not in the repository
.venv/bin/python scripts/evaluate_pick.py --attempts 400
.venv/bin/python scripts/evaluate_pattern.py
.venv-robot/bin/python scripts/compare_grasps.py --port /dev/...   # both ways in turn on the real arm
.venv-robot/bin/python scripts/arrange_snacks.py --port /dev/... --clear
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

**These numbers describe the motion only.** Object poses come from the simulator, not from the camera, and the order
of actions is fixed. Objects are simple boxes and cylinders, so real grasps will be harder.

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

Three to five cups of random size stand at random positions, and the target is hidden behind them. Which cup should
move first? The target counts as found once half of it shows, the limit measured above.

- **Rule:** the cup closest to the camera first, the best of four simple rules.
- **Geometric planner:** samples target poses and cup measurements, casts rays to the camera, discards what
  disagrees with each look, and picks the order with the fewest expected moves. It is told how large the
  measurement error is.
- **Neural network:** a U-Net with 1.6 M weights that sees one 160x96 camera picture and roughly where the cups are,
  not their size. It was trained on 84,000 rendered pictures with random colours, light and camera shake.

Cups moved until found, on 500 fully hidden scenes that were not used for training or development (95% intervals in
`results/search.json`):

| Error in the measured cup positions | Rule | Planner | Network | Knows the answer |
|---|---|---|---|---|
| 0 mm | 1.85 | 1.12 | 1.10 | 1.01 |
| 10 mm | 1.83 | 1.27 | **1.10** | 1.01 |
| 20 mm | 1.85 | 1.49 | **1.10** | 1.01 |
| 30 mm | 1.89 | 1.67 | **1.11** | 1.01 |

With exact measurements the network only ties with the planner. Its advantage is that it hardly needs them: it reads
the geometry from the picture. When up to 5% of the target may peek out, the network is ahead at every error level
(1.13 against 1.30 at 0 mm).

With the simulated arm, on 100 further fully hidden scenes and exact cup positions:

| Policy | Delivered | Mean time | Scenes with a toppled cup |
|---|---|---|---|
| Rule | 100/100 | 46 s | 12 |
| Planner | 100/100 | 33 s | 5 |
| Network | 100/100 | 33 s | 4 |

```bash
.venv/bin/python scripts/make_training_data.py        # 4 GB in data/search
.venv/bin/python scripts/train_search.py
.venv/bin/python scripts/evaluate_search.py --first-seed 3000 --learned
.venv/bin/python scripts/evaluate_search_arm.py --strict
.venv/bin/python scripts/search_demo.py --seed 4000 --strict
```

### What these numbers do not show

- Everything is simulated, and the test pictures come from the same renderer as the training pictures.
- The position error reaches the search policies only; the arm still grasps with exact positions.
- Whether the target is found is decided by the simulator, not yet by the detector.
- Shadows help a little: without them the network's first try is right in 86% of scenes instead of 90%.
- Training was stopped after 10 of 14 epochs. The weights are from epoch 7, the best on validation scenes.

## Sensing and recovery

In the sections above the arm is told where objects are. The agent in `agent.py` is not. It gets pictures with object
masks and the angle of its own gripper, and it checks after every step whether that step worked.

| What goes wrong | How it notices | What it does |
|---|---|---|
| Old or empty picture | time stamp stands still, or known objects vanish | looks again |
| Jaws close on nothing | they close further than any object allows | looks again, grasps slightly beside it |
| Object slips on the way | the same signal while carrying | looks where it went, picks it up there |
| Something was moved | every step starts from a fresh picture | plans again |
| Cup fell over | its outline does not fit a standing cup | avoids it |
| Joint blocked, connection lost | it trails its goal, or the driver raises an error | holds still and reports |

**Positions from one colour camera.** The table is flat and the camera's place is known, so an outline fixes the
position. Distance to the truth on 200 tables, with ragged masks and a slightly misplaced camera:

| Object | Median | 90% within |
|---|---|---|
| Mouse | 5 mm | 11 mm |
| Cup in view | 5 mm | 10 mm |
| Cup partly covered | 6 mm | 17 mm |

**Same tables, same faults, with and without the checks.** 50 fully hidden scenes per row. "False claim" means the
agent says it delivered the target but did not.

| Injected fault | With checks | False claims | Without checks | False claims |
|---|---|---|---|---|
| None | 49/50 | 0 | 48/50 | 2 |
| Grip fails once | 49/50 | 0 | 46/50 | 3 |
| Object nudged by 5 cm | 50/50 | 0 | 48/50 | 2 |
| Three bad pictures in a row | 49/50 | 0 | 31/50 | 1 |
| All of them | 49/50 | 0 | 13/50 | 14 |

The version without checks still looks at the table after every move; it only never verifies a grasp, a picture or the
delivery. These are final numbers on seeds that were not used before. Two earlier rounds on other seeds exposed an
acceptance limit that was too loose and a grasp that left too little room for camera error, and both were fixed.

```bash
.venv/bin/python scripts/evaluate_localisation.py
.venv/bin/python scripts/evaluate_recovery.py
.venv/bin/python scripts/recovery_demo.py --seed 8001
```

**Limits.** In simulation the masks come from the renderer, not from RF-DETR, which does not recognise a plain box as
a mouse. Dropped cups often topple; the agent works around them but does not stand them up. A blocked joint and a lost
connection are tested with a stand-in for the driver. The numbers above are all from simulation. Searching among cups has not been tried on
the real arm.

## Talking to it

`assistant/` turns a spoken or typed English sentence into something the arm can do. All models run on the Mac.

| Part | Model |
|---|---|
| Listening | Qwen3-ASR 0.6B |
| Understanding | Qwen3.5 9B, 4 bit |
| Finding what it was told | Qwen3-Embedding 0.6B, 8 bit, and BM25 |
| Speaking | Kokoro 82M |

The language model can only choose one of five actions: fetch, search the memory, remember, answer, or ask back. Code
checks every choice, so an unknown object is refused before the arm moves. The model never controls a motor.

**Memory.** While it looks at the desk, the robot stores what changed: which object lay where, from when until when,
what it did, and what it was told. That goes into SQLite with full-text search. Before each request it gets the last
sighting of every object and up to four facts that fit the sentence by their words or their meaning. For anything older
the model searches itself. Code works out the dates, because the model often got them wrong.

**Does the memory help?** 105 questions about 15 invented two-week histories. The wording differs from the questions
used during development, and the test ran once.

| Question | No memory | Latest 20 entries in the prompt | Search |
|---|---|---|---|
| "Can I have Gizmo?" (a nickname it was told) | 0/15 | 0/15 | 15/15 |
| The same, after the user corrected it | 0/15 | 1/15 | 14/15 |
| Where was it last seen? | 0/30 | 7/30 | 23/30 |
| When was it last seen? | 0/15 | 2/15 | 15/15 |
| Where was it on Sunday at 11:33? | 0/15 | 5/15 | 12/15 |
| Something it never saw (should say so) | 15/15 | 15/15 | 8/15 |
| All | 15/105 | 30/105 | 87/105 |

In the seven misses of the last question type it said "I do not have a passport in my memory" or similar. That is
right, but the scoring did not know this wording. The table shows the score as it was fixed before the test. The other
misses are real: asked "Any idea where the banana went?", it often says that it does not know instead of naming the
last place.

This was measured when facts were found by their words only.

**Asked in other words.** Facts are also stored as vectors (Qwen3-Embedding, about 16 ms per request), so that "my little
girl" finds "my daughter Lily". The rankings by words (BM25) and by meaning are put together by reciprocal rank fusion. The
test has 30 invented facts and 29 typed requests and was committed before the lookup by meaning was written. "Right" means
that the language model then chose the right pattern or gave the right answer:

| Requests | Empty memory | Words | Meaning | Both |
|---|---|---|---|---|
| Same words as the fact | 0/6 | 6/6 | 6/6 | 6/6 |
| Other words | 3/17 | 4/17 | 14/17 | 14/17 |
| Nobody told it (should say so or ask) | 3/3 | 3/3 | 3/3 | 3/3 |
| No memory needed | 3/3 | 3/3 | 3/3 | 3/3 |
| All | 9/29 | 16/29 | 26/29 | **26/29** |
| The needed fact was among those shown | 0/23 | 9/23 | 22/23 | 22/23 |

- This test shows no gain of both ways over the meaning alone. The words stay for names, which vectors can mix up.
- The first version made older tests worse: it also showed facts that had nothing to do with the request, and these distracted
  the language model (snack wishes 9 instead of 10 of 10). Now a fact is left out if its cosine is below 0.35 or more than
  0.10 below the best one, both chosen on development questions. After that the snack wishes were at 10 of 10 again and the
  questions where something lay at 18 of 21, against 17 by words only. The table shows the first run; repeated with the
  final version, every number was the same.
- One of the three misses is a real weakness: "Noah likes squares" was found, its later correction was not. In another, two
  people fitted "my sibling" and it asked which one.

**Facts that were corrected later.** "Noah changed his mind" has little to do with "my boy", so it was not found. Now up to
three facts are added that were told later and are much like a fact that was found (cosine of at least 0.60), and they are
shown right below it. Whether they correct it is left to the language model. Again the test was committed first: 28 facts,
16 requests, of which 12 are about something that was corrected. It ran once.

| | Words | Words and meaning | And what was said later |
|---|---|---|---|
| Right, corrected facts, in other words | 3/8 | 6/8 | 5/8 |
| Right, corrected facts, in the same words | 0/4 | 1/4 | 3/4 |
| Right, facts that were not corrected | 1/4 | 2/4 | 1/4 |
| Right, all | 4/16 | 9/16 | 9/16 |
| The needed fact was among those shown | 7/16 | 12/16 | 15/16 |
| The outdated pattern was laid | | 3 | 1 |

- **The right fact is found more often, but there are no more right answers.** With the right fact in front of it, the language
  model still says "I don't have any circles to fetch", or asks who is meant.
- On 24 requests made by a program for development it had looked better: 8 instead of 1 of 16 corrected facts, 5 instead
  of 6 of 8 others. The test did not confirm a gain of that size.
- Tried and given up: letting the language model rewrite a fact as soon as it is corrected. It got 6 of the 16 right and
  spoiled facts: "Hugo likes hearts" and "Hugo is on holiday" became "Hugo was on holiday".
- A mistake was found on the way: a search with a time only found what was told at that very minute. Now a fact holds from
  when it was told. This also counts for the first two columns.
- The test in other words above, repeated with this version: 26 of 29 right again, in other words 15 instead of
  14 of 17. The needed fact was now shown for all 23 requests. "My boy" got the corrected triangle; "Make what Grandpa Joe
  always wants" was lost, because the model wanted to fetch triangles.

`scripts/evaluate_meaning.py`, `benchmarks/memory.json`, `results/meaning.json`

**Copying a person, and finding the pattern again.** In simulation, 24 runs with random patterns of 4 to 7 snacks and a change
while the arm is at work (8 runs each: one snack moved, one taken away, everything changed). The final version ran once on
them: the copy was right in 24, the change was named correctly and once in 24, and the worst place of a copy was 4.1 mm off
(median). A few earlier runs were used to repair three faults:

- The held snack hung a little out of the fingers and was taken for a new one of the person.
- A changed pattern was turned to fit the old one, by up to 11 mm. Now that is done only if most snacks lie as before.
- The fingers hid a corner of the person's side. With a snack in them the arm now looks from a little farther away.

Which words mean what was tried with the real language model while it was written, so this is no test. All 18 sentences used
for that end right. Of 8 others, 4 did: "Lay the pattern I showed you for my buddy" got the wrong one of three, and
"Something for Victor, please" a question. One more line in the prompt after that changed nothing about these 8.

Two older mistakes were found on the way. When the arm cleared the table, it opened its fingers to look at the pile and
dropped the snack there from above instead of laying it down. And a lone question to the language model, as the narrator
asks to check its sentences, ended with the wrong role. With 32 sentences the check decides as before.

`scripts/evaluate_copy.py`, `scripts/copy_demo.py`, `results/copy_person.json`

**Remembering on the arm.** The robot sees an object, cups are put in front of it, and then somebody asks for it. With
memory, the arm first moves the cup that stands in front of the remembered place. 60 new simulated desks per row,
cups moved on average:

| | No memory | With memory |
|---|---|---|
| Object still where it was seen | 1.43 | 1.07 |
| Object moved since, so the memory is wrong | 1.58 | 1.92 |

A right memory saves a third of a cup, and a wrong one costs a third of a cup. The object arrived in 59 of 60 runs in
every group, and the robot never claimed a delivery that had not happened. So remembering pays off if objects are
mostly left in place, and the agent does not yet doubt an old memory more than a fresh one.

**Understanding requests.** 30 of 34 sentences led to the right action. All 6 impossible requests were declined and
all 4 unclear ones led to a question. The 4 misses were hints such as "I need to click on something and my touchpad is
dead", for which it wanted to bring the remote.

**Listening.** 33 of 34 sentences were transcribed exactly, and 32 of 34 with noise as loud as the voice.

```bash
.venv/bin/python scripts/talk.py            # typed, simulated desk
.venv/bin/python scripts/talk.py --voice    # microphone and loudspeaker
.venv/bin/python scripts/evaluate_assistant.py --split test
.venv/bin/python scripts/evaluate_voice.py
.venv/bin/python scripts/evaluate_remembering.py
.venv/bin/python scripts/assistant_demo.py
```

**Limits.** The voice in the listening test is synthetic, which is easier than real people in a real room. The
histories are invented, and four kinds of object are known. The microphone path has not been tested with a person.

## The physical arm

The arm lays out snacks (see above). Search among cups has run only with a simulated arm. The arm needs its own
environment, because LeRobot asks for an older torch:

```bash
uv venv --python 3.12 .venv-robot
# the versions in the file are those the arm has run with, on a Mac
uv pip install --python .venv-robot/bin/python -c constraints-robot.txt \
  -e ".[robot,perception,assistant,video,report,dev]"
# only for --voice: the language data that the speaking voice needs
uv pip install --python .venv-robot/bin/python \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
.venv-robot/bin/python scripts/check_arm.py        # reads all motors, never moves them
.venv-robot/bin/python scripts/check_range.py      # compares joints turned by hand with the stored limits
.venv-robot/bin/python scripts/calibrate_desk.py   # finds the camera; you move the arm by hand
.venv-robot/bin/python scripts/real_arm.py look    # what the camera sees, and where
.venv-robot/bin/python scripts/real_arm.py hold    # first movement: 5 degrees each way
.venv-robot/bin/python scripts/real_arm.py fetch mouse
```

Still to be done with the real arm:

```bash
.venv-robot/bin/python scripts/check_arm.py                       # prints the port, moves nothing
# Lost snacks: take one out of the hand while the arm turns to the pattern. It should fetch another at once.
.venv-robot/bin/python scripts/arrange_snacks.py --kind heart --count 8 --film-room \
  --out results/runs/lost-1 --port /dev/...
# Success, losses and seconds per snack: the same twice, without touching anything.
.venv-robot/bin/python scripts/arrange_snacks.py --kind heart --count 12 --film-room \
  --out results/runs/bench-1 --port /dev/...
# Other gains and weights, about 36 minutes. Read the top of the script first.
.venv-robot/bin/python scripts/record_motors.py --out results/motors/gains-1 --port /dev/...
```

`--film-room` also logs the joints and the jaw. Its pictures show the whole room and stay in `results/runs/`, which Git
ignores. `report.json` there counts the losses (`lost`).

- **No jump when switched on.** Each motor's target is set to where the joint already is, and read back, before the
  motors get power. If anything moves more than 3 degrees, they are switched off again.
- **The arm is the ruler.** To find the camera, the arm is moved by hand and its fingertip clicked in 12 pictures. In 20
  simulated set-ups with 2 pixels of clicking error, a small play in the joints and joint zeros a few degrees off,
  places on the table came out 3 mm off on average and 7 mm at worst. With more play it was 5 mm and 13 mm.
- **Movement needs a "yes"** typed by the person next to the arm, and the motors are never switched off before that
  person supports the arm. The snack programs are the exception: they start at once and the arm lies down by itself.
- **People do not stop it by themselves.** One camera cannot tell how far away somebody is, so the arm also held still when
  somebody only walked past. `real_arm.py` therefore watches for people only with `--watch`. Ctrl-C always stops the arm.
- **Warm motors get a break.** At 58 degrees the arm lies down, switches its motors off and goes on at 50. Just folding
  up was not enough: after 15 minutes with the motors on they were as warm as before.
