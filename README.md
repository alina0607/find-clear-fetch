# Say it, and a robot arm lays out your snacks as a heart

[![Film: the real SO-101 arm lays out a heart of 12 snacks](docs/films/real_arm.jpg)](https://youtu.be/xwHNgwFp350)

**[▶ Watch the real arm (6 min, with sound)](https://youtu.be/xwHNgwFp350)**: one spoken sentence, 12 snacks, and five corrections it made by itself.

"Lay out a heart for me, please." A low-cost robot arm (SO-101) understands the sentence, picks small chocolate snacks out of
a pile one by one without crushing them, and lays them out as a heart. It learned how to see, grasp and arrange them.
Once the models are downloaded, everything runs on one laptop, without the internet.

| | |
|---|---|
| **Fragile** | A little too much pressure and a snack is crushed. The arm has no force sensor and has to feel it through its motor |
| **Never the same twice** | Every snack differs a little in shape and size, and lies in a new place |
| **Learned by practice** | Reinforcement learning taught it how to move and how far to close the fingers. Only copying a program was clearly worse |
| **Five trained networks** | For seeing, choosing, grasping and arranging snacks, and for searching behind clutter |
| **From simulation to a real arm** | Learned in simulation, then corrected with records of the real arm |
| **Speaks and remembers** | Voice, a local language model, and a memory that is searched by meaning and by words (RAG) |

## Situation

Robots are good at picking up sturdy boxes that are all alike. Snacks are harder:

- **They break.** Too loose and the snack slips, too tight and it is crushed.
- **No two are alike.** One fixed movement does not fit them all.
- **They lie in a crowded pile,** 17 mm small, between fingers hardly wider than the gaps.
- **A cheap arm is inexact.** Its motors arrive late, have play and sag when the arm is stretched.
- **People do not talk like a database.** It is "Lily" today and "my little girl" tomorrow, and they change their minds.

The same problems appear wherever robots handle mixed, delicate goods.

## Task

Build an arm that takes a spoken wish and carries it out alone: understand it, remember what it was told, find the snacks,
pick them up gently, lay them out as a pattern, check the result and repair it. It should also work *with* a person: watch
what they lay, join in, and notice when they change their mind. The skills should be **learned, not programmed step by
step**, and each one had to be compared with a simple hand-written rule on the same test.

## Action

```mermaid
flowchart LR
  A[Voice] --> B[Language model<br/>+ memory, RAG] --> C[Pattern network:<br/>where next?] --> D[Detector:<br/>where are snacks?] --> E[Grasp network:<br/>which one, how?] --> F[Picking network:<br/>grasp gently] --> G[Lay down,<br/>look again]
  G --> C
```

![The simulated arm lays out a heart](docs/films/snack_demo.gif)

*Simulation, six times as fast. The networks that choose, grasp and arrange are the ones that run on the real arm.*

**1. Learned to grasp by practice, not only by copying.** The picking network first copied a hand-written rule (behaviour
cloning from a scripted expert, no human demonstrations). Then it practised by itself in simulation with reinforcement
learning (PPO), because copying shows one way to grasp but not what to do when a snack slips, rolls or turns out larger than
the last. It was rewarded for lifting a snack and punished for crushing one or pushing others around. Ten times per
second it looks through the camera on the hand, feels how far the finger motor trails behind, and decides how to move and
how far to close. A fixed limit on the squeeze is the safety net.

**2. Brought it from simulation to the real arm.** The first network grasped nearly everything in simulation and almost
nothing on the table. I recorded the real arm, measured what was different (delay, play and sag of the motors, a slightly
askew camera, ragged outlines) and put that into the simulation. Every practice snack got another size, height, friction and
breaking point. Later, records of successful real grasps were mixed into the training.

| What was different on the real arm | What it did | What helped |
|---|---|---|
| Motors react late and trail behind | After a quick movement the arm shot 17 to 25 mm too low | Compare each joint with where it should be *by now* |
| The stretched arm sags by up to 5 degrees | Fingertips about 2 cm too low | Correct it bit by bit, with the same code in simulation and reality |
| Light and colours change | A fixed colour rule found only 63.5% (F1) | A detector trained on many colours and lights |
| The joints have play | Two pictures of the same table differ by up to 2 cm, so snacks were counted twice | Lay the pictures over each other by the pattern of the snacks |
| Chocolate sticks and crumbles | A snack hangs on a finger, or a crumb looks like one | Look at the open fingers after letting go, shake once if needed |
| Laid snacks jump away or get pushed | The pattern is spoiled although every step went well | Never trust the plan: look again after each snack (see 6) |

How close the simulated motors are to the real ones is measured, not guessed: given only the goals of 22 minutes of
recordings that nothing was fitted to, fitted motors predict each joint to within 0.34° on average, against 0.95° without a motor
model. [The report](docs/motors.md) has every joint, the 95% intervals and what each part of the model adds. CI repeats
the comparison for every change.

**3. Learned which snack to take.** A second network predicts how likely each possible grasp is to work and takes the best
one. It learned from 20,000 simulated attempts. The idea is that of Dex-Net.

**4. Learned to see snacks in any light.** The detector RF-DETR was fine-tuned on 4,000 made-up pictures: snacks cut out of
real pictures and pasted onto others, in many colours and lights. Nobody had to outline thousands of photos.

**5. Learned what a heart looks like.** A denoising network, a relative of the ones that generate pictures, learned from
examples where the next snack belongs. If one lands a little off, it fits the others to it.

**6. Made it check and correct itself.** After every single snack the arm looks at the table and compares what lies there with
what should. A snack that jumped away is simply missing, so it fetches another one. If two lie too close together, or the shape
is more than 8 mm off, it finds the snack that spoils the pattern most, picks it up and lays it again. Where it goes is decided
anew by the pattern network, from what really lies there. It says that it is done only when the picture shows it.
[The exact rules](docs/experiments.md#how-it-corrects-itself)

**7. Gave it ears, a voice and a memory.** Speech recognition (Qwen3-ASR) and a speaking voice (Kokoro) surround a language
model (Qwen3.5 9B). The model only chooses *what* to do. Ordinary code checks its choice, and the trained networks move the
arm. Before it answers, it is shown the facts it was told that fit the request (retrieval-augmented generation, RAG):

- **Searched by words, at first.** "Emma likes hearts made of ten snacks" was found for "Surprise Emma", but "My daughter Lily
  loves circles" was not found for "my little girl".
- **Then by meaning, too.** An embedding model (Qwen3-Embedding) turns facts and requests into vectors, and both rankings are
  put together. Facts that fit much worse than the best one are left out, because they distracted the language model.
- **With what was said later.** "Noah changed his mind" is shown right below "My son Noah likes squares", so that the model can
  follow the newer one.

Where things lay is not RAG but an ordinary database lookup.

**8. Let it copy a person, and remember what they showed.** You lay snacks beside the arm and it lays the same, whatever the
shape. With every snack in its fingers it first looks over to your side. If you moved, added or took away something, it says
so and changes its own pattern. Say "Remember this one, my grandma always makes it at Christmas", and the places of the
snacks are stored together with that sentence. Later, "Make the one my granny does for the holidays" finds the sentence by its
meaning, and the arm lays the pattern again. This is ordinary code around the learned grasping, not a new network.

![The simulated arm copies a pattern, notices the change and follows](docs/films/copy_demo.gif)

*Simulation, sped up. [The whole film](docs/films/copy_demo.mp4), with the pattern laid again from memory.*

## Result

**On the real arm**

- **A spoken sentence becomes a heart of 8 snacks in 128 seconds**: 8 of 8 picked up at the first try, on average 6 mm from
  their ideal places. The arm talks about its work meanwhile.
- **A heart of 12, also spoken, that it corrected by itself five times** ([film](https://youtu.be/xwHNgwFp350)). Three snacks lay badly and were laid again. Two were
  not where they had been put, and it fetched others. In the end all 12 lay in place, about 8 mm off, after 319 seconds. The
  first heart of 12 had taken 33 minutes, breaks for warm motors included.
- **More than twice as fast as before, 34 → 16 seconds per snack**, by finding out where the time went: fewer looks at the
  table, quicker travel through the air, and still slow where a snack can break.
- Learning which snack to take: **13 of 13** picks held, against 7 of 11 with the rule, in less than half the time.

**Did learning help?** The same tests for the simple way and the learned one:

| Skill | Simple way | Learned |
|---|---|---|
| Picking up, 400 simulated piles | 75.5% (hand-written rule) | **88.5%** |
| The same, only copying the rule, 600 / 4,000 demonstrations | 75.3% / 78.3% | **88.5%** |
| Choosing the grasp, 1,000 simulated piles | 89.1% | **92.8%** |
| Finding snacks in 8 new real pictures (F1) | 63.5% (by colour) | **100%** |
| The same pictures, snacks turned green | 0% | **95%** |
| Finishing a half-laid pattern with a number of snacks it never saw | 36.8% (copies the best example) | **97.5%** |

**Copying was not enough.** Almost seven times as many demonstrations of the rule moved the result only from 75% to 78%: a
copy hardly gets better than its teacher. Practice with reinforcement learning brought it to 89%, **without a single human
demonstration**. Records of the real arm then left that number as it was (88.5%), but made the real arm hesitate less.

**Did the memory help?**

| Test | Without memory | With memory (RAG) |
|---|---|---|
| Spoken wishes such as "Lay out the pattern Nora likes" | 3 of 10 | **10 of 10** |
| Questions about two weeks of invented events | 15 of 105 | **87 of 105** |

These two were measured when the memory still searched by words only. Two later tests, each written before the change that it
measures, with about 30 facts in the memory:

| Right pattern or answer | By words only | By words and meaning | And what was said later |
|---|---|---|---|
| Asked in other words, such as "the man next door" for "our neighbour" | 4 of 17 | **14 of 17** | 15 of 17 (repeated) |
| All requests of that test | 16 of 29 | **26 of 29** | 26 of 29 (repeated) |
| Facts that were corrected later | 3 of 12 | 7 of 12 | 8 of 12 |
| All requests of that test, corrected or not | 4 of 16 | 9 of 16 | 9 of 16 |

**Searching by meaning helped a lot, showing the corrections only a little.** The needed fact was now found in 15 of 16 cases
instead of 12, and the outdated pattern was laid once instead of three times. But the number of right answers stayed the
same: with the right fact in front of it, the small language model still asks back or mixes up fetching and laying out.

**Does it notice a change of mind?** In 24 simulated runs with random patterns of 4 to 7 snacks, the person moved one snack,
took one away or changed everything while the arm was at work. The copy was right in **24 of 24** runs, in the middle
run the worst snack was 4 mm off, and every change was named correctly and only once.

**Did it understand?** 33 of 34 spoken sentences were written down exactly, and 21 of 30 typed wishes led to the right pattern
or a fitting answer.

### What is not proven

- The real arm made few picks, on one table with one kind of snack. Each heart above is a single success. Six tries before the
  heart of 12 stopped early, because of a loose cable, mistakes in my program, or by hand.
- The times per snack come from single runs of the heart of 8 on an empty table. The heart of 12 took 27 seconds per snack,
  with the breaks for warm motors and the check for sudden jumps switched off for that one run.
- On the real arm the picking network was faster than the rule. That it also picks up more has only been shown in simulation.
- "Only copying" means copying my hand-written rule. Learning from people who steer the arm by hand was not tried and may do
  better than that.
- The 34 sentences of the test were spoken by a synthetic voice. Of real people only one has spoken to it. It missed that
  person's short answer "Twelve" several times before I made it listen more closely.
- Copying a person has only been tried in simulation, with a simulated person whose hand never covers the snacks. On the real
  table the arm would move close to your hand, and the snack program does not watch for hands. Finding a shown
  pattern again is not reliable either: of 8 requests that were not used while writing it, 4 went right.
- The two later tests of the memory are small, typed, and made up by the same side that built it. Searching by meaning alone did
  as well in them as both ways together. That showing corrections leads to more right answers is not proven.
- The snacks in the simulation are round discs of different sizes, simpler than real ones.

Every number, how it was measured and the failed tries: **[all experiments in detail](docs/experiments.md)**.

## Before the snacks: searching behind clutter

The project began in simulation with another question: an object is hidden behind cups, which cup should move first? A network
that sees one camera picture needs 1.10 moves on average, a simple rule 1.85. An arm that checks every step and recovers from
faults delivered 49 of 50 objects with all faults switched on, and 13 of 50 without these checks. See the
[details](docs/experiments.md#search) and the [films](docs/films).

## Try it

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12
uv pip install -e ".[perception,learning,assistant,video,dev]"
.venv/bin/python scripts/fetch_arm_model.py              # SO-101 model, 18 MB
.venv/bin/pytest
.venv/bin/python scripts/snack_demo.py                   # film of the simulated arm laying a heart
.venv/bin/python scripts/copy_demo.py                    # film: it copies you, follows a change, remembers
.venv/bin/python scripts/talk.py --snacks                # type a wish
.venv/bin/python scripts/talk.py --snacks --voice        # or say it
```

The language model and the voice need an Apple computer. The rest also runs elsewhere, see the [notes](docs/notes.md). How to
set up the real arm: [the physical arm](docs/experiments.md#the-physical-arm).

| Folder | What is in it |
|---|---|
| `src/find_clear_fetch/learning` | training: picking (PPO), choice of grasps, patterns |
| `src/find_clear_fetch/perception` | detector, cameras, positions on the table |
| `src/find_clear_fetch/robot` | driver of the real arm, picking and arranging |
| `src/find_clear_fetch/sim` | MuJoCo simulation with the real arm's errors |
| `src/find_clear_fetch/identify` | fits the simulated motors to recordings of the real ones and tests them |
| `src/find_clear_fetch/assistant` | voice, language model, memory |
| `models`, `results` | trained networks, all measured results |

## Credits

SO-101 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0).
Benchmark photos from [COCO](https://cocodataset.org). `models/snack_net.pth` is a fine-tuned
[RF-DETR](https://github.com/roboflow/rf-detr) Seg Nano (Apache 2.0).
