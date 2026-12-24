"""Teach the picking skill from the real arm's own records, without forgetting what it learned in simulation.

    .venv/bin/python scripts/cotrain_pick.py --net results/runs/pick_zero.pt --out results/runs/pick_real.pt

In simulation the skill lifts a snack as soon as the fingers are tight. On the real arm it often kept
pressing, because a real grip looks and feels a little different. The records of real picks that held the
snack show these moments. There the net learns to lift; in simulated moments it learns to go on as before.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
import torch

from find_clear_fetch.learning.pick_env import CELLS, GENTLE, STATE, PickEnv
from find_clear_fetch.learning.pick_net import Learned, PickNet

RUNS = Path("results/runs")
CHECK = "choices-1"  # these records are only for checking
FIRST = 300_000  # simulated scenes that no comparison uses
HEIGHT, TURN, JAW = 2, 3, 4  # numbers of the actions
JAW_AT, GOAL_AT, NOW_AT, BEFORE_AT = (CELLS * CELLS + i for i in (7, 8, 9, 10))
TIGHT = 0.033  # radians the jaw trails its goal when a snack stops it


def practise(job: tuple[str, int, int]) -> np.ndarray:
    """What the net sees in simulation while it acts with the randomness it was trained with."""
    path, first, count = job
    torch.set_num_threads(1)
    mujoco.set_mju_user_warning(lambda text: None)
    env, skill, seen = PickEnv(), Learned.load(Path(path)), []
    spread = skill.net.spread.detach().exp().numpy()
    for seed in range(first, first + count):
        env.rng, noise = np.random.default_rng(seed), np.random.default_rng([seed, 1])
        now, done = env.reset(), False
        while not done:
            seen.append(now)
            now, _, done, _ = env.step(np.clip(skill(now) + noise.normal(0, spread), -1, 1))
    return np.array(seen, np.float32)


def real_grips(runs: list[Path]) -> np.ndarray:
    """What the net saw on the real arm between the moment the fingers were tight and the lift."""
    found = []
    for run in runs:
        rows = json.loads((run / "grasps.json").read_text())
        records = sorted(run.glob("[0-9]*_*.npz"), key=lambda p: p.stat().st_mtime)
        for row, record in zip(rows, records, strict=False):
            if not row["held"]:
                continue
            data = np.load(record)
            seen, goal = data["seen"], data["goal"][:, 2]
            if seen.shape[1] != CELLS * CELLS + STATE:
                continue
            tight = (seen[:, [NOW_AT, BEFORE_AT]] > 20 * TIGHT).all(axis=1) & (goal < 0.015)
            found.append(seen[tight])
    return np.concatenate(found).astype(np.float32)


def held_gently(seen: np.ndarray) -> np.ndarray:
    """The same moments as they feel now that the force is limited."""
    seen = seen.copy()
    for k in (NOW_AT, BEFORE_AT):
        seen[:, k] = np.minimum(seen[:, k], 20 * GENTLE)
    seen[:, GOAL_AT] = np.maximum(seen[:, GOAL_AT], seen[:, JAW_AT] - 5 * GENTLE)
    return seen


def cotrain(net: PickNet, simulated: np.ndarray, real: np.ndarray, steps: int, share: float) -> PickNet:
    torch.manual_seed(0)
    old, simulated, real = deepcopy(net).eval(), torch.from_numpy(simulated), torch.from_numpy(real)
    with torch.no_grad():
        lift = old.actor(real).clamp(-1, 1)
        lift[:, HEIGHT], lift[:, TURN], lift[:, JAW] = 1.0, 0.0, -0.3
    optimiser = torch.optim.Adam(net.actor.parameters(), 3e-4)
    for _ in range(steps):
        batch = simulated[torch.randint(len(simulated), (512,))]
        with torch.no_grad():
            same = old.actor(batch).clamp(-1, 1)
        pick = torch.randint(len(real), (64,))
        # The place and the turn of the arm change what it feels a little; so does the light.
        grips = real[pick] + 0.02 * torch.randn(64, real.shape[1]) * (torch.arange(real.shape[1]) >= CELLS**2)
        loss = (net.actor(batch) - same).square().mean() + share * (
            net.actor(grips) - lift[pick]
        ).square().mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", type=Path, default=Path("models/pick_net.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--share", type=float, default=0.3, help="weight of the real records")
    parser.add_argument("--attempts", type=int, default=600)
    args = parser.parse_args()
    runs = sorted(p.parent for p in RUNS.glob("compare-*/grasps.json"))
    raw = real_grips(runs)
    real = np.concatenate([raw, held_gently(raw)])
    with ProcessPoolExecutor(5) as pool:
        jobs = [(str(args.net), s, 20) for s in range(FIRST, FIRST + args.attempts, 20)]
        simulated = np.concatenate(list(pool.map(practise, jobs)))
    print(f"{len(simulated)} simulated moments, {len(raw)} real ones from {len(runs)} runs")
    net = Learned.load(args.net).net
    check = torch.from_numpy(real_grips([RUNS / CHECK]))

    def lifts() -> str:
        with torch.no_grad():
            up = net.actor(check)[:, HEIGHT]
        return f"{(up > 0.3).float().mean():.0%} of {len(check)} checked moments lead to a lift"

    print("before:", lifts())
    cotrain(net, simulated, real, args.steps, args.share)
    print("after:", lifts())
    torch.save(net.state_dict(), args.out)


if __name__ == "__main__":
    main()
