"""Teach the arm to pick up snacks: first copy the hand-written rule, then practise in simulation (PPO).

Usage: python scripts/train_pick.py --steps 1000000 --workers 4
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from find_clear_fetch.learning.pick_env import PickEnv, Rule
from find_clear_fetch.learning.pick_net import PickNet, advantages, improve

TRAINING_SEED = 100_000  # evaluation uses small seeds


def practise(pipe, seed: int, count: int) -> None:
    """Worker: runs `count` attempts side by side and starts a new one whenever one ends."""
    mujoco.set_mju_user_warning(lambda text: None)
    envs = [PickEnv(seed + i) for i in range(count)]
    pipe.send(np.stack([e.reset() for e in envs]))
    while (actions := pipe.recv()) is not None:
        rows = []
        for env, action in zip(envs, actions, strict=True):
            seen, reward, done, info = env.step(action)
            rows.append((env.reset() if done else seen, reward, done, info))
        pipe.send(rows)


def demonstrate(job: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The rule's own attempts, with noise on what is carried out so that it also shows how to recover."""
    seed, attempts = job
    mujoco.set_mju_user_warning(lambda text: None)
    env, rng, seen_all, actions = PickEnv(seed), np.random.default_rng(seed), [], []
    for _ in range(attempts):
        seen, rule, done = env.reset(), Rule(), False
        while not done:
            action = rule(seen)
            seen_all.append(seen)
            actions.append(action)
            seen, _, done, _ = env.step(action + rng.normal(0, 0.2, len(action)))
    return np.array(seen_all, np.float32), np.array(actions, np.float32)


def imitate(net: PickNet, seen: torch.Tensor, actions: torch.Tensor, epochs: int = 12) -> float:
    optimiser = torch.optim.Adam(net.actor.parameters(), 1e-3)
    for _ in range(epochs):
        total = 0.0
        for pick in torch.randperm(len(seen)).split(256):
            loss = (net.actor(seen[pick]) - actions[pick]).square().mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(pick)
    return total / len(seen)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--per-worker", type=int, default=8)
    p.add_argument("--horizon", type=int, default=96)
    p.add_argument("--demonstrations", type=int, default=600)
    p.add_argument("--start-from", type=Path, help="continue from this net instead of copying the rule")
    p.add_argument("--rate", type=float, default=2e-4)
    p.add_argument("--out", type=Path, default=Path("models/pick_net.pt"))
    p.add_argument("--log", type=Path, default=Path("results/train_pick.jsonl"))
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    a.log.parent.mkdir(parents=True, exist_ok=True)
    net, context = PickNet(), mp.get_context("spawn")

    if a.start_from:
        net.load_state_dict(torch.load(a.start_from))
    elif a.demonstrations:
        jobs = [(TRAINING_SEED - 1 - i, a.demonstrations // a.workers) for i in range(a.workers)]
        with context.Pool(a.workers) as pool:
            parts = pool.map(demonstrate, jobs)
        seen, actions = (torch.from_numpy(np.concatenate(x)) for x in zip(*parts, strict=True))
        print(f"copied {len(seen)} steps of the rule, error {imitate(net, seen, actions):.4f}", flush=True)
        torch.save(net.state_dict(), a.out.with_name(a.out.stem + "_copy.pt"))

    pipes = []
    for i in range(a.workers):
        ours, theirs = context.Pipe()
        context.Process(
            target=practise, args=(theirs, TRAINING_SEED + 1000 * i, a.per_worker), daemon=True
        ).start()
        pipes.append(ours)
    seen = np.concatenate([pipe.recv() for pipe in pipes])
    optimiser, done_steps, began, recent = torch.optim.Adam(net.parameters(), a.rate), 0, time.time(), []
    rounds = a.steps // (len(seen) * a.horizon)
    with a.log.open("w") as log:
        for k in range(rounds):
            for group in optimiser.param_groups:
                group["lr"] = a.rate * (1 - 0.9 * k / rounds)
            memory = []
            for _ in range(a.horizon):
                with torch.no_grad():
                    chances, value = net(torch.from_numpy(seen))
                    action = chances.sample()
                    chance = chances.log_prob(action).sum(-1)
                for pipe, part in zip(pipes, np.split(action.numpy(), a.workers), strict=True):
                    pipe.send(part)
                rows = [row for pipe in pipes for row in pipe.recv()]
                reward = np.array([r[1] for r in rows], np.float32)
                done = np.array([r[2] for r in rows], np.float32)
                memory.append((seen, action.numpy(), chance.numpy(), value.numpy(), reward, done))
                recent += [r[3] for r in rows if r[2] and not r[3]["void"]]
                seen = np.stack([r[0] for r in rows])
            old, action, chance, value, reward, done = (np.array(x) for x in zip(*memory, strict=True))
            with torch.no_grad():
                last = net(torch.from_numpy(seen))[1].numpy()
            gain = advantages(reward, value, done, last)
            flat = [x.reshape(-1, *x.shape[2:]) for x in (old, action, chance, gain, gain + value)]
            batch = [torch.from_numpy(x.astype(np.float32)) for x in flat]
            stats = improve(
                net, optimiser, batch, only_critic=k < 5 and a.demonstrations > 0 and not a.start_from
            )
            done_steps += reward.size
            recent = recent[-400:]
            line = {
                "steps": done_steps,
                "minutes": round((time.time() - began) / 60, 1),
                "success": float(np.mean([r["success"] for r in recent])),
                "broken": float(np.mean([r["broken"] for r in recent])),
                "pushed_mm": 1000 * float(np.mean([r["pushed"] for r in recent])),
                **stats,
            }
            log.write(json.dumps(line) + "\n")
            log.flush()
            if k % 10 == 9 or k == rounds - 1:
                print({n: round(v, 3) for n, v in line.items()}, flush=True)
                torch.save(net.state_dict(), a.out)
    for pipe in pipes:
        pipe.send(None)


if __name__ == "__main__":
    main()
