"""Learn to lay out patterns from finished examples.

Only even numbers of snacks are shown, so that the odd ones test whether the net understood the pattern.

Usage: python scripts/train_pattern.py --steps 12000
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from find_clear_fetch.learning.pattern import COUNTS, KINDS, PatternNet, counts, example, loss


def examples(per_kind: int, seed: int = 0) -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    shown = []
    for kind in KINDS:
        even = [n for n in counts(kind) if n % 2 == 0]
        shown += [(kind, example(rng, kind, int(rng.choice(even)))) for _ in range(per_kind)]
    return shown


def pack(shown: list[tuple[str, np.ndarray]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    points = torch.zeros(len(shown), max(COUNTS), 2)
    there = torch.zeros(len(shown), max(COUNTS), dtype=torch.bool)
    for i, (_, p) in enumerate(shown):
        points[i, : len(p)], there[i, : len(p)] = torch.from_numpy(p).float(), True
    return points, torch.tensor([KINDS.index(kind) for kind, _ in shown]), there


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--per-kind", type=int, default=400)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--rate", type=float, default=1e-3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("models/pattern_net.pt"))
    p.add_argument("--log", type=Path, default=Path("results/train_pattern.jsonl"))
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    points, kind, there = pack(examples(a.per_kind))
    net, rng = PatternNet(), torch.Generator().manual_seed(1)
    slowly = torch.optim.swa_utils.get_ema_multi_avg_fn(0.999)
    steady = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=slowly)
    optimiser = torch.optim.AdamW(net.parameters(), a.rate, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimiser, a.rate, total_steps=a.steps, pct_start=0.05)
    began, recent = time.time(), []
    with a.log.open("w") as log:
        for step in range(1, a.steps + 1):
            pick = torch.randint(len(points), (a.batch,), generator=rng)
            wrong = loss(net, points[pick], kind[pick], there[pick], rng)
            optimiser.zero_grad()
            wrong.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            plan.step()
            steady.update_parameters(net)
            recent.append(wrong.item())
            if step % 500 == 0 or step == a.steps:
                line = {"step": step, "loss": float(np.mean(recent)), "minutes": (time.time() - began) / 60}
                print({k: round(v, 3) for k, v in line.items()}, flush=True)
                log.write(json.dumps(line) + "\n")
                recent = []
                torch.save(steady.module.state_dict(), a.out)


if __name__ == "__main__":
    main()
