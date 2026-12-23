"""Train the picture-based search policy.

Usage: python scripts/train_search.py --epochs 16
"""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from find_clear_fetch.learning.model import SearchNet, map_cell
from find_clear_fetch.learning.policy import camera_model, cup_pixels
from find_clear_fetch.learning.render import project

MAX_POSITION_ERROR = 0.03


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Pictures:
    def __init__(self, paths: list[Path], camera: mujoco.MjModel):
        parts = [np.load(p) for p in paths]
        f = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
        self.image, self.cup_xy = f["image"], f["cup_xy"]
        self.present = torch.from_numpy(f["present"])
        self.reveals = torch.from_numpy(f["reveals"]).float()
        target = np.pad(f["target_xy"], ((0, 0), (0, 1)))
        self.camera = camera
        self.where = torch.from_numpy(map_cell(project(target, camera)))

    def __len__(self) -> int:
        return len(self.image)

    def batch(self, index: np.ndarray, rng: np.random.Generator | None):
        """With `rng`, pictures get noise and cups get a random position error, as the robot will have."""
        xy = self.cup_xy[index].astype(float)
        image = torch.from_numpy(self.image[index]).permute(0, 3, 1, 2)
        if rng is not None:
            sigma = rng.uniform(0, MAX_POSITION_ERROR, (len(index), 1, 1))
            xy = xy + rng.normal(size=xy.shape) * sigma
        pixels = cup_pixels(xy, self.camera)
        return image, pixels, self.present[index], self.reveals[index], self.where[index]


def losses(net, batch, device, augment: bool):
    image, pixels, present, reveals, where = (t.to(device) for t in batch)
    image = image.float() / 255
    if augment:
        n = len(image)
        gain = 1 + 0.25 * (torch.rand(n, 3, 1, 1, device=device) - 0.5)
        image = image * gain + 0.02 * torch.randn_like(image)
        image = image.clamp(0, 1)
    reveal, where_logits = net(image, pixels)
    per_cup = F.binary_cross_entropy_with_logits(reveal, reveals, reduction="none")
    reveal_loss = (per_cup * present).sum() / present.sum()
    where_loss = F.cross_entropy(where_logits, where)
    choice = reveal.masked_fill(~present, -torch.inf).argmax(dim=1)
    right = reveals.gather(1, choice[:, None]).squeeze(1)
    return reveal_loss, where_loss, right


@torch.no_grad()
def validate(net, data: Pictures, device: str) -> dict[str, float]:
    net.eval()
    totals = []
    for i in range(0, len(data), 512):
        index = np.arange(i, min(i + 512, len(data)))
        reveal, where, right = losses(net, data.batch(index, None), device, augment=False)
        totals.append((reveal.item() * len(index), where.item() * len(index), right.sum().item()))
    reveal, where, right = np.sum(totals, axis=0) / len(data)
    return {"val_reveal": reveal, "val_where": where, "val_first_try": right}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/search"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--out", type=Path, default=Path("models/search_net.pt"))
    args = parser.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = pick_device()
    camera = camera_model()
    train = Pictures([args.data / "train.npz", args.data / "train_strict.npz"], camera)
    val = Pictures([args.data / "val.npz"], camera)
    val_strict = Pictures([args.data / "val_strict.npz"], camera)
    net = SearchNet().to(device)
    print(f"{device}, {len(train)} training pictures, {sum(p.numel() for p in net.parameters()):,} weights")

    steps = len(train) // args.batch
    optimiser = torch.optim.AdamW(net.parameters(), lr=args.rate, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, args.rate, total_steps=steps * args.epochs, pct_start=0.15
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    history, best = [], np.inf
    for epoch in range(args.epochs):
        net.train()
        start, order, running = time.time(), rng.permutation(len(train)), 0.0
        for step in range(steps):
            index = np.sort(order[step * args.batch : (step + 1) * args.batch])
            reveal, where, _ = losses(net, train.batch(index, rng), device, augment=True)
            loss = reveal + 0.1 * where
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            if step % 20 == 0:
                running = reveal.item() if not running else 0.9 * running + 0.1 * reveal.item()
        strict = {f"{k}_strict": v for k, v in validate(net, val_strict, device).items()}
        row = {"epoch": epoch + 1, "train_reveal": running, **validate(net, val, device), **strict}
        history.append({k: round(float(v), 4) for k, v in row.items()})
        score = row["val_reveal"] + row["val_reveal_strict"]
        kept = score < best
        if kept:
            best = score
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, args.out)
        print(history[-1], f"{time.time() - start:.0f} s", "saved" if kept else "", flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/training.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
