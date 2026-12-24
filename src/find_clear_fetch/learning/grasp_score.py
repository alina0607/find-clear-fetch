"""How likely a grasp is to succeed, judged before the hand goes down.

The idea is that of Dex-Net's grasp quality network (Mahler et al., RSS 2017): a network learns from many
simulated attempts which grasps work, and the planner takes the one with the best score. Here a grasp is a
snack and a heading of the hand, and what counts as success is what the learned picking skill makes of it:
the score also knows the skill's weak sides, such as a stretched arm.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from find_clear_fetch.sim.arm import SHOULDER_X

SCORER = Path("models/grasp_score.pt")
WIDE, FINE = 24, 0.004  # the map of the snacks around the grasp is 96 mm wide
NUMBERS = 6
_SIDE = (np.arange(WIDE) - (WIDE - 1) / 2) * FINE
_CELLS = np.stack(np.meshgrid(_SIDE, _SIDE, indexing="ij"), axis=-1)


def describe(spots, radii, target: int, way: tuple[float, float, float]) -> np.ndarray:
    """What the network sees of a grasp: the snacks around it as a map in the hand's heading, and the arm.

    `spots`: (x, y) of all snacks; `way`: heading and lean of the hand and the wrist's angle, in radians,
    above the snack.
    """
    yaw, lean, wrist = way
    spots, radii = np.asarray(spots, float), np.asarray(radii, float)
    c, s = np.cos(yaw), np.sin(yaw)
    around = (spots - spots[target]) @ np.array([[c, -s], [s, c]])
    near = np.linalg.norm(_CELLS[None] - around[:, None, None], axis=-1) < radii[:, None, None]
    out = spots[target] - [SHOULDER_X, 0]
    turn = yaw - np.arctan2(out[1], out[0])
    numbers = [
        (np.hypot(*out) - 0.27) * 10,
        np.cos(turn),
        np.sin(turn),
        lean * 2,
        wrist / 2,
        (radii[target] - 0.008) * 500,
    ]
    return np.concatenate([near.any(axis=0).ravel(), numbers]).astype(np.float32)


class GraspScore(nn.Module):
    def __init__(self, width: int = 96):
        super().__init__()
        self.look = nn.Sequential(
            nn.Conv2d(1, 16, 5, 2, 2), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(), nn.Flatten()
        )
        features = 32 * (WIDE // 4) ** 2 + NUMBERS
        self.judge = nn.Sequential(
            nn.Linear(features, width), nn.ReLU(), nn.Dropout(0.2), nn.Linear(width, width), nn.ReLU()
        )
        self.last = nn.Linear(width, 1)

    def forward(self, grasps: torch.Tensor) -> torch.Tensor:
        """Log-odds of success."""
        seen, numbers = grasps[:, : WIDE * WIDE], grasps[:, WIDE * WIDE :]
        features = torch.cat([self.look(seen.view(-1, 1, WIDE, WIDE)), numbers], dim=1)
        return self.last(self.judge(features)).squeeze(-1)

    @classmethod
    def load(cls, path: Path = SCORER) -> "GraspScore":
        net = cls()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return net.eval()

    @torch.no_grad()
    def chances(self, grasps: list[np.ndarray]) -> np.ndarray:
        """Of success, 0 to 1, for each described grasp."""
        if not grasps:
            return np.zeros(0)
        return torch.sigmoid(self(torch.from_numpy(np.stack(grasps)))).numpy()


def fit(grasps: np.ndarray, worked: np.ndarray, rounds: int = 25, seed: int = 0) -> tuple[GraspScore, float]:
    """Train on attempts; a tenth is held back to choose the best round. Returns its loss there, too."""
    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(grasps))
    seen, right = torch.from_numpy(grasps[order]), torch.from_numpy(worked[order]).float()
    held_back = len(seen) // 10
    net, judge = GraspScore(), nn.BCEWithLogitsLoss()
    optimiser = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, rounds)
    best, kept = np.inf, None
    for _ in range(rounds):
        net.train()
        for pick in (torch.randperm(len(seen) - held_back) + held_back).split(256):
            loss = judge(net(seen[pick]), right[pick])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            now = float(judge(net(seen[:held_back]), right[:held_back]))
        if now < best:
            best, kept = now, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(kept)
    return net.eval(), best
