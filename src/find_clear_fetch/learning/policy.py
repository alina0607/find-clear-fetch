"""The trained network as a search policy."""

from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import torch

from find_clear_fetch.search.geometry import Cup
from find_clear_fetch.search.policies import View
from find_clear_fetch.sim.scene import Placement, build_model

from .model import MAP_SIZE, SearchNet
from .render import project

WEIGHTS = Path(__file__).resolve().parents[3] / "models/search_net.pt"
FOOT, RIM = 0.0, 0.085  # heights at which a cup is looked up in the picture; its real height is unknown


def cup_pixels(xy: np.ndarray, camera: mujoco.MjModel) -> torch.Tensor:
    """Foot and rim of each cup in the picture: [..., cup, 2, (column, row)]."""
    points = np.stack([np.concatenate([xy, np.full((*xy.shape[:-1], 1), z)], -1) for z in (FOOT, RIM)], -2)
    return torch.from_numpy(project(points, camera)).float()


@lru_cache(maxsize=1)
def camera_model() -> mujoco.MjModel:
    return build_model({"target": Placement("mouse", 0.2, 0.0)})


@lru_cache(maxsize=1)
def load_net() -> SearchNet:
    net = SearchNet()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return net.eval()


class Learned:
    """Move the cup that most likely uncovers the target, judged from the picture.

    It is told roughly where the cups are, so that its answers can be tied to cups the arm can move. It does
    not know their size or height, and it has no geometry built in.
    """

    needs_image = True

    def __init__(self, cups: list[Cup], seed: int = 0, sigma: float = 0.0):
        self.pixels = cup_pixels(np.array([[c.x, c.y] for c in cups]), camera_model())
        self.net = load_net()

    @torch.no_grad()
    def choose(self, view: View) -> int:
        image = torch.from_numpy(view.image.copy()).permute(2, 0, 1)[None].float() / 255
        reveal, where = self.net(image, self.pixels[None])
        self.reveal = torch.sigmoid(reveal[0]).numpy()
        self.where = where[0].softmax(0).reshape(MAP_SIZE).numpy()
        return max(view.present, key=lambda i: self.reveal[i])
