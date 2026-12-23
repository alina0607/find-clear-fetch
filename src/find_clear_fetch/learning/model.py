"""A small U-Net that looks at the camera picture and judges what each cup may be hiding."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .render import IMAGE_SIZE

STRIDE = 4  # output maps have a quarter of the image resolution
MAP_SIZE = (IMAGE_SIZE[0] // STRIDE, IMAGE_SIZE[1] // STRIDE)


def block(inputs: int, outputs: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class SearchNet(nn.Module):
    """Two answers from one picture.

    `reveal`: for each cup, the logit that removing it makes the target recognisable.
    `where`: for each map cell, the logit that the target stands on the table there, hidden or not.
    """

    def __init__(self, width: int = 32):
        super().__init__()
        w = width
        self.down1, self.down2 = block(5, w, 2), block(w, 2 * w, 2)
        self.down3, self.down4 = block(2 * w, 4 * w, 2), block(4 * w, 6 * w, 2)
        self.up3, self.up2 = block(10 * w, 4 * w), block(6 * w, 3 * w)
        self.where = nn.Conv2d(3 * w, 1, 1)
        # Features at the foot and at the rim of the cup, plus where the robot thinks the cup is.
        self.reveal = nn.Sequential(nn.Linear(6 * w + 4, 128), nn.ReLU(), nn.Linear(128, 1))
        rows, columns = torch.meshgrid(
            torch.linspace(-1, 1, IMAGE_SIZE[0]), torch.linspace(-1, 1, IMAGE_SIZE[1]), indexing="ij"
        )
        self.register_buffer("grid", torch.stack([columns, rows])[None], persistent=False)

    def forward(self, image: torch.Tensor, cup_pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`image` is [batch, 3, H, W] in 0..1; `cup_pixels` is [batch, cup, (foot, rim), (column, row)]."""
        x = torch.cat([image * 2 - 1, self.grid.expand(len(image), -1, -1, -1)], dim=1)
        a = self.down2(self.down1(x))
        b = self.down3(a)
        c = self.down4(b)
        b = self.up3(torch.cat([F.interpolate(c, scale_factor=2.0), b], dim=1))
        a = self.up2(torch.cat([F.interpolate(b, scale_factor=2.0), a], dim=1))
        size = image.new_tensor([IMAGE_SIZE[1], IMAGE_SIZE[0]])
        at = cup_pixels / size * 2 - 1
        features = F.grid_sample(a, at, align_corners=False, padding_mode="border")  # [batch, ch, cup, 2]
        features = features.permute(0, 2, 3, 1).flatten(2)
        reveal = self.reveal(torch.cat([features, at.flatten(2)], dim=-1)).squeeze(-1)
        return reveal, self.where(a).flatten(1)


def map_cell(pixels: np.ndarray) -> np.ndarray:
    """Index into the flattened `where` map for image positions [..., (column, row)]."""
    column = np.clip(pixels[..., 0] // STRIDE, 0, MAP_SIZE[1] - 1)
    row = np.clip(pixels[..., 1] // STRIDE, 0, MAP_SIZE[0] - 1)
    return (row * MAP_SIZE[1] + column).astype(np.int64)
