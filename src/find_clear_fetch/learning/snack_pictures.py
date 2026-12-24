"""Training pictures for the snack detector: real snacks, cut out and pasted onto real pictures of the table.

The idea is "Cut, Paste and Learn" (Dwibedi et al., ICCV 2017). Single snacks are easy to cut out of the hand
camera's pictures. Pasted together at random they give what is hard to label by hand: heaps of touching and
overlapping snacks with an exact outline for each. Colours, light, size and sharpness vary far more than on
the real table, so that the detector does not depend on one kind of snack or one lamp.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from find_clear_fetch.perception.hand_camera import HEIGHT, WIDTH, snack_mask

EDGE = 14  # pixels around a snack that are cut out with it, for its shadow
SINGLE = 250, 1300  # pixels of one snack seen from the usual height
FINGERS_END = 130  # row below which there are no fingers in the picture
SMALLEST = 60  # visible pixels a pasted snack must keep to be labelled


@dataclass(frozen=True)
class CutOut:
    picture: np.ndarray  # colours of the snack
    mask: np.ndarray  # where it is, 0 or 1
    shade: np.ndarray  # how much darker than the table it is around the snack, 0 to 1


def cut_out(picture: np.ndarray) -> list[CutOut]:
    """Every snack that lies alone and entirely inside the picture."""
    mask, found = snack_mask(picture), []
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask)
    for i, (x, y, w, h, area) in enumerate(boxes[1:], 1):
        x0, y0, x1, y1 = x - EDGE, y - EDGE, x + w + EDGE, y + h + EDGE
        if not SINGLE[0] < area < SINGLE[1] or x0 < 0 or y0 < FINGERS_END or x1 > WIDTH or y1 > HEIGHT:
            continue
        part, crop = labels[y0:y1, x0:x1], picture[y0:y1, x0:x1]
        outline = max(
            cv2.findContours((part == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
            key=len,
        )
        if (part[part != i] > 0).any() or area < 0.9 * cv2.contourArea(cv2.convexHull(outline)):
            continue  # not alone, or two snacks in one
        table = np.median(np.concatenate([crop[:3].reshape(-1, 3), crop[-3:].reshape(-1, 3)]), axis=0)
        shade = np.clip(crop.mean(-1) / table.mean(), 0.3, 1)
        found.append(CutOut(crop.copy(), (part == i).astype(np.uint8), shade.astype(np.float32)))
    return found


def cleared(picture: np.ndarray) -> np.ndarray:
    """The same table without snacks. Crumbs stay: they are what the detector must learn to leave alone."""
    hidden = cv2.dilate(snack_mask(picture), np.ones((25, 25), np.uint8))
    hidden[:FINGERS_END][fingers(picture)[:FINGERS_END] > 0] = 0
    return cv2.inpaint(picture, hidden, 5, cv2.INPAINT_TELEA)


def fingers(picture: np.ndarray) -> np.ndarray:
    """The pale grey fingers at the top of the picture."""
    grey = np.ptp(picture.astype(int), axis=-1) < 32
    mask = (grey & (picture.mean(-1) > 110)).astype(np.uint8)
    mask[FINGERS_END:] = 0
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def compose(rng: np.random.Generator, tables: list, snacks: list[CutOut]) -> tuple[np.ndarray, np.ndarray]:
    """A made-up picture and the number of the snack that each pixel shows, 0 for none."""
    table = tables[rng.integers(len(tables))]
    if rng.random() < 0.5:
        table = np.ascontiguousarray(table[:, ::-1])
    picture, owner = table.astype(np.float32), np.zeros((HEIGHT, WIDTH), np.int32)
    near = rng.random() < 0.35  # the hand is low, so everything looks larger
    size = rng.uniform(1.3, 2.6) if near else rng.uniform(0.9, 1.15)  # the overview is always from one height
    kind = Colours.random(rng)
    spots: list[np.ndarray] = []
    for number in range(1, rng.integers(1, 9 if near else 22) + 1):
        if spots and rng.random() < 0.7:  # right beside another one, touching or partly on it
            turn, reach = rng.uniform(0, 2 * np.pi), size * rng.uniform(17, 27)
            spot = spots[rng.integers(len(spots))] + reach * np.array([np.cos(turn), np.sin(turn)])
        else:
            spot = rng.uniform([0, 40], [WIDTH, HEIGHT])
        if any(np.linalg.norm(spot - s) < 15 * size for s in spots):
            continue
        spots.append(spot)
        _paste(picture, owner, number, spot, turned(rng, snacks[rng.integers(len(snacks))], size, kind))
    hand = fingers(table) > 0
    picture[hand], owner[hand] = table[hand], 0
    return _light(rng, picture), owner


@dataclass(frozen=True)
class Colours:
    """One kind of snack: how the colour of the real ones is changed."""

    turn: float  # of the hue, in degrees
    strength: float  # of the colour
    bright: float

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Colours":
        if rng.random() < 0.5:  # the chocolate, a little different
            return cls(rng.normal(0, 6), rng.uniform(0.7, 1.3), rng.uniform(0.8, 1.6))
        return cls(rng.uniform(0, 360), rng.uniform(0.2, 1.3), rng.uniform(0.7, 4.0))

    def __call__(self, picture: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0] + self.turn) % 360
        hsv[..., 1:] = np.clip(hsv[..., 1:] * [self.strength, self.bright], 0, 1)
        return 255 * cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def turned(rng: np.random.Generator, snack: CutOut, size: float, kind: Colours) -> CutOut:
    """The snack turned at random, resized and in another colour, on a square just large enough."""
    h, w = snack.mask.shape
    move = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), size * rng.uniform(0.9, 1.1))
    side = int(np.hypot(h, w) * size * 1.1) + 2
    move[:, 2] += side / 2 - np.array([w, h]) / 2

    def moved(image, border=0.0):
        return cv2.warpAffine(image, move, (side, side), flags=cv2.INTER_LINEAR, borderValue=border)

    mask = moved(snack.mask.astype(np.float32))
    return CutOut(moved(kind(snack.picture)), mask, moved(snack.shade, 1.0))


def _paste(picture: np.ndarray, owner: np.ndarray, number: int, spot, snack: CutOut) -> None:
    """Draw a snack with its shadow, over what is there already."""
    side = len(snack.mask)
    x, y = (np.asarray(spot) - side / 2).astype(int)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + side, WIDTH), min(y + side, HEIGHT)
    if x0 >= x1 or y0 >= y1:
        return
    part = np.s_[y0 - y : y1 - y, x0 - x : x1 - x]
    place, solid = np.s_[y0:y1, x0:x1], cv2.GaussianBlur(snack.mask, (3, 3), 0)[part][..., None]
    behind = picture[place] * snack.shade[part][..., None]
    picture[place] = solid * snack.picture[part] + (1 - solid) * behind
    owner[place][snack.mask[part] > 0.5] = number


def _light(rng: np.random.Generator, picture: np.ndarray) -> np.ndarray:
    """Another lamp, another exposure, a little out of focus, and noise."""
    x, y = np.meshgrid(np.linspace(-1, 1, WIDTH), np.linspace(-1, 1, HEIGHT))
    slope = 1 + rng.uniform(-0.2, 0.2) * x + rng.uniform(-0.2, 0.2) * y
    picture = picture * slope[..., None] * rng.uniform(0.6, 1.35) * rng.uniform(0.88, 1.12, 3)
    if rng.random() < 0.5:  # dark parts run together, so that no gap shows between touching snacks
        picture = 255 * np.clip(picture / 255, 0, 1) ** rng.uniform(1.0, 1.7)
    if rng.random() < 0.7:
        picture = cv2.GaussianBlur(picture, (0, 0), rng.uniform(0.5, 2.2))
    return np.clip(picture + rng.normal(0, rng.uniform(0, 6), picture.shape), 0, 255).astype(np.uint8)


def outlines(owner: np.ndarray) -> list[dict]:
    """COCO annotations of the snacks in a made-up picture, without ids."""
    found = []
    for number in np.unique(owner[owner > 0]):
        mask = (owner == number).astype(np.uint8)
        if mask.sum() < SMALLEST:
            continue
        shapes = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        shapes = [s for s in shapes if len(s) > 2]
        if shapes:
            box = [int(v) for v in cv2.boundingRect(np.concatenate(shapes))]
            polygons = [s.reshape(-1).astype(float).tolist() for s in shapes]
            found.append(dict(bbox=box, area=int(mask.sum()), segmentation=polygons, iscrowd=0))
    return found
