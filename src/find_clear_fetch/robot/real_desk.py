"""The physical desk behind the helper's `Desk` interface."""

import json
import signal
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from find_clear_fetch.agent import BOX_SIZES, FetchAgent, planning_model
from find_clear_fetch.learning.policy import Learned
from find_clear_fetch.perception.align import knocked
from find_clear_fetch.perception.pose import Seen, is_upright, locate
from find_clear_fetch.perception.table_camera import Frame, Lens, TableCamera
from find_clear_fetch.sim.arm import REST, Arm
from find_clear_fetch.sim.scene import OBJECTS

from . import Robot, RobotFault
from .so101 import SLOW, So101Robot

SETUP = Path("data/arm/desk.json")
BOTTLE_FITS, BOTTLE_HIGH = 0.88, 1.55  # least fit and height, in widths, of a bottle that stands
NARROW = 0.060  # metres; bottles are narrower than this, cups are wider
_bottle = OBJECTS["bottle"].size
SIZES = BOX_SIZES | {"bottle": (_bottle[0] / 2, _bottle[2])}  # what `locate` should expect on this desk
FOLDED = np.array([np.pi, 0.7, 0.7, 0.9, np.pi])  # radians each joint may differ from the resting pose
AT_HOME = 0.05  # radians
HOMEWARD = 1.0  # radians per second, before the pace slows it down


@dataclass(frozen=True)
class Setup:
    """What `scripts/calibrate_desk.py` found out about this desk."""

    lens: Lens
    offset: np.ndarray
    camera: int  # number of the camera
    reference: np.ndarray | None = None  # what the camera saw during the calibration

    def save(self, path: Path = SETUP) -> None:
        raw = {"lens": self.lens.as_dict(), "offset": self.offset.tolist(), "camera": self.camera}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(raw, indent=1) + "\n")
        if self.reference is not None:
            cv2.imwrite(str(path.with_suffix(".png")), self.reference)

    @classmethod
    def load(cls, path: Path = SETUP) -> "Setup":
        if not path.exists():
            raise SystemExit(f"{path} is missing; run scripts/calibrate_desk.py first")
        raw = json.loads(path.read_text())
        reference = cv2.imread(str(path.with_suffix(".png")))
        return cls(Lens.from_dict(raw["lens"]), np.array(raw["offset"]), raw["camera"], reference)

    def lens_now(self, picture: np.ndarray, tell: Callable[[str], None] = print) -> Lens:
        """The lens, corrected if somebody has knocked the camera since the calibration."""
        if self.reference is None:
            raise SystemExit("The picture of the calibration is missing; run scripts/calibrate_desk.py first")
        lens = knocked(self.lens, self.reference, picture)
        if lens is None:
            raise SystemExit("The camera has moved too far; run scripts/calibrate_desk.py again")
        spot = np.array([[0.25, 0.0, 0.0]])
        size = picture.shape[:2]
        distance = np.linalg.norm(lens.project(spot, *size) - self.lens.project(spot, *size))
        tell(f"The camera moved by {distance:.0f} pixels since the calibration; this is corrected.")
        return lens


def is_folded(joints: np.ndarray) -> bool:
    """Close enough to the resting pose to unfold from it without sweeping over the table."""
    return bool((np.abs(joints - REST) < FOLDED).all())


def allowed(what: str) -> bool:
    """Ask the person at the keyboard. Anything but "yes" means no."""
    return input(f"{what} Is the space around it free, and are you next to it? Type yes: ").strip() == "yes"


@contextmanager
def held_arm(port: str, offset: np.ndarray, pace: float = SLOW, alone: bool = False) -> Iterator[So101Robot]:
    """Switch the motors on, and never switch them off while the arm could fall.

    Normally somebody stands next to it, says yes, and supports it at the end. With `alone` nobody is asked,
    and the arm lies down by itself, where it lay before.
    """
    if not alone and not allowed("The motors will be switched on now."):
        raise SystemExit("Nothing was switched on.")
    robot = So101Robot.connect(port, offset, pace)
    lying, stopped = robot.joints(), False
    try:
        yield robot
    except KeyboardInterrupt:
        print("\nStopped.")
        stopped = True
    except RobotFault as e:
        print("Stopped:", e)
    finally:
        if alone:
            lie_down_alone(robot, lying, stopped)
        else:
            wait_for_support()
        robot.release()


def wait_for_support() -> None:
    while True:
        try:
            input("Support the arm with your hand, then press Enter to switch the motors off. ")
            return
        except KeyboardInterrupt:
            continue
        except EOFError:  # nobody can answer, so keep holding and leave the choice to the power plug
            print("Support the arm and unplug its power.")
            raise SystemExit(1) from None


def lie_down_alone(robot: So101Robot, lying: np.ndarray, stopped: bool, wait=signal.pause) -> None:
    """Return to `lying`. After a stop or a fault the arm holds still until Ctrl-C lets it try again."""
    while True:
        try:
            if stopped:
                print("The arm holds still. Ctrl-C makes it lie down.", flush=True)
                try:
                    wait()
                except KeyboardInterrupt:
                    pass
            lie_down(robot, lying)
            return
        except KeyboardInterrupt:
            stopped = True
        except RobotFault as e:
            print("It could not lie down:", e)
            stopped = True


def lie_down(robot: So101Robot, lying: np.ndarray) -> None:
    """Fold up where the arm is, turn to the front, and lie down where it lay without power before."""
    robot.accept()
    if np.abs(robot.joints() - lying).max() < AT_HOME:
        return
    arm, here = Arm(robot, planning_model()), robot.commanded
    for goal in (np.array([here[0], *REST[1:4], here[4]]), REST, lying):
        arm.move_joints(goal, HOMEWARD)
    arm.step(0.5)


def stands(thing: Seen) -> bool:
    """A bottle's cap is wider than its body, so even a standing one is no perfect cylinder.

    Its shape settles it: standing it looks over twice as high as wide, lying at most 1.4 times.
    """
    if thing.label != "bottle":
        return is_upright(thing)
    return thing.fit > BOTTLE_FITS and thing.size[2] > BOTTLE_HIGH * thing.size[0]


class BySize:
    """The table camera, with round things named by their width: the detector mixes up bottles and cups."""

    def __init__(self, camera: TableCamera):
        self.camera, self.believed = camera, camera.believed

    def look(self) -> Frame:
        frame = self.camera.look()
        places = locate(self.believed, frame.masks, SIZES)
        if len(places) != len(frame.masks):
            return frame  # some outline was too small to measure
        names = [
            ("bottle" if place.size[0] < NARROW else "cup") if label in ("bottle", "cup") else label
            for (label, _), place in zip(frame.masks, places, strict=True)
        ]
        return replace(frame, masks=[(n, m) for n, (_, m) in zip(names, frame.masks, strict=True)])


class RealDesk:
    def __init__(
        self,
        robot: Robot,
        camera: TableCamera,
        allow: Callable[[str], bool],
        tell: Callable[[str], None] | None = None,
    ):
        """`allow` asks the person next to the arm. Nothing moves unless it returns True."""
        if not is_folded(robot.joints()):
            raise RobotFault("the arm is not folded up; please fold it by hand first")
        self.robot, self.camera, self.allow, self.tell = robot, BySize(camera), allow, tell
        self.arm = Arm(robot, planning_model())

    def look(self) -> list[tuple[str, float, float]]:
        return [(s.label, s.x, s.y) for s in find(self.camera)]

    def fetch(self, thing: str, remembered: tuple[float, float] | None = None) -> tuple[bool, str]:
        if thing not in SIZES:
            return False, f"I have not learned how to hold a {thing}"
        if not self.allow(f"The arm will move now to fetch the {thing}."):
            return False, "I was not allowed to move"
        agent = FetchAgent(
            self.arm,
            self.camera,
            Learned,
            target=thing,
            tell=self.tell,
            remembered=remembered,
            sizes=SIZES,
            is_upright=stands,
        )
        report = agent.run()
        return report.ok, report.reason


def find(camera: TableCamera):
    seen = locate(camera.believed, camera.look().masks, SIZES)
    return [s for s in seen if s.label != "cup" or stands(s)]
