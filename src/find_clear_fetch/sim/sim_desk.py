"""The simulated desk behind the helper's `Desk` interface."""

import mujoco

from find_clear_fetch.agent import BOX_SIZES, FetchAgent, planning_model
from find_clear_fetch.learning.policy import Learned
from find_clear_fetch.perception.pose import FALLEN_BELOW, locate
from find_clear_fetch.robot.sim import SimRobot

from .arm import GRIPPER_CLOSED, REST, Arm
from .camera import SimCamera
from .scene import Placement, build_model


class SimDesk:
    def __init__(self, placements: dict[str, Placement], seed: int = 0, make_recorder=None, tell=None):
        self.model = build_model(placements)
        self.data = mujoco.MjData(self.model)
        self.camera = SimCamera(self.model, self.data, {n: p.kind for n, p in placements.items()}, seed)
        self.robot = SimRobot(self.model, self.data, make_recorder(self) if make_recorder else None)
        self.robot.reset(REST, GRIPPER_CLOSED)
        self.arm = Arm(self.robot, planning_model())
        self.tell = tell
        self.arm.step(0.3)

    def put(self, name: str, x: float, y: float) -> None:
        """Somebody moves an object while the arm rests."""
        a = self.model.joint(name).qposadr[0]
        self.data.qpos[a : a + 2] = x, y
        mujoco.mj_forward(self.model, self.data)

    def look(self) -> list[tuple[str, float, float]]:
        seen = locate(self.camera.believed, self.camera.look().masks, BOX_SIZES)
        return [(s.label, s.x, s.y) for s in seen if s.label != "cup" or s.fit >= FALLEN_BELOW]

    def fetch(self, thing: str, remembered: tuple[float, float] | None) -> tuple[bool, str]:
        agent = FetchAgent(
            self.arm, self.camera, Learned, target=thing, tell=self.tell, remembered=remembered
        )
        report = agent.run()
        return report.ok, report.reason
