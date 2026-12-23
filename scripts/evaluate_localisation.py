"""How far off are positions computed from one camera picture? Simulated camera with ragged masks and an
imperfect calibration (2 mm and 0.2 degrees per axis).

Usage: python scripts/evaluate_localisation.py --scenes 200
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from find_clear_fetch.perception.pose import FALLEN_BELOW, locate
from find_clear_fetch.search.clutter import random_clutter
from find_clear_fetch.sim.camera import SimCamera
from find_clear_fetch.sim.scene import OBJECTS, Placement, build_model


def errors(seed: int) -> dict[str, list[float]]:
    """Millimetres between seen and true position. Every second table has no cups, so the mouse is in view."""
    clutter = random_clutter(seed)
    t, cups = clutter.target, clutter.cups if seed % 2 else []
    scene = {"target": Placement("mouse", t.x, t.y, t.yaw)}
    for i, c in enumerate(cups):
        scene[f"cup{i}"] = Placement("cup", c.x, c.y, size=(2 * c.radius, 2 * c.radius, c.height))
    model = build_model(scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = SimCamera(model, data, {n: "mouse" if n == "target" else "cup" for n in scene}, seed)
    seen = locate(camera.believed, camera.look().masks, {"mouse": OBJECTS["mouse"].size})
    camera.close()
    out: dict[str, list[float]] = {"mouse": [], "cup in view": [], "cup partly covered": []}
    for s in seen:
        if s.label == "mouse":
            out["mouse"].append(1000 * float(np.hypot(s.x - t.x, s.y - t.y)))
        elif s.fit >= FALLEN_BELOW:
            nearest = min(1000 * float(np.hypot(s.x - c.x, s.y - c.y)) for c in cups)
            out["cup in view" if s.visible > 0.9 else "cup partly covered"].append(nearest)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=200)
    parser.add_argument("--first-seed", type=int, default=8000)
    args = parser.parse_args()
    rows = [errors(s) for s in range(args.first_seed, args.first_seed + args.scenes)]
    report = {}
    for kind in rows[0]:
        e = np.array([x for r in rows for x in r[kind]])
        median, p90 = np.percentile(e, [50, 90]).round(1)
        report[kind] = {
            "count": len(e),
            "median_mm": float(median),
            "p90_mm": float(p90),
            "max_mm": round(float(e.max()), 1),
        }
        print(kind, report[kind])
    Path("results/localisation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
