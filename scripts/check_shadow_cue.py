"""Does the network guess from shadows? Compare it on the same fully hidden scenes with and without them.

Usage: python scripts/check_shadow_cue.py --scenes 500
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from find_clear_fetch.learning.policy import Learned
from find_clear_fetch.learning.render import TableRenderer
from find_clear_fetch.search.clutter import FOUND_AT, random_clutter, visible_share
from find_clear_fetch.search.policies import View


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=500)
    parser.add_argument("--first-seed", type=int, default=3000)
    args = parser.parse_args()
    renderer = TableRenderer()
    right = {"shadows": [], "no shadows": []}
    traceless = []
    for seed in range(args.first_seed, args.first_seed + args.scenes):
        clutter = random_clutter(seed, strict=True)
        n = len(clutter.cups)
        policy = Learned(clutter.cups)
        for name, flag in (("shadows", 1), ("no shadows", 0)):
            renderer.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = flag
            image, empty = (
                renderer.render(clutter.cups, t, np.random.default_rng(seed)) for t in (clutter.target, None)
            )
            present = np.ones(n, bool)
            present[policy.choose(View(tuple(range(n)), 0.0, image))] = False
            right[name].append(visible_share(clutter, present) >= FOUND_AT)
        # Without shadows, is the picture identical with and without the target?
        traceless.append(np.abs(image.astype(int) - empty).max() <= 3)
    traceless = np.array(traceless)
    report = {f"first try, {k}": round(float(np.mean(v)), 3) for k, v in right.items()}
    report["scenes with no trace at all"] = int(traceless.sum())
    report["first try, no trace at all"] = round(float(np.array(right["no shadows"])[traceless].mean()), 3)
    print(report)
    Path("results/shadow_cue.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
