"""Turn the joint records of earlier runs into the data set for `identify_motors.py`.

    .venv/bin/python scripts/pack_motor_logs.py results/runs

Only angles and times are taken, no pictures. Which correction a run was made with follows from when it was
made. The runs with the newest correction are the test: they were made after the simulated motors were fixed,
and nothing may be fitted to them.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from find_clear_fetch.identify.data import write_run

OUT = Path("benchmarks/motors")
RUNS = {
    "compare-d": ("fit", "simple, 7 degrees"),
    "compare-e": ("fit", "simple, 7 degrees"),
    "compare-g": ("fit", "simple, 7 degrees"),
    "compare-h": ("fit", "simple, 7 degrees"),
    "compare-final": ("fit", "simple, 7 degrees"),
    "compare-fixed": ("fit", "simple, 10 degrees"),
    "compare-new": ("test", "expects delay"),
    "compare-new2": ("test", "expects delay"),
    "choices-1": ("test", "expects delay"),
    "nets-1": ("test", "expects delay"),
    "choices-2": ("test", "expects delay"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("runs", type=Path)
    runs, about = parser.parse_args().runs, []
    for name, (split, controller) in RUNS.items():
        rows = [json.loads(line) for line in (runs / name / "joints.jsonl").read_text().splitlines()]
        time = np.array([r["time"] for r in rows])
        goal, real = (np.radians([r[k] for r in rows]) for k in ("commanded", "measured"))
        write_run(OUT / f"{name}.csv", time - time[0], goal=goal, real=real)
        about.append({"name": name, "split": split, "controller": controller})
        print(f"{name}: {len(rows)} records")
    (OUT / "manifest.json").write_text(json.dumps({"runs": about}, indent=1) + "\n")


if __name__ == "__main__":
    main()
