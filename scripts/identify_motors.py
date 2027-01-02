"""Fit the simulated motors to recordings of the real arm, and test them on others.

    .venv/bin/python scripts/identify_motors.py fit       # about a minute; writes models/motors.json
    .venv/bin/python scripts/identify_motors.py report    # writes results/motors.json and docs/motors.md
    .venv/bin/python scripts/identify_motors.py check     # fails if an error is above its limit; runs in CI

`--data` takes another folder, such as one made by `scripts/record_motors.py`. Its parameters and report are
then written into that folder.
"""

import argparse
import json
from pathlib import Path

from find_clear_fetch.identify.report import draw, write
from find_clear_fetch.identify.study import DataSet, fit_all, judge, too_bad

USUAL = Path("benchmarks/motors")


def save(path: Path, what: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(what, indent=1) + "\n")
    print("Written:", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=("fit", "report", "check"))
    parser.add_argument("--data", type=Path, default=USUAL)
    parser.add_argument("--refits", type=int, default=12, help="fits to redrawn recordings, for the spread")
    args = parser.parse_args()
    usual, folder = args.data == USUAL, args.data
    parameters = Path("models/motors.json") if usual else folder / "parameters.json"
    numbers = Path("results/motors.json") if usual else folder / "results.json"
    text = Path("docs/motors.md") if usual else folder / "report.md"
    if args.what == "fit":
        save(parameters, fit_all(folder, args.refits))
        return
    found, data = json.loads(parameters.read_text()), DataSet.read(folder)
    result = judge(data, found)
    if args.what == "report":
        save(numbers, result)
        draw(data, found, result, text.with_suffix(".png"))
        text.write_text(write(result, found, text.with_suffix(".png").name))
        print("Written:", text)
        return
    for model in ("goal", "in use", "fitted"):
        m = result["models"][model]
        print(f"{model:8s} {m['mae_deg']['value']:.3f} degrees, {m['tip_median_mm']['value']:.2f} mm")
    wrong = too_bad(result, json.loads((folder / "limits.json").read_text()))
    if wrong:
        raise SystemExit("Worse than allowed:\n" + "\n".join(wrong))
    print("All errors are within their limits.")


if __name__ == "__main__":
    main()
