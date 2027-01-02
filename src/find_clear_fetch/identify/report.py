"""The results as a page that can be read without knowing the code."""

from pathlib import Path

import numpy as np

from find_clear_fetch.robot import JOINTS

from .data import LENGTH, WARM_UP
from .replay import Parameters
from .study import PARTS, DataSet

NAMES = {"goal": "Arm is where it was told to be", "in use": "Motors the simulation trains with"}
NAMES |= {"fitted": "**Motors fitted here**"}
SHORT = {"goal": "no motor model", "in use": "motors in use", "fitted": "fitted motors"}
COLOURS = {"goal": "#f47230", "in use": "#00b894", "fitted": "#257de0"}
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"


def sure(number: dict, digits: int = 2) -> str:
    return f"{number['value']:.{digits}f} ({number['low']:.{digits}f}-{number['high']:.{digits}f})"


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines) + "\n"


def write(result: dict, found: dict, picture: str) -> str:
    models, data = result["models"], result["data"]
    better = result["fitted_is_better_percent"]
    keys = ("mae_deg", "rmse_deg", "rmse_percent_of_span", "tip_median_mm", "tip_p90_mm")
    parts = [
        "# How far the simulated motors are from the real ones\n",
        "Written by `scripts/identify_motors.py report`; do not edit by hand.\n",
        f"Only the goals of a recording go in. The model predicts where every joint was for {LENGTH:.0f} "
        f"seconds, and this is compared with what the real motors measured. The first {WARM_UP:.0f} seconds "
        "of each window are not judged. In brackets: 95% intervals from a bootstrap over runs and windows.\n",
        table(
            ["", "Runs", "Windows", "Minutes judged", "Records"],
            [
                [name, len(d["runs"]), d["windows"], d["minutes_judged"], d["records"]]
                for name, d in (("Fitted to", data["fit"]), ("**Tested on**", data["test"]))
            ],
        ),
        "## Result on the test recordings\n",
        table(
            ["Model", "Joints, mean error", "RMSE", "RMSE, % of span", "Fingertips, median", "90% below"],
            [
                [
                    NAMES[m],
                    f"{sure(models[m][keys[0]])}°",
                    f"{sure(models[m][keys[1]])}°",
                    f"{sure(models[m][keys[2]])}%",
                    f"{sure(models[m][keys[3]], 1)} mm",
                    f"{sure(models[m][keys[4]], 1)} mm",
                ]
                for m in NAMES
            ],
        ),
        f"The fitted motors have a {sure(better['goal'], 0)}% smaller mean error than no motor model, and "
        f"{sure(better['in use'], 0)}% smaller than the motors in use.\n",
        "The span of a joint is the distance between its two outermost angles in the test recordings. A "
        "percentage of it looks small even without any model, so the degrees say more.\n",
        f"![Errors over time and per joint]({picture})\n",
        "## Joint by joint\n",
        table(
            ["Joint", "Span", "No motor model", "Motors in use", "Fitted", "95% of errors below", "Bias"],
            [
                [
                    name.replace("_", " "),
                    f"{result['span_deg'][j]:.0f}°",
                    *(f"{_joint(models[m]['joint_mae_deg'], j)}°" for m in ("goal", "in use", "fitted")),
                    f"{models['fitted']['joint_p95_deg']['value'][j]:.2f}°",
                    f"{models['fitted']['joint_bias_deg']['value'][j]:+.2f}°",
                ]
                for j, name in enumerate(JOINTS)
            ],
        ),
        "## Group by group\n",
        table(
            ["Recordings", *(f"{SHORT[m]}, degrees" for m in NAMES), *(f"{SHORT[m]}, mm" for m in NAMES)],
            [
                [name, *(f"{g[m][k]:.2f}" for k in ("mae_deg", "tip_median_mm") for m in NAMES)]
                for name, g in result["groups"].items()
            ],
        ),
        "## Which part of the model matters\n",
        "Each row is a model without that part, fitted again.\n",
        table(
            ["Without", "Joints, mean error", "Fingertips, median"],
            [["nothing", *_row(models["fitted"])], *([p, *_row(models[f"without {p}"])] for p in PARTS)],
        ),
    ]
    if "told_apart" in result:
        parts += _corrections(result)
    return "\n".join([*parts, *_parameters(found)])


def _row(model: dict) -> list[str]:
    return [f"{sure(model['mae_deg'], 3)}°", f"{sure(model['tip_median_mm'], 2)} mm"]


def _joint(number: dict, j: int) -> str:
    return sure({k: v[j] for k, v in number.items()})


def _corrections(result: dict) -> list[str]:
    names = list(result["wrong_correction"])
    return [
        "## Does the simulation notice a change of the controller?\n",
        "The program around the motors corrects their sag, and this correction was changed twice. Here the "
        "test recordings are replayed with each version. Only the last one was really running.\n",
        table(
            ["Replayed with", "Joints, mean error"],
            [[n, f"{sure(result['wrong_correction'][n])}°"] for n in names],
        ),
        "And the other way round: for each window, the version that explains it best. The windows with the "
        "two simple versions were also used for the fit; those of the last version were not.\n",
        table(
            ["Really running", *(f"Guessed: {n}" for n in names)],
            [[true, *(row[n] for n in names)] for true, row in result["told_apart"].items()],
        ),
    ]


def _parameters(found: dict) -> list[str]:
    fitted = Parameters.from_dict(found["fitted"])
    again = [Parameters.from_dict(r) for r in found["refits"]]
    units = {"slack": ("slack, degrees", np.degrees, 2), "delay": ("delay, ms", lambda v: 1000 * v, 0)}
    units |= {"rate": ("rate, 1/s", lambda v: v, 0), "weight": ("constant sag, degrees", np.degrees, 2)}
    units |= {"yields": ("sag, degrees per Nm", np.degrees, 1)}
    rows = []
    for j, name in enumerate(JOINTS):
        row = [name.replace("_", " ")]
        for key, (_, turn, digits) in units.items():
            drawn = [turn(getattr(p, key)[j]) for p in again]
            value = turn(getattr(fitted, key)[j])
            row.append(f"{value:.{digits}f} ({min(drawn):.{digits}f} to {max(drawn):.{digits}f})")
        rows.append(row)
    return [
        "## The fitted parameters\n",
        f"In brackets: lowest and highest value in {len(again)} fits to redrawn recordings. A wide range "
        "means that the recordings cannot settle this number. The delay counts from sending a goal until the "
        "motor begins to follow.\n",
        table(["Joint", *(u[0] for u in units.values())], rows),
    ]


def draw(data: DataSet, found: dict, result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batch, joint = data.test, JOINTS.index("shoulder_lift")
    predicted = np.degrees(batch.predict(Parameters.from_dict(found["fitted"])) - batch.asked)[:, joint]
    real = np.degrees(batch.real - batch.asked)[:, joint]
    # A usual window, not the nicest: the one whose error is the median.
    off = np.bincount(batch.window, np.abs(predicted - real)) / np.bincount(batch.window)
    here = batch.window == np.argsort(off)[len(off) // 2]
    seconds = batch.when[here] * batch.step

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=(1.35, 1), layout="constrained")
    left.axhline(0, color=QUIET, lw=1)
    left.plot(seconds, real[here], color=INK, lw=2, label="real arm")
    left.plot(seconds, predicted[here], color=COLOURS["fitted"], lw=2, label="predicted from the goals alone")
    left.set_title("How far the shoulder is from its goal, in a window of median error", loc="left")
    left.set_xlabel("seconds")
    left.set_ylabel("degrees")
    left.legend(frameon=False, loc="best")

    place = np.arange(len(JOINTS))
    for k, m in enumerate(SHORT):
        n = {a: np.array(b) for a, b in result["models"][m]["joint_mae_deg"].items()}
        at, bars = place + (k - 1) * 0.27, (n["value"] - n["low"], n["high"] - n["value"])
        right.bar(at, n["value"], 0.24, color=COLOURS[m], label=SHORT[m])
        right.errorbar(at, n["value"], bars, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    right.set_xticks(place, [j.replace("_", "\n") for j in JOINTS])
    right.set_title("Mean error per joint, with 95% intervals", loc="left")
    right.set_ylabel("degrees")
    right.legend(frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=QUIET, length=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
