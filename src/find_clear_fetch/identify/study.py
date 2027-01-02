"""The whole comparison: simple and fitted models on recordings that nothing was fitted to."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import Run, read_runs, windows
from .fit import fit
from .metrics import Draws, Errors, told_apart
from .replay import AS_SENT, CONTROLLERS, Batch, Body, Parameters

PARTS = {  # what a fitted model can do without, and how the report calls it
    "delay": ("delay",),
    "slack": ("slack",),
    "sag": ("weight", "yields"),
    "rate": ("rate",),
}


@dataclass
class DataSet:
    runs: list[Run]
    fit: Batch
    test: Batch

    @classmethod
    def read(cls, folder: Path) -> "DataSet":
        runs, body = read_runs(folder), Body()
        parts = {s: [w for r in runs if r.split == s for w in windows(r)] for s in ("fit", "test")}
        for split, found in parts.items():
            if not found:
                raise SystemExit(f"{folder} has no usable windows to {split}")
        return cls(runs, Batch(parts["fit"], body), Batch(parts["test"], body))


def _job(job: tuple[Path, int, tuple[str, ...], bool]) -> dict:
    """One fit in a process of its own. With `redraw` on a random choice of the recordings."""
    folder, seed, leave_out, redraw = job
    batch, weights = DataSet.read(folder).fit, None
    if redraw:
        rng, runs = np.random.default_rng(seed), {}
        for i, w in enumerate(batch.windows):
            runs.setdefault(w.run.name, []).append(i)
        names, weights = list(runs), np.zeros(len(batch.windows))
        for name in rng.choice(names, len(names)):
            np.add.at(weights, rng.choice(runs[name], len(runs[name])), 1)
    return fit(batch, seed, leave_out, weights).as_dict()


def fit_all(folder: Path, refits: int, workers: int = 6) -> dict:
    """The fitted parameters, the same with one part missing each, and fits to redrawn recordings."""
    jobs = [(folder, 0, (), False)]
    jobs += [(folder, 0, names, False) for names in PARTS.values()]
    jobs += [(folder, 1 + k, (), True) for k in range(refits)]
    with ProcessPoolExecutor(workers) as pool:
        found = list(pool.map(_job, jobs))
    return {
        "fitted": found[0],
        "without": dict(zip(PARTS, found[1 : 1 + len(PARTS)], strict=True)),
        "refits": found[1 + len(PARTS) :],
    }


def judge(data: DataSet, found: dict) -> dict:
    """Every number of the report, as plain JSON."""
    test, fitted = data.test, Parameters.from_dict(found["fitted"])
    models = {"goal": test.asked, "in use": test.predict(Parameters.in_use()), "fitted": test.predict(fitted)}
    models |= {f"without {k}": test.predict(Parameters.from_dict(p)) for k, p in found["without"].items()}
    errors, draws = {k: Errors.of(test, v) for k, v in models.items()}, Draws(test)
    out = {
        "data": _describe(data),
        "span_deg": np.round(errors["goal"].span, 1).tolist(),
        "models": {k: draws.judge(e) for k, e in errors.items()},
        "fitted_is_better_percent": {
            than: draws.less(errors["fitted"], errors[than]) for than in ("goal", "in use")
        },
        "groups": _by(test, errors, lambda run: run.group or run.name),
    }
    used = {w.run.controller for w in [*data.fit.windows, *test.windows]}
    if AS_SENT not in used:
        names = [c for c in CONTROLLERS if c in used]
        # The fitted model saw the older corrections, so their rows are no test of the motors themselves.
        out["told_apart"] = told_apart(data.fit, fitted, names) | told_apart(test, fitted, names)
        out["wrong_correction"] = {
            n: draws.judge(Errors.of(test, test.predict(fitted, n)))["mae_deg"] for n in names
        }
    return out


def _describe(data: DataSet) -> dict:
    return {
        split: {
            "runs": sorted({w.run.name for w in batch.windows}),
            "windows": len(batch.windows),
            "minutes_judged": round(sum(np.ptp(w.time[w.judged]) for w in batch.windows) / 60, 1),
            "records": len(batch.real),
        }
        for split, batch in (("fit", data.fit), ("test", data.test))
    }


def _by(batch: Batch, errors: dict[str, Errors], group) -> dict[str, dict]:
    of = np.array([group(w.run) for w in batch.windows])[batch.window]
    keys = ("mae_deg", "tip_median_mm")
    return {
        str(name): {
            model: {k: round(float(errors[model].summary(of == name)[k]), 3) for k in keys}
            for model in ("goal", "in use", "fitted")
        }
        for name in dict.fromkeys(of)
    }


def too_bad(result: dict, limits: dict) -> list[str]:
    """What is worse than allowed. `limits` gives the highest value per model and number."""
    return [
        f"{model}: {key} is {value:.3f}, allowed are {most:.3f}"
        for model, numbers in limits.items()
        for key, most in numbers.items()
        if (value := result["models"][model][key]["value"]) > most
    ]
