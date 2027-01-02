"""The comparison of simulated and real motors: replay, fit, metrics and the recordings it is made with."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from find_clear_fetch.identify import motions
from find_clear_fetch.identify.data import Run, read_runs, windows, write_run
from find_clear_fetch.identify.fit import fit, loss
from find_clear_fetch.identify.metrics import Draws, Errors
from find_clear_fetch.identify.replay import AS_SENT, CONTROLLERS, Batch, Body, Corrections, Parameters
from find_clear_fetch.identify.study import too_bad
from find_clear_fetch.robot.correction import Correction

RECORDINGS = Path("benchmarks/motors")
STEP = 0.02


@pytest.fixture(scope="module")
def body() -> Body:
    return Body()


def made_up(seconds: float = 60.5, **about) -> Run:
    """A recording of an arm that follows at once. Its weight pulls differently all the time."""
    t = np.arange(0, seconds, STEP)
    waves = [
        np.clip(1.6 * np.sin(2 * np.pi * h * t + k), -1, 1)
        for k, h in enumerate((0.11, 0.17, 0.23, 0.31, 0.41))
    ]
    goal = np.array([0, -0.9, 0.2, 0.6, 0]) + 0.35 * np.column_stack(waves)
    about = {"name": "made up", "split": "fit", "controller": AS_SENT, "period": STEP} | about
    return Run(time=t, goal=goal, real=goal.copy(), sent=goal.copy(), **about)


def moved_by(p: Parameters, body: Body, pose: str, **about) -> Run:
    """The movements of `scripts/record_motors.py`, made by motors that behave as `p` says."""
    goal = np.concatenate([g for _, g in motions.alone(motions.POSES[pose], STEP)])
    about = {"name": pose, "split": "fit", "controller": AS_SENT, "period": STEP} | about
    run = Run(time=STEP * np.arange(len(goal)), goal=goal, real=goal, sent=goal, **about)
    path = Batch(list(windows(run)), body)._replay(p, None)
    real = np.concatenate(list(path.swapaxes(0, 1))).astype(float)
    n = len(real)
    return replace(run, time=run.time[:n], goal=goal[:n], real=real, sent=goal[:n])


TRUE = Parameters(
    slack=np.radians([1.0, 2.5, 1.5, 0.6, 0.5]),
    delay=np.array([0.05, 0.06, 0.04, 0.07, 0.05]),
    rate=np.array([12.0, 15, 20, 18, 14]),
    weight=np.radians([0.3, 2.0, -1.5, 0.8, -0.2]),
    yields=np.radians([0, 8.0, 6.0, 5.0, 0]),
)


# --- replay ---------------------------------------------------------------------------------------


def test_many_corrections_at_once_do_what_the_arm_does():
    """If this fails because `Correction` was changed: new recordings need a new entry in CONTROLLERS."""
    step, rng = 0.02 / 0.6, np.random.default_rng(0)
    at, hang = rng.normal(size=(1, 5)), np.radians(rng.normal(0, 3, (1, 5)))
    one, many = Correction(at[0], step, hang[0]), Corrections(["expects delay"], at, step, hang)
    goal = at[0]
    for _ in range(200):
        goal = goal + rng.normal(0, 0.02, 5)
        measured = goal + rng.normal(0, 0.1, 5)
        one.update(goal, measured)
        many.update(goal[None], measured[None])
        np.testing.assert_allclose(many.value[0], one.value, atol=1e-12)


def test_several_versions_can_be_replayed_together(body):
    runs = [made_up(controller=c, name=c) for c in CONTROLLERS]
    each = [w for r in runs for w in windows(r)]
    together = Batch(each, body).predict(TRUE)
    apart = np.concatenate([Batch(list(windows(r)), body).predict(TRUE) for r in runs])
    np.testing.assert_allclose(together, apart, atol=1e-6)


def test_trying_many_parameters_gives_the_same_as_one(body):
    batch = Batch(list(windows(made_up())), body)
    usual = Parameters.in_use()
    both = Parameters(*(np.stack([getattr(TRUE, k), getattr(usual, k)]) for k in vars(TRUE)))
    for k, p in enumerate((TRUE, usual)):
        np.testing.assert_allclose(batch.predict(both)[:, k], batch.predict(p), atol=1e-6)


def test_twice_the_gain_halves_the_sag(body):
    still, hangs = made_up(31), []
    here = still.goal[0] + 2e-4 * (still.time[:, None] // 10 % 2)  # all but still, or it counts as a break
    loose = Parameters(np.zeros(5), TRUE.delay, TRUE.rate, TRUE.weight, TRUE.yields)
    for gain in (16, 32):
        batch = Batch(list(windows(replace(still, goal=here, sent=here, gain=gain))), body)
        hangs.append((batch.predict(loose) - batch.asked)[-1])
    np.testing.assert_allclose(hangs[0], 2 * hangs[1], atol=1e-3)


def test_a_payload_pulls_as_much_as_lifting_it_takes(body):
    """Torque is how the height energy changes with the joint."""
    pose, at, kg, little = np.array([0.3, -0.6, 0.2, 0.5, 0.4]), (0.01, 0.02, -0.06), 0.1, 1e-5

    def energy(q):
        body.fingertip(q[None])  # moves the model there
        return kg * 9.81 * body._point(at)[2]

    slopes = [(energy(pose + d) - energy(pose - d)) / (2 * little) for d in little * np.eye(5)]
    extra = body.torque(pose[None], kg, at) - body.torque(pose[None])
    np.testing.assert_allclose(extra[0], slopes, atol=1e-4)


# --- fit ------------------------------------------------------------------------------------------


def test_the_fit_finds_motors_that_are_known(body):
    """The movements to be recorded show everything that is asked for, even slack and delay apart."""
    moved = [moved_by(TRUE, body, pose) for pose in motions.POSES]
    fitted = fit(Batch([w for r in moved for w in windows(r)], body))
    np.testing.assert_allclose(np.degrees(fitted.slack), np.degrees(TRUE.slack), atol=0.05)
    np.testing.assert_allclose(fitted.delay, TRUE.delay, atol=0.005)
    np.testing.assert_allclose(fitted.rate, TRUE.rate, rtol=0.1)
    stiffer = moved_by(TRUE, body, "stretched", split="test", gain=24)
    assert np.degrees(loss(Batch(list(windows(stiffer)), body), fitted)).max() < 0.05


def test_a_part_can_be_left_out(body):
    found = fit(Batch(list(windows(made_up())), body), leave_out=("weight", "yields"), rounds=2)
    assert not found.weight.any() and not found.yields.any()


# --- recordings -----------------------------------------------------------------------------------


def test_breaks_and_gaps_are_left_out():
    run = made_up(151)
    run.goal[1600:2400] = run.goal[1600]  # 32 to 48 seconds
    late = run.time.copy()
    late[3200:] += 2  # 64 seconds
    starts = [w.time[0] for w in windows(replace(run, time=late))]
    np.testing.assert_allclose(starts, [0, 90, 120], atol=STEP)


def test_what_is_written_can_be_read_again(tmp_path):
    run = made_up(2)
    write_run(tmp_path / "a.csv", run.time, goal=run.goal, real=run.real, sent=run.sent)
    about = {"name": "a", "split": "test", "controller": AS_SENT, "gain": 12, "payload": 0.05}
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [about]}))
    (again,) = read_runs(tmp_path)
    assert (again.gain, again.payload, again.split) == (12, 0.05, "test")
    np.testing.assert_allclose(again.sent, run.sent, atol=np.radians(0.006))


def test_nothing_is_fitted_to_the_test_recordings():
    runs = read_runs(RECORDINGS)
    parts = {s: [r for r in runs if r.split == s] for s in ("fit", "test")}
    assert parts["fit"] and parts["test"] and len(parts["fit"]) + len(parts["test"]) == len(runs)
    assert not {r.name for r in parts["fit"]} & {r.name for r in parts["test"]}
    # The test asks for more than new movements: its correction was not in any recording of the fit.
    assert not {r.controller for r in parts["fit"]} & {r.controller for r in parts["test"]}


# --- metrics --------------------------------------------------------------------------------------


def test_errors_are_measured_right(body):
    batch = Batch([w for n in "abc" for w in windows(made_up(name=n))], body)
    none = Errors.of(batch, batch.real).summary()
    assert none["mae_deg"] == 0 and none["tip_p90_mm"] == 0
    off = Errors.of(batch, batch.real + np.radians([1, 0, 0, 0, 0])).summary()
    np.testing.assert_allclose(off["joint_mae_deg"], [1, 0, 0, 0, 0], atol=1e-9)
    assert off["mae_deg"] == pytest.approx(0.2)
    assert off["rmse_percent_of_span"] == pytest.approx(100 / np.degrees(np.ptp(batch.real[:, 0])) / 5)


def test_the_interval_is_wider_when_runs_differ(body):
    batch = Batch([w for n in "abcdef" for w in windows(made_up(name=n))], body)
    which = batch.window // 2  # every run has two windows
    alike, unlike = batch.real + 0.01, batch.real + 0.01 * (which[:, None] % 3)
    draws = Draws(batch, 200)
    a, b = (draws.judge(Errors.of(batch, p))["mae_deg"] for p in (alike, unlike))
    assert a["high"] - a["low"] < 1e-3 < b["high"] - b["low"]
    assert b["low"] <= b["value"] <= b["high"]
    half = draws.less(Errors.of(batch, batch.real + 0.005), Errors.of(batch, alike))
    assert half["value"] == pytest.approx(50, abs=0.1)


def test_a_worse_result_is_reported():
    result = {"models": {"fitted": {"mae_deg": {"value": 0.4}}}}
    assert too_bad(result, {"fitted": {"mae_deg": 0.5}}) == []
    (message,) = too_bad(result, {"fitted": {"mae_deg": 0.3}})
    assert "fitted" in message and "0.400" in message
