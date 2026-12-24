"""Let the learned picking skill try thousands of simulated grasps, and learn from them which ones work.

.venv/bin/python scripts/train_grasp_score.py collect --attempts 12000
.venv/bin/python scripts/train_grasp_score.py train
.venv/bin/python scripts/train_grasp_score.py compare     # choosing by score against choosing by rule
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import torch

from find_clear_fetch.learning.grasp_score import SCORER, GraspScore, describe, fit
from find_clear_fetch.learning.pick_env import GAP, TOOL, PickEnv
from find_clear_fetch.learning.pick_net import Learned
from find_clear_fetch.robot.snack_hand import AROUND, MIN_CHANCE, ROOM, under_fingers
from find_clear_fetch.sim.arm import REST, SHOULDER_X, Unreachable

DATA = Path("data/grasps.npz")
SKILL = Path("models/pick_net.pt")
WORKERS = 5
SEEN = 0.0015  # metres, error of the places in the overview picture
FIRST_TEST = 50_000  # seeds from here on are for comparing only
LEANS = np.radians([0, 15, 30, 45])


def start_worker() -> None:
    torch.set_num_threads(1)
    mujoco.set_mju_user_warning(lambda text: None)


def attempt(env: PickEnv, skill, seen: np.ndarray) -> dict:
    done, info = False, {}
    while not done:
        seen, _, done, info = env.step(skill(seen))
    return info


def collect(first: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    env, skill, grasps, worked = PickEnv(), Learned.load(SKILL), [], []
    for seed in range(first, first + count):
        env.rng = np.random.default_rng(seed)
        seen = env.reset()
        spots = env.start[: env.count, :2] + env.rng.normal(0, SEEN, (env.count, 2))
        grasps.append(describe(spots, env.radius[: env.count], env.target, (env.yaw, env.lean, env.wrist)))
        worked.append(attempt(env, skill, seen)["success"])
    return np.array(grasps), np.array(worked)


def ways_above(env: PickEnv, spot: np.ndarray) -> list[tuple[float, float, float]]:
    """(heading, lean, wrist) of the hand above a snack, for each heading the arm can take there."""
    found = []
    for yaw in AROUND[::2]:
        for lean in LEANS:
            try:
                q = env.arm.solve([*spot, 0.045], yaw, TOOL[0], lean)
            except Unreachable:
                continue
            if abs(q[4]) < 2.4:
                found.append((yaw, lean, q[4]))
            break
    return found


def fingers_fit(spots, radii, target: int, yaw: float) -> bool:
    points = under_fingers(yaw, spots[target], GAP, GAP / 2)
    others = np.delete(np.arange(len(spots)), target)
    far = np.linalg.norm(points[:, None] - spots[others][None], axis=-1) - radii[others]
    return not (far < 0.001).any()


def by_rule(env: PickEnv):
    """The closest snack that has room, with the hand leaning and twisting as little as possible."""

    def choose(spots, radii):
        env.robot.reset(REST, 0.0)
        gaps = np.linalg.norm(spots[:, None] - spots[None], axis=-1) + np.eye(len(spots))
        for i in np.argsort(np.hypot(spots[:, 0] - SHOULDER_X, spots[:, 1])):
            if gaps[i].min() <= ROOM:
                continue
            ways = [w for w in ways_above(env, spots[i]) if fingers_fit(spots, radii, i, w[0])]
            if ways:
                return i, min(ways, key=lambda w: 2 * w[1] + abs(w[2]) / 6)[0]
        return None

    return choose


def by_score(env: PickEnv, net: GraspScore):
    """The grasp with the best score among those where the fingers do not come down on a snack."""

    def choose(spots, radii):
        env.robot.reset(REST, 0.0)
        seen = spots + np.random.default_rng(int(1e6 * abs(spots[0, 0]))).normal(0, SEEN, spots.shape)
        grasps = [(i, w) for i in range(len(spots)) for w in ways_above(env, spots[i])]
        grasps = [g for g in grasps if fingers_fit(spots, radii, g[0], g[1][0])]
        chances = net.chances([describe(seen, radii, *g) for g in grasps])
        if not len(chances) or chances.max() < MIN_CHANCE:
            return None
        target, way = grasps[int(chances.argmax())]
        return target, way[0]

    return choose


def compare(way: str, first: int, count: int) -> list[tuple]:
    """(whether a grasp was found, success, broken, distance from the shoulder) in each scene."""
    env, skill, results = PickEnv(), Learned.load(SKILL), []
    choose = by_rule(env) if way == "rule" else by_score(env, GraspScore.load())
    for seed in range(first, first + count):
        found = []

        def aim(spots, radii, found=found):
            found.append(choose(spots, radii))
            return found[-1] or (0, 0.0)

        env.aim, env.rng = aim, np.random.default_rng(seed)
        seen = env.reset()
        if found[-1] is None:
            results.append((False, False, False, 0.0))
            continue
        spot = env.start[env.target, :2]
        info = attempt(env, skill, seen)
        reach = float(np.hypot(spot[0] - SHOULDER_X, spot[1]))
        results.append((True, info["success"], info.get("broken", False), reach))
    return results


def in_parts(job, first: int, count: int, *before) -> list:
    """Run `job(*before, first seed, number)` in several processes."""
    size = 25
    starts = range(first, first + count, size)
    with ProcessPoolExecutor(WORKERS, initializer=start_worker) as pool:
        jobs = [pool.submit(job, *before, s, min(size, first + count - s)) for s in starts]
        return [j.result() for j in jobs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["collect", "train", "compare"])
    parser.add_argument("--attempts", type=int, default=12_000)
    parser.add_argument("--first", type=int, default=100_000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.step == "collect":
        parts = in_parts(collect, args.first, args.attempts)
        grasps, worked = (np.concatenate(p) for p in zip(*parts, strict=True))
        np.savez_compressed(DATA, grasps=grasps, worked=worked)
        print(f"{len(worked)} attempts, {worked.mean():.1%} worked")
    elif args.step == "train":
        data = np.load(DATA)
        net, loss = fit(data["grasps"], data["worked"])
        share = data["worked"].mean()
        guess = -(share * np.log(share) + (1 - share) * np.log(1 - share))
        torch.save(net.state_dict(), SCORER)
        print(f"loss on held-back attempts {loss:.3f}; always guessing the average gives {guess:.3f}")
    else:
        results = {}
        for way in ("rule", "score"):
            r = np.array(sum(in_parts(compare, FIRST_TEST, args.attempts, way), []), float)
            tried = r[:, 0] > 0
            results[way] = dict(
                scenes=len(r), tried=int(tried.sum()), held=int(r[:, 1].sum()), broken=int(r[:, 2].sum())
            )
            print(way, results[way], f"mean reach {100 * r[tried, 3].mean():.1f} cm")
        if args.out:
            args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
