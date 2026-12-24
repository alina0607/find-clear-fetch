"""Is the calibration the arm came with right? Reads the motors and never moves them.

Turn each joint by hand from one end stop to the other. The program compares what it sees with the limits
stored in the motors, and ends once every joint has reached both of its limits. The wrist roll has no end
stops and only has to be turned a little.

`lerobot-calibrate` is avoided on purpose: it switches the motors on while connecting, and their stored
target is 0.

Usage: .venv-robot/bin/python scripts/check_range.py --port /dev/cu.usbmodem...
"""

import argparse
import time

from check_arm import MOTORS, STEPS_PER_TURN, find_port, open_bus, read

NEAR = 10  # degrees between a turned joint and its stored limit that still count as reached
NO_STOPS = "wrist_roll"


def degrees(steps: float) -> float:
    return steps / STEPS_PER_TURN * 360


def gaps(seen: tuple[int, int], limits: tuple[int, int]) -> tuple[float, float]:
    """Degrees by which each end was missed. Negative when the joint went beyond the stored limit."""
    return degrees(seen[0] - limits[0]), degrees(limits[1] - seen[1])


def judge(name: str, seen: tuple[int, int], limits: tuple[int, int]) -> str:
    if name == NO_STOPS:
        return "ok" if degrees(seen[1] - seen[0]) > 30 else "turn it"
    low, high = gaps(seen, limits)
    if min(low, high) < -NEAR:
        return "beyond the limit"
    return "ok" if max(low, high) <= NEAR else "not at both ends yet"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--port")
    parser.add_argument("--minutes", type=float, default=15)
    args = parser.parse_args()
    bus = open_bus(args.port or find_port())
    try:
        limits = {n: (read(bus, "Min_Position_Limit", n), read(bus, "Max_Position_Limit", n)) for n in MOTORS}
        if any(v is None for pair in limits.values() for v in pair):
            raise SystemExit("A motor does not answer. Run scripts/check_arm.py first.")
        seen: dict[str, tuple[int, int]] = {}
        end = time.monotonic() + args.minutes * 60
        told = {}
        while time.monotonic() < end:
            for name in MOTORS:
                position = read(bus, "Present_Position", name)
                if position is not None:
                    low, high = seen.get(name, (position, position))
                    seen[name] = (min(low, position), max(high, position))
            state = {n: judge(n, seen[n], limits[n]) for n in seen}
            for name, verdict in state.items():
                if verdict != told.get(name):
                    print(f"{name}: {verdict}", flush=True)
            told = state
            if len(state) == len(MOTORS) and all(v in ("ok", "beyond the limit") for v in state.values()):
                time.sleep(0.5)
                break
    finally:
        bus.disconnect(disable_torque=False)
    print(f"\n{'motor':14s} {'stored limits':>15s} {'turned by hand':>15s}  verdict")
    for n in MOTORS:
        a, b = ("-", "-") if n not in seen else (f"{degrees(x):.0f}" for x in seen[n])
        stored = " ".join(f"{degrees(x):7.0f}" for x in limits[n])
        print(f"{n:14s} {stored} {a:>7s} {b:>7s}  {told.get(n)}")


if __name__ == "__main__":
    main()
