"""First look at the physical arm: reads the motors and never moves them.

Shows for each motor whether it answers, its angle, supply voltage and temperature. Turn the joints by hand
while it runs and watch the numbers change. It writes nothing to the motors, so it is safe before calibration.

Usage: .venv-robot/bin/python scripts/check_arm.py            # finds the port itself
       .venv-robot/bin/python scripts/check_arm.py --seconds 60
"""

import argparse
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lerobot.motors.motors_bus import SerialMotorsBus

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")  # ids 1 to 6
STEPS_PER_TURN = 4096
HOT = 55  # degrees Celsius
NOISE = 25  # steps; a joint counts as turned beyond this


def find_port() -> str:
    from serial.tools import list_ports

    ports = [p.device for p in list_ports.comports() if p.vid is not None]
    if not ports:
        raise SystemExit("No arm found. Is the USB cable plugged in, and is it a data cable?")
    if len(ports) > 1:
        raise SystemExit(f"Several devices found: {ports}. Plug in one arm, or choose with --port.")
    return ports[0].replace("/dev/tty.", "/dev/cu.")


def open_bus(port: str) -> "SerialMotorsBus":
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.motors_bus import SerialMotorsBus

    motors = {n: Motor(i, "sts3215", MotorNormMode.DEGREES) for i, n in enumerate(MOTORS, 1)}
    bus = SerialMotorsBus(port, motors)
    bus.connect(handshake=False)  # so that one silent motor does not hide the others
    return bus


def read(bus: "SerialMotorsBus", register: str, name: str) -> int | None:
    try:
        return int(bus.read(register, name, normalize=False))
    except (ConnectionError, RuntimeError, OSError):
        return None


def report(bus: "SerialMotorsBus") -> list[str]:
    """Names of the motors that answer, after printing the state of all of them."""
    alive = []
    print(f"{'motor':14s} {'angle':>7s} {'volts':>6s} {'temp':>5s}")
    for name in MOTORS:
        position = read(bus, "Present_Position", name)
        if position is None:
            print(f"{name:14s} no answer")
            continue
        alive.append(name)
        volts, warm = read(bus, "Present_Voltage", name), read(bus, "Present_Temperature", name)
        angle = position / STEPS_PER_TURN * 360
        print(
            f"{name:14s} {angle:6.0f}° {'?' if volts is None else f'{volts / 10:.1f}':>6s}"
            f" {'?' if warm is None else warm:>4}°{'  HOT, unplug it' if warm and warm > HOT else ''}"
        )
    return alive


def watch(bus: "SerialMotorsBus", names: list[str], seconds: float) -> dict[str, int]:
    """How far each joint was turned by hand, in steps."""
    low, high = {}, {}
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for name in names:
            position = read(bus, "Present_Position", name)
            if position is not None:
                low[name] = min(low.get(name, position), position)
                high[name] = max(high.get(name, position), position)
        turned = [n for n in low if high[n] - low[n] > NOISE]
        print(f"\rTurned so far: {', '.join(turned) or 'nothing yet'}   ", end="", flush=True)
        time.sleep(0.05)
    print()
    return {n: high[n] - low[n] for n in low}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--port")
    parser.add_argument("--seconds", type=float, default=30, help="how long to watch the joints")
    args = parser.parse_args()
    port = args.port or find_port()
    print("Port:", port)
    bus = open_bus(port)
    try:
        alive = report(bus)
        if not alive:
            raise SystemExit("No motor answers. Is the power supply plugged in and switched on?")
        print("\nNow turn every joint gently by hand, one after the other.")
        turned = watch(bus, alive, args.seconds)
    finally:
        bus.disconnect(disable_torque=False)
    still = [n for n in alive if turned.get(n, 0) <= NOISE]
    silent = [n for n in MOTORS if n not in alive]
    print("No answer:", ", ".join(silent) or "none")
    print("Not turned:", ", ".join(still) or "none")
    if not silent and not still:
        print("All six motors answer and report their movement.")


if __name__ == "__main__":
    main()
