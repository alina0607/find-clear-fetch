"""Ask the robot for things, typed or spoken. Everything runs on this computer.

Usage: python scripts/talk.py            # type, read
       python scripts/talk.py --voice    # speak, listen
       .venv-robot/bin/python scripts/talk.py --port /dev/cu.usbmodem...    # with the physical arm
"""

import argparse
from pathlib import Path

from find_clear_fetch.assistant.brain import Brain, Qwen
from find_clear_fetch.assistant.helper import Helper
from find_clear_fetch.assistant.memory import Memory
from find_clear_fetch.sim.desk import THINGS, random_desk
from find_clear_fetch.sim.sim_desk import SimDesk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--voice", action="store_true")
    parser.add_argument("--port", help="use the physical arm; needs scripts/calibrate_desk.py first")
    parser.add_argument("--seed", type=int, default=0, help="which desk")
    parser.add_argument(
        "--memory", type=Path, help="file to keep the memory in; forgotten at the end without"
    )
    args = parser.parse_args()

    voice = None
    if args.voice:
        from find_clear_fetch.assistant.voice import Voice

        voice = Voice()

    def say(text: str) -> None:
        print("Robot:", text)
        if voice:
            voice.say(text)

    def tell(text: str) -> None:
        print("   ...", text)

    if not args.port:
        desk = SimDesk(random_desk(args.seed).placements(), args.seed, tell=tell)
        talk(desk, args.memory, voice, say)
        return
    from find_clear_fetch.perception.table_camera import Detector, TableCamera, Webcam
    from find_clear_fetch.robot.real_desk import RealDesk, Setup, allowed, held_arm

    setup = Setup.load()
    camera = TableCamera(Webcam(setup.camera), Detector(), setup.lens)
    with held_arm(args.port, setup.offset) as robot:
        talk(RealDesk(robot, camera, allowed, tell), args.memory, voice, say)


def talk(desk, memory_file: Path | None, voice, say) -> None:
    memory = Memory(memory_file or ":memory:")
    helper = Helper(Brain(Qwen(), list(THINGS), memory), memory, desk, say)
    print("On the desk:", ", ".join(name for name, _, _ in helper.look()), "\nSay goodbye to stop.")
    while True:
        try:
            request = voice.transcribe(voice.record()) if voice else input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if voice:
            print("You:", request)
        if request.lower().strip(" .!") in ("goodbye", "bye"):
            break
        if request:
            helper.hear(request)


if __name__ == "__main__":
    main()
