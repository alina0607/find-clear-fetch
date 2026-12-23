"""Ask the simulated robot for things, typed or spoken. Everything runs on this computer.

Usage: python scripts/talk.py            # type, read
       python scripts/talk.py --voice    # speak, listen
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

    desk = SimDesk(random_desk(args.seed).placements(), args.seed, tell=lambda text: print("   ...", text))
    memory = Memory(args.memory or ":memory:")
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
