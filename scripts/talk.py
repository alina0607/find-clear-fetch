"""Ask the robot for things, typed or spoken. Everything runs on this computer.

Usage: python scripts/talk.py            # type, read
       python scripts/talk.py --voice    # speak, listen
       python scripts/talk.py --snacks   # "Lay out a heart for me, please."
       python scripts/talk.py --snacks --copy   # "Watch me and lay the same."
       .venv-robot/bin/python scripts/talk.py --port /dev/cu.usbmodem...    # with the physical arm
"""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import count
from pathlib import Path

from find_clear_fetch.assistant.brain import Brain, Qwen
from find_clear_fetch.assistant.helper import Helper
from find_clear_fetch.assistant.meaning import Meaning
from find_clear_fetch.assistant.memory import Memory
from find_clear_fetch.learning.pattern import KINDS, PatternPlanner, counts
from find_clear_fetch.sim.desk import THINGS, random_desk
from find_clear_fetch.sim.sim_desk import SimDesk

PATTERN_NET = Path("models/pattern_net.pt")
NOISES = ("the", "a", "oh", "uh", "um", "hmm", "mm", "you", "i", "so", "and")  # heard in the noise of a room
HELLO = "Hello! I am listening. What shall I do for you?"
HELLO_SNACKS = "Hi there! I'm ready to play with some snacks. What would you like me to make?"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--voice", action="store_true")
    parser.add_argument(
        "--count", type=int, default=0, help="snacks per pattern when the user says no number"
    )
    parser.add_argument("--hands-free", action="store_true", help="with --voice: listen without any key")
    parser.add_argument("--port", help="use the physical arm; needs scripts/calibrate_desk.py first")
    parser.add_argument("--seed", type=int, default=0, help="which desk")
    parser.add_argument(
        "--memory", type=Path, help="file to keep the memory in; forgotten at the end without"
    )
    parser.add_argument("--snacks", action="store_true", help="snacks lie on the desk, to be laid out")
    parser.add_argument(
        "--copy", action="store_true", help="with --snacks: also copy what you lay beside the arm"
    )
    parser.add_argument(
        "--from-behind", action="store_true", help="patterns stand upright for a person behind the arm"
    )
    parser.add_argument("--pace", type=float, default=0.6, help="speed of the arm; 1 is the simulated one")
    parser.add_argument("--no-step-check", action="store_true", help="also carry out sudden jumps of the arm")
    parser.add_argument("--no-breaks", action="store_true", help="do not stop to let warm motors cool")
    parser.add_argument("--travel", type=float, help="radians per second in the air")
    parser.add_argument(
        "--out", type=Path, default=Path("results/runs/talk"), help="for pictures of the snacks"
    )
    parser.add_argument("--keep-off", nargs="*", default=[], help="tall things there: x,y,width,height")
    args = parser.parse_args()

    voice = talker = None
    if args.voice:
        from find_clear_fetch.assistant.narrator import Talker
        from find_clear_fetch.assistant.voice import Voice

        talker, voice = Talker(), Voice(speaks=False)
        if args.hands_free:
            voice.record = voice.listen

    def tell(text: str) -> None:
        print("   ...", text)
        if talker:
            talker.progress(text)

    if args.snacks:
        with snack_desk(args, tell) as desk:
            talk(desk, args, voice, talker, [], {kind: counts(kind) for kind in KINDS})
        return
    if not args.port:
        desk = SimDesk(random_desk(args.seed).placements(), args.seed, tell=tell)
        talk(desk, args, voice, talker)
        return
    from find_clear_fetch.perception.table_camera import Detector, TableCamera, Webcam
    from find_clear_fetch.robot.real_desk import RealDesk, Setup, allowed, held_arm

    setup = Setup.load()
    camera = TableCamera(Webcam(setup.camera), Detector(), setup.lens)
    with held_arm(args.port, setup.offset) as robot:
        talk(RealDesk(robot, camera, allowed, tell), args, voice, talker)


@contextmanager
def snack_desk(args: argparse.Namespace, tell):
    """A desk with snacks and the trained nets that pick them up and lay them out."""
    from arrange_snacks import keep, physical, simulated, trained
    from find_clear_fetch.learning.grasp_score import SCORER
    from find_clear_fetch.learning.pick_net import Learned
    from find_clear_fetch.perception.hand_camera import HandCamera
    from find_clear_fetch.perception.snack_net import WEIGHTS
    from find_clear_fetch.robot.copier import Copier
    from find_clear_fetch.robot.snack_desk import SnackDesk
    from find_clear_fetch.robot.snack_hand import SnackHand, snack_arm

    camera = HandCamera.load()
    options = argparse.Namespace(
        port=args.port,
        seed=args.seed,
        count=16,
        hand_camera=0,
        pace=args.pace,
        film_room=False,
        out=args.out,
    )
    keep_off = [tuple(map(float, thing.split(","))) for thing in args.keep_off]
    with (physical if args.port else simulated)(options, camera) as (robot, look):
        if args.port:
            robot.refuses_jumps, robot.takes_breaks = not args.no_step_check, not args.no_breaks
        nets = trained(str(WEIGHTS), str(SCORER), args.port)
        hand = SnackHand(snack_arm(robot, camera, keep_off), camera, look, tell, **nets)
        hand.speed = args.travel or hand.speed
        policy, planner = Learned.load(Path("models/pick_net.pt")), PatternPlanner.load(PATTERN_NET)
        arranger = Copier(hand, policy, planner, tell, args.from_behind)
        if args.port:
            args.out.mkdir(parents=True, exist_ok=True)
            arranger.on_change = lambda report: keep(args.out, hand, report)
        yield SnackDesk(arranger)


def talk(desk, args: argparse.Namespace, voice, talker, things=THINGS, patterns=None) -> None:
    memory = Memory(args.memory or ":memory:", Meaning())
    asks = {"ask_number": voice is not None, "usual": args.count, "copies": args.copy}
    brain = Brain(Qwen(), list(things), memory, patterns=patterns, **asks)
    say, tell = (talker.say, talker.tell) if talker else (lambda text: print("Robot:", text), None)
    helper = Helper(brain, memory, desk, say, tell=tell)
    seen = ", ".join(name for name, _, _ in helper.look()) or f"snacks for a {', '.join(patterns or {})}"
    print("On the desk:", seen, "\nSay goodbye to stop.")
    if talker:
        talker.say(HELLO_SNACKS if patterns else HELLO)
    for request in spoken(voice, talker, args.out, bool(patterns)) if voice else typed():
        if request.lower().strip(" .!") in ("goodbye", "bye"):
            break
        helper.hear(request)


def typed() -> Iterator[str]:
    while True:
        try:
            request = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if request:
            yield request


def spoken(voice, talker, keep: Path, snacks: bool) -> Iterator[str]:
    """What the user says. The sound of every request goes into the folder `keep` if there are `snacks`."""
    from find_clear_fetch.assistant.voice import meant

    for number in count(1):
        talker.finish()  # so that it does not hear itself
        try:
            request = voice.transcribe(voice.record(), keep / f"heard_{number}.wav" if snacks else None)
        except (EOFError, KeyboardInterrupt):
            return
        request = meant(request) if snacks else request
        print("You:", request)
        if request.lower().strip(" .,!?") not in ("", *NOISES):
            yield request


if __name__ == "__main__":
    main()
