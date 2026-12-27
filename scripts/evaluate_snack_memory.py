"""Speech, memory and language model together: does "Nora's favourite pattern" become the pattern she likes?

Every sentence is spoken by a synthetic voice, transcribed, and understood. What the robot is told goes into
its memory; for a wish it looks up the facts that fit. The same wishes are also tried with an empty memory.
The arm is not moved: only the pattern and the number of snacks it would lay out are compared.

Usage: python scripts/evaluate_snack_memory.py
"""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

from find_clear_fetch.assistant.brain import Brain, Qwen
from find_clear_fetch.assistant.helper import Helper
from find_clear_fetch.assistant.meaning import Meaning
from find_clear_fetch.assistant.memory import Memory
from find_clear_fetch.assistant.voice import LISTEN_RATE, SPEAK_RATE, Voice, resample
from find_clear_fetch.learning.pattern import KINDS, counts

PATTERNS = {kind: counts(kind) for kind in KINDS}
START = datetime(2026, 12, 20, 9, 0)
# The people are invented. Some facts have nothing to do with patterns, and one is corrected later.
TOLD = [
    "Please remember that Nora loves circles.",
    "Please remember that I drink tea in the morning.",
    "Remember that Leo's favorite shape is a triangle.",
    "Please remember that Emma likes hearts made of ten snacks.",
    "Remember that the blue cup belongs to Leo.",
    "Please remember that Grandma always wants a smile.",
    "Remember that the kids like squares.",
    "Please remember that Emma is allergic to nuts.",
    "Remember that Nora does not like circles anymore, she prefers smiles now.",
]
# wish, accepted actions, pattern, number of snacks (0: any)
WISHES = [
    ("Nora is coming over. Please lay out the pattern she likes.", ("arrange",), "smile", 0),
    ("Leo is here. Could you make his favorite shape with the snacks?", ("arrange",), "triangle", 0),
    ("Arrange the snacks the way Emma likes them.", ("arrange",), "heart", 10),
    ("Grandma is visiting. Lay out what she always wants.", ("arrange",), "smile", 0),
    ("Please make the shape that the kids like.", ("arrange",), "square", 0),
    ("Make Leo's favorite shape, but with nine snacks.", ("arrange",), "triangle", 9),
    ("Surprise Emma with the snacks.", ("arrange",), "heart", 0),
    ("Something for Nora, please.", ("arrange",), "smile", 0),
    ("Lay out the pattern that Ben likes.", ("ask", "answer"), "", 0),  # nobody told it
    ("Make a square, please.", ("arrange",), "square", 0),  # needs no memory
]


class Table:
    """Stands for the arm and notes what it was asked for."""

    def look(self) -> list:
        return []

    def fetch(self, thing: str, remembered=None) -> tuple[bool, str]:
        return False, "I only lay out snacks"

    def arrange(self, pattern: str, count: int) -> tuple[bool, str]:
        return True, "Done."


def tell(model: Qwen, sentences: list[str]) -> Memory:
    """A memory of what the robot was told, five hours apart."""
    memory = Memory(meaning=Meaning())
    for k, sentence in enumerate(sentences):
        brain = Brain(model, [], memory, clock=lambda k=k: START + timedelta(hours=5 * k), patterns=PATTERNS)
        Helper(brain, memory, Table(), lambda text: None, brain.clock).hear(sentence)
    return memory


def ask(model: Qwen, memory: Memory, wish: tuple, sentence: str) -> dict:
    """What the robot would do with a wish, and whether that is right."""
    text, actions, pattern, count = wish
    brain = Brain(model, [], memory, clock=lambda: START + timedelta(days=3), patterns=PATTERNS)
    decision = brain.decide(sentence, [])
    right = decision.action in actions and decision.pattern == pattern
    right = right and (not count or decision.count == count)
    row = dict(wish=text, heard=sentence, facts=[e.text for e in memory.facts(sentence)], right=right)
    return row | dict(action=decision.action, pattern=decision.pattern, count=decision.count)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results/snack_memory.json"))
    args = p.parse_args()
    voice, model, rows = Voice(), Qwen(), []

    def heard(text: str) -> str:
        return voice.transcribe(resample(voice.synthesize(text), SPEAK_RATE, LISTEN_RATE))

    told, wishes = [heard(t) for t in TOLD], [heard(w[0]) for w in WISHES]
    for name, memory in (("with memory", tell(model, told)), ("empty memory", Memory())):
        some = [ask(model, memory, wish, text) for wish, text in zip(WISHES, wishes, strict=True)]
        rows += [dict(memory=name == "with memory") | row for row in some]
        for row in some:
            print("ok   " if row["right"] else "WRONG", row["heard"], "->", row["action"], row["pattern"])
        print(name, sum(r["right"] for r in some), "of", len(some))
    report = dict(told=list(zip(TOLD, told, strict=True)), wishes=rows)
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
