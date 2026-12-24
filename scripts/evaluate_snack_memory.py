"""Speech, memory and language model together: does "Nora's favourite pattern" become the pattern she likes?

Every sentence is spoken by a synthetic voice, transcribed, and understood. What the robot is told goes into its
memory; for a wish it looks up the facts that fit. The same wishes are also tried with an empty memory. The arm is
not moved: only the pattern and the number of snacks it would lay out are compared.

Usage: python scripts/evaluate_snack_memory.py
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

from find_clear_fetch.assistant.brain import Brain, Qwen
from find_clear_fetch.assistant.helper import Helper
from find_clear_fetch.assistant.memory import Memory
from find_clear_fetch.assistant.voice import LISTEN_RATE, SPEAK_RATE, Voice, resample
from find_clear_fetch.learning.pattern import KINDS, counts

OUT = Path("results/snack_memory.json")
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


def main() -> None:
    voice, model, patterns = Voice(), Qwen(), {kind: counts(kind) for kind in KINDS}

    def heard(text: str) -> str:
        return voice.transcribe(resample(voice.synthesize(text), SPEAK_RATE, LISTEN_RATE))

    told, wishes = [heard(t) for t in TOLD], [heard(w[0]) for w in WISHES]
    rows = []
    for remembers in (True, False):
        memory, now = Memory(), datetime(2026, 12, 20, 9, 0)
        if remembers:
            for k, sentence in enumerate(told):
                clock = lambda at=now + timedelta(hours=5 * k): at  # noqa: E731
                brain = Brain(model, [], memory, clock=clock, patterns=patterns)
                Helper(brain, memory, Table(), lambda text: None, clock).hear(sentence)
            print("Remembered:", *(e.text for e in memory.recent(20)), sep="\n  ")
        for (wish, actions, pattern, count), sentence in zip(WISHES, wishes, strict=True):
            brain = Brain(model, [], memory, clock=lambda: now + timedelta(days=3), patterns=patterns)
            decision = brain.decide(sentence, [])
            right = decision.action in actions and decision.pattern == pattern
            right = right and (not count or decision.count == count)
            facts = [e.text for e in memory.facts(sentence)]
            row = dict(memory=remembers, wish=wish, heard=sentence, facts=facts, right=right)
            rows.append(row | dict(action=decision.action, pattern=decision.pattern, count=decision.count))
            got = f"{decision.action} {decision.pattern} {decision.count or ''}"
            print("ok   " if right else "WRONG", "memory" if remembers else "empty ", sentence, "->", got)
    for remembers in (True, False):
        some = [r["right"] for r in rows if r["memory"] == remembers]
        print("with memory" if remembers else "without memory", sum(some), "of", len(some))
    OUT.write_text(json.dumps(dict(told=list(zip(TOLD, told, strict=True)), wishes=rows), indent=1) + "\n")


if __name__ == "__main__":
    main()
