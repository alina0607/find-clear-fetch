"""Does the language model turn wishes about snacks into the right pattern and number?

Usage: python scripts/evaluate_wishes.py
"""

import argparse
import json
from pathlib import Path

from find_clear_fetch.assistant.brain import Brain, Qwen
from find_clear_fetch.learning.pattern import KINDS, counts

# request, accepted actions, accepted patterns, number of snacks (0: the usual one)
WISHES = [
    ("Please make a heart out of the snacks.", ("arrange",), ("heart",), 0),
    ("Lay out a circle with ten snacks.", ("arrange",), ("circle",), 10),
    ("Can you put the snacks into a square?", ("arrange",), ("square",), 0),
    ("I'd like a triangle made of nine pieces.", ("arrange",), ("triangle",), 9),
    ("It is our wedding anniversary. Surprise us with the snacks!", ("arrange",), ("heart",), 0),
    ("I feel sad today. Make something that smiles at me.", ("arrange",), ("smile",), 0),
    ("Draw a dragon with the snacks.", ("answer", "ask"), (), 0),
    ("How many patterns do you know?", ("answer",), (), 0),
    ("Make a heart with fourteen snacks.", ("arrange",), ("heart",), 14),
    ("What is the capital of France?", ("answer",), (), 0),
    ("Bring me the snacks in the shape of a ring, sixteen of them.", ("arrange",), ("circle",), 16),
    ("Don't move anything, I am still eating.", ("answer", "ask", "remember"), (), 0),
    ("Could you do the snacks as a loop, with eight?", ("arrange",), ("circle",), 8),
    ("I love my husband. Show him with the sweets.", ("arrange",), ("heart",), 0),
    ("A box shape, please.", ("arrange",), ("square",), 0),
    ("Arrange the snacks like the roof of a house, only the three sides.", ("arrange",), ("triangle",), 0),
    ("Make a happy face.", ("arrange",), ("smile",), 0),
    ("Write my name with the snacks.", ("answer", "ask"), (), 0),
    ("Can you do a heart with fifty snacks?", ("answer", "ask"), (), 0),
    ("Make something nice.", ("arrange", "ask"), KINDS, 0),
    # Written after the last change to the instructions, and tried once:
    ("Put the candies in an O.", ("arrange",), ("circle",), 0),
    ("Something with four equal sides and twelve snacks.", ("arrange",), ("square",), 12),
    ("Make a pyramid seen from the front.", ("arrange",), ("triangle",), 0),
    ("Do that yellow emoji everybody uses.", ("arrange", "ask"), ("smile",), 0),
    ("Valentine's Day is coming. Lay out the snacks to match.", ("arrange",), ("heart",), 0),
    ("Lay out a snowflake.", ("answer", "ask"), (), 0),
    ("Spell HELLO with the snacks.", ("answer", "ask"), (), 0),
    ("A wheel out of nine snacks, please.", ("arrange",), ("circle",), 9),
    ("Which shapes can you make?", ("answer",), (), 0),
    ("A cat, please!", ("answer", "ask"), (), 0),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/wishes.json"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--step", type=int, default=1, help="with --start: only every so many-th wish")
    a = p.parse_args()
    model, patterns, rows = Qwen(), {kind: counts(kind) for kind in KINDS}, []
    for request, actions, kinds, count in WISHES[a.start :: a.step]:
        decision = Brain(model, [], patterns=patterns).decide(request, [])
        right = decision.action in actions
        if decision.action == "arrange":
            right = right and decision.pattern in kinds and (not count or decision.count == count)
        rows.append({"request": request, "right": right, **vars(decision)})
        got = f"{decision.action} {decision.pattern} {decision.count or ''}"
        print("ok   " if right else "WRONG", request, "->", got, "|", decision.say, flush=True)
    print(f"{sum(r['right'] for r in rows)} of {len(rows)} right")
    a.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
