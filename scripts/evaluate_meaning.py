"""Does the memory find what it was told when somebody asks in other words?

Ways to look things up are compared on the same invented facts (`benchmarks/memory.json`): by the
words alone, by the meaning alone, and by both. "found" says whether the fact that is needed was among those
shown to the language model, "right" whether the robot then chose the right thing. An empty memory shows what
guessing is worth. The arm is not moved.

Usage: python scripts/evaluate_meaning.py --split test
       python scripts/evaluate_meaning.py --only-find      # without the language model, in seconds
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from find_clear_fetch.assistant.brain import Brain, Qwen
from find_clear_fetch.assistant.meaning import Meaning
from find_clear_fetch.assistant.memory import Memory
from find_clear_fetch.learning.pattern import KINDS, counts

PATTERNS = {kind: counts(kind) for kind in KINDS}
START = datetime(2026, 12, 1, 9, 0)
ASKED = datetime(2026, 12, 18, 18, 0)  # a Friday


def filled(told: list[str], meaning: Meaning | None, **options) -> Memory:
    memory = Memory(meaning=meaning, **options)
    for k, fact in enumerate(told):
        memory.told(START + timedelta(hours=5 * k), fact)
    return memory


def is_right(asked: dict, action: str, pattern: str, say: str) -> bool:
    if not asked["action"]:  # nobody told it, so it has to say so or ask
        return action in ("answer", "ask")
    if asked["action"] == "arrange":
        return action == "arrange" and pattern == asked["want"]
    return action == "answer" and asked["want"] in say.lower()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--split", default="dev", help="dev, test, corrections dev or corrections test")
    p.add_argument("--only-find", action="store_true", help="do not ask the language model")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    questions = json.loads(Path("benchmarks/memory.json").read_text())[args.split]
    told, meaning, model = questions["told"], Meaning(), None if args.only_find else Qwen()
    ways = {
        "empty memory": Memory(),
        "words": filled(told, None),
        "meaning": filled(told, meaning, words=False, later=False),
        "words and meaning": filled(told, meaning, later=False),
        "and what was said later": filled(told, meaning),
    }
    report = {}
    for way, memory in ways.items():
        rows, share = [], defaultdict(lambda: defaultdict(list))
        for asked in questions["asked"]:
            facts = [e.text.removeprefix("The user said: ") for e in memory.facts(asked["request"])]
            row = dict(kind=asked["kind"], request=asked["request"], facts=facts)
            if asked["fact"] is not None:
                row["found"] = told[asked["fact"]] in facts
            if model:
                d = Brain(model, [], memory, clock=lambda: ASKED, patterns=PATTERNS).decide(
                    asked["request"], []
                )
                row |= dict(right=is_right(asked, d.action, d.pattern, d.say), action=d.action)
                row |= dict(pattern=d.pattern, say=d.say, searches=len(d.searches))
            rows.append(row)
            for what in ("found", "right"):
                if what in row:
                    share[what][asked["kind"]].append(row[what])
                    share[what]["all"].append(row[what])
        told_by = {w: {k: f"{sum(v)}/{len(v)}" for k, v in s.items()} for w, s in share.items()}
        report[way] = dict(summary=told_by, rows=rows)
        print(way, told_by, flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
