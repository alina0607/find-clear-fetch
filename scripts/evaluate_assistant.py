"""Does the robot understand requests, and does searching its memory help it answer?

Two parts: fixed requests that need no memory (`benchmarks/requests.json`), and questions about two invented
weeks on the desk, asked with no memory, with the latest 20 entries in the prompt, and with memory search.

Usage: python scripts/evaluate_assistant.py --split test --weeks 15
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from find_clear_fetch.assistant.brain import Brain, Qwen
from find_clear_fetch.assistant.meaning import Meaning
from find_clear_fetch.assistant.quiz import NOW, THINGS, correct, invent

FIRST_SEED = {"dev": 0, "test": 1000}
DESK = [
    ("banana", "left side of the desk, close to the user"),
    ("remote", "middle of the desk, close to the user"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--weeks", type=int, default=15, help="number of invented fortnights")
    parser.add_argument("--part", choices=("requests", "memory", "both"), default="both")
    parser.add_argument("--meaning", action="store_true", help="look facts up by their meaning, too")
    args = parser.parse_args()
    model, things, meaning = Qwen(), list(THINGS), Meaning() if args.meaning else None
    out = Path(f"results/assistant_{args.split}{'_meaning' if meaning else ''}.json")
    report = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}

    if args.part != "memory":
        rows, started = [], time.time()
        requests = json.loads(Path("benchmarks/requests.json").read_text(encoding="utf-8"))[args.split]
        for text, expected, thing in requests:
            d = Brain(model, things, clock=lambda: NOW).decide(text, DESK)
            wanted = {"decline": ("answer", "ask")}.get(expected, (expected,))
            ok = d.action in wanted and d.thing == thing
            rows.append(
                {
                    "request": text,
                    "expected": expected,
                    "ok": ok,
                    "got": f"{d.action} {d.thing}",
                    "say": d.say,
                }
            )
        seconds = (time.time() - started) / len(rows)
        by_kind = _share(rows, "expected")
        report["requests"] = {"by_kind": by_kind, "seconds_each": round(seconds, 1), "rows": rows}
        print("requests", by_kind, f"{seconds:.1f} s each")
        for r in rows:
            if not r["ok"]:
                print("  wrong:", r)

    if args.part != "requests":
        report["memory"] = {}
        for name in ("no memory", "latest 20 entries", "memory search"):
            rows, started = [], time.time()
            for seed in range(FIRST_SEED[args.split], FIRST_SEED[args.split] + args.weeks):
                memory, visible, questions = invent(seed, args.split, meaning)
                for q in questions:
                    use = None if name == "no memory" else memory
                    shown = 20 if name == "latest 20 entries" else 0
                    d = Brain(model, things, use, shown, clock=lambda: NOW).decide(q.text, visible)
                    ok = correct(q, d.action, d.thing, d.say)
                    truth = q.spot or q.day or q.thing
                    rows.append(
                        {"seed": seed, "kind": q.kind, "question": q.text, "truth": truth, "ok": ok,
                         "got": f"{d.action} {d.thing}", "say": d.say, "searches": len(d.searches)}
                    )  # fmt: skip
            seconds = (time.time() - started) / len(rows)
            by_kind = _share(rows, "kind")
            report["memory"][name] = {"by_kind": by_kind, "seconds_each": round(seconds, 1), "rows": rows}
            print(name, by_kind, f"{seconds:.1f} s each", flush=True)
            if name == "memory search":
                for r in rows:
                    if not r["ok"]:
                        print("  wrong:", r)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _share(rows: list[dict], key: str) -> dict[str, str]:
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r["ok"])
        groups["all"].append(r["ok"])
    return {k: f"{sum(v)}/{len(v)}" for k, v in groups.items()}


if __name__ == "__main__":
    main()
