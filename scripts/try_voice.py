"""Read a few wishes aloud and see what the robot hears and what it would do. The arm stays still.

Usage: python scripts/try_voice.py

Nothing you say is kept, only the text that was understood.
"""

import json
import re
from pathlib import Path

from find_clear_fetch.assistant.brain import Brain, Qwen
from find_clear_fetch.assistant.memory import Memory
from find_clear_fetch.assistant.voice import LISTEN_RATE, Voice
from find_clear_fetch.learning.pattern import KINDS, counts

WISHES = [
    ("Could you lay out a heart for me with twelve snacks, please?", "heart", 12),
    ("Make a circle with eight snacks.", "circle", 8),
    ("Please arrange the chocolates into a smile.", "smile", None),
    ("I want a triangle.", "triangle", None),
    ("Can you make a square with twelve snacks?", "square", 12),
]
OUT = Path("results/try_voice.json")
QUIET = 0.003  # loudness below which the microphone heard nothing
SHORTEST = 0.5  # seconds


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def main() -> None:
    print("Loading the models, about half a minute ...")
    voice = Voice()
    brain = Brain(Qwen(), [], Memory(), patterns={kind: counts(kind) for kind in KINDS})
    rows = []
    for number, (wish, pattern, count) in enumerate(WISHES, 1):
        print(f"\n{number} of {len(WISHES)}. Please read aloud:\n\n    {wish}\n")
        sound = voice.record()
        loudness = float((sound**2).mean() ** 0.5) if len(sound) else 0.0
        if len(sound) < SHORTEST * LISTEN_RATE or loudness < QUIET:
            print(f"I heard almost nothing (loudness {loudness:.4f}). Is the microphone allowed?")
            rows.append({"wish": wish, "heard": "", "right": False, "loudness": loudness})
            continue
        heard = voice.transcribe(sound)
        decision = brain.decide(heard, [])
        right = decision.pattern == pattern and count in (None, decision.count)
        rows.append({"wish": wish, "heard": heard, "right": right, "loudness": loudness})
        print(f"I heard:  {heard}")
        print(f"I would:  {f'lay out a {decision.pattern} of {decision.count}' if right else decision}")
        print("Every word right." if words(heard) == words(wish) else "Not every word is the same.")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"\nUnderstood {sum(r['right'] for r in rows)} of {len(rows)}. finished")


if __name__ == "__main__":
    main()
