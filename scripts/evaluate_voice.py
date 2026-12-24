"""Can the robot hear requests correctly? Say the test requests with a synthetic voice, add noise, transcribe.

A synthetic voice is easier to understand than people are. This checks the pipeline, not real-world accuracy.

Usage: python scripts/evaluate_voice.py
"""

import json
import re
import time
from pathlib import Path

import numpy as np

from find_clear_fetch.assistant.voice import LISTEN_RATE, SPEAK_RATE, Voice, resample


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def word_errors(truth: list[str], heard: list[str]) -> int:
    """Edit distance between two word lists."""
    row = list(range(len(heard) + 1))
    for i, a in enumerate(truth, 1):
        last, row[0] = row[0], i
        for j, b in enumerate(heard, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (a != b))
    return row[-1]


def main() -> None:
    requests = [
        r[0] for r in json.loads(Path("benchmarks/requests.json").read_text(encoding="utf-8"))["test"]
    ]
    voice, rng, report = Voice(), np.random.default_rng(0), {}
    spoken = [resample(voice.synthesize(r), SPEAK_RATE, LISTEN_RATE) for r in requests]
    for snr in (None, 10, 0):
        errors = total = 0
        started, wrong = time.time(), []
        for text, audio in zip(requests, spoken, strict=True):
            if snr is not None:
                power = (audio**2).mean() / 10 ** (snr / 10)
                audio = audio + rng.normal(0, np.sqrt(power), len(audio)).astype(np.float32)
            heard = voice.transcribe(audio)
            e = word_errors(words(text), words(heard))
            errors, total = errors + e, total + len(words(text))
            if e:
                wrong.append([text, heard])
        name = "clean" if snr is None else f"noise at {snr} dB"
        report[name] = {
            "word_error_rate": round(errors / total, 3),
            "requests_heard_exactly": f"{len(requests) - len(wrong)}/{len(requests)}",
            "seconds_each": round((time.time() - started) / len(requests), 2),
            "wrong": wrong,
        }
        print(name, report[name])
    Path("results/voice.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
