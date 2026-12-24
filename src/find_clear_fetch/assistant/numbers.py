"""Numbers in what somebody says."""

import re

TEENS = "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
WORDS = f"zero one two three four five six seven eight nine ten {TEENS}"
NUMBERS = {word: str(k) for k, word in enumerate(WORDS.split())} | {"dozen": "12"}


def numbers(text: str) -> set[str]:
    """Every number in `text`, in digits. "One" only counts if it says how many."""
    text = re.sub(r"\bone\b(?!\s+(of|snack|more|left)\b)", "", text.lower())
    return {
        NUMBERS.get(word, word)
        for word in re.findall(r"\d+|[a-z]+", text)
        if word.isdigit() or word in NUMBERS
    }
