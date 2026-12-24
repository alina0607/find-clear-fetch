"""Say in natural words what the robot does, while it goes on working.

The robot reports plain facts. The language model puts them into words, and code checks that the sentence
claims nothing else. All of this runs in a process of its own, so that the arm never waits for it.
"""

import multiprocessing
import queue
import re
import signal
from collections.abc import Callable

from .brain import LanguageModel, Qwen

PROMPT = """You are the voice of a small, friendly robot arm that lays out snacks on a table.
A person stands next to you and listens. You get the facts of this moment. Say them aloud as a warm, relaxed
helper would who chats while working. Nobody has asked you anything just now, so never answer or agree.
- One short sentence, at most 16 words. Two only if there are two facts.
- Say only what the facts say. Never add numbers, results, promises, places or things that are not in them.
- Keep every number that says how many snacks there are.
- Say "I" and use everyday words and contractions. No emojis, no quotation marks.
- Never repeat yourself: neither an opening nor a remark that you used before. Rather leave the remark out.
- Speak only of this moment, never of what happened earlier.
- Plain and true is better than funny."""
EXAMPLES = (  # they set the tone, which the model picks up better than a description
    (
        "I see 9 snacks in the pile. I need 5 for the square.",
        "There are nine snacks in the pile, and five go into the square.",
    ),
    ("One snack is out of place. I lay it again.", "Hmm, one snack is a bit off. Let me fix that."),
    ("I have laid 1 of 5 snacks.", "And there goes the first one, 1 of 5!"),
    ("I have laid 2 of 5 snacks.", "Two of five down. This one sits nicely."),
    ("I have laid 3 of 5 snacks.", "That makes three of five. Slowly it gets a shape."),
    ("I have laid 4 of 5 snacks.", "Four of five, only a little to go!"),
    ("I missed it. I try again.", "Oops, that one slipped away. Let me have another go."),
    (
        "First I clear the table. 6 snacks lie where I want to build.",
        "Let me tidy up first, six snacks are right where I want to build.",
    ),
    ("One snack left to clear away.", "Just one snack left to tidy up!"),
    ("The snack sticks to my fingers. I shake it off.", "Sticky little thing! Hang on, I'm shaking it off."),
    (
        "Your circle of 5 snacks is ready. It took me 90 seconds.",
        "Ta-da, your circle of five snacks is ready! That took me 90 seconds.",
    ),
)
INSTRUCTIONS = "\n".join([PROMPT, "Examples:", *(f"Facts: {fact}\nYou: {said}" for fact, said in EXAMPLES)])
TEENS = "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
WORDS = f"zero one two three four five six seven eight nine ten {TEENS}"
NUMBERS = {word: str(k) for k, word in enumerate(WORDS.split())}
DONE = r"\b(ready|done|finished|complete|completed|all set|tada|ta-da|perfect|(here|there) (it is|you go))\b"
REPLIES = r"(got it|sure|okay|ok|of course|no problem|absolutely|yes|will do|understood)\b"  # to nobody
JUDGE = """Facts: {fact}
Sentence: {sentence}
Does the sentence give the same facts, only in other words? Cheering and small remarks are fine. A different
meaning of a number, a different event, or a plan or result that the facts do not give is not.
Answer with yes or no."""
TRIES = 4  # then the plain fact is said
MOST_WORDS = 35
REMEMBERED = 12  # own sentences that the model sees, so that it does not repeat itself


class Narrator:
    def __init__(self, model: LanguageModel):
        self.model = model
        self.said: list[str] = []

    def tell(self, fact: str) -> str:
        """`fact` in the model's words, or as it is if the model claims something else."""
        before = "\n".join(f"- {s}" for s in self.said[-REMEMBERED:])
        user = f"Facts now: {fact}\nSay it."
        if before:
            user = f"You said before:\n{before}\n{user}"
        asked = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": user}]
        sentence = fact
        for _ in range(TRIES):
            words = " ".join(self.model(asked).replace('"', "").split())
            if is_true(words, fact) and self._is_new(words) and self._agrees(words, fact):
                sentence = words
                break
        self.said.append(sentence)
        return sentence

    def _is_new(self, sentence: str) -> bool:
        """Whether it shares no three words in a row with something said before, numbers left out."""
        return not any(phrases(sentence) & phrases(before) for before in self.said[-REMEMBERED:])

    def _agrees(self, sentence: str, fact: str) -> bool:
        """Ask the model itself, in a fresh question, whether it added something."""
        question = JUDGE.format(fact=fact, sentence=sentence)
        return self.model([{"role": "user", "content": question}]).strip().lower().startswith("yes")


def phrases(sentence: str) -> set[tuple[str, ...]]:
    words = [w for w in re.findall(r"[a-z']+", sentence.lower()) if w not in NUMBERS]
    return set(zip(words, words[1:], words[2:], strict=False))


def is_true(sentence: str, fact: str) -> bool:
    """Whether `sentence` has the numbers of `fact` and does not claim to be done before that is so."""
    if not sentence or len(sentence.split()) > MOST_WORDS:
        return False
    if re.match(REPLIES, sentence.lower()) or "half" in sentence.lower():  # it is bad at fractions
        return False
    if re.search(DONE, sentence.lower()) and not re.search(r"\bis (ready|clear)\b", fact.lower()):
        return False
    return numbers(sentence) == numbers(fact)


def numbers(text: str) -> set[str]:
    """Every number in `text`, in digits. "One" only counts if it says how many."""
    text = re.sub(r"\bone\b(?!\s+(of|snack|more|left)\b)", "", text.lower())
    return {
        NUMBERS.get(word, word)
        for word in re.findall(r"\d+|[a-z]+", text)
        if word.isdigit() or word in NUMBERS
    }


class Talker:
    """Speaks in the background. Nothing here waits, except `finish`."""

    def __init__(self):
        context = multiprocessing.get_context("spawn")
        self.waiting = context.JoinableQueue()
        self.process = context.Process(target=_speak, args=(self.waiting,), daemon=True)
        self.process.start()

    def say(self, text: str) -> None:
        """Speak exactly these words."""
        self.waiting.put(("say", text))

    def tell(self, fact: str) -> None:
        """Speak in the model's words."""
        self.waiting.put(("tell", fact))

    def progress(self, fact: str) -> None:
        """As `tell`, but what would come too late is left out."""
        self.waiting.put(("progress", fact))

    def finish(self) -> None:
        """Wait until everything has been said."""
        self.waiting.join()


def _speak(waiting) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is for the arm; this process ends with it
    from .voice import Voice

    voice, narrator = Voice(listens=False), Narrator(Qwen(max_tokens=60, temperature=0.7))
    serve(waiting, narrator, voice.say)


def serve(waiting, narrator: Narrator, say: Callable[[str], None], once: bool = False) -> None:
    """Say what waits in the queue. Progress that piled up meanwhile becomes one sentence."""
    while True:
        items = [waiting.get(not once)] if not (once and waiting.empty()) else []
        while True:
            try:
                items.append(waiting.get(timeout=0.05))
            except queue.Empty:
                break
        for kind, text in merged(items):
            try:
                sentence = text if kind == "say" else narrator.tell(text)
                print("Robot:", sentence, flush=True)
                say(sentence)
            except Exception as e:  # a robot that cannot speak must still answer `finish`
                print("I could not say it:", e, flush=True)
        for _ in items:
            waiting.task_done()
        if once:
            return


def merged(items: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The last two pieces of progress in a row become one; older ones are out of date."""
    result: list[tuple[str, list[str]]] = []
    for kind, text in items:
        if kind == "progress" and result and result[-1][0] == "progress":
            result[-1] = kind, [*result[-1][1], text][-2:]
        else:
            result.append((kind, [text]))
    return [(kind, " ".join(texts)) for kind, texts in result]
