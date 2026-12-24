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
helper would who chats while working.
- One short sentence, at most 16 words. Two only if there are two facts.
- Say only what the facts say. Never add numbers, results, promises, places or things that are not in them.
- Keep every number that says how many snacks there are.
- Say "I" and use everyday words and contractions. No emojis, no quotation marks.
- Begin differently and use other words than in what you said before.
- What the person asked for is known. Do not repeat it each time."""
EXAMPLES = (  # they set the tone, which the model picks up better than a description
    ("Now I lay out the square with 5 snacks.", "Alright, let's build a square out of five snacks!"),
    ("One snack is out of place. I lay it again.", "Hmm, one snack is a bit off. Let me fix that."),
    ("I have laid 2 of 5 snacks.", "Two of five down, and it's starting to look like something!"),
    (
        "I have laid 3 of 5 snacks. I see 9 snacks in the pile.",
        "That makes three of five, with nine still in the pile.",
    ),
    ("I missed it. I try again.", "Oops, that one slipped away. Let me have another go."),
    (
        "First I clear the table. I see 6 snacks where the pattern goes.",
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
MOST_WORDS = 35
REMEMBERED = 5  # own sentences that the model sees, so that it does not repeat itself


class Narrator:
    def __init__(self, model: LanguageModel):
        self.model, self.request = model, ""
        self.said: list[str] = []

    def tell(self, fact: str) -> str:
        """`fact` in the model's words, or as it is if the model claims something else."""
        before = "\n".join(f"- {s}" for s in self.said[-REMEMBERED:]) or "- nothing yet"
        asked = f'The person asked: "{self.request}"\n' if self.request else ""
        user = f"{asked}You said before:\n{before}\nFacts now: {fact}\nSay it."
        reply = self.model([{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": user}])
        sentence = " ".join(reply.replace('"', "").split())
        if not is_true(sentence, fact):
            sentence = fact
        self.said.append(sentence)
        return sentence


def is_true(sentence: str, fact: str) -> bool:
    """Whether `sentence` has the numbers of `fact` and does not claim to be done before that is so."""
    if not sentence or len(sentence.split()) > MOST_WORDS:
        return False
    if re.search(DONE, sentence.lower()) and not re.search(r"\b(ready|clear)\b", fact.lower()):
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

    def heard(self, request: str) -> None:
        self.waiting.put(("heard", request))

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
                if kind == "heard":
                    narrator.request = text
                    continue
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
