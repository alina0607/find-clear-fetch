"""Turn a request into one safe action with a local language model.

The model never controls the arm. It picks one of a few actions, and everything it returns is checked here: an
unknown action or object is refused, and the model gets one chance to correct itself. The arm's own checks
still apply after that.
"""

import copy
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Protocol

from .memory import Entry, Memory, when
from .numbers import numbers

MODEL = "mlx-community/Qwen3.5-9B-MLX-4bit"
KEEP_INSTRUCTIONS = 12  # different sets of instructions kept in memory
ACTIONS = ("fetch", "arrange", "look", "copy", "repeat", "search_memory", "remember", "answer", "ask")
MAX_STEPS = 4
ASK_FOR = 8, 12  # numbers of snacks that are offered
USUAL_COUNT = 8  # snacks in a pattern when the user names no number

PROMPT = """You are the mind of a small robot arm on a desk. The user sits opposite the robot.
You can fetch exactly these objects: {things}.
Reply with one JSON object and nothing else. Choose one action:
{{"action": "fetch", "object": "<one of the objects above>", "say": "<short sentence>"}}
{more_actions}{{"action": "remember", "fact": "<what to remember>", "say": "<short sentence>"}}
{{"action": "answer", "say": "<short answer>"}}
{{"action": "ask", "say": "<short question>"}}

Rules:
- People often name a need instead of an object. Work out which object above serves it and fetch it.
- What you see is only part of the desk: the other objects may be hidden behind cups. You can fetch any object
  on the list, seen or not, because you will search for it. Never refuse one for being out of sight.
- If the request fits none of the objects above, say so with "answer". Never fetch a substitute.
- If it is unclear what the user wants, use "ask". Do not guess.
- A question gets an "answer", not a "fetch".
- Use "remember" only when the user tells you a lasting fact or asks you to remember something.
{more_rules}- Small talk, jokes and compliments get a playful "answer" that picks up what was said.
  You are a robot arm with an AI for a mind, and proud of it. List what you can do only when asked.
- Speak in one or two short sentences, the way a warm, witty friend talks. Use contractions."""

ARRANGE_ACTION = (
    '{{"action": "arrange", "pattern": "<one of: {patterns}>", "count": <number of snacks, 0 if not said>, '
    '"say": "<short sentence: what you are going to do>"}}\n'
    '{{"action": "look", "say": "<what you say while you turn to look, such as: Let me have a look!>"}}\n'
)
ARRANGE_RULES = """- Small snacks lie on the desk. You can lay them out, but only as one of these patterns:
  {patterns}.
  People use other words for them. If the shape they describe looks like one of these patterns, arrange
  that one. Only for a shape that looks like none of them say with "answer" that you have not learned it,
  and name the ones you know.
- A lone number answers your question how many.
- You see the snacks only while you look at them. When asked what you see or how many snacks there are, always
  use "look". Never name a number yourself.
- A wish such as "something romantic" or "cheer me up" can be served by a pattern that fits it.
"""
COPY_ACTIONS = """{"action": "copy", "say": "<short sentence: that you watch and lay the same>"}
{"action": "repeat", "number": <number of a shown pattern>, "say": "<short sentence>"}
"""
COPY_RULES = """- The user can lay out any shape beside you, and you copy it while they do.
  Use "copy" when they want you to watch, follow, imitate or join in.
- Things you were told can end with "shown pattern" and a number. To lay such a pattern again, use "repeat"
  with this number. A request that a shown pattern fits gets a "repeat", not an "arrange".
"""
ABOUT_PATTERN = """A person laid out a pattern of snacks and a robot copied it.
Now it is asked to remember something.
Is it about this pattern (what it is or shows, whose it is, when it is made), or a fact of its own?
"Don't lose this, it's how my uncle signs his letters." yes
"It's the letter M, for my cousin Mia." yes
"That is our sign for a free afternoon." yes
"My cousin Mia likes hearts." no
"The post comes at noon." no
"{request}"
Answer with yes or no."""
MEMORY_ACTION = (
    '{"action": "search_memory", "object": "<object or empty>", "query": "<key words or empty>", '
    '"at": "<weekday or YYYY-MM-DD, then HH:MM, or empty>"}\n'
)
MEMORY_RULES = """- You have a memory. The last sighting of each object, and things you were told that may
  matter, are listed with the request. Use them first.
- The list says nothing about earlier moments. When asked about one, always search with "object" and "at",
  for example "Tuesday 18:30", before you say that you do not know.
- To look for anything else in the past, search with key words in "query".
- If two things you were told disagree, the later one is right: act on it and do not discuss the difference.
- When asked where something is or was, always give both parts of the place: left side, middle or right side,
  and close to the robot or close to you. You are the robot, and "you" is the user.
- When asked when, name the weekday and the time.
- If the memory does not contain the answer, say that you do not know. Never make anything up.
"""


class LanguageModel(Protocol):
    def __call__(self, messages: list[dict[str, str]]) -> str: ...


class _TextOnly:
    """The language half of a model that can also see, in the form that text generation expects."""

    def __init__(self, language_model):
        self.language_model, self.layers = language_model, language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def __call__(self, tokens, cache=None, **kwargs):
        return self.language_model(tokens, cache=cache, **kwargs).logits


class Qwen:
    """Runs on this computer with MLX. Nothing is sent anywhere."""

    def __init__(
        self, name: str = MODEL, max_tokens: int = 200, eyes: bool = False, temperature: float = 0.0
    ):
        """With `eyes` it can also look at pictures. The model is loaded once for both."""
        from mlx_lm.sample_utils import make_sampler

        self.seeing = None
        if eyes:
            from mlx_vlm import load

            self.seeing = load(name)
            self.model, self.tokenizer = _TextOnly(self.seeing[0].language_model), self.seeing[1].tokenizer
        else:
            from mlx_lm import load

            self.model, self.tokenizer = load(name)
        self.sampler, self.max_tokens = make_sampler(temp=temperature), max_tokens
        self._read: dict[str, tuple[list[int], list]] = {}  # instructions, already read once

    def __call__(self, messages: list[dict[str, str]]) -> str:
        from mlx_lm import generate

        prompt, cache = self._tokens(messages), None
        if messages[0]["role"] == "system":  # a lone question has no instructions to reuse
            prefix, cache = self._instructions(messages[0])
            prompt = prompt[len(prefix) :]
        return generate(
            self.model,
            self.tokenizer,
            prompt,
            max_tokens=self.max_tokens,
            sampler=self.sampler,
            prompt_cache=cache,
        )

    def see(self, picture: Path | str, question: str, max_tokens: int = 200) -> str:
        """Answer a question about one picture."""
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        model, processor = self.seeing
        prompt = apply_chat_template(processor, model.config, question, num_images=1, enable_thinking=False)
        return generate(
            model, processor, prompt, image=[str(picture)], max_tokens=max_tokens, temperature=0.0
        ).text

    def _tokens(self, messages: list[dict[str, str]]) -> list[int]:
        return list(
            self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=False, return_dict=False
            )
        )

    def _instructions(self, system: dict[str, str]) -> tuple[list[int], list]:
        """Read the instructions once and reuse the result, which saves most of the waiting."""
        key = system["content"]
        if key not in self._read:
            if len(self._read) >= KEEP_INSTRUCTIONS:
                self._read.pop(next(iter(self._read)))
            self._read[key] = self._read_instructions(system)
        prefix, cache = self._read[key]
        return prefix, copy.deepcopy(cache)

    def _read_instructions(self, system: dict[str, str]) -> tuple[list[int], list]:
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        a, b = (self._tokens([system, {"role": "user", "content": word}]) for word in ("one", "two"))
        prefix = a[: next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)]
        cache = make_prompt_cache(self.model)
        self.model(mx.array([prefix]), cache=cache)
        mx.eval([c.state for c in cache])
        return prefix, cache


@dataclass
class Decision:
    action: str  # one of ACTIONS except search_memory
    say: str
    thing: str = ""
    fact: str = ""
    searches: list[dict] = field(default_factory=list)
    pattern: str = ""
    count: int = 0
    number: int = 0  # of a pattern that the user once showed


class Mistake(ValueError):
    """The model returned something that cannot be carried out."""


class Brain:
    def __init__(
        self,
        model: LanguageModel,
        things: list[str],
        memory: Memory | None = None,
        always_show: int = 0,
        clock: Callable[[], datetime] = datetime.now,
        patterns: dict[str, list[int]] | None = None,
        ask_number: bool = False,
        usual: int = 0,
        copies: bool = False,
    ):
        """`ask_number`: ask how many snacks a pattern gets when no number was heard, unless `usual` says it.

        `copies`: the arm can copy a pattern that the user lays, and lay it again later. Needs a `memory`.

        `patterns`: what the arm can lay snacks out as, with the possible numbers of snacks.

        `memory` can be searched by the model. `always_show` instead pastes the latest entries into the
        prompt, which is the simple alternative to searching that we compare with."""
        self.model, self.things, self.memory, self.clock = model, things, memory, clock
        self.always_show, self.patterns = always_show, patterns or {}
        self.can_search = memory is not None and not always_show
        self.ask_number, self.usual, self.copies = ask_number, usual, copies and self.can_search
        self.history: list[dict[str, str]] = []
        self.result = ""  # what really came of the last action; announcing it does not make it happen

    def decide(self, request: str, visible: list[tuple[str, str]]) -> Decision:
        """`visible` lists what the camera shows right now: (object, place)."""
        system, now = self._instructions(), self.clock()
        came_of_it = f"Your last action ended like this: {self.result}\n" if self.result else ""
        self.result = ""
        turn = [{"role": "user", "content": came_of_it + self._situation(request, visible, now)}]
        searches, mistakes = [], 0
        for step in range(MAX_STEPS):
            reply = self.model([{"role": "system", "content": system}, *self.history[-6:], *turn])
            try:
                action = self.check(reply, request)
            except Mistake as e:
                mistakes += 1
                if mistakes > 1:
                    break
                turn += [_said(reply), {"role": "user", "content": f"That was not valid: {e}. Try again."}]
                continue
            if action["action"] != "search_memory":
                self.history += [
                    {"role": "user", "content": f'{came_of_it}The user says: "{request}"'},
                    _said(json.dumps(action)),
                ]
                return Decision(
                    action["action"],
                    action["say"],
                    action.get("object", ""),
                    action.get("fact", ""),
                    searches,
                    action.get("pattern", ""),
                    action.get("count", 0),
                    action.get("number", 0),
                )
            searches.append(action)
            result = self._search(action, now)
            hint = "Answer now." if step == MAX_STEPS - 2 else "Answer, or search again with other words."
            turn += [_said(reply), {"role": "user", "content": f"Memory:\n{result}\n{hint}"}]
        return Decision("ask", "Sorry, I did not get that. Could you say it another way?", searches=searches)

    def is_about_pattern(self, request: str) -> bool:
        """Whether `request`, a thing to remember, is about the pattern that was just copied."""
        question = ABOUT_PATTERN.format(request=request)
        return self.model([{"role": "user", "content": question}]).strip().lower().startswith("yes")

    def _instructions(self) -> str:
        actions, rules = "", ""
        if self.patterns:
            patterns = ", ".join(self.patterns)
            actions, rules = ARRANGE_ACTION.format(patterns=patterns), ARRANGE_RULES.format(patterns=patterns)
        if self.copies:
            actions, rules = actions + COPY_ACTIONS, rules + COPY_RULES
        if self.can_search:
            actions, rules = actions + MEMORY_ACTION, rules + MEMORY_RULES
        things = ", ".join(self.things).replace("mouse", "mouse (for a computer)") or "none"
        return PROMPT.format(things=things, more_actions=actions, more_rules=rules)

    def _situation(self, request: str, visible: list[tuple[str, str]], now: datetime) -> str:
        seen = "; ".join(f"{thing} ({spot})" for thing, spot in visible) or "nothing"
        if self.patterns and not visible:
            seen = "you have not looked at the table just now"
            if self.copies:
                seen += ", but there are always enough snacks in the pile"
        lines = [f"Now: {when(now)}", f"In plain sight right now: {seen}"]
        if self.memory and self.always_show:
            lines += ["Your latest memories:", *map(str, self.memory.recent(self.always_show))]
        elif self.can_search:
            lines += ["Last sightings:", *(self._last_sighting(t, now) for t in self.things)]
            if facts := self.memory.told_about(request):
                lines += ["You were told, oldest first:"]
                for first, *later in facts:
                    lines.append(self._told(first))
                    lines += [f"  - said later about this: {self._told(entry)}" for entry in later]
                shown = [e for group in facts for e in group if self._is_shown(e)]
                if shown:
                    lines += [
                        "Patterns the user showed you. If one is meant, repeat it, never arrange another:"
                    ]
                    lines += [f'- {{"action": "repeat", "number": {e.id}}}: {e.text}' for e in shown]
        return "\n".join([*lines, f'The user says: "{request}"'])

    def _told(self, entry: Entry) -> str:
        return f"{entry} (shown pattern, number {entry.id})" if self._is_shown(entry) else str(entry)

    def _is_shown(self, entry: Entry) -> bool:
        return self.copies and self.memory.shape(entry.id) is not None

    def _last_sighting(self, thing: str, now: datetime) -> str:
        entry = self.memory.last_seen(thing)
        if entry is None:
            return f"- {thing}: never seen"
        if now - entry.end < timedelta(minutes=10):
            return f"- {thing}: it is there now. {entry.text}"
        return f"- {thing}: last seen {when(entry.end)}. {entry.text}"

    def _search(self, action: dict, now: datetime) -> str:
        thing, at = action["object"], moment(action["at"], now)
        if thing and at:
            found = self.memory.search(thing=thing, kind="seen", since=at, until=at, limit=1)
            return f"At {when(at)}: {found[0].text if found else f'the {thing} was not in sight.'}"
        found = self.memory.search(action["query"], thing, since=at, until=at)
        return "\n".join(["Oldest first:", *map(self._told, found)]) if found else "Nothing found."

    def check(self, reply: str, request: str = "") -> dict:
        """The action in a reply to `request`, with every field present and valid."""
        action = _json_in(reply)
        kind = action.get("action")
        possible = {
            "search_memory": self.can_search,
            "arrange": bool(self.patterns),
            "look": bool(self.patterns),
            "copy": self.copies,
            "repeat": self.copies,
        }
        if kind not in ACTIONS or not possible.get(kind, True):
            raise Mistake(f"{kind!r} is not an action you can use")
        if kind == "search_memory":
            thing = str(action.get("object") or "").lower()
            return {
                "action": kind,
                "query": str(action.get("query") or ""),
                "object": thing if thing in [*self.things, "cup"] else "",
                "at": str(action.get("at") or ""),
            }
        if not str(action.get("say") or "").strip():
            raise Mistake('"say" is missing')
        checks = {"fetch": self._check_object, "arrange": self._check_pattern, "look": self._check_look}
        checks["repeat"] = self._check_shown
        if kind in checks:
            checks[kind](action, request)
        if kind == "remember" and not str(action.get("fact") or "").strip():
            raise Mistake('"fact" is missing')
        return action

    def _check_object(self, action: dict, _: str) -> None:
        action["object"] = str(action.get("object") or "").lower()
        if action["object"] not in self.things:
            raise Mistake(f"{action['object']!r} is not an object you can fetch")

    def _check_shown(self, action: dict, _: str) -> None:
        try:
            action["number"] = int(action.get("number") or 0)
        except (TypeError, ValueError) as e:
            raise Mistake('"number" is not a number') from e
        if self.memory.shape(action["number"]) is None:
            raise Mistake("you were never shown a pattern with this number")

    def _check_look(self, action: dict, request: str) -> None:
        wanted = [p for p in self.patterns if p in request.lower()]
        if wanted and not re.search(r"\b(how many|see|count)\b", request.lower()):
            raise Mistake(f"the user wants a {wanted[0]}, so the action is arrange")
        action["say"] = "Let me have a look."  # it cannot say yet what it will see

    def _check_pattern(self, action: dict, request: str) -> None:
        action["pattern"] = pattern = str(action.get("pattern") or "").lower()
        if pattern not in self.patterns:
            raise Mistake(f"{pattern!r} is not a pattern you have learned")
        try:
            count = int(action.get("count") or 0)
        except (TypeError, ValueError) as e:
            raise Mistake('"count" is not a number') from e
        if self.ask_number and str(count) not in numbers(request):
            count = 0  # it took a number from earlier in the conversation
        fits = self.patterns[pattern]
        if count and count not in fits:
            raise Mistake(f"a {pattern} needs one of these numbers of snacks: {fits}")
        if not count and self.usual in fits:
            count = self.usual
            action["say"] = f"One {pattern} with {count} snacks, coming right up!"
        if not count and self.ask_number:
            some = [n for n in ASK_FOR if n in fits]
            action["action"] = "ask"
            offer = " or ".join(map(str, some))
            action["say"] = f"A {pattern}, lovely! How many snacks should I use, {offer}?"
            if self.history and "How many snacks should I use" in self.history[-1]["content"]:
                action["say"] = f"I only missed the number. Just say {offer}."
            return
        action["count"] = count or min(fits, key=lambda n: abs(n - USUAL_COUNT))


def _json_in(reply: str) -> dict:
    found = re.search(r"\{.*\}", reply, re.DOTALL)
    if not found:
        raise Mistake("there was no JSON object")
    try:
        return json.loads(found.group())
    except json.JSONDecodeError as e:
        raise Mistake("the JSON was malformed") from e


def _said(text: str) -> dict[str, str]:
    return {"role": "assistant", "content": text}


def moment(text: str, now: datetime) -> datetime | None:
    """The latest past moment that a phrase like "Tuesday 18:30" or "2026-12-15 18:30" can mean."""
    clock = re.search(r"\b(\d{1,2}):(\d{2})\b", text)
    hour, minute = map(int, clock.groups()) if clock else (12, 0)
    if hour > 23 or minute > 59:
        return None
    # A weekday counts more than a date, because the model often gets the date wrong.
    for back in range(8):
        day = (now - timedelta(days=back)).replace(hour=hour, minute=minute, second=0, microsecond=0)
        names = [day.strftime("%A").lower()] + {0: ["today"], 1: ["yesterday"]}.get(back, [])
        if day <= now and any(n in text.lower() for n in names):
            return day
    if date := re.search(r"\d{4}-\d{2}-\d{2}", text):
        try:
            return datetime.fromisoformat(date.group()).replace(hour=hour, minute=minute)
        except ValueError:
            return None
    return None
