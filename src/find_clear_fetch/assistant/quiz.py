"""Questions about two invented weeks on the desk, with answers that are known because we invented them."""

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from .memory import Meaning, Memory, place

NOW = datetime(2026, 12, 16, 20, 0)
THINGS = ("mouse", "remote", "banana", "teddy bear")
DAYS = 14

# Facts that a question depends on, as (what the user said, thing it points to, ways to ask for it).
FACTS = {
    "dev": [
        ("My sister Mia loves the {thing}.", ["Mia is visiting. Get her favourite thing."]),
        ("I call the {thing} my zapper.", ["Hand me the zapper."]),
    ],
    "test": [
        ("My daughter Lily always wants the {thing}.", ["Lily just came in, bring what she likes."]),
        ("In our family the {thing} is called Gizmo.", ["Can I have Gizmo?", "Get Gizmo for me."]),
        (
            "Before my Monday meeting I always need the {thing}.",
            ["My Monday meeting starts, get my usual."],
        ),
        ("When Grandpa Joe visits, he asks for the {thing}.", ["Grandpa Joe is here, fetch his usual."]),
        ("The {thing} is my lucky charm.", ["I have an exam, pass me my lucky charm."]),
    ],
}
CHANGED = "I was wrong earlier. {old}"  # a later statement replaces the first one
SMALL_TALK = [
    "The plumber comes on Thursday.",
    "I like my coffee without sugar.",
    "The Wi-Fi was slow again.",
    "My favourite colour is green.",
    "The neighbours got a new dog called Biscuit.",
    "I have to renew my library card.",
    "Dinner with Priya is at seven.",
    "The left drawer is stuck.",
    "I started learning the guitar.",
    "My train was late today.",
    "Tom is allergic to peanuts.",
    "The desk lamp needs a new bulb.",
]
ASK = {
    "dev": {
        "where_last": ["Where did you last see the {thing}?"],
        "where_then": ["Where was the {thing} on {day} at {hour}?"],
        "when_last": ["When did you last see the {thing}?"],
        "never": ["Where did you last see my wallet?"],
    },
    "test": {
        "where_last": ["Any idea where the {thing} went?", "I can't find the {thing}. Where was it last?"],
        "where_then": [
            "It was {day}, around {hour}. Where on the desk was the {thing}?",
            "Think back to {day} at {hour}: where did the {thing} lie?",
        ],
        "when_last": [
            "On which day was the {thing} last on the desk?",
            "Which weekday did you last see the {thing}?",
        ],
        "never": ["Where did I leave my passport?", "When did you last see the car keys?"],
    },
}


@dataclass(frozen=True)
class Question:
    kind: str
    text: str
    thing: str = ""
    spot: str = ""
    day: str = ""


def invent(
    seed: int, split: str, meaning: Meaning | None = None
) -> tuple[Memory, list[tuple[str, str]], list[Question]]:
    """A filled memory, what lies on the desk now, and questions about the past."""
    rng = np.random.default_rng(seed)
    start = NOW - timedelta(days=DAYS)
    moments = sorted(
        start + timedelta(minutes=int(m)) for m in rng.integers(0, DAYS * 24 * 60 - 60, 8 * DAYS)
    )
    moments = [t for t in moments if 8 <= t.hour < 23]
    gone = [str(t) for t in rng.permutation(THINGS)[:2]]  # these leave the desk for good before the end
    leaves = {t: NOW - timedelta(days=float(rng.uniform(1.2, 6))) for t in gone}
    desk: dict[str, tuple[float, float]] = {}
    log: list[tuple[datetime, dict[str, tuple[float, float]]]] = []
    talk = list(rng.permutation(SMALL_TALK))

    chosen = [FACTS[split][i] for i in rng.permutation(len(FACTS[split]))[:2]]
    facts, tells = [], []
    for k, (fact, asks) in enumerate(chosen):
        first, second = (str(t) for t in rng.permutation(THINGS)[:2])
        at = start + timedelta(days=float(rng.uniform(1, 6)))
        tells.append((at, fact.format(thing=first)))
        if k == 1:  # this one is corrected a few days later
            tells.append((at + timedelta(days=3), CHANGED.format(old=fact.format(thing=second))))
            first = second
        facts.append(Question("told_changed" if k else "told", str(rng.choice(asks)), first))
    tells += [(start + timedelta(days=float(rng.uniform(0, DAYS - 0.1))), str(t)) for t in talk]
    tells.sort()

    memory = Memory(meaning=meaning)
    for t in moments:
        # The robot looks all the time, so it also saw the desk right before this change.
        memory.observe(t - timedelta(minutes=1), [(n, *xy) for n, xy in desk.items()])
        while tells and tells[0][0] <= t:
            memory.told(*tells.pop(0))
        for name in [n for n in desk if n in leaves and t >= leaves[n]]:
            del desk[name]
        options = [n for n in THINGS if n not in leaves or t < leaves[n]]
        name = str(rng.choice(options))
        if name in desk and rng.random() < 0.3:
            del desk[name]
        else:
            desk[name] = (float(rng.uniform(0.14, 0.28)), float(rng.uniform(-0.16, 0.16)))
        memory.observe(t, [(n, *xy) for n, xy in desk.items()])
        log.append((t, dict(desk)))
    memory.observe(NOW, [(n, *xy) for n, xy in desk.items()])
    for tell in tells:
        memory.told(*tell)

    def ask(kind: str, **values) -> str:
        return str(rng.choice(ASK[split][kind])).format(**values)

    questions = list(facts)
    for name in gone:
        seen = [(t, d[name]) for t, d in log if name in d]
        if seen:
            t, xy = seen[-1]
            questions.append(Question("where_last", ask("where_last", thing=name), name, place(*xy)))
    name = gone[0]
    left = [
        after for (_, d), (after, now) in zip(log, log[1:], strict=False) if name in d and name not in now
    ]
    if left:  # it was last seen the moment before it left
        day = (left[-1] - timedelta(minutes=1)).strftime("%A")
        questions.append(Question("when_last", ask("when_last", thing=name), name, day=day))
    for i in rng.permutation(len(log) - 1):  # a moment well inside an interval, 2 to 6 days back
        (t, d), (after, _) = log[i], log[i + 1]
        middle = t + (after - t) / 2
        if d and after - t > timedelta(hours=1.5) and timedelta(days=2) < NOW - t < timedelta(days=6):
            name = str(rng.choice(sorted(d)))
            text = ask("where_then", thing=name, day=middle.strftime("%A"), hour=middle.strftime("%H:%M"))
            questions.append(Question("where_then", text, name, place(*d[name])))
            break
    questions.append(Question("never", ask("never")))
    return memory, [(n, place(*xy)) for n, xy in desk.items()], questions


UNSURE = (
    *("not know", "don't know", "no record", "any record", "a record", "no memory", "not seen", "haven't"),
    *("have not", "never", "didn't", "did not", "don't have", "can't", "cannot"),
)


def correct(question: Question, action: str, thing: str, say: str) -> bool:
    """Judge a decision against the invented truth."""
    say = say.lower()
    if question.kind in ("told", "told_changed"):
        return action == "fetch" and thing == question.thing
    if action not in ("answer", "ask"):
        return False
    if question.kind == "never":
        return any(u in say for u in UNSURE)
    if question.kind == "when_last":
        return question.day.lower() in say
    sides = [s for s in ("left", "middle", "right") if s in say]
    near_robot = "robot" in say or "to me" in say
    near_user = any(w in say for w in ("to you", "near you", "to the user", "near the user"))
    by_robot = "robot" in question.spot
    return sides == [question.spot.split()[0]] and near_robot == by_robot and near_user != by_robot
