"""The assistant without its models: a scripted language model stands in for Qwen."""

import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from find_clear_fetch.assistant.brain import Brain, Decision, moment
from find_clear_fetch.assistant.helper import Helper, announcement
from find_clear_fetch.assistant.memory import Memory
from find_clear_fetch.assistant.voice import LISTEN_RATE, Sentence, meant

NOW = datetime(2026, 12, 16, 20, 0)  # a Wednesday
THINGS = ["mouse", "banana"]
LEFT, RIGHT = (0.18, -0.15), (0.30, 0.15)  # as the user sees them


class Script:
    """Returns prepared replies and keeps what it was shown."""

    def __init__(self, *replies):
        self.replies, self.shown = list(replies), []

    def __call__(self, messages):
        self.shown.append(messages)
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)


def brain(script, memory=None):
    return Brain(script, THINGS, memory, clock=lambda: NOW)


def two_places() -> Memory:
    memory = Memory()
    memory.observe(NOW - timedelta(days=2), [("mouse", *LEFT)])
    memory.observe(NOW - timedelta(days=1, minutes=1), [("mouse", *LEFT)])
    memory.observe(NOW - timedelta(days=1), [("mouse", *RIGHT)])
    memory.observe(NOW - timedelta(hours=5), [("mouse", *RIGHT)])
    memory.observe(NOW - timedelta(hours=4), [])
    return memory


def test_memory_stores_changes_not_every_look():
    memory = Memory()
    for minute in range(50):
        memory.observe(NOW + timedelta(minutes=minute), [("mouse", *LEFT)])
    entries = memory.search(thing="mouse", kind="seen")
    assert len(entries) == 1
    assert entries[0].end - entries[0].start == timedelta(minutes=49)


def test_memory_answers_for_now_and_for_an_earlier_moment():
    memory = two_places()
    last = memory.last_seen("mouse")
    assert (last.x, last.y) == RIGHT and last.end == NOW - timedelta(hours=5)
    then = NOW - timedelta(days=1, hours=8)
    (entry,) = memory.search(thing="mouse", kind="seen", since=then, until=then)
    assert (entry.x, entry.y) == LEFT


def test_later_facts_come_last():
    memory = Memory()
    memory.told(NOW - timedelta(days=2), "Mia loves the mouse.")
    memory.told(NOW - timedelta(days=1), "I was wrong, Mia loves the banana.")
    memory.told(NOW, "Tom is allergic to peanuts.")
    assert [("mouse" in f.text, "banana" in f.text) for f in memory.facts("What does Mia love?")] == [
        (True, False),
        (False, True),
    ]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Monday 09:30", datetime(2026, 12, 14, 9, 30)),
        ("Sunday 2026-12-06 20:26", datetime(2026, 12, 13, 20, 26)),  # the weekday wins
        ("Wednesday 21:00", datetime(2026, 12, 9, 21, 0)),  # tonight at nine has not happened yet
        ("2026-12-10 08:15", datetime(2026, 12, 10, 8, 15)),
        ("25:99", None),
        ("", None),
    ],
)
def test_moment(text, expected):
    assert moment(text, NOW) == expected


def test_search_result_reaches_the_model():
    script = Script(
        {"action": "search_memory", "object": "mouse", "query": "", "at": "Tuesday 12:00"},
        {"action": "answer", "say": "On the left."},
    )
    decision = brain(script, two_places()).decide("Where was the mouse on Tuesday at noon?", [])
    assert decision.say == "On the left." and len(decision.searches) == 1
    assert "left side" in script.shown[1][-1]["content"]


def test_unknown_object_is_never_fetched():
    script = Script(*[{"action": "fetch", "object": "knife", "say": "Coming."}] * 2)
    decision = brain(script).decide("Bring me a knife.", [])
    assert decision.action == "ask" and not decision.thing


def test_one_bad_reply_is_forgiven():
    script = Script("Sure!", {"action": "fetch", "object": "mouse", "say": "Coming."})
    assert brain(script).decide("Mouse, please.", []).thing == "mouse"


def test_endless_searching_stops():
    search = {"action": "search_memory", "object": "", "query": "mouse", "at": ""}
    assert brain(Script(*[search] * 20), two_places()).decide("Where is it?", []).action == "ask"


class FakeDesk:
    def __init__(self, works=True):
        self.visible, self.works, self.asked = [("mouse", *LEFT), ("cup", 0.3, 0.0)], works, []

    def look(self):
        return self.visible

    def fetch(self, thing, remembered):
        self.asked.append((thing, remembered))
        return self.works, "Here you are." if self.works else "I could not reach it."


def test_helper_passes_the_remembered_place_to_the_arm():
    desk, memory, said = FakeDesk(), Memory(), []
    script = Script(
        {"action": "remember", "fact": "Mia loves the mouse.", "say": "Noted."},
        {"action": "fetch", "object": "mouse", "say": "Coming."},
    )
    helper = Helper(brain(script, memory), memory, desk, said.append, clock=lambda: NOW)
    helper.hear("Mia loves the mouse.")
    desk.visible = [("cup", *LEFT)]
    helper.hear("Get Mia her favourite thing.")
    assert desk.asked == [("mouse", LEFT)]
    assert said == ["Noted.", "Coming.", "Here you are."]
    assert memory.facts("Mia")[0].text.count("Mia loves the mouse")


def test_helper_remembers_a_failure_as_a_failure():
    desk, memory = FakeDesk(works=False), Memory()
    script = Script({"action": "fetch", "object": "mouse", "say": "Coming."})
    Helper(brain(script, memory), memory, desk, lambda _: None, clock=lambda: NOW).hear("Mouse!")
    (entry,) = memory.search(kind="did")
    assert "failed" in entry.text


def test_a_sentence_ends_when_the_speaker_pauses():
    rng, sentence = np.random.default_rng(0), Sentence()
    room, voice = (lambda: rng.normal(0, 0.002, 1600)), (lambda: rng.normal(0, 0.05, 1600))
    for _ in range(20):
        assert not sentence.add(room())
    assert not sentence.speaking
    for _ in range(15):
        assert not sentence.add(voice())
    for _ in range(5):  # a short breath
        assert not sentence.add(room())
    assert not sentence.add(voice())
    assert [sentence.add(room()) for _ in range(16)] == [False] * 15 + [True]
    assert 3.7 < len(sentence.sound()) / LISTEN_RATE < 4.6


def test_a_single_bang_is_no_sentence():
    sentence = Sentence()
    for k in range(60):
        assert not sentence.add(np.full(1600, 0.2 if k % 10 == 0 else 0.001))
    assert not sentence.speaking


def test_there_are_no_snakes_on_the_table():
    assert meant("A heart with a snake for me, please?") == "A heart with some snacks for me, please?"
    assert meant("Eight snacks, please.") == "Eight snacks, please."


def test_it_announces_what_it_is_going_to_do():
    for said, fine in (
        ("Twelve hearts it is!", False),
        ("Eight snacks, coming up!", False),
        ("Sure, a heart of twelve!", True),
        ("Right away!", True),
    ):
        told = announcement(Decision("arrange", said, pattern="heart", count=12))
        assert told == (said if fine else "One heart with 12 snacks, coming right up!")
