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


class Topics:
    """Stands for the language model that knows what sentences mean: here they only have a topic."""

    def __init__(self, name="topics"):
        self.name, self.read = name, []

    def __call__(self, text, asked=False):
        self.read.append(text)
        topics = (("lily", "daughter", "little girl"), ("tim", "brother"), ("train", "station"))
        vector = np.array([any(w in text.lower() for w in words) for words in topics] + [0.1], np.float32)
        return vector / np.linalg.norm(vector)


FACTS = "My daughter Lily loves circles.", "My brother Tim likes hearts.", "The train leaves at six."


def told(meaning=None, path=":memory:", **options) -> Memory:
    memory = Memory(path, meaning, **options)
    for day, fact in enumerate(FACTS):
        memory.told(NOW - timedelta(days=5 - day), fact)
    return memory


def test_facts_are_found_in_other_words():
    wish = "Something for the little girl"
    assert told().facts(wish) == []
    assert [f.text for f in told(Topics()).facts(wish)] == [f"The user said: {FACTS[0]}"]
    assert [f.text for f in told(Topics()).search("the little girl", limit=2)][0].endswith(FACTS[0])


def test_what_has_nothing_to_do_with_the_request_is_left_out():
    assert told(Topics()).facts("Nice weather") == []


def test_what_fits_much_worse_than_the_best_is_left_out():
    class Degrees(Topics):
        def __call__(self, text, asked=False):
            alike = 1.0 if asked else {"Lily": 0.8, "Tim": 0.75, "train": 0.6}[text.split()[5].strip(".")]
            return np.array([alike, np.sqrt(1 - alike**2)], np.float32)

    memory = Memory(meaning=Degrees())
    for fact in ("I know that Lily waits.", "I know that Tim waits.", "I know that train is late."):
        memory._add("told", "", f"The user {fact}", NOW, NOW)
    assert [f.text.split()[5] for f in memory.facts("Who?")] == ["Lily", "Tim"]


def test_words_and_meaning_together_find_what_either_finds():
    memory = told(Topics())
    found = [f.text.removeprefix("The user said: ") for f in memory.facts("Hearts for the little girl")]
    assert found == [FACTS[0], FACTS[1]]
    alone = told(Topics(), words=False).facts("Hearts for the little girl")
    assert [f.text.removeprefix("The user said: ") for f in alone] == [FACTS[0]]


class Boys(Topics):
    """Noah's name says nothing about "my boy", but both facts about him are alike."""

    def __call__(self, text, asked=False):
        if asked:
            return np.array([1, 0, 0], np.float32)
        vector = {"son": [0.8, 0.6, 0], "Noah": [0.2, 0.98, 0]}
        return np.array(next((v for k, v in vector.items() if k in text), [0, 0, 1]), np.float32)


def test_a_later_correction_is_shown_with_the_fact_that_it_corrects():
    facts = "My son Noah likes squares.", "Noah changed his mind.", "The train is late."
    for order, found in (
        (facts, facts[:2]),
        (facts[1::-1], facts[:1]),
    ):  # what was said before changes nothing
        memory = Memory(meaning=Boys())
        for day, fact in enumerate(order):
            memory.told(NOW + timedelta(days=day), fact)
        assert [f.text.removeprefix("The user said: ") for f in memory.facts("For my boy")] == list(found)
    memory.adds_later = False
    assert len(memory.facts("For my boy")) == 1


def test_the_language_model_sees_a_correction_right_below_the_fact():
    memory = Memory(meaning=Boys())
    for day, fact in enumerate(
        ("My son Noah likes squares.", "The son of Tim waits.", "Noah changed his mind.")
    ):
        memory.told(NOW - timedelta(days=9 - day), fact)
    groups = [
        [e.text.removeprefix("The user said: ") for e in group] for group in memory.told_about("My boy")
    ]
    assert groups == [["My son Noah likes squares.", "The son of Tim waits.", "Noah changed his mind."]]
    script = Script({"action": "answer", "say": "Hello."})
    brain(script, memory).decide("For my boy", [])
    assert "  - said later about this: [" in script.shown[0][-1]["content"]


def test_a_fact_still_holds_long_after_it_was_told():
    memory = Memory()
    memory.told(NOW - timedelta(days=9), "The plumber comes on Friday.")
    memory.did(NOW - timedelta(days=9), "I brought the plumber a banana.")
    assert [e.kind for e in memory.search("plumber", since=NOW, until=NOW)] == ["told"]
    before = NOW - timedelta(days=10)
    assert memory.search("plumber", since=before, until=before) == []


def test_a_search_is_not_filled_up_with_facts_that_do_not_fit():
    memory = told(Topics())
    memory.did(NOW, "I waved.")
    found = [e.text for e in memory.search("the little girl")]
    assert found == [f"The user said: {FACTS[0]}", "I waved."]


def test_an_old_memory_learns_what_its_facts_mean(tmp_path):
    told(path=tmp_path / "memory.db").db.close()
    first, same, other = Topics(), Topics(), Topics("another model")
    assert len(Memory(tmp_path / "memory.db", first).facts("the little girl")) == 1
    assert len(first.read) == len(FACTS) + 1
    assert len(Memory(tmp_path / "memory.db", same).facts("the little girl")) == 1
    assert len(same.read) == 1  # only the request: the facts were stored
    assert len(Memory(tmp_path / "memory.db", other).facts("the little girl")) == 1
    assert len(other.read) == len(FACTS) + 1  # vectors of two models cannot be compared


def test_where_things_lay_is_not_looked_up_by_meaning():
    memory = Memory(meaning=Topics())
    memory.observe(NOW, [("mouse", *LEFT)])
    assert memory.meaning.read == []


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
    room, voice = (lambda: rng.normal(0, 0.001, 1600)), (lambda: rng.normal(0, 0.05, 1600))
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
