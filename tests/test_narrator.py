"""What the robot says while it works must be true, and never late."""

import queue

import pytest

from find_clear_fetch.assistant.narrator import Narrator, is_true, merged, serve

LAID = "I have laid 3 of 8 snacks."


@pytest.mark.parametrize(
    ("sentence", "true"),
    [
        ("That's three down out of eight, looking good!", True),
        ("Three of 8 are in place, on to the next one.", True),
        ("Four of eight are in place.", False),
        ("Another snack is in place!", False),  # leaves the numbers out
        ("Three of eight, and your heart is ready!", False),  # not yet
        ("Got it, three of eight are laid!", False),  # nobody asked
        ("Halfway there, three of eight!", False),
        ("", False),
        ("word " * 40 + "three eight", False),
    ],
)
def test_a_sentence_must_agree_with_the_fact(sentence, true):
    assert is_true(sentence, LAID) == true


def test_one_only_counts_when_it_says_how_many():
    fact = "I missed it. I try again."
    assert is_true("Oops, missed that one! Let me try again.", fact)
    assert not is_true("Oops, one snack is gone!", fact)
    assert is_true("Hmm, one snack is a bit off.", "One snack is out of place. I lay it again.")
    assert is_true("Just one snack left to clear away.", "One snack left to clear away.")


def test_it_does_not_cheer_before_it_has_begun():
    begins = "Now I lay out the heart with 8 snacks."
    assert not is_true("There it is, a perfect heart of eight snacks!", begins)
    assert is_true("Alright, eight snacks, let's build a heart!", begins)


def test_a_wrong_sentence_is_replaced_by_the_fact():
    asked, judged = [], iter(["No.", "Yes"])
    replies = iter([*["Seven of eight already!"] * 3, "Three of eight. I fly.", "Three of eight, nice."])
    narrator = Narrator(
        lambda messages: next(judged) if len(messages) == 1 else asked.append(messages) or next(replies)
    )
    assert narrator.tell(LAID) == LAID  # wrong numbers, then the model itself finds something added
    assert narrator.tell(LAID) == "Three of eight, nice."
    assert LAID in asked[-1][1]["content"].split("Facts now")[0]


def test_old_progress_is_left_out_but_answers_never_are():
    items = [("progress", "a"), ("progress", "b"), ("progress", "c"), ("tell", "d"), ("progress", "e")]
    assert merged(items) == [("progress", "b c"), ("tell", "d"), ("progress", "e")]


def test_the_queue_is_emptied_even_if_speaking_fails():
    waiting, said = queue.Queue(), []
    for item in [("say", "exactly this"), ("tell", "I see 4 snacks.")]:
        waiting.put(item)
    narrator = Narrator(lambda messages: "There are four snacks here." if len(messages) > 1 else "Yes.")
    serve(waiting, narrator, said.append, once=True)
    assert said == ["exactly this", "There are four snacks here."]
    waiting.put(("say", "x"))
    serve(waiting, narrator, lambda text: 1 / 0, once=True)
    waiting.join()


def test_a_remark_is_not_used_twice():
    narrator = Narrator(
        lambda messages: next(replies, "Three of eight. Neat!") if len(messages) > 1 else "Yes"
    )
    replies = iter(["Two of eight, we are making progress!", "Three of eight, we are making progress!"])
    narrator.tell("I have laid 2 of 8 snacks.")
    assert narrator.tell(LAID) == "Three of eight. Neat!"
