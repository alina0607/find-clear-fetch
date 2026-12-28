import json

import numpy as np
import pytest

from find_clear_fetch.assistant.brain import Brain, Mistake
from find_clear_fetch.assistant.helper import Helper, recalled
from find_clear_fetch.assistant.memory import Memory
from find_clear_fetch.learning.pick_env import Rule
from find_clear_fetch.perception.hand_camera import USUAL
from find_clear_fetch.robot.arranger import CENTRE, PATTERN_AREA, PILE, Report, within
from find_clear_fetch.robot.copier import YOURS, Copier, differences, reaction
from find_clear_fetch.robot.snack_desk import SnackDesk
from find_clear_fetch.robot.snack_hand import SnackHand, snack_arm
from find_clear_fetch.sim.person import Person
from find_clear_fetch.sim.snack_table import SnackTable, scattered

LINE = np.array([[-0.04, 0.0], [0.0, 0.0], [0.04, 0.0]])


def make(pile: np.ndarray, yours: np.ndarray) -> tuple[SnackTable, Copier, list[str]]:
    table, said = SnackTable(np.vstack([pile, yours + YOURS]), USUAL), []
    hand = SnackHand(snack_arm(table.robot, USUAL), USUAL, table.look, said.append)
    return table, Copier(hand, Rule(), note=said.append), said


def laid(table: SnackTable) -> np.ndarray:
    return np.array([s for s in table.spots()[:, :2] if within(s, PATTERN_AREA)]).reshape(-1, 2) - CENTRE


def is_same(wanted: np.ndarray, there: np.ndarray) -> bool:
    return not any(map(len, differences(wanted, there)))


def test_the_arm_follows_when_the_person_changes_the_pattern():
    table, copier, said = make(scattered(6), LINE)
    person, moved = Person(table, table.names[6:]), []
    new = np.array([0.0, 0.05])

    def change(report):
        if any(a.held for a in report.attempts) and not moved:
            moved.append(True)
            person.lay({0: new + YOURS})

    copier.on_change, table.robot.on_step = change, person.step
    report = copier.copy()
    assert report.ok, report.reason
    assert is_same(np.vstack([LINE[1:], new]), laid(table))
    assert [s for s in said if s.startswith("You ")] == [
        "You have laid 3 snacks. I copy that.",
        "You moved one snack! I move mine, too.",
    ]


def test_a_pattern_is_laid_again_with_nobody_showing_it():
    table, copier, _ = make(scattered(6), np.zeros((0, 2)))
    assert copier.repeat(LINE).ok
    assert is_same(LINE, laid(table))


def test_it_gives_up_if_nobody_lays_anything():
    _, copier, said = make(scattered(3), np.zeros((0, 2)))
    assert not len(copier.copy().lying) and not len(copier.yours) and not said


def test_a_snack_in_the_fingers_stays_there_while_the_arm_looks():
    table, copier, _ = make(np.array([PILE]), LINE)
    copier.hand.get_ready()
    report = Report("copy", 3, np.zeros((0, 2)))
    assert copier._take(report, copier.hand.survey(PILE), [], (0, 0.4, -0.5, 0)) is not None
    assert is_same(LINE, copier._look_over(holding=True))  # and it is not taken for one of the person's
    assert table.data.body("snack0").xpos[2] > 0.05


def test_what_changed_is_said():
    assert reaction(0, 0, 5) == "You have laid 5 snacks. I copy that."
    assert reaction(5, 1, 1).startswith("You moved one snack!")
    assert reaction(5, 2, 0).startswith("You took 2 snacks away.")
    assert reaction(5, 0, 1).startswith("You added one snack.")
    assert reaction(5, 4, 4).startswith("You changed the whole pattern!")


class Says:
    """A language model that gives these answers, one after the other."""

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def __call__(self, messages):
        self.asked.append(messages[-1]["content"])
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps({"say": "Sure."} | reply)


class FakeCopier:
    yours = LINE

    def clear(self):
        return Report("empty table", 0, np.zeros((0, 2)))

    def copy(self):
        return Report("copy", 3, LINE)

    def repeat(self, spots):
        self.repeated = spots
        return Report("pattern", len(spots), spots)


def make_helper(*replies):
    says, memory, copier, said = Says(*replies), Memory(), FakeCopier(), []
    brain = Brain(says, [], memory, patterns={"heart": [8]}, copies=True)
    return Helper(brain, memory, SnackDesk(copier), said.append), says, copier, said


def test_a_shown_pattern_is_remembered_and_laid_again():
    fact = {"action": "remember", "fact": "Grandma makes it at Christmas."}
    helper, says, copier, said = make_helper({"action": "copy"}, fact, "yes")
    helper.hear("Watch me.")
    helper.hear("Remember this, grandma makes it at Christmas.")
    (entry,) = helper.memory.search(kind="told")
    assert np.allclose(helper.memory.shape(entry.id), LINE)
    says.replies = [{"action": "repeat", "number": entry.id, "say": "Eight treats for grandma!"}]
    helper.hear("The one that grandma makes.")
    assert f'{{"action": "repeat", "number": {entry.id}}}' in says.asked[-1]
    assert np.allclose(copier.repeated, LINE)
    assert said[-2:] == ["I remember that one. Here it comes!", "The pattern of 3 snacks is ready."]


def test_another_fact_does_not_keep_the_pattern():
    helper, *_ = make_helper({"action": "copy"}, {"action": "remember", "fact": "Tom hates raisins."}, "no")
    helper.hear("Watch me.")
    helper.hear("Remember that Tom hates raisins.")
    (entry,) = helper.memory.search(kind="told")
    assert helper.memory.shape(entry.id) is None


def test_a_pattern_that_was_never_shown_is_refused():
    brain = Brain(Says(), [], Memory(), copies=True)
    for number in (3, "x", None):
        with pytest.raises(Mistake):
            brain.check(json.dumps({"action": "repeat", "number": number, "say": "Sure."}))
    with pytest.raises(Mistake):  # without a memory there is nothing to repeat
        Brain(Says(), [], copies=True).check(json.dumps({"action": "copy", "say": "Sure."}))


def test_no_wrong_number_is_said():
    assert recalled("Here are your six snacks!", 6) == "Here are your six snacks!"
    assert "eight" not in recalled("I'll lay out eight of them!", 6)
