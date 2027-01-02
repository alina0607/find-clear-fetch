import json

import cv2
import numpy as np
import pytest

from find_clear_fetch.assistant.brain import Brain, Mistake
from find_clear_fetch.assistant.helper import Helper
from find_clear_fetch.assistant.memory import Memory
from find_clear_fetch.learning.grasp_score import NUMBERS, describe
from find_clear_fetch.learning.pattern import KINDS, by_formula, counts, ideal, misfit
from find_clear_fetch.learning.pick_env import Rule
from find_clear_fetch.learning.snack_pictures import cleared, compose, cut_out, outlines
from find_clear_fetch.perception.hand_camera import HEIGHT, USUAL, WIDTH, snack_mask
from find_clear_fetch.perception.snack_net import SeenColours, single_snacks, without_doubles
from find_clear_fetch.perception.snacks import MIDDLE, find_snacks, middles, usual_size
from find_clear_fetch.robot.arranger import (
    CENTRE,
    LOST,
    PILE,
    PILE_AREA,
    VIEWS,
    Arranger,
    Limits,
    Report,
    all_there,
    clearing,
    from_table,
    to_table,
    within,
)
from find_clear_fetch.robot.pick_real import RealPick
from find_clear_fetch.robot.snack_desk import SnackDesk
from find_clear_fetch.robot.snack_hand import (
    GONE,
    LIES,
    ON_THE_WAY,
    STUCK_ON,
    Attempt,
    Lost,
    SnackHand,
    in_fingers,
    lies_at,
    pushes,
    snack_arm,
    under_fingers,
)
from find_clear_fetch.sim.arm import REST, SHOULDER_X
from find_clear_fetch.sim.snack_table import SnackTable, scattered


def quiet(*_):
    pass


def make_hand(spots) -> tuple[SnackTable, SnackHand]:
    table = SnackTable(np.array(spots), USUAL)
    return table, SnackHand(snack_arm(table.robot, USUAL), USUAL, table.look, quiet)


def first_ways(hand, survey):
    return next(hand.grasps(survey, lambda snack: True))[1]


def test_camera_finds_the_way_back_from_pixel_to_table():
    rot, hand = np.eye(3), np.array([0.2, 0.0, 0.2])  # fingers down
    points = np.array([[0.2, 0.0, MIDDLE], [0.22, -0.03, MIDDLE], [0.17, -0.06, MIDDLE]])
    for point, pixel in zip(points, USUAL.project(points, hand, rot), strict=True):
        assert USUAL.on_table(pixel, hand, rot, MIDDLE) == pytest.approx(point[:2], abs=1e-4)


def test_survey_finds_every_snack_and_who_has_room():
    spots = [[0.14, -0.30], [0.158, -0.30], [0.19, -0.33], [0.13, -0.35]]  # the first two nearly touch
    _, hand = make_hand(spots)
    survey = hand.survey(PILE)
    found = np.array([s.spot for s in survey.snacks])
    assert len(found) == 4
    for spot in spots:
        assert np.linalg.norm(found - spot, axis=1).min() < 0.003
    assert sorted(round(s.y, 2) for s in survey.with_room()) == [-0.35, -0.33]
    assert not survey.is_free(under_fingers(0.0, np.array(spots[1]), 0.028, 0.014))
    assert survey.is_free(under_fingers(0.0, np.array(spots[2]), 0.028, 0.014))


def test_snacks_are_picked_up_laid_down_and_reported(monkeypatch):
    table, hand = make_hand(scattered(4, seed=2))
    goals = to_table(np.array([[0.0, 0.3], [0.0, -0.3]]))

    def planner(kind, count, lying):
        away = [np.linalg.norm(from_table(goals)[i] - x) for x in lying for i in range(2)]
        taken = {i % 2 for i, a in enumerate(away) if a < 0.15}
        return from_table(goals)[[i for i in range(2) if i not in taken]]

    monkeypatch.setattr("find_clear_fetch.robot.arranger.misfit", lambda kind, count, lying: None)
    arranger = Arranger(hand, Rule(), planner, quiet)
    reports = []
    arranger.on_change = lambda report: reports.append(len(report.lying))
    report = arranger.arrange("circle", 2)
    assert report.ok and report.reason == "done"
    assert reports[0] == 0 and reports[-1] == 2
    for goal in goals:
        assert np.linalg.norm(table.spots()[:, :2] - goal, axis=1).min() < 0.008
    assert len(report.landed) == 2


def test_snacks_in_the_way_are_carried_back_to_the_pile():
    table, hand = make_hand([[CENTRE[0], CENTRE[1]], [CENTRE[0] + 0.05, CENTRE[1] - 0.03], [0.16, -0.31]])
    report = Arranger(hand, Rule(), None, quiet).clear()
    assert report.reason == "done" and not len(report.lying)
    spots = table.spots()[:, :2]
    assert all(within(spot, PILE_AREA) for spot in spots)
    assert min(np.linalg.norm(a - b) for i, a in enumerate(spots) for b in spots[:i]) > 0.022


def test_closing_on_nothing_is_noticed():
    _, hand = make_hand([[0.16, -0.31]])
    hand.get_ready()
    survey = hand.survey(PILE)
    assert hand.hover(first_ways(hand, survey))
    assert not hand.close_gently()  # still high above it


def test_a_push_goes_into_free_space():
    heap = np.array([[0.15, -0.30], [0.166, -0.30], [0.158, -0.285]])
    options = pushes(heap, PILE_AREA)
    assert options
    for spot, start, stop in options:
        others = heap[np.linalg.norm(heap - spot, axis=1) > 1e-6]
        assert np.linalg.norm(others - start, axis=1).min() > 0.017
        assert np.linalg.norm(stop - start) > 0.02
    assert not pushes(np.array([[0.15, -0.30], [0.2, -0.35]]), PILE_AREA)  # they have room already


def test_patterns_stand_upright_for_the_person_opposite():
    top = to_table(np.array([[0.0, 1.0]]))[0]
    assert top[0] < CENTRE[0] and top[1] == pytest.approx(CENTRE[1])
    places = np.random.default_rng(0).normal(size=(5, 2))
    np.testing.assert_allclose(from_table(to_table(places)), places)
    np.testing.assert_allclose(from_table(to_table(places, True), True), places)
    # seen from behind the arm, the top is the far end, and the right stays on the right
    assert to_table(np.array([[0.0, 1.0]]), True)[0][0] > CENTRE[0]
    assert to_table(np.array([[1.0, 0.0]]), True)[0][1] < CENTRE[1]


class Says:
    """A language model with a fixed reply."""

    def __init__(self, **reply):
        self.reply = json.dumps({"say": "Sure."} | reply)

    def __call__(self, messages):
        self.system, self.asked = messages[0]["content"], messages[-1]["content"]
        return self.reply


PATTERNS = {kind: counts(kind) for kind in KINDS}


def test_a_spoken_wish_becomes_a_pattern():
    class FakeArranger:
        def clear(self):
            return Report("empty table", 0, np.zeros((0, 2)))

        def arrange(self, kind, count):
            self.asked = kind, count
            return Report(kind, count, np.zeros((count, 2)))

    arranger, heard, memory = FakeArranger(), [], Memory(":memory:")
    brain = Brain(Says(action="arrange", pattern="Heart", count=0), [], memory, patterns=PATTERNS)
    Helper(brain, memory, SnackDesk(arranger), heard.append).hear("Something for my husband, please.")
    assert arranger.asked == ("heart", 8)
    assert heard == ["Sure.", "Your heart of 8 snacks is ready."]


def test_a_failure_is_not_forgotten():
    class Unlucky:
        def arrange(self, kind, count):
            return False, "I laid 3 of 8 snacks and stopped: I missed too often."

        def look(self):
            return []

    says, memory = Says(action="arrange", pattern="circle", count=8), Memory(":memory:")
    helper = Helper(Brain(says, [], memory, patterns=PATTERNS), memory, Unlucky(), quiet)
    helper.hear("A circle of eight, please.")
    helper.hear("What did you just do?")
    assert "I failed to lay out the circle: I laid 3 of 8" in says.asked


def test_impossible_patterns_are_refused():
    brain = Brain(Says(), [], patterns=PATTERNS)
    for wrong in (
        {"pattern": "dragon"},
        {"pattern": "heart", "count": 40},
        {"pattern": "heart", "count": "x"},
    ):
        with pytest.raises(Mistake):
            brain.check(json.dumps({"action": "arrange", "say": "Sure."} | wrong))


def test_without_snacks_nothing_changes_for_the_language_model():
    says = Says(action="answer")
    Brain(says, ["mouse"]).decide("Hello", [])
    assert "arrange" not in says.system and "pattern" not in says.system
    with pytest.raises(Mistake):
        Brain(says, ["mouse"]).check(json.dumps({"action": "arrange", "pattern": "heart", "say": "Sure."}))


def test_the_arm_asks_before_it_moves():
    ok, message = SnackDesk(None, allow=lambda what: False).arrange("heart", 12)
    assert not ok and "not allowed" in message


def test_touching_snacks_are_counted_by_size():
    """Two flat ones side by side form a bar without a neck, as in a picture from the real arm."""
    rot, hand = np.eye(3), np.array([0.2, 0.0, 0.22])
    picture = np.full((HEIGHT, WIDTH, 3), (166, 175, 208), np.uint8)
    picture[200:228, 300:370] = (5, 12, 58)
    picture[320:350, 200:232] = (5, 12, 58)
    snacks, _ = find_snacks(picture, USUAL, hand, rot)
    assert len(snacks) == 3


def test_two_views_leave_no_blind_spot_behind_the_fingers():
    """In real pictures the open fingers cover these columns down to row 118."""
    _, hand = make_hand([[0.16, -0.31]])
    hand.get_ready()
    surveys = [hand.survey(view) for view in VIEWS]
    spots = [to_table(ideal(kind, 12)) for kind in KINDS]
    for spot in np.concatenate(spots):
        open_views = 0
        for view in surveys:
            u, v = view.camera.project(np.array([[*spot, MIDDLE]]), view.hand, view.rot)[0]
            behind = v < 118 and (180 < u < 285 or 360 < u < 440)
            open_views += view.sees(spot) and not behind
        assert open_views


def test_warm_motors_get_a_break():
    _, hand = make_hand([[0.16, -0.31]])
    warm, breaks = iter([True, False]), []
    hand.arm.robot.is_warm = lambda: next(warm)
    hand.arm.robot.take_break = lambda: breaks.append("off")
    hand.cool_down()
    hand.cool_down()
    assert breaks == ["off"]
    assert np.allclose(hand.arm.robot.commanded, REST, atol=0.02)


def test_the_snack_that_spoils_the_pattern_is_found():
    heart = ideal("heart", 12)
    assert misfit("heart", 12, heart) is None and misfit("heart", 12, heart[:5]) is None
    moved = heart.copy()
    moved[4] = moved[3] + [0.05, 0.12]  # 13 mm from its neighbour
    assert misfit("heart", 12, moved) == 4
    assert misfit("heart", 12, np.vstack([heart, [[0.0, -0.2]]])) == 12
    moved[4] = [0.0, -0.2]
    assert misfit("heart", 12, moved) == 4


def test_a_snack_in_the_wrong_place_is_laid_again():
    circle = ideal("circle", 8)
    wrong = circle.copy()
    wrong[2] = [0.0, 0.0]
    table, hand = make_hand([*to_table(wrong), [0.16, -0.31]])
    report = Arranger(hand, Rule(), by_formula, quiet).arrange("circle", 8)
    assert report.ok and report.repairs == 1 and len(report.attempts) == 1
    assert np.linalg.norm(table.spots()[:, :2] - to_table(circle[[2]])[0], axis=1).min() < 0.01


def test_no_joint_whips_round_during_an_attempt(monkeypatch):
    """The real arm refuses jumps, which a small movement of a stretched arm can ask for."""
    _, hand = make_hand([[0.16, -0.31]])
    hand.get_ready()
    pick = RealPick(hand.arm, hand.camera, hand.look)
    before = hand.arm.robot.commanded.copy()
    monkeypatch.setattr("find_clear_fetch.robot.pick_real.follow", lambda arm, joints, *_: joints + 0.6)
    pick.step(np.zeros(5))
    assert np.abs(hand.arm.robot.commanded - before).max() < np.radians(4.0) * 5


def test_only_misses_in_a_row_make_it_give_up():
    _, hand = make_hand([[0.16, -0.31]])
    arranger = Arranger(hand, Rule(), None, quiet)
    hit, miss = Attempt(True, 1.0, 10, 0.04, 0.0), Attempt(False, 1.0, 10, 0.02, 0.0)
    report = Report("heart", 12, np.zeros((0, 2)), attempts=[miss, miss, hit, miss, miss])
    assert arranger._go_on(report, 4, None, PILE_AREA, Limits(2, 0))
    report.attempts.append(miss)
    assert not arranger._go_on(report, 5, None, PILE_AREA, Limits(2, 0))
    assert report.reason == "I missed too often"


def test_two_overlapping_snacks_are_not_placed_too_close_together():
    """Their necks lie 10 mm apart, so near that no way to push them apart would be found."""
    mask = np.zeros((480, 640), np.uint8)
    for middle in ((300, 240), (320, 225)):
        cv2.circle(mask, middle, 17, 1, -1)
    usual = np.pi * 17**2
    found = middles(mask, usual * 0.85)
    assert len(found) == 2 and np.hypot(found[0][0] - found[1][0], found[0][1] - found[1][1]) > 22


def test_a_snack_that_sticks_to_the_fingers_is_shaken_off(monkeypatch):
    _, hand = make_hand([[0.16, -0.31]])
    hand.get_ready()
    survey = hand.survey(PILE)
    assert hand.hover(first_ways(hand, survey))
    attempt, _ = hand.attempt(Rule())
    nothing = np.zeros((0, 2))
    assert attempt.held and hand.outcome(np.array(CENTRE), nothing) == STUCK_ON  # held looks the same
    shaken = []
    monkeypatch.setattr(hand, "outcome", lambda *_: STUCK_ON)
    monkeypatch.setattr(hand, "shake", lambda: shaken.append(hand.arm.robot.commanded_gripper))
    with pytest.raises(Lost, match=STUCK_ON):
        hand.lay(np.array(CENTRE), nothing, attempt.jaw)
    assert len(shaken) == 1  # not again and again


def with_a_snack(spot=(0.16, -0.31)):
    table, hand = make_hand([spot])
    hand.get_ready()
    assert hand.hover(first_ways(hand, hand.survey(PILE)))
    attempt, _ = hand.attempt(Rule())
    assert attempt.held
    return table, hand, attempt.jaw


def lose(table, hand, monkeypatch, turns):
    """Lose the snack in the hand during the turns with these numbers, counted from 0."""
    go, count = hand.go, iter(range(1000))

    def careless(q):
        far = abs(q[0] - hand.arm.robot.commanded[0]) > 0.8  # from the pile to the pattern
        held = [i for i, s in enumerate(table.spots()) if s[2] > 0.03]
        if far and held and next(count) in turns:
            table.put(held[0], (0.20, -0.10))  # between the two
        go(q)

    monkeypatch.setattr(hand, "go", careless)


def test_a_snack_lost_on_the_way_is_noticed_before_it_is_laid_down(monkeypatch):
    table, hand, jaw = with_a_snack()
    lose(table, hand, monkeypatch, {0})
    lowered = []
    monkeypatch.setattr(hand, "lower", lambda way: lowered.append(way))
    with pytest.raises(Lost, match=ON_THE_WAY):
        hand.lay(np.array(CENTRE), np.zeros((0, 2)), jaw)
    assert not lowered


def test_a_held_snack_is_checked_in_no_time():
    _, hand, _ = with_a_snack()
    before = hand.arm.robot.now()
    assert hand.close_gently()
    assert hand.arm.robot.now() - before < 0.3


def test_one_picture_tells_whether_the_snack_lies_there():
    table, hand, jaw = with_a_snack()
    spot, nothing = np.array(CENTRE), np.zeros((0, 2))
    assert hand.lay(spot, nothing, jaw)
    assert hand.outcome(spot, nothing) == LIES
    table.put(0, spot + [0.011, 0.0])  # not exact, but laid
    assert hand.outcome(spot, nothing) == LIES
    table.put(0, (0.16, -0.31))
    assert hand.outcome(spot, nothing) == GONE
    assert hand.outcome(spot, spot[None] + [0.0, 0.022]) == LIES  # so close to another one nobody can tell


def test_what_is_not_there_is_shaken_off_and_looked_for_again(monkeypatch):
    """A snack hung on one finger once, seen neither there nor missed on the table, and fell off elsewhere."""
    _, hand, jaw = with_a_snack()
    seen, shaken = iter([GONE, LIES]), []
    monkeypatch.setattr(hand, "outcome", lambda *_: next(seen))
    monkeypatch.setattr(hand, "shake", lambda: shaken.append(1))
    assert hand.lay(np.array(CENTRE), np.zeros((0, 2)), jaw)
    assert len(shaken) == 1


def arrange_two(monkeypatch, turns, most_misses=3):
    table, hand = make_hand(scattered(5, seed=2))
    lose(table, hand, monkeypatch, turns)
    goals = np.array([[0.0, 0.3], [0.0, -0.3]])

    def planner(kind, count, lying):
        return np.array([g for g in goals if all(np.linalg.norm(g - x) > 0.15 for x in lying)])

    monkeypatch.setattr("find_clear_fetch.robot.arranger.misfit", lambda kind, count, lying: None)
    said = []
    return table, Arranger(hand, Rule(), planner, said.append).arrange("circle", 2, most_misses), said


def test_a_lost_snack_is_replaced(monkeypatch):
    table, report, said = arrange_two(monkeypatch, {0})
    assert report.ok and report.lost == [ON_THE_WAY] and said.count(LOST) == 1
    assert len(report.landed) == 2 and max(report.landed) < 0.012  # nothing is learned from the lost one


def test_it_stops_if_it_loses_every_snack(monkeypatch):
    _, report, _ = arrange_two(monkeypatch, range(1000), most_misses=1)
    assert not report.ok and "lost too many" in report.reason and len(report.lost) == 2


def test_shaking_leaves_a_loose_snack_in_place():
    table, hand = make_hand([[0.16, -0.31]])
    hand.get_ready()
    survey = hand.survey(PILE)
    assert hand.hover(first_ways(hand, survey))
    attempt, _ = hand.attempt(Rule())
    real, looks = hand.outcome, iter([STUCK_ON, LIES])
    hand.outcome = lambda *_: next(looks)
    assert hand.lay(np.array(CENTRE), np.zeros((0, 2)), attempt.jaw)
    assert np.linalg.norm(table.spots()[0, :2] - CENTRE) < 0.012
    assert real(np.array(CENTRE), np.zeros((0, 2))) == LIES


class LikesFar:
    """Stands in for the scorer: prefers the snack farthest from the arm."""

    def chances(self, grasps):
        return np.array([0.6 + 0.1 * g[-NUMBERS] for g in grasps])


def test_the_scorer_decides_which_snack_comes_first():
    spots = [[0.14, -0.24], [0.13, -0.32]]
    _, hand = make_hand(spots)
    survey = hand.survey(PILE)
    by_rule = [snack.y for snack, _ in hand.grasps(survey, lambda s: True)]
    hand.scorer = LikesFar()
    by_score = [snack.y for snack, _ in hand.grasps(survey, lambda s: True)]
    assert by_rule == by_score[::-1] and len(by_rule) == 2


def test_a_grasp_that_will_fail_is_not_offered():
    _, hand = make_hand([[0.14, -0.24]])
    hand.scorer = LikesFar()
    hand.scorer.chances = lambda grasps: np.full(len(grasps), 0.1)
    assert not list(hand.grasps(hand.survey(PILE), lambda s: True))


def test_a_grasp_looks_the_same_wherever_the_arm_turns():
    spots, radii = np.array([[0.20, 0.0], [0.22, 0.01]]), np.full(2, 0.008)
    c, s = np.cos(0.7), np.sin(0.7)
    turned = (spots - [SHOULDER_X, 0]) @ np.array([[c, s], [-s, c]]) + [SHOULDER_X, 0]
    a, b = describe(spots, radii, 0, (0.3, 0.1, 0.5)), describe(turned, radii, 0, (1.0, 0.1, 0.5))
    assert np.abs(a[-NUMBERS:] - b[-NUMBERS:]).max() < 1e-5
    assert (a != b)[:-NUMBERS].mean() < 0.02


def test_made_up_pictures_label_what_they_show():
    table = np.full((HEIGHT, WIDTH, 3), (165, 175, 205), np.uint8)
    real = table.copy()
    cv2.circle(real, (300, 300), 14, (15, 20, 70), -1)
    snacks = cut_out(real)
    assert len(snacks) == 1 and not snack_mask(cleared(real)).any()
    rng, shown = np.random.default_rng(0), 0
    for _ in range(5):
        picture, owner = compose(rng, [table], snacks)
        found = outlines(owner)
        assert picture.shape == real.shape and len(found) <= owner.max()
        for label in found:
            x, y, w, h = label["bbox"]
            assert (owner[y : y + h, x : x + w] > 0).sum() >= label["area"]
        shown += len(found)
    assert shown > 5


def test_one_snack_is_not_counted_twice():
    masks = np.zeros((3, 40, 40), bool)
    masks[0, 5:20, 5:20], masks[1, 6:20, 5:20], masks[2, 17:32, 5:20] = True, True, True
    assert len(without_doubles(masks)) == 2


def test_the_fast_helper_learns_any_snack_colour_from_the_outlines():
    table = np.full((HEIGHT, WIDTH, 3), (150, 155, 185), np.uint8)
    for colour in ((8, 6, 50), (40, 160, 60)):  # chocolate and green
        helper, picture, mask = SeenColours(), table.copy(), np.zeros((HEIGHT, WIDTH), bool)
        assert helper.chance is None
        helper.learn(picture, mask)
        assert helper.chance is None  # nothing seen, nothing learned
        mask[200:225, 300:325] = True
        picture[mask] = colour
        helper.learn(picture, mask)
        later, moved = table.copy(), np.zeros_like(mask)
        moved[300:360, 100:160] = True  # nearer and elsewhere
        later[moved], later[100:130, 400:430] = colour, (75, 78, 92)  # and a shadow
        found = helper.mask(later) > 0
        assert (found & moved).sum() > 0.9 * moved.sum() and (found & ~moved).sum() < 0.1 * moved.sum()


def test_an_outline_around_two_touching_snacks_counts_as_two():
    outline = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.circle(outline, (300, 200), 16, 1, -1)
    assert len(single_snacks(outline, 900)) == 1
    cv2.circle(outline, (332, 200), 16, 1, -1)
    assert np.allclose(sorted(s[0] for s in single_snacks(outline, 900)), [300, 332], atol=3)


def test_a_snack_that_hangs_on_one_finger_is_noticed():
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.circle(mask, (320, 100), 16, 1, -1)  # one on the table, seen between the fingers
    assert not in_fingers(mask, 900)
    mask[:] = 0
    mask[42:128, 262:304] = 1  # as in the picture in which it was missed
    assert in_fingers(mask, 900)


def test_crumbs_on_the_fingers_are_no_snack_when_it_lies_on_the_table():
    mask, there, usual = np.zeros((HEIGHT, WIDTH), np.uint8), np.array([330.0, 130.0]), np.pi * 17**2
    mask[42:100, 262:304] = 1  # crumbs
    assert in_fingers(mask, 900) and not lies_at(mask, there, usual)
    cv2.circle(mask, (333, 133), 16, 1, -1)
    assert lies_at(mask, there, usual)
    mask[:] = 0
    cv2.circle(mask, (333, 133), 30, 1, -1)  # so large that it hangs above the table
    assert not lies_at(mask, there, usual)


def test_a_second_look_is_only_needed_when_something_is_missing():
    lying = np.array([[0.20, 0.10], [0.25, 0.10]])
    assert all_there(lying, lying + 0.004)
    assert not all_there(np.vstack([lying, [0.30, 0.10]]), lying)
    assert not all_there(lying, np.zeros((0, 2)))


def test_a_look_can_be_used_again_without_the_snack_that_was_taken():
    spots = np.array([[0.14, -0.30], [0.19, -0.33]])
    _, hand = make_hand(spots)
    survey = hand.survey(PILE)
    taken = min(survey.snacks, key=lambda s: np.linalg.norm(s.spot - spots[0]))
    rest = survey.without(taken)
    assert len(survey.snacks) == 2 and [round(s.x, 2) for s in rest.snacks] == [0.19]
    assert rest.is_free(np.array([taken.spot])) and not survey.is_free(np.array([taken.spot]))
    assert not rest.is_free(spots[1:])


def test_the_pile_is_looked_at_again_after_a_while_or_a_miss():
    _, hand = make_hand([[0.14, -0.30]])
    arranger, fresh, looks = Arranger(hand, None, None, quiet), hand.survey(PILE), []
    hand.survey = lambda *_: looks.append(1) or fresh
    picked = Report("heart", 8, np.zeros((0, 2)), attempts=[None])
    assert arranger._look_at_pile(picked) is fresh
    arranger.pile = old = fresh.without(fresh.snacks[0])  # after a pick that worked
    assert [arranger._look_at_pile(picked) is old for _ in range(3)] == [True, True, False]
    arranger.pile = None  # after a miss
    assert arranger._look_at_pile(picked) is fresh and len(looks) == 3


def test_the_robot_says_what_it_does():
    said = []
    _, hand = make_hand(scattered(4, seed=2))
    goals = np.array([[0.0, 0.3], [0.0, -0.3]])
    arranger = Arranger(hand, Rule(), lambda kind, count, lying: goals[len(lying) :], said.append)
    arranger.clear()
    arranger.arrange("heart", 2)
    assert said[0] == "I see 4 snacks in the pile. I need 2 for the heart."  # nothing had to be cleared away
    assert "I have laid 1 of 2 snacks." in said
    assert clearing(1, first=True).startswith("First I clear the table. One snack lies")


def test_pictures_are_taken_when_the_hand_hangs_still():
    _, hand = make_hand([[0.16, -0.31]])
    turning, steps = iter([0.10, 0.05, 0.02, 0.019, 0.5]), []
    hand.arm.robot.joints = lambda: np.full(5, next(turning))
    hand.arm.step = steps.append
    hand.wait_until_still()
    assert len(steps) == 3


def test_the_robot_looks_before_it_says_how_many_snacks_there_are():
    _, hand = make_hand(np.vstack([scattered(4, seed=2), CENTRE]))
    said, script = [], iter(['{"action": "look", "say": "I see nothing."}'])
    brain = Brain(lambda messages: next(script), [], Memory(":memory:"), patterns=PATTERNS)
    desk = SnackDesk(Arranger(hand, Rule(), None, quiet))
    Helper(brain, brain.memory, desk, said.append).hear("How many snacks do you see?")
    assert said == [
        "Let me have a look.",
        "I see 4 snacks in the pile and one snack on the side where I build.",
    ]
    assert brain.result == said[1]


def test_a_snack_in_the_corner_of_the_picture_is_not_put_elsewhere():
    """The lens formula has no answer there. A snack in the pile was once counted as part of the pattern."""
    _, hand = make_hand([[0.16, -0.31]])
    hand.get_ready()
    hand.survey(VIEWS[0])
    pose = hand.pose()
    assert not USUAL.is_sure((22, 12), *pose, MIDDLE)
    assert all(USUAL.is_sure(p, *pose, MIDDLE) for p in ((320, 240), (60, 240), (580, 240), (320, 460)))


def test_a_snack_seen_from_several_sides_counts_once():
    table = np.vstack([scattered(12, seed=3), [[0.33, -0.16], [0.02, -0.40]], CENTRE])
    _, hand = make_hand(table)
    assert Arranger(hand, None, None, quiet).count() == (14, 1)


def test_snacks_on_the_table_behind_the_fingers_do_not_stick():
    """Several times the arm shook its empty fingers because it saw the snacks lying behind them."""
    _, hand = make_hand([[0.16, -0.31]])
    hand.get_ready()
    hand.survey(PILE)
    pose = hand.pose()
    behind = np.array([hand.camera.on_table(p, *pose, MIDDLE) for p in ((310, 85), (335, 115), (355, 145))])
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for spot in behind:
        pixel = hand.camera.project(np.array([[*spot, MIDDLE]]), *pose)[0]
        cv2.circle(mask, tuple(int(p) for p in pixel), 24, 1, -1)
    hand.mask, hand.look = lambda picture: mask, lambda: None
    away = np.array([0.3, 0.2])
    assert hand.outcome(away, np.zeros((0, 2))) == STUCK_ON
    assert hand.outcome(away, behind) == LIES


def test_what_is_put_away_gets_room():
    _, hand = make_hand([[0.16, -0.31]])
    others, laid = np.array(scattered(12, seed=5)), []
    hand.lay = lambda spot, *_: laid.append(spot) or True
    spot = Arranger(hand, None, None, quiet)._put_away(others, 0.3)
    assert np.linalg.norm(others - spot, axis=1).min() > 0.035


def test_it_asks_how_many_when_it_heard_no_number():
    says = iter(['{"action": "arrange", "pattern": "heart", "count": 0, "say": "Sure."}'])
    brain = Brain(lambda messages: next(says), [], patterns=PATTERNS, ask_number=True)
    decision = brain.decide("Could you lay out a heart for me, please?", [])
    assert decision.action == "ask" and "8 or 12" in decision.say
    assert "8 or 12" in brain.history[-1]["content"]  # so that "Twelve" makes sense to it afterwards


def test_it_does_not_take_a_number_from_earlier():
    says = iter(['{"action": "arrange", "pattern": "heart", "count": 16, "say": "I use 16."}'] * 2)
    brain = Brain(lambda messages: next(says), [], patterns=PATTERNS, ask_number=True)
    first, again = (brain.decide("Could you build a heart for me, please?", []) for _ in range(2))
    assert first.action == again.action == "ask" and first.say != again.say and "8 or 12" in again.say


def test_a_dozen_is_a_number():
    says = '{"action": "arrange", "pattern": "heart", "count": 12, "say": "Sure."}'
    brain = Brain(lambda messages: says, [], patterns=PATTERNS, ask_number=True)
    for request in ("A heart with a dozen snacks", "Twelve.", "12"):
        assert brain.decide(request, []).count == 12


def test_asking_for_a_heart_is_not_a_question_about_the_table():
    look = '{"action": "look", "say": "Let me see."}'
    says = iter([look, '{"action": "arrange", "pattern": "heart", "count": 0, "say": "Sure."}', look])
    brain = Brain(lambda messages: next(says), [], patterns=PATTERNS, ask_number=True)
    assert brain.decide("Could you build a heart for me, please?", []).action == "ask"
    assert brain.decide("How many snacks do you see for a heart?", []).action == "look"


def test_a_snack_has_a_size_everywhere_in_the_picture():
    """At the edge a part of it can lie beyond what the lens formula covers. That stopped the program once."""
    _, hand = make_hand([[0.16, -0.31]])
    hand.get_ready()
    hand.survey(PILE)
    (at, rot), mask = hand.pose(), np.ones((HEIGHT, WIDTH), np.uint8)
    sizes, beyond = [], 0
    for u in range(0, WIDTH, 16):
        for v in range(0, HEIGHT, 16):
            sizes.append(usual_size(USUAL, at, rot, (u, v)))
            spot = USUAL.on_table((u, v), at, rot, MIDDLE)
            rim = USUAL.project(np.array([[*(spot + d), MIDDLE] for d in (0.012, -0.012)]), at, rot)
            beyond += np.isnan(rim).any()
            hand._leave_out(mask, spot[None], at, rot)
    assert beyond and np.isfinite(sizes).all() and min(sizes) > 0


def test_it_can_have_a_usual_number():
    says = '{"action": "arrange", "pattern": "heart", "count": 16, "say": "I use 16."}'
    brain = Brain(lambda messages: says, [], patterns=PATTERNS, ask_number=True, usual=12)
    decision = brain.decide("Could you lay out a heart for me, please?", [])
    assert decision.action == "arrange" and decision.count == 12 and "12" in decision.say
    asked = Brain(lambda messages: says.replace("16", "12"), [], patterns=PATTERNS, ask_number=True)
    assert asked.decide("Twelfth.", []).count == 12  # what "Twelve" was taken for
