import sys

sys.path.insert(0, "scripts")
from check_range import judge  # noqa: E402

LIMITS = (1000, 3000)


def test_both_ends_must_be_reached():
    assert judge("elbow_flex", (1040, 2960), LIMITS) == "ok"
    assert judge("elbow_flex", (1040, 2000), LIMITS) == "not at both ends yet"


def test_wrong_limits_are_noticed():
    assert judge("elbow_flex", (700, 2000), LIMITS) == "beyond the limit"


def test_the_wrist_roll_only_has_to_turn():
    assert judge("wrist_roll", (2000, 2010), LIMITS) == "turn it"
    assert judge("wrist_roll", (1500, 2500), LIMITS) == "ok"
