import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from tracefault.scoring.evaluate import (
    Item,
    Verdict,
    accuracy,
    breakdown,
    calibration,
    categories,
    chance,
    compare,
    compare_brier,
    distance_bin,
    exact,
    fixed_position,
    interval,
    length_bin,
    macro_f1,
    near,
    position_bias,
    stability,
)

NUMBERS = (2, 5, 6, 9)  # Gaps, so numbers and positions differ.


def item(i, gold=5, group=None, domain="x", numbers=NUMBERS):
    positions = {n: p for p, n in enumerate(numbers, start=1)}
    return Item(f"t{i}", domain, group or f"g{i}", gold, "c", positions, len(numbers))


def verdicts(*rows):
    return {f"t{i}": row for i, row in enumerate(rows)}


def ok(number, confidence=None):
    return Verdict("ok", number, confidence)


BAD, LOST = Verdict("invalid"), Verdict("resource")


def test_verdicts_must_be_consistent():
    for args in (("ok", None), ("invalid", 3), ("resource", 3)):
        with pytest.raises(ValueError):
            Verdict(*args)


def test_near_uses_ordered_position_not_step_numbers():
    i = item(0, gold=5)
    assert near(i, ok(2)) and near(i, ok(6)) and not near(i, ok(9))
    assert not exact(i, ok(2)) and exact(i, ok(5))
    assert not near(i, BAD) and not exact(i, LOST)


def test_failures_count_as_misses_and_resource_failures_leave_completed_view():
    items = [item(i) for i in range(4)]
    result = accuracy(items, verdicts(ok(5), ok(6), BAD, LOST))
    assert result["all"]["estimate"] == 0.25 and result["all"]["n"] == 4
    assert result["completed"]["estimate"] == pytest.approx(1 / 3)
    assert result["all_within_one"]["estimate"] == 0.5
    assert (result["resource_failures"], result["invalid_replies"]) == (1, 1)


def test_comparison_cohorts():
    items = [item(i) for i in range(4)]
    a = verdicts(ok(5), ok(5), ok(2), ok(5))
    b = verdicts(ok(5), BAD, ok(5), LOST)
    result = compare(items, a, b, margin=0.05)
    # An invalid reply stays in the matched cohort. A resource failure does not.
    assert result["matched"]["n"] == 3 and result["matched"]["estimate"] == 0
    assert result["all"]["n"] == 4 and result["all"]["estimate"] == 0.25
    assert (
        result["all"]["only_first_correct"] == 2 and result["all"]["only_second_correct"] == 1
    )
    flipped = compare(items, b, a, margin=0.05)
    assert flipped["all"]["estimate"] == -0.25
    assert flipped["all"]["low"] == pytest.approx(-result["all"]["high"])


def test_margin_uses_the_lower_bound():
    items = [item(i) for i in range(20)]
    same = verdicts(*[ok(5)] * 20)
    worse = verdicts(*[ok(2 if i < 6 else 5) for i in range(20)])
    assert compare(items, same, same, 0.05)["all"]["above_margin"]
    assert not compare(items, worse, same, 0.05)["all"]["above_margin"]


def test_interval_is_deterministic_and_matches_theory():
    items = [item(i) for i in range(400)]
    values = [i % 2 for i in range(400)]
    one = interval(items, values)
    assert one == interval(items, values)
    expected = 1.96 * math.sqrt(0.25 / 400)
    assert one["high"] - 0.5 == pytest.approx(expected, rel=0.06)
    assert 0.5 - one["low"] == pytest.approx(expected, rel=0.06)


def test_interval_resamples_whole_groups():
    values = [i // 10 % 2 for i in range(200)]
    alone = interval([item(i) for i in range(200)], values)
    grouped = interval([item(i, group=f"g{i // 10}") for i in range(200)], values)
    assert grouped["groups"] == 20 and alone["groups"] == 200
    width = [r["high"] - r["low"] for r in (alone, grouped)]
    assert width[1] / width[0] == pytest.approx(math.sqrt(10), rel=0.1)


def test_interval_keeps_domain_sizes_fixed():
    # All variation is between domains, so resampling within them must give zero width.
    items = [item(i, domain="x" if i < 10 else "y") for i in range(40)]
    result = interval(items, [i < 10 for i in range(40)])
    assert result["low"] == result["high"] == result["estimate"] == 0.25


def test_interval_edge_cases():
    assert interval([], [])["estimate"] is None
    with pytest.raises(ValueError):
        interval([item(0)], [])


def test_simple_baselines():
    items = [item(0), item(1, numbers=(1, 5))]
    assert chance(items)["estimate"] == pytest.approx((1 / 4 + 1 / 2) / 2)
    steps = {"t0": NUMBERS, "t1": (1, 5)}
    assert [v.number for v in fixed_position(items, steps, 0).values()] == [2, 1]
    assert [v.number for v in fixed_position(items, steps, -1).values()] == [9, 5]


def test_calibration_by_hand():
    items = [item(i) for i in range(5)]
    rows = verdicts(ok(5, 1.0), ok(2, 0.9), ok(5, 0.1), ok(2), BAD)
    result = calibration(items, rows)
    assert result["coverage"] == 3
    assert result["brier"]["estimate"] == pytest.approx((0 + 0.81 + 0.81) / 3)
    assert [b["n"] for b in result["bins"]] == [1, 0, 0, 0, 2]
    assert result["ece"] == pytest.approx(1 / 3 * 0.9 + 2 / 3 * 0.45)
    empty = calibration(items, verdicts(*[BAD] * 5))
    assert empty["coverage"] == 0 and empty["ece"] is None


def test_brier_comparison_needs_the_same_choice():
    items = [item(0), item(1)]
    raw, fitted = verdicts(ok(5, 0.5), ok(2, 0.5)), verdicts(ok(5, 1.0), ok(2, 0.0))
    assert compare_brier(items, fitted, raw)["estimate"] == pytest.approx(-0.25)
    with pytest.raises(ValueError, match="identical"):
        compare_brier(items, raw, verdicts(ok(6, 0.5), ok(2, 0.5)))


def test_stability_separates_changes_from_lost_answers():
    items = [item(i) for i in range(6)]
    base = verdicts(ok(5), ok(5), ok(5), ok(5), LOST, BAD)
    after = verdicts(ok(5), ok(6), BAD, LOST, ok(5), ok(5))
    result = stability(items, base, after)
    assert result["changed"]["n"] == 2 and result["changed"]["estimate"] == 0.5
    assert result["changed_or_lost"]["n"] == 4 and result["changed_or_lost"]["estimate"] == 0.75
    assert (result["lost_invalid"], result["lost_resource"]) == (1, 1)


def test_position_bias_and_breakdowns():
    items = [item(0), item(1)]
    assert position_bias(items, verdicts(ok(2), BAD))["estimate"] == pytest.approx(-1 / 3)
    assert distance_bin(item(0)) == "0 to 4" and length_bin(item(0)) == "up to 25"
    long = item(0, gold=1, numbers=tuple(range(1, 46)))
    assert distance_bin(long) == "15+" and length_bin(long) == "45+"
    table = breakdown(items, verdicts(ok(5), BAD), lambda i: i.category)
    assert table == {"c": {"correct": 1, "n": 2}}


def test_macro_f1_by_hand():
    truth = ["a", "a", "b", "c"]
    # a: 2*1/(2+1), b: 2*1/(1+2), c: never guessed. The guess "z" is outside the annotations.
    assert macro_f1(truth, ["a", "b", "b", None]) == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)
    assert macro_f1(truth, truth) == 1 and macro_f1(truth, ["z"] * 4) == 0


def test_categories_need_the_right_step_for_joint_credit():
    items = [Item(f"t{i}", "x", f"g{i}", 5, c, {2: 1, 5: 2}, 2) for i, c in enumerate("aabu")]
    chosen = {"t0": 5, "t1": 2, "t2": 5, "t3": None}
    labels = {("t0", 5): "a", ("t1", 2): "a", ("t2", 5): "a"}
    result = categories(items, chosen, labels, {"a": "plan", "b": "plan"})
    assert result["category"]["estimate"] == 0.5 and result["joint"]["estimate"] == 0.25
    # Category b was called a, which is wrong natively but shares the broad label.
    assert result["broad"]["n"] == 3 and result["broad"]["estimate"] == 1
    assert result["unlabelled"] == 1
