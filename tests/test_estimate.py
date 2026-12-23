"""Estimating a big task from a part (openbench.estimate, experiment)."""

from __future__ import annotations

import json
import math

import pytest

from openbench.estimate import (
    JOINING_NOT_MEASURED,
    MIN_FINISHED_JOBS,
    NOT_A_TESTED_RANGE,
    FinishedJob,
    Measured,
    Part,
    choose_parts,
    conformal_rank,
    predict_whole,
    replay_finished_job,
)
from openbench.performance import PricingConfig

PRICES = PricingConfig(prompt_cost_per_1k_tokens=1.0, completion_cost_per_1k_tokens=2.0)
#: Three typical parts (600 in all) and one hard part of 400.
PARTS = [Part("a", 100), Part("b", 200), Part("c", 300), Part("d", 400, "hard")]
TESTED = [Measured("b", 1000, 500, 10, 0.9), Measured("d", 2000, 3000, 60, 0.5)]
ALL = [
    Measured("a", 700, 300, 7, 0.8), Measured("b", 1000, 500, 10, 0.9),
    Measured("c", 1300, 900, 20, 1.0), Measured("d", 2000, 3000, 60, 0.5),
]


def jobs(count: int, **fields) -> list[FinishedJob]:
    """Finished jobs whose true totals are 1%, 2%, 3%... above the estimate."""
    values = [100 + i for i in range(1, count + 1)]
    return [
        FinishedJob(f"j{i}", 100, v, 100, v, 0.5, 0.5 + i / 100, **fields)
        for i, v in enumerate(values, start=1)
    ]


def codes(result) -> list[str]:
    return [warning["code"] for warning in result["warnings"]]


# --- the estimate ---------------------------------------------------------------------------


def test_hand_worked_totals():
    result = predict_whole(PARTS, TESTED, PRICES)
    # Typical: b is 200 of 600, so three times b. Hard: d is all of it.
    assert result["input_tokens"] == pytest.approx(3 * 1000 + 2000)
    assert result["output_tokens"] == pytest.approx(3 * 500 + 3000)
    assert result["cost"]["amount"] == pytest.approx(5.0 * 1.0 + 4.5 * 2.0)
    assert result["seconds"]["amount"] == pytest.approx(3 * 10 + 60)
    assert result["marks_share"]["amount"] == pytest.approx((600 * 0.9 + 400 * 0.5) / 1000)
    assert result["share_tested"] == pytest.approx(0.6)
    assert (result["parts"], result["parts_tested"], result["currency"]) == (4, 2, "USD")
    assert result["cost"]["basis"] == "estimated" and result["warnings"] == []


def test_rates_are_pooled_over_the_tested_parts_of_a_kind():
    parts = [Part("a", 100), Part("b", 300), Part("c", 400)]
    measured = [Measured("a", 0, 100, 1, 1.0), Measured("b", 0, 700, 1, 0.0)]
    result = predict_whole(parts, measured, PRICES)
    assert result["output_tokens"] == pytest.approx(800 + 400 * 800 / 400)
    assert result["marks_share"]["amount"] == pytest.approx(100 / 400)


def test_all_parts_tested_gives_the_exact_total_and_no_range():
    result = predict_whole(PARTS, ALL, PRICES, jobs(12))
    assert result["input_tokens"] == 5000 and result["output_tokens"] == 4700
    assert result["seconds"]["amount"] == 97
    assert result["cost"]["amount"] == pytest.approx(14.4, rel=1e-15)
    assert result["marks_share"]["amount"] == pytest.approx(0.76, rel=1e-15)
    for name in ("cost", "seconds", "marks_share"):
        assert result[name]["basis"] == "measured" and result[name]["range"] is None
    assert "measured on every part" in " ".join(result["sentences"])


def test_small_costs_are_not_rounded_away():
    tiny = PricingConfig(1e-7, 1e-7)
    result = predict_whole(PARTS, TESTED, tiny)
    assert result["cost"]["amount"] == pytest.approx(9.5e-7)
    assert "e-" not in " ".join(result["sentences"])


def test_a_kind_without_a_tested_part_borrows_the_other_rate_with_a_warning():
    result = predict_whole(PARTS, TESTED[:1], PRICES)
    assert result["seconds"]["amount"] == pytest.approx(1000 / 200 * 10)
    assert codes(result) == ["kind_not_tested"]
    assert "No hard part has a result for cost, time, marks" in result["warnings"][0]["message"]
    other = predict_whole(PARTS, TESTED[1:], PRICES)
    assert other["seconds"]["amount"] == pytest.approx(150)
    assert "No typical part" in other["warnings"][0]["message"]


def test_a_job_with_one_kind_only_has_no_warning():
    assert predict_whole(PARTS[:3], TESTED[:1], PRICES)["warnings"] == []


def test_missing_results_are_never_counted_as_zero():
    measured = [Measured("b", 1000, None, None, 0.9), Measured("d", 2000, 3000, 60, None)]
    result = predict_whole(PARTS, measured, PRICES)
    assert result["marks_share"]["amount"] == pytest.approx(0.9)
    assert result["seconds"]["amount"] == pytest.approx(150)
    assert result["cost"]["amount"] == pytest.approx(8.0 * 1000 / 400)
    assert codes(result).count("no_result") == 3 and codes(result).count("kind_not_tested") == 2


def test_nothing_known_about_a_quantity_gives_no_amount():
    result = predict_whole(PARTS, [Measured("b", 10, 10, None, None)], None, jobs(10))
    for name in ("cost", "seconds", "marks_share"):
        assert result[name]["amount"] is None and result[name]["basis"] == "unknown"
        assert result[name]["range"] is None and result[name]["rates_seen"] is None
    assert result["currency"] is None
    assert "Cost: not known, because no prices were given." in result["sentences"]


def test_every_result_says_that_joining_is_not_measured_and_that_it_is_an_experiment():
    for finished in ([], jobs(10)):
        for measured in (TESTED, ALL):
            result = predict_whole(PARTS, measured, PRICES, finished)
            assert result["sentences"][-1] == JOINING_NOT_MEASURED
            assert result["experimental"] is True and "experiment" in result["sentences"][0]


def test_order_of_the_input_changes_nothing():
    a = predict_whole(PARTS, TESTED, PRICES, jobs(11))
    b = predict_whole(PARTS[::-1], TESTED[::-1], PRICES, jobs(11)[::-1])
    assert json.dumps(a) == json.dumps(b)


# --- the range ------------------------------------------------------------------------------


def test_ten_finished_jobs_give_a_range_and_nine_do_not():
    assert MIN_FINISHED_JOBS == 10
    nine = predict_whole(PARTS, TESTED, PRICES, jobs(9))
    ten = predict_whole(PARTS, TESTED, PRICES, jobs(10))
    for name in ("cost", "seconds", "marks_share"):
        assert nine[name]["range"] is None and nine[name]["finished_jobs"] == 9
        assert ten[name]["range"]["finished_jobs"] == 10
        assert ten[name]["range"]["level"] == 0.8
        assert ten[name]["amount"] == nine[name]["amount"]
    text = " ".join(nine["sentences"])
    assert "10 finished jobs, and there are 9" in text and text.count(NOT_A_TESTED_RANGE) == 3
    assert NOT_A_TESTED_RANGE not in " ".join(ten["sentences"])


def test_range_uses_the_ninth_smallest_of_ten_errors():
    result = predict_whole(PARTS, TESTED, PRICES, jobs(10))
    assert result["seconds"]["range"]["low"] == pytest.approx(90 / 1.09)
    assert result["seconds"]["range"]["high"] == pytest.approx(90 * 1.09)
    assert result["marks_share"]["range"]["low"] == pytest.approx(0.74 - 0.09)
    # Not 0.74 + 0.09: the tested parts earned 0.38 of the marks, and only 0.4 is still open.
    assert result["marks_share"]["range"]["high"] == pytest.approx(0.78)


def test_too_high_and_too_low_count_the_same():
    low = [FinishedJob(f"j{i}", 100, 100 / (1 + i / 100)) for i in range(1, 11)]
    high = [FinishedJob(f"j{i}", 100, 100 * (1 + i / 100)) for i in range(1, 11)]
    a = predict_whole(PARTS, TESTED, PRICES, low)["cost"]["range"]
    b = predict_whole(PARTS, TESTED, PRICES, high)["cost"]["range"]
    assert a["low"] == pytest.approx(b["low"]) and a["high"] == pytest.approx(b["high"])


def test_conformal_rank():
    assert [conformal_rank(m) for m in (10, 11, 12, 14, 19, 20)] == [9, 10, 11, 12, 16, 17]


def test_rates_seen_are_per_unit_of_size():
    seen = predict_whole(PARTS, TESTED, PRICES)["seconds"]["rates_seen"]
    assert seen == {"lowest": 10 / 200, "highest": 60 / 400, "label": NOT_A_TESTED_RANGE}
    marks = predict_whole(PARTS, TESTED, PRICES)["marks_share"]["rates_seen"]
    assert (marks["lowest"], marks["highest"]) == (0.5, 0.9)


def test_marks_range_stays_within_what_can_still_be_earned():
    wild = [FinishedJob(f"j{i}", None, None, None, None, 1.0, 0.0) for i in range(10)]
    limits = predict_whole(PARTS, TESTED, PRICES, wild)["marks_share"]["range"]
    # b earned 0.9 of its 200 and d 0.5 of its 400. Those parts are settled; 400 is still open.
    assert limits["low"] == pytest.approx((180 + 200) / 1000)
    assert limits["high"] == pytest.approx((180 + 200 + 400) / 1000)


def test_range_never_starts_below_what_was_already_spent():
    parts = [Part(f"p{i}", 1) for i in range(10)]
    measured = [Measured(f"p{i}", 1000, 0, 2, 0.5) for i in range(9)]
    off = [FinishedJob(f"j{i}", 1, 1.5, 1, 1.5, 0.8, 0.4) for i in range(10)]
    result = predict_whole(parts, measured, PRICES, off)
    assert result["cost"]["amount"] == pytest.approx(10)
    assert (result["cost"]["range"]["low"], result["cost"]["range"]["high"]) == (9, 15)
    assert (result["seconds"]["range"]["low"], result["seconds"]["range"]["high"]) == (18, 30)
    marks = result["marks_share"]["range"]
    assert (marks["low"], marks["high"]) == (pytest.approx(0.45), pytest.approx(0.55))
    assert "between 9 USD and 15 USD" in " ".join(result["sentences"])


def test_the_estimate_and_the_truth_are_always_inside_the_limits_of_the_tested_parts():
    off = [FinishedJob(f"j{i}", 1, 100, 1, 100, 0.0, 1.0) for i in range(10)]
    for tested in (ALL[:1], ALL[:2], ALL[1:], [ALL[0], ALL[3]]):
        result = predict_whole(PARTS, tested, PRICES, off)
        truth = predict_whole(PARTS, ALL, PRICES)
        for name in ("cost", "seconds", "marks_share"):
            limits = result[name]["range"]
            for value in (result[name]["amount"], truth[name]["amount"]):
                assert limits["low"] <= value <= limits["high"], (name, len(tested))


def test_each_quantity_counts_its_own_finished_jobs():
    some = [*jobs(9), FinishedJob("last", 1, 1, None, None, None, None)]
    result = predict_whole(PARTS, TESTED, PRICES, some)
    assert result["cost"]["range"] and result["seconds"]["range"] is None


def test_free_models_and_estimates_of_zero():
    free = PricingConfig(0.0, 0.0)
    zero = [FinishedJob(f"j{i}", 0, 0) for i in range(10)]
    limits = predict_whole(PARTS, TESTED, free, zero)["cost"]["range"]
    assert (limits["low"], limits["high"]) == (0.0, 0.0)
    wrong = [FinishedJob(f"j{i}", 0, 5) for i in range(10)]
    cost = predict_whole(PARTS, TESTED, PRICES, wrong)
    assert cost["cost"]["range"] is None
    assert "too far off" in " ".join(cost["sentences"])
    json.dumps(cost, allow_nan=False)


def test_a_smaller_share_than_in_the_finished_jobs_is_warned_about():
    small = predict_whole(PARTS, TESTED[:1], PRICES, jobs(10, share_tested=0.5))
    assert "less_tested_than_finished_jobs" in codes(small)
    enough = predict_whole(PARTS, TESTED, PRICES, jobs(10, share_tested=0.5))
    assert enough["warnings"] == []


# --- replaying a finished job ---------------------------------------------------------------


def test_replay_keeps_the_estimate_beside_the_truth():
    job = replay_finished_job("old", PARTS, ALL, {"b", "d"}, PRICES)
    estimate = predict_whole(PARTS, TESTED, PRICES)
    assert job.predicted_cost == estimate["cost"]["amount"]
    assert job.predicted_seconds == estimate["seconds"]["amount"]
    assert job.predicted_marks_share == estimate["marks_share"]["amount"]
    assert (job.actual_cost, job.actual_seconds) == (pytest.approx(14.4), 97)
    assert job.actual_marks_share == pytest.approx(0.76)
    assert job.share_tested == pytest.approx(0.6)


def test_replay_leaves_out_a_quantity_without_a_true_total():
    measured = [*ALL[:3], Measured("d", 2000, 3000, 60, None)]
    job = replay_finished_job("old", PARTS, measured, ["b"], PRICES)
    assert job.predicted_marks_share is None and job.actual_marks_share is None
    assert job.predicted_cost is not None
    assert replay_finished_job("old", PARTS, ALL, ["b"], None).actual_cost is None


@pytest.mark.parametrize(
    ("measured", "tested", "message"),
    [(TESTED, ["b"], "isn't finished"), (ALL, ["zz"], "isn't a part"), (ALL, [], "must be tested")],
)
def test_replay_refuses_bad_input(measured, tested, message):
    with pytest.raises(ValueError, match=message):
        replay_finished_job("old", PARTS, measured, tested, PRICES)


# --- choosing the parts ---------------------------------------------------------------------


def test_one_of_each_kind_is_always_chosen():
    choice = choose_parts(PARTS, 0.01)
    assert [part.id for part in choice.parts] == ["b", "d"]
    assert choice.share == pytest.approx(0.6)


def test_then_the_parts_nearest_the_middle_size():
    parts = [Part(f"p{i}", 100 + 10 * i) for i in range(9)]  # middle size 140, total 1260
    assert [p.id for p in choose_parts(parts, 0.05).parts] == ["p4"]
    # p3 and p5 are equally near, so the id decides.
    assert [p.id for p in choose_parts(parts, 0.2).parts] == ["p3", "p4"]
    assert [p.id for p in choose_parts(parts, 0.3).parts] == ["p3", "p4", "p5"]
    assert choose_parts(parts, 0.3).share == pytest.approx(420 / 1260)
    assert choose_parts(parts, 1.0).parts == tuple(parts)


def test_choice_does_not_depend_on_the_order_given():
    parts = [Part(f"p{i}", 1 + i % 3, "hard" if i % 4 == 0 else "typical") for i in range(12)]
    for share in (0.1, 0.4, 0.8):
        first, second = choose_parts(parts, share), choose_parts(parts[::-1], share)
        assert {p.id for p in first.parts} == {p.id for p in second.parts}
        assert first.share == second.share


def test_share_reached_exactly_adds_no_extra_part():
    parts = [Part(f"p{i}", 0.7) for i in range(10)]
    for count in range(1, 11):
        assert len(choose_parts(parts, count / 10).parts) == count


# --- input that is refused ------------------------------------------------------------------


@pytest.mark.parametrize("size", [0, -1, math.nan, math.inf, True, "5", None])
def test_bad_sizes_are_refused(size):
    with pytest.raises(ValueError, match="Size of part"):
        Part("a", size)


@pytest.mark.parametrize("share", [0, -0.1, 1.01, math.nan, True, "0.1"])
def test_bad_shares_are_refused(share):
    with pytest.raises(ValueError, match="share"):
        choose_parts(PARTS, share)


def test_other_bad_input_is_refused():
    with pytest.raises(ValueError, match="Kind of part"):
        Part("a", 1, "easy")
    with pytest.raises(ValueError, match="Part id"):
        Part(" ", 1)
    with pytest.raises(ValueError, match="marks_share"):
        Measured("a", 1, 1, 1, 1.2)
    with pytest.raises(ValueError, match="output_tokens"):
        Measured("a", 1, -1, 1, 1)
    with pytest.raises(ValueError, match="actual_cost"):
        FinishedJob("j", 1, math.nan)
    with pytest.raises(ValueError, match="at least one part"):
        choose_parts([], 0.1)
    with pytest.raises(ValueError, match="same id"):
        choose_parts([Part("a", 1), Part("a", 2)], 0.1)
    with pytest.raises(ValueError, match="At least one part must be measured"):
        predict_whole(PARTS, [], PRICES)
    with pytest.raises(ValueError, match="isn't a part"):
        predict_whole(PARTS, [Measured("z", 1, 1, 1, 1)], PRICES)
    with pytest.raises(ValueError, match="measured twice"):
        predict_whole(PARTS, [TESTED[0], TESTED[0]], PRICES)
    with pytest.raises(ValueError, match="finished jobs have the same id"):
        predict_whole(PARTS, TESTED, PRICES, [FinishedJob("j"), FinishedJob("j")])


def test_the_example_in_the_docs_runs(capsys):
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "estimating_a_big_task.md"
    text = page.read_text(encoding="utf-8")
    exec(text.split("```python\n")[1].split("```")[0], {})
    printed = capsys.readouterr().out
    assert "2 of 5 parts were tested, 35% of the job by size." in printed
    assert "experiment" in text.splitlines()[0].lower()
