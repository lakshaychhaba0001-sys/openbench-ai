"""Checking the judge against people, and correcting its solved rate (``openbench.judge_check``)."""

from __future__ import annotations

import json
import random
from itertools import product
from pathlib import Path
from statistics import NormalDist

import pytest

from openbench.judge_check import (
    PointMark,
    _tail_beyond_range,
    corrected_rates,
    judge_check,
    recommended_marked_tasks,
)

FAST = {"resamples": 1_000}
RANDOM = {"sampling": "simple_random_tasks", "resamples": 1_000}


def mark(task: str, point: str, judge, people, *, arm: str = "model-a", must_pass: bool = False) -> PointMark:
    return PointMark(task, f"{task}/{arm}", arm, point, judge, people, must_pass)


def codes(result) -> list[str]:
    return [w["code"] for w in result["warnings"]]


# --- judge_check ---------------------------------------------------------------------------------


def worked_example() -> list[PointMark]:
    # point      judge  ana  ben   judge with a person   ana with ben
    # t1 / p1    yes    yes  yes   2 of 2 = 1            1
    # t1 / p2    yes    no   no    0 of 2 = 0            1
    # t2 / p1    no     no   yes   1 of 2 = 0.5          0
    # t2 / p2    yes    yes  -     1 of 1 = 1            (one person only)
    # t3 / p1    -      yes  yes   (no judge mark)       1
    # t3 / p2    no     unsure -   (nobody's mark)       (nobody's mark)
    return [
        mark("t1", "p1", True, {"ana": True, "ben": True}, must_pass=True),
        mark("t1", "p2", True, {"ana": False, "ben": False}),
        mark("t2", "p1", False, {"ana": False, "ben": True}, must_pass=True),
        mark("t2", "p2", True, {"ana": True}),
        mark("t3", "p1", None, {"ana": True, "ben": True}, must_pass=True),
        mark("t3", "p2", False, {"ana": None}),
    ]


def test_worked_example_by_hand():
    result = judge_check(worked_example(), **FAST)

    judge = result["judge_with_person"]
    assert judge["points"] == 4
    assert judge["agreement"] == pytest.approx((1 + 0 + 0.5 + 1) / 4)
    # ana: yes/yes, yes/no, no/no, yes/yes = 3 of 4. By chance: 0.75 * 0.5 + 0.25 * 0.5 = 0.5.
    # ben: yes/yes, yes/no, no/yes = 1 of 3. By chance: 2/3 * 2/3 + 1/3 * 1/3 = 5/9.
    ana, ben = judge["by_person"]
    assert (ana["reviewer_id"], ana["points"], ana["agreement"]) == ("ana", 4, 0.75)
    assert ana["kappa"] == pytest.approx(0.5)
    assert (ben["reviewer_id"], ben["points"]) == ("ben", 3)
    assert ben["agreement"] == pytest.approx(1 / 3)
    assert ben["kappa"] == pytest.approx((1 / 3 - 5 / 9) / (4 / 9))
    assert judge["kappa"] == pytest.approx((4 * 0.5 + 3 * -0.5) / 7)

    # ana and ben share t1/p1, t1/p2, t2/p1 and t3/p1, and agree on three of them.
    people = result["person_with_person"]
    assert (people["points"], people["agreement"]) == (4, 0.75)
    assert people["by_pair"][0]["reviewer_ids"] == ["ana", "ben"]

    # The difference uses the three points with the judge's mark and two people's.
    gap = result["difference"]
    assert gap["points"] == 3
    assert gap["judge_with_person"] == pytest.approx(0.5)
    assert gap["person_with_person"] == pytest.approx(2 / 3)
    assert gap["estimate"] == pytest.approx(-1 / 6)
    assert gap["interval"][0] <= gap["estimate"] <= gap["interval"][1]

    # People's yes: 1, 0, 0.5, 1 and 1. The judge says yes on 3 of its 4 points, people on 2.5.
    assert result["people_yes_share"] == pytest.approx(3.5 / 5)
    row = result["by_model"]["model-a"]
    assert (row["judge_yes_share"], row["people_yes_share"]) == (0.75, 0.625)
    assert row["judge_minus_people"] == pytest.approx(0.125)

    assert result["left_out"] == {"no_judge_mark": 1, "unsure_marks": 1, "no_person_mark": 1, "one_person_only": 1}
    assert codes(result) == ["few_tasks"]

    must = result["must_pass"]
    assert (must["points"], must["judge_with_person"]["points"]) == (3, 2)
    assert must["judge_with_person"]["agreement"] == pytest.approx(0.75)
    json.dumps(result, allow_nan=False)


def random_marks(n_tasks: int = 30, seed: int = 3) -> list[PointMark]:
    rng = random.Random(seed)
    out = []
    for t in range(n_tasks):
        for arm in ("model-a", "model-b"):
            for p in range(4):
                people = {who: rng.random() < 0.6 for who in ("ana", "ben", "cem")}
                out.append(mark(f"t{t:02d}", f"p{p}", rng.random() < 0.7, people, arm=arm, must_pass=p == 0))
    return out


def test_judge_that_copies_one_person_agrees_with_others_as_that_person_does():
    marks = [PointMark(m.record_id, m.answer_id, m.arm_id, m.point_id, m.people["ana"], m.people) for m in random_marks()]
    result = judge_check(marks, **FAST)
    judge = {row["reviewer_id"]: row for row in result["judge_with_person"]["by_person"]}
    pairs = {tuple(row["reviewer_ids"]): row for row in result["person_with_person"]["by_pair"]}
    assert judge["ana"]["agreement"] == 1.0 and judge["ana"]["kappa"] == 1.0
    for other in ("ben", "cem"):
        assert judge[other]["agreement"] == pairs["ana", other]["agreement"]
        assert judge[other]["kappa"] == pairs["ana", other]["kappa"]


def test_judge_that_is_one_more_person_shows_no_difference():
    """All eight ways to mark a point, equally often: judge and two people are interchangeable."""
    marks = []
    for i in range(48):
        judge, ana, ben = (bool(i % 8 & bit) for bit in (1, 2, 4))
        marks.append(mark(f"t{i:02d}", "p", judge, {"ana": ana, "ben": ben}))
    gap = judge_check(marks, **FAST)["difference"]
    assert gap["estimate"] == 0
    assert gap["interval"][0] < 0 < gap["interval"][1]


def test_judge_that_always_says_yes_has_high_agreement_and_no_kappa():
    # 19 of 20 points are a yes for both people.
    marks = [mark(f"t{i // 2:02d}", f"p{i % 2}", True, {"ana": i % 20 > 0, "ben": i % 20 > 0}) for i in range(60)]
    result = judge_check(marks, **FAST)
    assert result["judge_with_person"]["agreement"] == pytest.approx(0.95)
    assert result["judge_with_person"]["kappa"] == pytest.approx(0, abs=1e-12)
    assert result["person_with_person"]["kappa"] == pytest.approx(1)
    assert "one_sided_marks" in codes(result)
    assert result["by_model"]["model-a"]["judge_minus_people"] == pytest.approx(0.05)


def test_too_kind_to_one_model_shows_by_model():
    marks = []
    for i in range(40):
        truth = i % 2 == 0
        people = {"ana": truth, "ben": truth}
        marks.append(mark(f"t{i:02d}", "p", truth, people, arm="model-a"))
        marks.append(mark(f"t{i:02d}", "p", truth or i % 4 == 1, people, arm="model-b"))
    result = judge_check(marks, **FAST)
    assert result["by_model"]["model-a"]["judge_minus_people"] == 0
    kind = result["by_model"]["model-b"]
    assert kind["judge_minus_people"] == pytest.approx(0.25)
    assert kind["interval"][0] > 0
    text = " ".join(result["sentences"])
    assert "For model-b, the judge said yes 25.0 percentage points more often than people did" in text
    assert "For model-a, the judge said yes as often as people did" in text


def test_row_and_reviewer_order_change_nothing():
    marks = random_marks()
    shuffled = [PointMark(m.record_id, m.answer_id, m.arm_id, m.point_id, m.judge,
                          dict(reversed(m.people.items())), m.must_pass) for m in marks]
    random.Random(1).shuffle(shuffled)
    assert judge_check(marks, **FAST) == judge_check(shuffled, **FAST)


def test_whole_tasks_are_resampled_not_points():
    """Copying every point four times adds no information, so the interval stays as it was."""
    once = [mark(f"t{i:02d}", "p0", i % 3 > 0, {"ana": True, "ben": i % 5 > 0}) for i in range(30)]
    four = [mark(m.record_id, f"p{k}", m.judge, m.people) for m in once for k in range(4)]
    width = [high - low for low, high in (judge_check(rows, resamples=4_000)["judge_with_person"]["interval"]
                                          for rows in (once, four))]
    assert width[1] == pytest.approx(width[0], rel=0.1)


def test_nobody_shares_a_point():
    marks = [mark(f"t{i:02d}", "p", i % 2 > 0, {("ana" if i % 4 < 2 else "ben"): i % 3 > 0}) for i in range(24)]
    result = judge_check(marks, **FAST)
    assert codes(result) == ["no_shared_points"]
    assert result["person_with_person"]["agreement"] is None
    assert result["difference"] == {"judge_with_person": None, "person_with_person": None, "estimate": None,
                                    "interval": None, "points": 0, "tasks": 0}
    assert result["left_out"]["one_person_only"] == 24


@pytest.mark.parametrize("marks", [[], [mark("t1", "p", None, {"ana": True, "ben": True})], [mark("t1", "p", True, {})]])
def test_nothing_to_compare(marks):
    result = judge_check(marks, **FAST)
    assert result["judge_with_person"]["agreement"] is None
    assert result["must_pass"] is None
    assert result["sentences"] == ["No point has both the judge's mark and a person's, so the judge can't be compared with people."]
    json.dumps(result, allow_nan=False)


def test_one_task_has_no_interval():
    result = judge_check([mark("t1", "p1", True, {"ana": True, "ben": False}), mark("t1", "p2", True, {"ana": True, "ben": True})], **FAST)
    assert result["judge_with_person"]["agreement"] == 0.75
    assert result["judge_with_person"]["interval"] is None
    assert "Too few marked tasks to say how sure" in " ".join(result["sentences"])


@pytest.mark.parametrize(("marks", "message"), [
    ([mark("t1", "p", True, {"ana": True})] * 2, "two rows"),
    ([PointMark("t1", "x", "a", "p", True, {}), PointMark("t2", "x", "a", "q", True, {})], "two tasks or models"),
    ([PointMark("t1", "x", "a", "p", True, {}), PointMark("t1", "x", "b", "q", True, {})], "two tasks or models"),
    ([mark("t1", "p", 1, {})], "the judge must be True, False or None"),
    ([mark("t1", "p", True, {"ana": "yes"})], "ana must be True, False or None"),
    ([mark("t1", " ", True, {})], "point_id must be a non-empty string"),
    ([mark("t1", "p", True, {"": True})], "reviewer IDs"),
    ([mark("t1", "p", True, {}, must_pass=None)], "must_pass"),
])
def test_bad_rows_are_refused(marks, message):
    with pytest.raises(ValueError, match=message):
        judge_check(marks)


# --- corrected_rates -----------------------------------------------------------------------------


def hand_example():
    # Ten tasks. The judge calls 6 of model a's and 8 of model b's solved. People marked t0 to t3.
    #            t0 t1 t2 t3 | t4 t5 t6 t7 t8 t9
    # judge a     1  1  0  0 |  1  1  1  1  0  0    6 of 10
    # people a    1  1  1  0 |                      people - judge: 0 0 +1 0, average +0.25
    # judge b     1  1  1  1 |  1  1  1  1  0  0    8 of 10
    # people b    1  0  0  1 |                      people - judge: 0 -1 -1 0, average -0.5
    def row(text):
        return {f"t{i}": float(c) for i, c in enumerate(text)}
    return {"a": row("1100111100"), "b": row("1111111100")}, {"a": row("1110"), "b": row("1001")}


def test_correction_worked_out_by_hand():
    judge, people = hand_example()
    result = corrected_rates(judge, people, **RANDOM)
    a, b = result["models"]
    assert (a["judge_rate"], a["judge_rate_marked"], a["people_rate_marked"], a["correction"]) == (0.6, 0.5, 0.75, 0.25)
    assert a["corrected_rate"] == pytest.approx(0.6 + 0.25)
    assert b["corrected_rate"] == pytest.approx(0.8 - 0.5)
    assert (a["tasks_with_a_difference"], b["tasks_with_a_difference"]) == (1, 2)
    pair = result["pairs"][0]
    assert (pair["a"], pair["b"]) == ("a", "b")
    assert pair["judge_difference"] == pytest.approx(0.2)
    assert pair["corrected_difference"] == pytest.approx(0.3 - 0.85)
    assert (pair["ahead_by_judge"], pair["ahead_corrected"]) == ("b", "a")
    assert pair["order_changed"] is True and result["order_changed"] is True
    assert ("By the judge's marks alone, b was ahead. With so few marked tasks, that change could be chance."
            in result["sentences"])
    assert (result["tasks"], result["tasks_drawn"], result["tasks_marked"]) == (10, 4, 4)
    assert "few_marked_tasks" in codes(result)
    json.dumps(result, allow_nan=False)


def test_interval_matches_every_possible_draw():
    """Two marked and two unmarked tasks: 4 x 4 equally likely draws, listed in full."""
    judge = {"a": {"t0": 1.0, "t1": 0.0, "t2": 1.0, "t3": 0.0}}
    people = {"a": {"t0": 0.0, "t1": 0.0}}
    # Marked draw: judge sum 0, 1 or 2 with correction 0, -0.5 or -1 (chances 1/4, 1/2, 1/4).
    # Unmarked draw: judge sum 0, 1 or 2 with the same chances. Rate = (sum of both) / 4 + correction.
    # Lowest: (2 + 0) / 4 - 1 = -0.5 (1 in 16). Highest: (0 + 2) / 4 + 0 = 0.5 (1 in 16).
    result = corrected_rates(judge, people, sampling="simple_random_tasks", resamples=5_000, confidence_level=0.95)
    model = result["models"][0]
    assert model["corrected_rate"] == pytest.approx(0.5 - 0.5)
    assert model["interval"] == pytest.approx([-0.5, 0.5])
    # At 80% each tail leaves out 10%: past the 1/16 at the end, and into the next value, which is
    # -0.25 (chance 1/8) below and 0.25 (chance 1/8) above.
    narrow = corrected_rates(judge, people, sampling="simple_random_tasks", resamples=5_000, confidence_level=0.8)
    assert narrow["models"][0]["interval"] == pytest.approx([-0.25, 0.25])
    assert "outside_0_to_1" in codes(result)


def judged(n: int, seed: int, chance: float = 0.6) -> dict[str, float]:
    rng = random.Random(seed)
    return {f"t{i:03d}": float(rng.random() < chance) for i in range(n)}


def test_judge_that_is_always_right_leaves_the_rate_as_it_is():
    judge = {"a": judged(120, 1), "b": judged(120, 2)}
    people = {arm: dict(list(row.items())[:60]) for arm, row in judge.items()}
    result = corrected_rates(judge, people, **RANDOM)
    for model in result["models"]:
        assert model["corrected_rate"] == model["judge_rate"]
        assert model["interval"][0] < model["judge_rate"] < model["interval"][1]
    assert result["order_changed"] is False
    # Sixty tasks without a mistake still allow a judge that is wrong on 1 - 0.05 ** (1 / 60) = 4.9%.
    assert codes(result) == ["no_difference_seen"] * 2
    assert "4.9% of tasks" in result["warnings"][0]["message"]


def test_every_task_marked_gives_the_rate_by_people():
    judge, truth = {"a": judged(50, 1)}, judged(50, 5)
    result = corrected_rates(judge, {"a": truth}, **RANDOM)
    assert result["models"][0]["corrected_rate"] == pytest.approx(sum(truth.values()) / 50)


def test_order_of_tasks_and_models_changes_nothing():
    judge, people = hand_example()

    def turned(data):
        return {arm: dict(reversed(row.items())) for arm, row in reversed(data.items())}
    assert corrected_rates(judge, people, **RANDOM) == corrected_rates(turned(judge), turned(people), **RANDOM)


def test_difference_uses_the_same_draws_for_both_models():
    """Two models with the same results always differ by exactly zero, in every draw."""
    judge = judged(80, 1)
    people = dict(list(judged(80, 9).items())[:50])
    result = corrected_rates({"a": judge, "b": dict(judge)}, {"a": people, "b": dict(people)}, **RANDOM)
    assert result["pairs"][0]["interval"] == [0, 0]
    assert result["pairs"][0]["ahead_corrected"] is None
    assert result["order_changed"] is False


def test_average_of_several_people_is_allowed():
    judge = {"a": judged(60, 1)}
    people = {"a": {t: 0.5 for t in judge["a"]}}
    assert corrected_rates(judge, people, **RANDOM)["models"][0]["corrected_rate"] == pytest.approx(0.5)


def test_three_models_give_three_pairs():
    judge = {arm: judged(60, k) for k, arm in enumerate("cab")}
    result = corrected_rates(judge, {arm: dict(list(row.items())[:50]) for arm, row in judge.items()}, **RANDOM)
    assert [(p["a"], p["b"]) for p in result["pairs"]] == [("a", "b"), ("a", "c"), ("b", "c")]


def test_missing_results_are_counted_and_compared_on_the_same_tasks():
    judge, people = hand_example()
    judge["a"]["t9"] = None       # no judge result for a: the task goes for both models
    people["b"]["t3"] = None      # nobody got to it: t3 stays, as an unmarked task
    result = corrected_rates(judge, people, not_asked=["t3"], **RANDOM)
    a, b = result["models"]
    assert (result["tasks"], result["tasks_drawn"], result["tasks_marked"]) == (9, 4, 3)
    assert a["judge_rate"] == pytest.approx(6 / 9) and b["judge_rate"] == pytest.approx(8 / 9)
    assert a["correction"] == pytest.approx(1 / 3) and b["correction"] == pytest.approx(-2 / 3)
    assert result["left_out"] == {"tasks_without_a_judge_result": 1, "no_judge_result": {"a": 1, "b": 0},
                                  "tasks_with_open_answers": 0, "drawn_tasks_not_used": 1, "no_people_result": {"a": 0, "b": 1}}
    assert {"tasks_without_a_judge_result", "drawn_tasks_not_used"} <= set(codes(result))


def test_open_answers_give_a_range_worked_out_by_hand():
    judge, people = hand_example()
    people["b"]["t3"] = None
    result = corrected_rates(judge, people, **RANDOM)
    a, b = result["models"]
    # b: the judge says 0.8. On t0 to t3, people minus judge is 0, -1, -1 and then -1 or 0.
    assert b["corrected_range"] == pytest.approx([0.8 - 0.75, 0.8 - 0.5]) and b["open_answers"] == 1
    assert b["corrected_rate"] == pytest.approx(0.175)
    # a is known on t3 too, so it is the same as without the gap.
    assert a["corrected_range"] == pytest.approx([0.85, 0.85]) and a["open_answers"] == 0
    pair = result["pairs"][0]
    assert pair["corrected_range"] == pytest.approx([0.05 - 0.85, 0.3 - 0.85])
    assert pair["ahead_corrected"] == "a" and pair["open_answers_decide"] is False
    settled = corrected_rates(judge, people, not_asked=["t3"], **RANDOM)["pairs"][0]
    assert pair["without_open_tasks"] == {name: settled[name] for name in ("corrected_difference", "interval", "order_changed")}
    assert settled["without_open_tasks"] is None
    assert (result["tasks_marked"], result["left_out"]["tasks_with_open_answers"]) == (3, 1)
    assert "b: 80.0% solved by the judge's marks, 5.0% to 30.0% after the correction" in result["sentences"][1]
    assert "After the correction, a is 55.0 to 80.0 percentage points ahead of b" in result["sentences"][2]
    # The two ends are what a full set of marks would have given.
    for end, found in enumerate((0.0, 1.0)):
        full = corrected_rates(judge, {**people, "b": {**people["b"], "t3": found}}, **RANDOM)
        assert full["models"][1]["corrected_rate"] == pytest.approx(b["corrected_range"][end])
        # The interval goes beyond the range, but not as far as that of a full set of marks.
        sign = 1 if end else -1
        for mine, theirs in ((b, full["models"][1]), (pair, full["pairs"][0])):
            assert sign * mine["corrected_range"][end] <= sign * mine["interval"][end] <= sign * theirs["interval"][end]
        assert full["models"][0] == {**a, "corrected_range": None, "judge_rate_marked": 0.5, "people_rate_marked": 0.75,
                                     "correction": 0.25, "tasks_with_a_difference": 1}


@pytest.mark.parametrize(("width", "tail"), [
    pytest.param(1e-9, 0.025, id="no-range"), pytest.param(100.0, 0.05, id="wide-range"),
    pytest.param(0.01, None, id="as-wide-as-the-error"),
])
def test_how_far_the_interval_goes_beyond_the_range(width, tail):
    """Imbens and Manski (2004): the truth is at one end at most, so with a wide range 5% can be cut off at each."""
    found = _tail_beyond_range(width, 0.01, 0.95)
    if tail is not None:
        assert found == pytest.approx(tail, abs=1e-6)
    c = -NormalDist().inv_cdf(found)
    assert NormalDist().cdf(c + width / 0.01) - NormalDist().cdf(-c) == pytest.approx(0.95)
    assert 0.025 - 1e-9 <= found <= 0.05 + 1e-9
    assert _tail_beyond_range(width, 0.0, 0.95) == pytest.approx(0.05)  # no resample differs, so there is nothing to cut


def test_the_interval_is_narrower_only_where_answers_are_open(monkeypatch):
    judge = {arm: judged(100, k) for k, arm in enumerate("abc")}
    people = {arm: {t: float(int(t[1:]) % (4 + k) > 0) for t in list(row)[:50]} for k, (arm, row) in enumerate(judge.items())}
    for i in range(5, 15):
        people["c"][f"t{i:03d}"] = None
    now = corrected_rates(judge, people, **RANDOM)
    monkeypatch.setattr("openbench.judge_check._tail_beyond_range", lambda _width, _error, level: (1.0 - level) / 2)
    whole = corrected_rates(judge, people, **RANDOM)

    def widths(result):
        return [row["interval"][1] - row["interval"][0] for row in [*result["models"], *result["pairs"]]]

    a, b, c, ab, ac, bc = zip(widths(now), widths(whole), strict=True)
    assert all(mine == before for mine, before in (a, b, ab))
    assert all(mine < before for mine, before in (c, ac, bc))


def test_every_way_to_settle_the_open_answers_lies_in_the_range():
    judge = {arm: judged(60, k) for k, arm in enumerate("ab")}
    people = {arm: {t: float(int(t[1:]) % 4 > 0) for t in list(judge[arm])[:30]} for arm in "ab"}
    gaps = [("a", list(judge["a"])[3]), ("a", list(judge["a"])[7]), ("b", list(judge["b"])[7]), ("b", list(judge["b"])[20])]
    for arm, task in gaps:
        people[arm][task] = None
    result = corrected_rates(judge, people, **RANDOM)
    low, high = result["pairs"][0]["corrected_range"]
    seen = []
    for values in product((0.0, 1.0), repeat=4):
        filled = {arm: dict(row) for arm, row in people.items()}
        for (arm, task), value in zip(gaps, values, strict=True):
            filled[arm][task] = value
        full = corrected_rates(judge, filled, **RANDOM)
        seen.append(full["pairs"][0]["corrected_difference"])
        for mine, theirs in zip(result["models"], full["models"], strict=True):
            assert mine["corrected_range"][0] - 1e-9 <= theirs["corrected_rate"] <= mine["corrected_range"][1] + 1e-9
    assert (min(seen), max(seen)) == pytest.approx((low, high))


def test_open_answers_that_decide_who_is_ahead_name_no_leader():
    judge = {arm: {f"t{i:03d}": float(i % 5 > 0) for i in range(100)} for arm in "abc"}
    people = {arm: {t: v for t, v in list(row.items())[:50]} for arm, row in judge.items()}
    for i in (1, 2, 3):
        people["a"][f"t{i:03d}"] = 0.0
    for i in range(10, 20):
        people["b"][f"t{i:03d}"] = None
    people["c"]["t010"] = None
    result = corrected_rates(judge, people, **RANDOM)
    ab, ac, _ = result["pairs"]
    assert ab["corrected_range"][0] < 0 < ab["corrected_range"][1]
    assert ab["open_answers_decide"] is True and ab["ahead_corrected"] is None and ab["order_changed"] is None
    text = next(s for s in result["sentences"] if "decide whether" in s)
    assert text.startswith("After the correction, the answers that people left open decide whether a or b is ahead. "
                           "b minus a is between -10.0 and +10.0 percentage points (95% interval ")
    assert not any("ahead of b" in s and "a is" in s for s in result["sentences"])
    assert ac["ahead_corrected"] == "c"


def test_a_range_only_where_the_two_models_have_open_answers():
    """Only c has some, so the difference between a and b is one number."""
    judge = {arm: judged(60, k) for k, arm in enumerate("abc")}
    people = {arm: dict(list(row.items())[:30]) for arm, row in judge.items()}
    people["a"]["t003"] = 1.0 - people["a"]["t003"]
    people["c"]["t005"] = None
    result = corrected_rates(judge, people, **RANDOM)
    ab, ac = (next(s for s in result["sentences"] if f"ahead of {y}" in s and f"{x} is" in s or f"ahead of {x}" in s and f"{y} is" in s)
              for x, y in ("ab", "ac"))
    assert " to " not in ab.split(" percentage points")[0] and " to " in ac.split(" percentage points")[0]


def test_open_answers_are_named_with_their_models():
    judge = {arm: {f"t{i:03d}": float(i % 5 > 0) for i in range(100)} for arm in "abc"}
    people = {arm: {t: v for t, v in list(row.items())[:50]} for arm, row in judge.items()}
    for i in range(10, 20):
        people["b"][f"t{i:03d}"] = None
    people["c"]["t010"] = None
    result = corrected_rates(judge, people, **RANDOM)
    message = next(w["message"] for w in result["warnings"] if w["code"] == "answers_left_open")
    assert message == ("People left 10 answers of b open and 1 of c. So the corrected rates are given as a range: with all "
                       "of these answers solved, and with none.")
    assert "drawn_tasks_not_used" not in codes(result)


@pytest.mark.parametrize("marked", [0, 1])
def test_too_few_marked_tasks_give_no_correction(marked):
    judge, people = hand_example()
    people = {arm: dict(list(row.items())[:marked]) for arm, row in people.items()}
    result = corrected_rates(judge, people, **RANDOM)
    assert result["unavailable_reason"] == "fewer_than_two_marked_tasks"
    assert [m["corrected_rate"] for m in result["models"]] == [None, None]
    assert result["order_changed"] is None and result["pairs"][0]["interval"] is None
    assert result["models"][0]["judge_rate"] == 0.6
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("sampling", ["by_hand", "", None])
def test_tasks_not_drawn_at_random_are_refused(sampling):
    with pytest.raises(ValueError, match="only valid when the marked tasks were drawn at random"):
        corrected_rates(*hand_example(), sampling=sampling)


def test_every_model_has_to_be_marked():
    judge, people = hand_example()
    with pytest.raises(ValueError, match="same models"):
        corrected_rates(judge, {"a": people["a"]}, **RANDOM)
    del people["b"]["t2"]
    with pytest.raises(ValueError, match="'t2' was marked for some models but not for 'b'"):
        corrected_rates(judge, people, **RANDOM)


@pytest.mark.parametrize(("change", "message"), [
    (lambda j, p: [p[arm].update(zz=1.0) for arm in p], "isn't among the judge's tasks"),
    (lambda j, p: j["a"].update(t0=1.5), "from 0 to 1"),
    (lambda j, p: p["a"].update(t0=float("nan")), "from 0 to 1"),
    (lambda j, p: (j.clear(), p.clear()), "empty"),
])
def test_bad_results_are_refused(change, message):
    judge, people = hand_example()
    change(judge, people)
    with pytest.raises(ValueError, match=message):
        corrected_rates(judge, people, **RANDOM)


@pytest.mark.parametrize("settings", [{"confidence_level": 0.4}, {"resamples": 0}])
def test_bad_settings_are_refused(settings):
    with pytest.raises(ValueError):
        judge_check(worked_example(), **settings)
    with pytest.raises(ValueError):
        corrected_rates(*hand_example(), sampling="simple_random_tasks", **settings)


def test_no_text_passes_judgement_on_the_judge():
    judge, people = hand_example()
    results = [judge_check(random_marks(), **FAST), judge_check(worked_example(), **FAST), corrected_rates(judge, people, **RANDOM)]
    for result in results:
        text = json.dumps(result).lower()
        for phrase in ("good enough", "reliable", "trust", "accurate", "equivalent"):
            assert phrase not in text


def test_example_in_the_docs_runs(capsys):
    text = (Path(__file__).resolve().parents[1] / "docs" / "checking_the_judge.md").read_text(encoding="utf-8")
    code = text.split("```python\n")[1].split("```")[0]
    exec(compile(code, "checking_the_judge.md", "exec"), {})
    assert "After the correction, model-a is" in capsys.readouterr().out


# --- how sure the text may sound -----------------------------------------------------------------

SURE = ("more than chance", "isn't settled", "interval")


def one_sided_check(tasks: int):
    """The judge says yes every time, both people say no every time but one."""
    return judge_check([mark(f"t{i:02d}", "p", True, {"ana": i == 0, "ben": i == 0}) for i in range(tasks)], **FAST)


def one_sided_correction(marked: int, total: int = 200):
    """The judge puts b far ahead; people solve b on one marked task only."""
    judge = {"a": {f"t{i:04d}": float(i % 2) for i in range(total)}, "b": {f"t{i:04d}": 1.0 for i in range(total)}}
    people = {"a": {t: v for t, v in list(judge["a"].items())[:marked]},
              "b": {t: float(k == 0) for k, t in enumerate(list(judge["b"])[:marked])}}
    return corrected_rates(judge, people, **RANDOM)


def test_judge_check_claims_nothing_about_sureness_below_20_tasks():
    few, enough = one_sided_check(19), one_sided_check(20)
    text = " ".join(few["sentences"])
    assert not any(phrase in text for phrase in SURE)
    assert text.count("Too few marked tasks to say how sure that is.") == 2  # the difference and the one model
    assert "far too narrow" in few["warnings"][0]["message"]
    assert "more than chance would easily explain" in " ".join(enough["sentences"])
    assert "few_tasks" not in codes(enough)


def test_judge_check_counts_the_tasks_behind_each_sentence():
    """Forty tasks are marked, but two people share only five of them."""
    marks = [mark(f"t{i:02d}", "p", i % 2 > 0, {"ana": i % 3 > 0, **({"ben": True} if i < 5 else {})}) for i in range(40)]
    result = judge_check(marks, **FAST)
    assert (result["tasks"], result["difference"]["tasks"], result["by_model"]["model-a"]["tasks"]) == (40, 5, 40)
    shared, model = result["sentences"][2:]
    assert shared.endswith("Too few marked tasks to say how sure that is.")
    assert "95% interval" in model


def test_correction_claims_nothing_about_sureness_below_20_marked_tasks():
    few, enough = one_sided_correction(19), one_sided_correction(20)
    text = " ".join(few["sentences"])
    assert not any(phrase in text for phrase in SURE)
    assert text.count("Too few marked tasks to say how sure that is.") == 3  # both models and their difference
    assert few["order_changed"] is True
    assert "The correction changes who is ahead" not in text
    assert few["sentences"][-1] == ("By the judge's marks alone, b was ahead. With so few marked tasks, "
                                    "that change could be chance.")
    warning = few["warnings"][0]
    assert warning["code"] == "few_marked_tasks"
    assert "far too narrow" in warning["message"] and "For 200 tasks, mark 50." in warning["message"]
    text = " ".join(enough["sentences"])
    assert "more than chance would easily explain" in text
    assert "The correction changes who is ahead: by the judge's marks alone, b was ahead." in text


@pytest.mark.parametrize(("total", "marked"), [
    (0, 0), (15, 15), (50, 50), (200, 50), (201, 100), (500, 100), (501, 150), (1_000, 150),
    (1_001, 300), (5_000, 300), (100_000, 300),
])
def test_number_to_mark_follows_the_number_of_tasks(total, marked):
    assert recommended_marked_tasks(total) == marked


@pytest.mark.parametrize("total", [-1, 2.5, True])
def test_number_to_mark_needs_a_whole_number(total):
    with pytest.raises((TypeError, ValueError)):
        recommended_marked_tasks(total)


def test_warning_follows_the_number_of_tasks():
    assert "few_marked_tasks" not in codes(one_sided_correction(50, total=200))
    for marked, total, advised in ((49, 200, 50), (50, 1_000, 150)):
        result = one_sided_correction(marked, total=total)
        assert result["warnings"][0]["code"] == "few_marked_tasks"
        assert f"For {total} tasks, {advised} are advised" in result["warnings"][0]["message"]
    # Marking every task of a small test is all that anyone can do, but fewer than 20 stay too few.
    assert "few_marked_tasks" not in codes(one_sided_correction(30, total=30))
    assert "few_marked_tasks" in codes(one_sided_correction(15, total=15))


@pytest.mark.parametrize(("solved", "kind"), [(4, "solved"), (0, "solved"), (26, "not solved"), (30, "not solved"), (5, None), (25, None)])
def test_nearly_all_results_alike_gives_a_warning(solved, kind):
    """Thirty tasks, all marked, as in a small test where one model solves nearly everything."""
    row = {f"t{i:02d}": float(i < solved) for i in range(30)}
    even = {f"t{i:02d}": float(i % 2) for i in range(30)}
    result = corrected_rates({"a": even, "b": row}, {"a": dict(even), "b": dict(row)}, **RANDOM)
    messages = [w["message"] for w in result["warnings"] if w["code"] == "nearly_all_alike"]
    if kind is None:
        assert messages == []
    else:
        assert len(messages) == 1
        assert f"fewer than 5 marked tasks were {kind} for b" in messages[0]
        assert "own rate can be too narrow" in messages[0]


def test_nearly_all_alike_counts_people_not_the_judge():
    judge = {"a": {f"t{i:02d}": 1.0 for i in range(40)}}
    people = {"a": {f"t{i:02d}": float(i % 2) for i in range(40)}}
    assert "nearly_all_alike" not in codes(corrected_rates(judge, people, **RANDOM))
    assert "nearly_all_alike" in codes(corrected_rates(people, judge, **RANDOM))
