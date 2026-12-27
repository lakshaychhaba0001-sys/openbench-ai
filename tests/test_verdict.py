"""The verdict: better, tied or not settled yet (openbench.verdict)."""

from __future__ import annotations

import functools
import itertools
import json
import random
import re
from pathlib import Path

import pytest

from _v040_helpers import correct_answers, evaluate, write_dataset
from openbench import verdict
from openbench.evaluator import EvaluationResult
from openbench.exceptions import ConfigurationError, IncompatibleComparisonError
from openbench.metrics import METRIC_REGISTRY
from openbench.metrics.exact_match import ExactMatchMetric
from openbench.paired import ComparisonArm
from openbench.verdict import (
    CLOSING_SENTENCE,
    OutcomeDetails,
    decide,
    describe,
    outcomes_from_arms,
    use_costs,
)

FAST = {"resamples": 200}
#: The tie test and the planner are the slow parts, and many tests ask them the same question.
TIE_TEST = functools.lru_cache(maxsize=None)(verdict.tost_paired_binary_exact)
PLANNER = functools.lru_cache(maxsize=None)(verdict.plan_binary)


@pytest.fixture(autouse=True)
def _remember_answers(monkeypatch):
    monkeypatch.setattr(verdict, "plan_binary", PLANNER)
    monkeypatch.setattr(verdict, "tost_paired_binary_exact", TIE_TEST)


def columns(n: int, *solved: set[int] | range) -> dict[str, dict[str, float | None]]:
    """One model per set of solved task numbers, with arm IDs a, b, c, ..."""
    return {
        chr(ord("a") + i): {f"t{t:04d}": float(t in tasks) for t in range(n)}
        for i, tasks in enumerate(solved)
    }


def pair(n: int, only_b: int, only_a: int, both: int = 0) -> dict[str, dict[str, float | None]]:
    shared = set(range(only_a + only_b, only_a + only_b + both))
    return columns(n, set(range(only_a)) | shared, set(range(only_a, only_a + only_b)) | shared)


def text(payload: dict) -> str:
    return " ".join(payload["sentences"])


def codes(payload: dict) -> list[str]:
    return [w["code"] for w in payload["warnings"]]


# --- two models: the known answers ------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "only_b", "only_a", "p_difference", "p_tie", "result"),
    [
        (60, 19, 4, 0.0026, 0.978, "better"),
        (200, 17, 14, 0.720, 0.0029, "tied"),
        (300, 16, 3, 0.0044, 0.0012, "tied"),
        (120, 12, 3, 0.0352, 0.247, "better"),
        (20, 4, 1, 0.375, 0.748, "not_settled"),
        (20, 6, 0, 0.0312, 0.998, "better"),
        (20, 5, 0, 0.0625, 0.989, "not_settled"),
    ],
)
def test_known_answers(n, only_b, only_a, p_difference, p_tie, result):
    payload = decide(pair(n, only_b, only_a), gap=0.1, **FAST)
    (compared,) = payload["pairs"]
    assert (compared["only_a"], compared["only_b"]) == (only_a, only_b)
    assert compared["difference"] == pytest.approx((only_b - only_a) / n)
    # The table gives p-values to two or three significant digits.
    assert compared["p_difference"] == pytest.approx(p_difference, rel=0.05)
    assert compared["p_tie"] == pytest.approx(p_tie, rel=0.05)
    assert compared["result"] == payload["outcome"] == result


@pytest.mark.parametrize(("only_b", "only_a"), [(0, 0), (2, 1), (3, 1), (4, 2), (5, 1), (7, 3), (9, 0)])
def test_the_quick_tie_test_decides_as_the_full_one(only_b, only_a):
    full = verdict.tost_paired_binary_exact(only_b, only_a, 40, margin=0.15, compute_interval=False)
    quick = verdict._tie_test(only_b, only_a, 40, 0.15, 0.05)
    assert quick.result_unadjusted == full.result_unadjusted
    assert full.p_tost <= quick.p_tost <= full.p_tost + 1.1e-3
    if full.p_tost <= 0.05:
        assert quick.p_tost == full.p_tost


def test_payload_has_exactly_the_agreed_fields():
    payload = decide(
        pair(20, 4, 1, both=13), gap=0.1, costs={"a": (0.0021, "USD"), "b": (0.004, "USD")},
        details=OutcomeDetails(metric="checklist_solved", labels={"a": "model-a"}), **FAST,
    )
    assert list(payload) == [
        "schema_version", "analysis", "outcome", "headline", "sentences", "metric", "gap", "alpha",
        "tasks_compared", "left_out", "models", "pairs", "recommended", "recommended_because",
        "more_tasks", "missing", "warnings",
    ]
    assert (payload["schema_version"], payload["analysis"]) == ("0.6.0", "verdict")
    assert payload["models"][1] == {
        "arm_id": "a", "label": "model-a", "solved": 14, "tasks": 20, "solved_rate": 0.7,
        "marks_share": None, "candidate": True, "cost_per_task": 0.0021, "currency": "USD",
    }
    assert set(payload["pairs"][0]) == {
        "a", "b", "tasks", "only_a", "only_b", "difference", "interval", "p_difference", "p_tie", "result",
        "open_tasks", "p_difference_worst", "gaps_decide",
    }
    assert payload["missing"] is None
    low, high = payload["pairs"][0]["interval"]
    assert low < 0.15 < high
    assert payload["more_tasks"] == {
        "about": 220, "for": "tie", "assumes_disagreement": pytest.approx(6 / 22),
    }
    # The sentences follow from the payload alone, also after a trip through JSON.
    assert describe(json.loads(json.dumps(payload, allow_nan=False))) == payload["sentences"]


# --- the words --------------------------------------------------------------------------------


def test_wording_better():
    payload = decide(
        pair(60, 19, 4, both=29), gap=0.1, details=OutcomeDetails(labels={"a": "A", "b": "B"}), **FAST
    )
    assert text(payload) == (
        "B solved more of these tasks: 48 of 60, against 33 for A. That is more than luck "
        "would explain. " + CLOSING_SENTENCE
    )
    assert (payload["recommended"], payload["recommended_because"]) == ("b", "solved_more")
    assert payload["more_tasks"] is None


@pytest.mark.parametrize(
    ("costs", "recommended", "ending"),
    [
        (
            {"a": (0.001, "USD"), "b": (0.002, "USD")}, None,
            "Average cost per task: A 0.001 USD and B 0.002 USD. That difference could be chance, so cost doesn't decide it.",
        ),
        (None, None, "Add prices to see which one costs less."),
        ({"a": (0.001, "USD")}, None, "Add prices to see which one costs less."),
        (
            {"a": (0.001, "USD"), "b": (0.002, "EUR")}, None,
            "Their prices are in different currencies, so this can't say which one costs less.",
        ),
        (
            {"a": (0.1 + 0.2, "USD"), "b": (0.3, "USD")}, None,
            "A and B cost as much as each other, so cost doesn't decide it.",
        ),
        ({"a": (0.0, "USD"), "b": (0.002, "USD")}, "a", "A costs less, so it is the sensible choice."),
    ],
    ids=["averages-only", "no-prices", "one-price", "two-currencies", "same-cost", "free-model"],
)
def test_wording_tied_and_costs(costs, recommended, ending):
    """From averages alone. Only a model that costs nothing is surely the cheaper one."""
    payload = decide(
        pair(200, 14, 14, both=90), gap=0.1, costs=costs,
        details=OutcomeDetails(labels={"a": "A", "b": "B"}), **FAST,
    )
    assert text(payload) == (
        "A and B are tied on these tasks: the difference is smaller than the 10 percentage points you chose. "
        f"{ending} {CLOSING_SENTENCE}"
    )
    assert payload["recommended"] == recommended
    assert payload["recommended_because"] == ("costs_less" if recommended else None)


def cost_row(a, b, interval=None, reason=None, tasks=200, missing=()):
    """What use_costs reads of a cost difference, ``b`` minus ``a``."""
    return {
        "a": a, "b": b, "interval": interval, "difference": sum(interval) / 2 if interval else 1.0, "tasks": tasks,
        "unavailable_reason": reason,
        "answers_missing": [{"arm_id": arm, "failed": n, "cost_unknown": 0} for arm, n in missing],
    }


SURE = "A costs less, so it is the sensible choice."
AVERAGES = "Average cost per task: A 1.00 USD and B 2.00 USD."


@pytest.mark.parametrize(
    ("row", "recommended", "ending"),
    [
        pytest.param(cost_row("a", "b", [0.5, 1.5]), "a", SURE, id="range-on-one-side"),
        pytest.param(cost_row("a", "b", reason="same_on_every_task", tasks=80), "a", SURE, id="same-on-80-tasks"),
        pytest.param(
            cost_row("a", "b", reason="same_on_every_task", tasks=79), None,
            f"{AVERAGES} With fewer than 80 tasks, that difference could be chance, so cost doesn't decide it.",
            id="same-on-79-tasks",
        ),
        pytest.param(
            cost_row("a", "b", [-0.1, 2.1]), None,
            f"{AVERAGES} That difference could be chance, so cost doesn't decide it.", id="range-over-zero",
        ),
        pytest.param(
            cost_row("a", "b", [-1.5, -0.5]), None,  # the averages of the compared tasks say the opposite
            f"{AVERAGES} That difference could be chance, so cost doesn't decide it.", id="two-ways",
        ),
        pytest.param(
            cost_row("a", "b", reason="few_tasks", tasks=60), None,
            f"{AVERAGES} With fewer than 80 tasks, that difference could be chance, so cost doesn't decide it.", id="few-tasks",
        ),
        pytest.param(
            cost_row("a", "b", reason="answers_missing", missing=[("a", 10)]), None,
            f"{AVERAGES} But 10 answers of A are missing, and these costs leave them out, so cost doesn't decide it.",
            id="missing",
        ),
        pytest.param(
            cost_row("a", "b", reason="answers_missing", missing=[("a", 1), ("b", 3)]), None,
            f"{AVERAGES} But 1 answer of A is missing and 3 answers of B are missing, and these costs leave them out, "
            "so cost doesn't decide it.", id="missing-in-both",
        ),
    ],
)
def test_a_tie_names_the_cheaper_model_only_if_that_isnt_chance(row, recommended, ending):
    payload = decide(
        pair(200, 14, 14, both=90), gap=0.1, costs={"a": (1.0, "USD"), "b": (2.0, "USD")},
        details=OutcomeDetails(labels={"a": "A", "b": "B"}), **FAST,
    )
    before = json.loads(json.dumps(payload))
    use_costs(payload, [row])
    assert payload["sentences"][1:-1] == ending.replace(". ", ".|").split("|")
    assert (payload["recommended"], payload["recommended_because"]) == (recommended, "costs_less" if recommended else None)
    changed = {"recommended", "recommended_because", "sentences", "cost_differences"}
    assert {k: v for k, v in payload.items() if k not in changed} == {k: v for k, v in before.items() if k not in changed}
    assert describe(payload) == payload["sentences"]


def test_a_free_model_is_named_unless_its_answers_are_missing():
    payload = decide(pair(60, 1, 1, both=50), gap=0.1, costs={"a": (0.0, "USD"), "b": (2.0, "USD")}, **FAST)
    use_costs(payload, [cost_row("a", "b", reason="few_tasks", tasks=60)])
    assert payload["recommended"] == "a"
    use_costs(payload, [cost_row("a", "b", reason="answers_missing", missing=[("a", 2)])])
    assert payload["recommended"] is None


def test_costs_never_touch_another_result():
    for outcomes in (A_IS_BETTER, pair(20, 4, 1)):
        payload = decide(outcomes, gap=0.1, costs={"a": (1.0, "USD"), "b": (2.0, "USD")}, **FAST)
        before = json.loads(json.dumps(payload))
        use_costs(payload, [cost_row("a", "b", [-1.5, -0.5])])
        del payload["cost_differences"]
        assert payload == before


def test_a_real_gap_inside_the_chosen_one_is_a_tie_that_names_who_is_ahead():
    payload = decide(
        pair(300, 16, 3), gap=0.1, costs={"a": (1.0, "USD"), "b": (2.0, "USD")},
        details=OutcomeDetails(labels={"a": "A", "b": "B"}), **FAST,
    )
    assert payload["outcome"] == "tied"
    assert (
        "B is slightly ahead of A: it solved 13 more of 300 tasks, which is more than "
        "luck would explain." in payload["sentences"]
    )
    use_costs(payload, [cost_row("a", "b", [0.5, 1.5])])
    assert payload["recommended"] == "a"


def test_wording_not_settled_recommends_nothing_even_when_one_is_much_cheaper():
    payload = decide(
        pair(20, 4, 1), gap=0.1, costs={"a": (0.00001, "USD"), "b": (9.0, "USD")},
        details=OutcomeDetails(labels={"a": "A", "b": "B"}), **FAST,
    )
    assert text(payload) == (
        "Not settled yet. B solved 3 more of 20 tasks, which could still be luck. Roughly 220 more "
        "tasks would be needed to settle a gap of 10 percentage points. " + CLOSING_SENTENCE
    )
    assert payload["recommended"] is payload["recommended_because"] is None


def test_wording_not_settled_when_both_solved_as_many():
    payload = decide(pair(20, 3, 3, both=5), gap=0.1, **FAST)
    assert "a and b each solved 8 of 20 tasks, which isn't enough to call a tie." in text(payload)


@pytest.mark.parametrize("shared", [0, 1])
def test_fewer_than_two_shared_tasks(shared):
    outcomes = {"a": {"t0": 1.0, "t1": 1.0}, "b": {"t0" if shared else "t2": 0.0, "t3": 1.0}}
    payload = decide(outcomes, gap=0.1, costs={"a": (1.0, "USD"), "b": (2.0, "USD")})
    assert payload["outcome"] == "no_comparison"
    assert payload["tasks_compared"] == shared
    assert payload["pairs"] == [] and payload["recommended"] is payload["more_tasks"] is None
    assert not any(m["candidate"] for m in payload["models"])
    assert payload["sentences"] == ([
        "a solved this task, and b didn't.", "One task can't show which model is better.",
        "Add similar ones, such as last week's and next week's version of it: from 6 tasks on, a large difference can show.",
    ] if shared else ["These runs can't be compared: there is no task that every model has a result for."])
    assert payload["headline"] == payload["sentences"][0]


@pytest.mark.parametrize(
    ("solved", "sentence", "fewest"),
    [
        ((1, 1), "Both models solved this task.", 6), ((0, 0), "Neither of the models solved this task.", 6),
        ((1, 1, 1), "All models solved this task.", 7), ((0, 0, 0), "None of the models solved this task.", 7),
        ((1, 0, 0), "a solved this task, and b and c didn't.", 7),
    ],
)
def test_one_task_says_who_solved_it_and_how_many_a_comparison_needs(solved, sentence, fewest):
    payload = decide({arm: {"t0": float(yes)} for arm, yes in zip("abc", solved, strict=False)}, gap=0.1)
    assert payload["sentences"][0] == sentence
    assert f"from {fewest} tasks on" in payload["sentences"][-1]
    # That number is true: with it a clear win can be found, and with one task less it can't.
    for tasks, outcome in ((fewest, "better"), (fewest - 1, "not_settled")):
        clear = {arm: {f"t{i}": float(arm == "a") for i in range(tasks)} for arm in "abc"[:len(solved)]}
        assert decide(clear, gap=0.1, **FAST)["outcome"] == outcome


def test_the_words_equal_and_the_same_never_appear():
    a, b = set(range(40)), set(range(5, 45))
    cases = [
        decide(pair(n, x, y, both), gap=gap, costs=costs, **FAST)
        for n, x, y, both in [(60, 19, 4, 9), (200, 14, 14, 9), (20, 4, 1, 3), (20, 3, 3, 3), (20, 0, 0, 5), (3, 3, 0, 0), (620, 9, 9, 9)]
        for gap in (0.2, 0.3)
        for costs in (None, {"a": (1.0, "USD"), "b": (1.0, "USD")}, {"a": (1.0, "USD"), "b": (1.0, "EUR")})
    ]
    cases += [decide(columns(50, a, b, b, set()), gap=0.3, **FAST)]
    cases += [decide({"a": tasks, "b": tasks}, gap=0.1) for tasks in ({}, {"t0": 1.0})]
    for payload in cases:
        words = " ".join([payload["headline"], *payload["sentences"], *(w["message"] for w in payload["warnings"])])
        assert "equal" not in words.lower() and "the same" not in words.lower()
        assert (payload["sentences"][-1] == CLOSING_SENTENCE) == (payload["outcome"] != "no_comparison")


@pytest.mark.parametrize(
    ("gap", "words"),
    [(0.01, "1 percentage point"), (0.07, "7 percentage points"), (0.125, "12.5 percentage points"), (0.29, "29 percentage points")],
)
def test_gap_in_points(gap, words):
    payload = decide(pair(20, 4, 1), gap=gap, **FAST)
    assert re.search(rf"gap of {re.escape(words)}\b", text(payload))


def test_two_runs_of_one_model_are_told_apart():
    payload = decide(pair(20, 4, 1), gap=0.1, details=OutcomeDetails(labels={"a": "m\n1", "b": "m 1"}), **FAST)
    assert "m 1 (b) solved 3 more" in text(payload)


# --- three and four models --------------------------------------------------------------------


def test_three_models_one_winner():
    payload = decide(columns(60, range(20), range(50), range(24)), gap=0.1, **FAST)
    assert payload["outcome"] == "better" and payload["recommended"] == "b"
    assert [m["arm_id"] for m in payload["models"]] == ["b", "c", "a"]
    assert [(p["a"], p["b"]) for p in payload["pairs"]] == [("a", "b"), ("a", "c"), ("b", "c")]
    assert payload["sentences"][0] == (
        "b solved more of these tasks: 50 of 60, against 24 for c and 20 for a."
    )


def test_two_tied_leaders_and_a_third_that_is_out():
    outcomes = columns(200, range(150), set(range(148)) | {198, 199}, range(90))
    costs = {"a": (2.0, "USD"), "b": (1.0, "USD"), "c": (0.1, "USD")}
    payload = decide(outcomes, gap=0.1, costs=costs, **FAST)
    assert payload["outcome"] == "tied"
    # Only the two tied ones count, whatever is missing for the third.
    rows = [
        cost_row("a", "b", [-1.5, -0.5]), cost_row("a", "c", reason="answers_missing", missing=[("c", 5)]),
        cost_row("b", "c", reason="answers_missing", missing=[("c", 5)]),
    ]
    use_costs(payload, rows)
    # The cheapest model of all is out, so it isn't the one named.
    assert payload["recommended"] == "b"
    assert (
        "c is out: it solved 90 of 200 tasks, against 150 for a, which is more than luck "
        "would explain." in payload["sentences"]
    )
    # A missing price of a model that is out doesn't matter.
    del costs["c"]
    payload = decide(outcomes, gap=0.1, costs=costs, **FAST)
    use_costs(payload, rows)
    assert payload["recommended"] == "b"


def test_three_tied_models_use_costs_least():
    solved = range(150)
    costs = {"a": (2.0, "USD"), "b": (1.0, "USD"), "c": (1.0, "USD")}
    payload = decide(columns(200, solved, solved, solved), gap=0.1, costs=costs, **FAST)
    assert payload["sentences"][:2] == [
        "a, b and c are tied on these tasks: the differences are smaller than the 10 percentage points you chose.",
        "b and c cost as much as each other, so cost doesn't decide it.",
    ]
    assert payload["recommended"] is None
    costs["c"] = (0.5, "USD")
    payload = decide(columns(200, solved, solved, solved), gap=0.1, costs=costs, **FAST)
    use_costs(payload, [cost_row("a", "b", [-2, -1]), cost_row("a", "c", [-2, -1]), cost_row("b", "c", [-1, 0.1])])
    assert payload["recommended"] is None
    assert "Which one costs least could be chance, so cost doesn't decide it." in payload["sentences"]
    use_costs(payload, [cost_row("a", "b", [-1, 1]), cost_row("a", "c", [-2, -1]), cost_row("b", "c", [-1, -0.1])])
    assert payload["recommended"] == "c"
    assert "c costs least, so it is the sensible choice." in payload["sentences"]


def test_three_leaders_with_one_open_pair_are_not_settled():
    # a and b are tied; c disagrees with both on many tasks, so those pairs stay open.
    base = set(range(100))
    outcomes = columns(150, base, base, set(range(25, 100)) | set(range(100, 122)))
    costs = {"a": (1.0, "USD"), "b": (2.0, "USD"), "c": (3.0, "USD")}
    payload = decide(outcomes, gap=0.1, costs=costs, **FAST)
    assert [p["result"] for p in payload["pairs"]] == ["tied", "not_settled", "not_settled"]
    assert payload["outcome"] == "not_settled" and payload["recommended"] is None
    assert payload["sentences"][1] == (
        "a, b and c solved 100, 100 and 97 of 150 tasks, which isn't enough to separate them "
        "all or to call a tie."
    )
    assert payload["more_tasks"]["assumes_disagreement"] == pytest.approx(48 / 152)


def test_four_models_two_out_and_two_open():
    payload = decide(columns(40, range(30), range(3, 36), range(8), range(6)), gap=0.1, **FAST)
    assert payload["outcome"] == "not_settled"
    assert {m["arm_id"] for m in payload["models"] if m["candidate"]} == {"a", "b"}
    assert text(payload).count("is out") == 2


def test_p_values_are_adjusted_for_the_number_of_pairs():
    two = decide(columns(20, set(), range(6)), gap=0.1, **FAST)
    three = decide(columns(20, set(), range(6), set()), gap=0.1, **FAST)
    assert two["outcome"] == "better"
    first = three["pairs"][0]
    assert first["p_difference"] == pytest.approx(3 * two["pairs"][0]["p_difference"])
    assert first["result"] == "not_settled"
    # An unadjusted tie at 0.0029 stays one after the adjustment; the p-value shows it.
    tie = decide({**pair(200, 17, 14), "c": pair(200, 0, 0)["a"]}, gap=0.1, **FAST)["pairs"][0]
    assert tie["p_tie"] > 0.0029 and tie["result"] == "tied"


# --- tasks that can't be compared -------------------------------------------------------------


def test_tasks_without_a_result_are_left_out_and_counted():
    outcomes = pair(30, 6, 2)
    outcomes["b"]["t0005"] = None
    outcomes["b"]["t0006"] = None
    del outcomes["a"]["t0007"]
    details = OutcomeDetails(reasons={"b": {"t0005": "request_failed", "t0006": "no_result"}})
    payload = decide(outcomes, gap=0.1, details=details, **FAST)
    assert payload["tasks_compared"] == 27
    assert payload["left_out"] == {
        "a": {"no_result": 1, "request_failed": 0}, "b": {"no_result": 1, "request_failed": 1},
    }
    assert codes(payload) == ["tasks_left_out", "tasks_not_in_every_run", "few_tasks"]
    assert "a lacks 1" in payload["warnings"][1]["message"]


def test_order_of_arms_and_tasks_changes_nothing():
    outcomes = columns(40, range(25), range(5, 32), range(12))
    costs = {"a": (1.0, "USD"), "b": (2.0, "USD"), "c": (0.5, "USD")}
    expected = json.dumps(decide(outcomes, gap=0.2, costs=costs, **FAST))
    rng = random.Random(7)
    for _ in range(3):
        arms = list(outcomes)
        rng.shuffle(arms)
        shuffled = {}
        for a in arms:
            tasks = list(outcomes[a].items())
            rng.shuffle(tasks)
            shuffled[a] = dict(tasks)
        assert json.dumps(decide(shuffled, gap=0.2, costs=dict(reversed(costs.items())), **FAST)) == expected


def test_swapping_two_models_mirrors_the_result():
    outcomes = pair(40, 9, 5)
    one = decide(outcomes, gap=0.2, **FAST)["pairs"][0]
    other = decide({"a": outcomes["b"], "b": outcomes["a"]}, gap=0.2, **FAST)["pairs"][0]
    assert other["difference"] == -one["difference"]
    assert (other["p_difference"], other["p_tie"], other["result"]) == (
        one["p_difference"], one["p_tie"], one["result"],
    )


# --- size limits and the number of extra tasks ------------------------------------------------


def test_above_500_tasks_a_tie_is_never_claimed():
    payload = decide(pair(501, 0, 0, both=300), gap=0.1, costs={"a": (1.0, "USD"), "b": (2.0, "USD")}, resamples=1)
    assert payload["outcome"] == "not_settled" and payload["recommended"] is None
    assert payload["pairs"][0]["p_tie"] is None
    assert "tie_not_tested" in codes(payload)
    assert payload["more_tasks"] is None
    assert "A tie can't be confirmed, because the tie test covers up to 500 tasks." in payload["sentences"]
    # A difference can still be found there.
    assert decide(pair(501, 40, 10), gap=0.1, resamples=1)["outcome"] == "better"


def test_above_500_tasks_only_a_difference_is_planned():
    payload = decide(pair(600, 90, 80), gap=0.02, resamples=1)
    assert payload["more_tasks"]["for"] == "difference"
    assert "Finding a gap of 2 percentage points would take roughly" in text(payload)


def test_a_tie_that_needs_more_than_500_tasks_is_flagged():
    payload = decide(pair(20, 4, 1), gap=0.05, **FAST)
    assert payload["more_tasks"]["for"] == "difference" and payload["more_tasks"]["about"] > 480
    assert "tie_out_of_reach" in codes(payload)
    assert "tie_out_of_reach" not in codes(decide(pair(20, 4, 1), gap=0.1, **FAST))


def test_a_tie_out_of_reach_is_not_promised():
    outcomes = columns(100, range(30), range(15, 48))
    payload = decide(outcomes, gap=0.05, **FAST)
    needed = verdict._tasks_needed(34 / 102, 0.05, 0.05)
    about = verdict._round_up(needed["difference"] - 100)
    assert payload["sentences"][2:4] == [
        f"Finding a gap of 5 percentage points would take roughly {about:,} more tasks.",
        "A tie that close can't be confirmed, because the tie test covers up to 500 tasks.",
    ]
    assert payload["more_tasks"] == {
        "about": about, "for": "difference", "assumes_disagreement": pytest.approx(34 / 102),
    }
    assert describe(json.loads(json.dumps(payload))) == payload["sentences"]


def test_a_better_model_with_a_lead_inside_the_gap_says_so():
    lead = "The lead seen here is smaller than the 10 percentage points you chose."
    payload = decide(pair(120, 12, 3), gap=0.1, **FAST)
    assert (payload["outcome"], payload["recommended"]) == ("better", "b")
    assert payload["sentences"][1:3] == ["That is more than luck would explain.", lead]
    assert lead not in decide(pair(60, 19, 4), gap=0.1, **FAST)["sentences"]
    # A lead of exactly the gap isn't smaller than it, whatever the rounding.
    assert lead not in decide(pair(60, 6, 0), gap=0.1, **FAST)["sentences"]


def test_enough_tasks_but_still_open_doesnt_promise_one_more_task():
    payload = decide(pair(100, 14, 5), gap=0.15, **FAST)
    assert payload["outcome"] == "not_settled"
    assert payload["more_tasks"]["about"] == 1
    assert "Roughly" not in text(payload)
    assert "This many tasks usually settles a gap of 15 percentage points" in text(payload)


def test_numerical_failure_of_the_tie_test_is_not_a_tie(monkeypatch):
    real = verdict.tost_paired_binary_exact
    monkeypatch.setattr(verdict, "tost_paired_binary_exact", lambda *a, **k: real(*a, **{**k, "max_n": 1}))
    payload = decide(pair(200, 0, 0), gap=0.1, **FAST)
    assert payload["outcome"] == "not_settled" and "tie_not_tested" in codes(payload)


@pytest.mark.parametrize(
    ("value", "rounded"),
    [(1, 1), (9, 9), (10, 10), (99, 99), (100, 100), (101, 110), (214, 220), (991, 1000), (1000, 1000), (1001, 1100)],
)
def test_round_up_to_two_significant_digits(value, rounded):
    assert verdict._round_up(value) == rounded


def test_few_tasks_warning_says_when_nothing_could_be_found():
    assert "too few to find any model better" in decide(pair(5, 5, 0), gap=0.3, **FAST)["warnings"][0]["message"]
    assert "only a large gap" in decide(pair(6, 5, 0), gap=0.3, **FAST)["warnings"][0]["message"]
    assert "few_tasks" not in codes(decide(pair(30, 5, 0), gap=0.3, **FAST))
    assert "interval_without_width" in codes(decide(pair(5, 5, 0), gap=0.3, **FAST))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gap": 0}, {"gap": 1}, {"gap": -0.1}, {"gap": True}, {"gap": float("nan")}, {"gap": "0.1"},
        {"gap": 0.1, "alpha": 0.5}, {"gap": 0.1, "alpha": 0},
        {"gap": 0.1, "costs": {"x": (1.0, "USD")}}, {"gap": 0.1, "costs": {"a": (-1.0, "USD")}},
        {"gap": 0.1, "costs": {"a": (float("inf"), "USD")}}, {"gap": 0.1, "costs": {"a": (1.0, "")}},
    ],
)
def test_bad_options_are_refused(kwargs):
    with pytest.raises(ConfigurationError):
        decide(pair(10, 1, 1), **kwargs)


def test_the_gap_has_no_default():
    with pytest.raises(TypeError):
        decide(pair(10, 1, 1))


def test_bad_outcomes_are_refused():
    with pytest.raises(ConfigurationError, match="at least two models"):
        decide({"a": {"t": 1.0}}, gap=0.1)
    with pytest.raises(ConfigurationError, match="task 't' for 'b'"):
        decide({"a": {"t": 1.0}, "b": {"t": 0.5}}, gap=0.1)


# --- from stored runs -------------------------------------------------------------------------


@pytest.fixture
def make_arm(tmp_path):
    dataset = write_dataset(tmp_path / "tasks.jsonl", 8)

    def build(arm_id: str, *repetitions: dict, label: str | None = None, data: Path = dataset, metrics=("exact_match", "keyword_coverage"), edit=None):
        evaluations = []
        for i, answers in enumerate(repetitions):
            path = evaluate(data, answers, label or f"model-{arm_id}", tmp_path / f"{arm_id}_{i}.json", metrics)
            payload = json.loads(path.read_text(encoding="utf-8"))
            if edit:
                edit(payload)
            evaluations.append(EvaluationResult.from_dict(payload))
        return ComparisonArm(arm_id=arm_id, label=evaluations[0].model_name, evaluations=evaluations)

    return build


def drop_scores(metric: str, *task_ids: str):
    """Make stored answers look like ones that the metric couldn't mark."""
    def edit(payload):
        for item in payload["individual_results"]:
            if item["id"] in task_ids:
                del item["metrics"][metric]
    return edit


def test_empty_reply_failed_request_and_unmarked_answer(make_arm):
    a = make_arm("a", correct_answers(8, wrong=(1,), empty=(2,)))
    b = make_arm("b", correct_answers(8, missing=(3,)), edit=drop_scores("exact_match", "item_004"))
    outcomes, details = outcomes_from_arms([b, a], "exact_match")
    assert list(outcomes) == ["a", "b"]
    assert outcomes["a"]["item_001"] == outcomes["a"]["item_002"] == 0.0
    assert outcomes["b"]["item_003"] is None and outcomes["b"]["item_004"] is None
    payload = decide(outcomes, gap=0.1, details=details, **FAST)
    assert payload["left_out"] == {"b": {"no_result": 1, "request_failed": 1}}
    assert payload["metric"] == "exact_match"
    assert [m["label"] for m in payload["models"]] == ["model-b", "model-a"]
    assert [m["solved"] for m in payload["models"]] == [6, 4]


def test_repetitions_count_by_majority(make_arm):
    good, bad = correct_answers(8), correct_answers(8, wrong=(1,))
    three = make_arm("three", good, good, bad)
    two = make_arm("two", good, bad)
    outcomes, details = outcomes_from_arms([three, two], "exact_match")
    assert outcomes["three"]["item_001"] == 1.0  # 2 of 3
    assert outcomes["two"]["item_001"] == 0.0  # 1 of 2
    (note,) = [w for w in details.warnings if w["code"] == "repetitions_by_majority"]
    assert "exactly half counts as not solved" in note["message"] and "odd number" in note["message"]
    # 1 solved and 1 missing of 2 can go either way. None of none is no result either.
    gappy = make_arm("gappy", good, correct_answers(8, missing=(1, 2)))
    gone = make_arm("gone", correct_answers(8, missing=(2,)), correct_answers(8, missing=(2,)))
    outcomes, details = outcomes_from_arms([gappy, gone], "exact_match")
    assert outcomes["gappy"]["item_001"] is None
    assert details.reasons["gappy"] == {"item_001": "request_failed", "item_002": "request_failed"}
    assert details.answers["gappy"] == {"answers": 16, "no_mark": 0, "request_failed": 2}
    assert outcomes["gone"]["item_002"] is None
    assert details.reasons["gone"] == {"item_002": "request_failed"}


def test_only_a_solved_or_not_metric_is_allowed(make_arm):
    arms = [make_arm("a", correct_answers(8)), make_arm("b", correct_answers(8))]
    with pytest.raises(ConfigurationError, match="'keyword_coverage' doesn't. Use exact_match"):
        outcomes_from_arms(arms, "keyword_coverage")
    with pytest.raises(ConfigurationError, match="'accuracy' was not computed for every run. Use exact_match"):
        outcomes_from_arms(arms, "accuracy")
    arms = [make_arm(x, correct_answers(8), metrics=("keyword_coverage",)) for x in "ab"]
    with pytest.raises(ConfigurationError, match="Run the tasks again with a metric such as exact_match"):
        outcomes_from_arms(arms, "keyword_coverage")


def test_a_metric_that_breaks_its_promise_or_runs_backwards_is_refused(make_arm, monkeypatch):
    def half(payload):
        payload["individual_results"][0]["metrics"]["exact_match"]["score"] = 0.5

    arms = [make_arm("a", correct_answers(8), edit=half), make_arm("b", correct_answers(8))]
    with pytest.raises(ConfigurationError, match="score other than 0 or 1"):
        outcomes_from_arms(arms, "exact_match")
    monkeypatch.setattr(ExactMatchMetric, "higher_is_better", False)
    with pytest.raises(ConfigurationError, match="'exact_match' doesn't"):
        outcomes_from_arms(arms, "exact_match")


def test_checklist_runs_carry_the_marks_share(make_arm, monkeypatch):
    for name, kind in (("checklist", "bounded_continuous"), ("checklist_solved", "binary")):
        fake = type(name, (ExactMatchMetric,), {"name": name, "score_kind": kind})
        monkeypatch.setitem(METRIC_REGISTRY, name, fake)

    def edit(payload):
        payload["aggregate_results"]["checklist"] = payload["aggregate_results"]["keyword_coverage"]
        payload["aggregate_results"]["checklist_solved"] = payload["aggregate_results"]["exact_match"]
        for item in payload["individual_results"]:
            if item["metrics"]:
                item["metrics"]["checklist_solved"] = item["metrics"]["exact_match"]
                item["metrics"]["checklist"] = {**item["metrics"]["exact_match"], "score": 0.75}

    arms = [make_arm("a", correct_answers(8, empty=(1,)), edit=edit), make_arm("b", correct_answers(8), edit=edit)]
    outcomes, details = outcomes_from_arms(arms, "checklist_solved")
    payload = decide(outcomes, gap=0.1, details=details, **FAST)
    assert {m["arm_id"]: m["marks_share"] for m in payload["models"]} == {
        "a": pytest.approx(0.75 * 7 / 8), "b": 0.75,
    }
    with pytest.raises(ConfigurationError, match="'checklist' doesn't. Use checklist_solved."):
        outcomes_from_arms(arms, "checklist")


def test_runs_that_cant_be_compared_fairly_are_refused(make_arm, tmp_path):
    other = write_dataset(tmp_path / "other.jsonl", 8, tweak={"item_001": "changed"})
    arms = [make_arm("a", correct_answers(8)), make_arm("b", correct_answers(8)), make_arm("c", correct_answers(8), data=other)]
    with pytest.raises(IncompatibleComparisonError, match="a vs c"):
        outcomes_from_arms(arms, "exact_match")
    with pytest.raises(ConfigurationError, match="must be unique"):
        outcomes_from_arms([arms[0], arms[0]], "exact_match")
    with pytest.raises(ConfigurationError, match="at least two"):
        outcomes_from_arms(arms[:1], "exact_match")


def test_compatibility_warnings_are_passed_on_once(make_arm):
    def mock(payload):
        payload["model"]["model_provider"] = "mock"

    arms = [make_arm(x, correct_answers(8), edit=mock) for x in "abc"]
    _, details = outcomes_from_arms(arms, "exact_match")
    messages = [w["message"] for w in details.warnings if w["code"] == "mock_provider"]
    assert len(messages) == 3 == len(set(messages))


# --- missing marks ----------------------------------------------------------------------------


def with_gaps(outcomes: dict, arm: str, tasks) -> dict:
    """The same outcomes, with no result for these task numbers of one model."""
    gaps = {f"t{t:04d}" for t in tasks}
    return {a: {t: None if a == arm and t in gaps else v for t, v in row.items()} for a, row in outcomes.items()}


#: a gets 8 of 60 tasks wrong, and b gets 20 others wrong.
A_IS_BETTER = columns(60, set(range(60)) - set(range(8)), set(range(60)) - set(range(8, 28)))


def test_unmarked_wrong_answers_cant_make_a_winner():
    assert decide(A_IS_BETTER, gap=0.1, **FAST)["recommended"] == "a"
    costs = {"a": (2.0, "USD"), "b": (1.0, "USD")}
    payload = decide(with_gaps(A_IS_BETTER, "b", range(8, 28)), gap=0.1, costs=costs, **FAST)
    assert payload["outcome"] == "not_settled"
    assert payload["recommended"] is payload["recommended_because"] is payload["more_tasks"] is None
    assert payload["sentences"] == [
        "Not settled yet.",
        "20 of b's 60 answers have no mark, and that could change the result.",
        "What helps: ask the judge for the missing marks again, or get them from another judge or from people.",
        CLOSING_SENTENCE,
    ]
    assert payload["missing"] == {
        "by_model": {"b": {"answers": 60, "no_mark": 20, "request_failed": 0, "tasks_open": 20}},
        "tasks_asked": 60, "could_change_result": True, "result_without_them": "better",
    }
    (compared,) = payload["pairs"]
    assert compared["gaps_decide"] and compared["open_tasks"] == 20
    assert compared["p_difference"] <= 0.05 < compared["p_difference_worst"]
    assert describe(json.loads(json.dumps(payload))) == payload["sentences"]


def test_unmarked_wrong_answers_cant_make_a_tie():
    better = columns(60, range(60), range(6, 60))
    assert decide(better, gap=0.1, **FAST)["outcome"] == "better"
    costs = {"a": (2.0, "USD"), "b": (1.0, "USD")}
    payload = decide(with_gaps(better, "b", range(5)), gap=0.1, costs=costs, **FAST)
    assert payload["missing"]["result_without_them"] == "tied"
    assert payload["outcome"] == "not_settled" and payload["recommended"] is None


def test_a_few_missing_marks_that_change_nothing_get_a_plain_note():
    payload = decide(with_gaps(columns(60, range(50), range(20)), "b", [55, 56, 57]), gap=0.1, **FAST)
    assert (payload["outcome"], payload["recommended"]) == ("better", "a")
    assert payload["sentences"][-2] == "3 of b's 60 answers have no mark. That can't change the result."
    assert not payload["missing"]["could_change_result"]
    # The same for a tie, and for a single one.
    payload = decide(with_gaps(columns(200, range(150), range(150)), "a", [3]), gap=0.1, **FAST)
    assert payload["outcome"] == "tied"
    assert "1 of a's 200 answers has no mark. That can't change the result." in payload["sentences"]


def test_an_open_result_just_names_the_gaps():
    payload = decide(with_gaps(pair(20, 4, 1), "a", [19]), gap=0.1, **FAST)
    assert payload["sentences"][1:3] == [
        "b solved 3 more of 19 tasks, which could still be luck.", "1 of a's 20 answers has no mark.",
    ]
    # The mark alone settles nothing, so the number of tasks is there too, but after it.
    assert payload["more_tasks"] and not payload["missing"]["could_change_result"]
    said = text(payload)
    assert said.index("What helps: ask the judge for the missing marks") < said.index(" more tasks would be needed")


@pytest.mark.parametrize("models", [2, 3])
def test_marks_that_could_settle_it_come_instead_of_more_tasks(models):
    """b got 40 of 60 wrong and none of these has a mark. The marked tasks alone show nothing."""
    outcomes = with_gaps(columns(60, range(60), range(40, 60), *([range(50)] if models == 3 else [])), "b", range(40))
    if models == 3:
        outcomes = with_gaps(outcomes, "c", range(50, 60))
    payload = decide(outcomes, gap=0.1, **FAST)
    assert payload["outcome"] == payload["missing"]["result_without_them"] == "not_settled"
    assert payload["missing"]["could_change_result"] and payload["more_tasks"] is None
    assert "could change the result. What helps: ask the judge for the missing marks" in text(payload)
    assert "more tasks" not in text(payload)


def test_above_the_limit_of_the_tie_test_marks_that_cant_help_arent_asked_for():
    payload = decide(with_gaps(columns(503, range(450), range(450)), "b", [1, 2, 3]), gap=0.1, **FAST)
    assert payload["missing"]["result_without_them"] == "tied" and not payload["missing"]["could_change_result"]
    assert payload["sentences"][:3] == [
        "Not settled yet.", "3 of b's 503 answers have no mark.",
        "Even with them, a tie couldn't be confirmed: these runs have 503 tasks, and the tie test covers up to 500.",
    ]


def test_could_change_the_result_means_that_some_marks_would_settle_it():
    """Compared with every way of filling the gaps, for many small invented tests of two models."""
    rng, seen = random.Random(51), set()
    for _ in range(60):
        n, gap = rng.choice([8, 12, 16]), rng.choice([0.2, 0.3, 0.5])
        rates = rng.choice([(0.9, 0.9), (0.9, 0.4), (0.7, 0.6)])
        outcomes = columns(n, *({t for t in range(n) if rng.random() < rate} for rate in rates))
        cells = [(a, t) for a in "ab" for t in outcomes[a]]
        gaps = rng.sample(cells, rng.randint(1, 4))
        open_ = {a: {t: None if (a, t) in gaps else v for t, v in row.items()} for a, row in outcomes.items()}
        payload = decide(open_, gap=gap, resamples=10)
        if payload["outcome"] != "not_settled":
            continue
        ends = set()
        for marks in itertools.product((0.0, 1.0), repeat=len(gaps)):
            filled = dict(zip(gaps, marks, strict=True))
            whole = {a: {t: filled.get((a, t), v) for t, v in row.items()} for a, row in open_.items()}
            ends.add(decide(whole, gap=gap, resamples=10)["outcome"])
        assert payload["missing"]["could_change_result"] == (ends != {"not_settled"})
        seen.add(payload["missing"]["could_change_result"])
    assert seen == {True, False}


def test_failed_requests_follow_the_same_rule():
    outcomes = with_gaps(with_gaps(A_IS_BETTER, "b", range(8, 28)), "a", [59])
    details = OutcomeDetails(reasons={"b": {f"t{t:04d}": "request_failed" for t in range(8, 28)}})
    payload = decide(outcomes, gap=0.1, details=details, **FAST)
    assert payload["sentences"][1:3] == [
        "1 of a's 60 answers has no mark and 20 of b's 60 answers are missing, and that could change the result.",
        "What helps: get the missing answers, for example by sending failed requests again, and ask the judge for the "
        "missing marks again.",
    ]


def test_too_few_results_to_compare():
    payload = decide(with_gaps(pair(20, 4, 1), "a", range(19)), gap=0.1, **FAST)
    assert payload["outcome"] == "no_comparison"
    assert payload["sentences"][:2] == [
        "Only one task has a result for every model, and one task can't show which model is better.",
        "19 of a's 20 answers have no mark.",
    ]
    payload = decide(with_gaps(pair(20, 4, 1), "a", range(20)), gap=0.1, **FAST)
    assert payload["sentences"][:2] == [
        "These runs can't be compared: there is no task that every model has a result for.",
        "20 of a's 20 answers have no mark.",
    ]


def test_tasks_nobody_was_asked_to_mark_are_no_gaps():
    """People marked a random part, or were split on a task: that says nothing about a model."""
    outcomes = with_gaps(with_gaps(A_IS_BETTER, "a", range(40, 60)), "b", range(40, 60))
    skipped = {f"t{t:04d}": "not_asked" for t in range(40, 60)}
    details = OutcomeDetails(reasons={"a": skipped, "b": skipped})
    payload = decide(outcomes, gap=0.1, details=details, **FAST)
    asked = decide({a: {t: v for t, v in row.items() if v is not None} for a, row in outcomes.items()}, gap=0.1, **FAST)
    assert payload["missing"] is None
    assert (payload["outcome"], payload["pairs"]) == (asked["outcome"], asked["pairs"])
    # Tasks that one run never had aren't gaps either.
    del outcomes["a"]["t0040"]
    assert decide(outcomes, gap=0.1, details=details, **FAST)["missing"] is None


def test_three_models_only_the_pairs_that_matter_hold_the_result_back():
    # a leads clearly. c's gaps can't bring it up to a, but they could bring it past b.
    outcomes = columns(60, range(58), range(30), range(20))
    payload = decide(with_gaps(outcomes, "c", range(30, 42)), gap=0.1, **FAST)
    assert (payload["outcome"], payload["recommended"]) == ("better", "a")
    # a's own gaps leave the lead over c open. b is out all the same.
    outcomes = columns(60, range(60), range(0, 60, 2), range(48))
    payload = decide(with_gaps(outcomes, "a", range(8)), gap=0.1, **FAST)
    assert payload["missing"]["result_without_them"] == "better"
    assert payload["outcome"] == "not_settled"
    assert {m["arm_id"] for m in payload["models"] if m["candidate"]} == {"a", "c"}


ALL60 = {f"t{t:04d}" for t in range(60)}


def test_a_model_without_any_mark_doesnt_stop_the_other_two():
    outcomes = columns(60, range(55), range(32), range(40))
    payload = decide(with_gaps(outcomes, "c", range(60)), gap=0.1, **FAST)
    ab, ac, bc = payload["pairs"]
    assert (ab["tasks"], ab["only_a"], ab["only_b"], ab["result"]) == (60, 23, 0, "better")
    for pair_ in (ac, bc):
        assert (pair_["tasks"], pair_["difference"], pair_["interval"], pair_["p_tie"]) == (0, None, None, None)
        assert (pair_["p_difference"], pair_["result"]) == (1.0, "not_settled")
    # Nobody is recommended: c could still be the best one.
    assert (payload["outcome"], payload["recommended"], payload["tasks_compared"]) == ("not_settled", None, 60)
    assert payload["sentences"] == [
        "Not settled yet.",
        "b is out: it solved 32 of 60 tasks, against 55 for a, which is more than luck would explain.",
        "60 of c's 60 answers have no mark, and that could change the result.",
        "What helps: ask the judge for the missing marks again, or get them from another judge or from people.",
        "This is about these tasks. Other tasks can come out differently.",
    ]
    last = payload["models"][-1]
    assert (last["arm_id"], last["tasks"], last["solved_rate"], last["candidate"]) == ("c", 0, None, True)
    assert "model_without_result" in codes(payload) and "pairs_on_different_tasks" not in codes(payload)
    # The pair counts as one of three, as with every mark. Missing marks must not make a result easier to get.
    alone = decide({a: outcomes[a] for a in "ab"}, gap=0.1, **FAST)["pairs"][0]
    assert ab["p_difference"] == pytest.approx(3 * alone["p_difference"])
    assert describe(json.loads(json.dumps(payload, allow_nan=False))) == payload["sentences"]


@pytest.mark.parametrize(("a", "b", "says"), [
    pytest.param(range(54), range(54), "a and b are tied on the 60 tasks that both have a result for: the difference is "
                 "smaller than the 20 percentage points you chose.", id="tied"),
    pytest.param(range(30), range(12, 46), "b solved 4 more than a of the 60 tasks that both have a result for, which could "
                 "still be luck.", id="open"),
    pytest.param(range(30), range(20, 50), "a and b solved equally many of the 60 tasks that both have a result for, which "
                 "isn't enough to call a tie.", id="level"),
])
def test_what_is_known_about_the_other_two_is_said(a, b, says):
    payload = decide(with_gaps(columns(60, a, b, range(50)), "c", range(60)), gap=0.2, **FAST)
    assert payload["outcome"] == "not_settled" and says in payload["sentences"]
    assert payload["more_tasks"] is None  # more tasks would leave the same gaps


def test_each_pair_counts_the_tasks_that_both_have_a_result_for():
    outcomes = with_gaps(with_gaps(columns(60, range(58), range(30), range(20)), "c", range(50, 60)), "b", range(1))
    payload = decide(outcomes, gap=0.1, **FAST)
    assert [(p["a"] + p["b"], p["tasks"]) for p in payload["pairs"]] == [("ab", 59), ("ac", 50), ("bc", 49)]
    assert [(m["arm_id"], m["solved"], m["tasks"]) for m in payload["models"]] == [("a", 58, 60), ("b", 29, 59), ("c", 20, 50)]
    assert payload["recommended"] == "a" and payload["tasks_compared"] == 60
    assert payload["sentences"][0] == "a solved more of these tasks: 58 of 60, against 29 of 59 for b and 20 of 50 for c."
    [warning] = [w["message"] for w in payload["warnings"] if w["code"] == "pairs_on_different_tasks"]
    assert "That is 59 of 60 for b and 50 of 60 for c." in warning


def test_a_task_that_one_run_never_had_counts_for_no_pair():
    outcomes = columns(60, range(58), range(30), range(20))
    outcomes["c"] = {t: v for t, v in outcomes["c"].items() if t < "t0040"}
    payload = decide(outcomes, gap=0.1, **FAST)
    assert {p["tasks"] for p in payload["pairs"]} == {40} and payload["missing"] is None


def test_the_marks_of_a_model_cover_the_tasks_it_is_compared_on():
    outcomes = with_gaps(columns(60, range(58), range(30), range(20)), "c", range(50, 60))
    shares = {a: {t: 0.5 if t < "t0030" else 1.0 for t in ALL60} for a in "abc"}
    payload = decide(outcomes, gap=0.1, details=OutcomeDetails(marks_share=shares), **FAST)
    assert {m["arm_id"]: m["marks_share"] for m in payload["models"]} == {
        "a": pytest.approx(0.75), "b": pytest.approx(0.75), "c": pytest.approx(0.7),
    }


def test_every_way_to_fill_the_gaps_agrees_with_the_rule(monkeypatch):
    """The rule looks at three cases for each pair. Here all of them are tried."""
    monkeypatch.setattr(verdict, "_more_tasks", lambda *args: (None, False))
    rng = random.Random(3)
    kept = held_back = 0

    def conclusion(payload):
        return payload["outcome"], payload["recommended"], [m["candidate"] for m in sorted(payload["models"], key=lambda m: m["arm_id"])]

    for number in range(45):
        n, arms = rng.choice([10, 16]), "ab" if number % 3 else "abc"
        rates = [rng.choice([0.1, 0.5, 0.9, 1.0]) for _ in arms]
        full = {a: {f"t{t}": float(rng.random() < rate) for t in range(n)} for a, rate in zip(arms, rates, strict=True)}
        cells = rng.sample([(a, t) for a in arms for t in full[a]], rng.randint(1, 4))
        costs = {a: (float(i), "USD") for i, a in enumerate(arms)}
        run = functools.partial(decide, gap=0.5, costs=costs, resamples=1)
        payload = run({a: {t: None if (a, t) in cells else v for t, v in full[a].items()} for a in arms})
        fillings = set()
        for values in itertools.product((0.0, 1.0), repeat=len(cells)):
            filled = {a: dict(full[a]) for a in arms}
            for (a, t), value in zip(cells, values, strict=True):
                filled[a][t] = value
            fillings.add(json.dumps(conclusion(run(filled))))
        if payload["outcome"] in ("better", "tied"):
            kept += 1
            assert fillings == {json.dumps(conclusion(payload))}
        elif payload["missing"]["could_change_result"] and len(arms) == 2:
            held_back += 1
            assert len(fillings) > 1
    assert kept >= 5 and held_back >= 5


def test_pair_counts_are_the_extremes_over_every_filling():
    values = (1.0, 0.0, None)
    a = {f"t{i}": x for i, (x, _) in enumerate(itertools.product(values, repeat=2))}
    b = {f"t{i}": y for i, (_, y) in enumerate(itertools.product(values, repeat=2))}
    counts = verdict.pair_counts(a, {**b, "extra": 1.0})
    # a only: known for (1, 0); possible for (1, 0), (1, None), (None, 0) and (None, None).
    assert counts == verdict.PairCounts(tasks=9, open_tasks=5, only_a=(1, 4), only_b=(1, 4))
    assert verdict.pair_counts(a, b, ["t0", "t1"]) == verdict.PairCounts(2, 0, (1, 1), (0, 0))


def test_repetitions_without_a_mark_are_never_dropped_silently(make_arm):
    good, bad = correct_answers(8), correct_answers(8, wrong=(1, 2, 3, 4))
    unmarked = drop_scores("exact_match", *(f"item_00{i}" for i in (1, 2, 3, 4)))
    # model b solves tasks 1 to 4 once in three times, and the two wrong answers have no mark.
    first, *rest = (make_arm("b", x, edit=e).evaluations[0] for x, e in ((good, None), (bad, unmarked), (bad, unmarked)))
    b = ComparisonArm(arm_id="b", label="b", evaluations=[first, *rest])
    a = make_arm("a", good, good, good)
    outcomes, details = outcomes_from_arms([a, b], "exact_match")
    assert [outcomes["b"][f"item_00{i}"] for i in (1, 4, 5)] == [None, None, 1.0]
    assert details.reasons["b"]["item_001"] == "no_result"
    payload = decide(outcomes, gap=0.4, details=details, **FAST)
    assert payload["missing"]["by_model"] == {
        "b": {"answers": 24, "no_mark": 8, "request_failed": 0, "tasks_open": 4},
    }
    # One gap in three can't change two solved ones, but it is still named.
    once = make_arm("b", good, edit=drop_scores("exact_match", "item_001")).evaluations[0]
    b = ComparisonArm(arm_id="b", label="b", evaluations=[first, first, once])
    outcomes, details = outcomes_from_arms([a, b], "exact_match")
    assert outcomes["b"]["item_001"] == 1.0
    payload = decide(outcomes, gap=0.4, details=details, **FAST)
    assert "1 of b's 24 answers has no mark" in text(payload)
    assert payload["missing"]["by_model"]["b"]["tasks_open"] == 0


def test_answers_made_elsewhere_that_leave_out_a_task_for_every_model(make_arm):
    """A file with answers to some of the tasks only: nobody asked the others."""
    arms = [make_arm("a", correct_answers(8, missing=(1, 2))), make_arm("b", correct_answers(8, missing=(1, 2, 3)))]
    outcomes, details = outcomes_from_arms(arms, "exact_match")
    assert details.reasons == {
        "a": {"item_001": "not_asked", "item_002": "not_asked"},
        "b": {"item_001": "not_asked", "item_002": "not_asked", "item_003": "request_failed"},
    }
    assert decide(outcomes, gap=0.4, details=details, **FAST)["missing"]["by_model"] == {
        "b": {"answers": 6, "no_mark": 0, "request_failed": 1, "tasks_open": 1},
    }
    # In runs that OpenBench made, the same gaps are failed requests.
    for arm in arms:
        arm.run_records = [{"execution_origin": "provider_executed"}]
    assert outcomes_from_arms(arms, "exact_match")[1].reasons["a"]["item_001"] == "request_failed"


def test_not_asked_tasks_from_stored_runs(make_arm):
    arms = [make_arm(x, correct_answers(8), edit=drop_scores("exact_match", "item_001", "item_002")) for x in "ab"]
    outcomes, details = outcomes_from_arms(arms, "exact_match", not_asked={"item_001"})
    assert outcomes["a"]["item_001"] is None and details.reasons["a"]["item_001"] == "not_asked"
    assert details.answers["a"] == {"answers": 7, "no_mark": 1, "request_failed": 0}


# --- the docs page ----------------------------------------------------------------------------


def test_docs_page_quotes_what_the_code_says():
    page = (Path(__file__).resolve().parents[1] / "docs" / "verdict.md").read_text(encoding="utf-8")
    quotes = " ".join(page.replace("\n> ", " ").split())
    names = OutcomeDetails(labels={"a": "model-a", "b": "model-b"})
    costs = {"a": (0.0021, "USD"), "b": (0.0040, "USD")}
    for outcomes, prices in [
        (pair(60, 19, 4, both=29), None),
        (pair(20, 4, 1), None),
        ({"a": {}, "b": {}}, None),
        ({"a": {"t": 0.0}, "b": {"t": 1.0}}, None),
    ]:
        assert text(decide(outcomes, gap=0.1, details=names, costs=prices, **FAST)) in quotes
    tied = decide(pair(200, 17, 14), gap=0.1, details=names, costs=costs, **FAST)
    for row in (
        cost_row("a", "b", [0.001, 0.003]), cost_row("a", "b", [-0.001, 0.003]),
        cost_row("a", "b", reason="few_tasks", tasks=60), cost_row("a", "b", reason="answers_missing", missing=[("a", 10)]),
    ):
        use_costs(tied, [row])
        assert " ".join(tied["sentences"][-2 if tied["recommended"] else -3:-1]) in quotes
        assert not tied["recommended"] or text(tied) in quotes
    unmarked = decide(with_gaps(A_IS_BETTER, "b", range(8, 28)), gap=0.1, details=names, **FAST)
    assert text(unmarked) in quotes
    ahead = decide(pair(300, 16, 3), gap=0.1, details=names, **FAST)["sentences"][1]
    assert ahead in quotes
    lead = decide(pair(120, 12, 3), gap=0.1, **FAST)["sentences"][2]
    assert lead in quotes


def test_docs_table_of_tasks_needed():
    page = (Path(__file__).resolve().parents[1] / "docs" / "verdict.md").read_text(encoding="utf-8")
    for gap, row in ((0.2, [None, 43, 65, 86]), (0.1, [86, 172, 257, 343]), (0.05, [343, 686, 1028, 1371])):
        cells = ["-" if v is None else f"{v:,}" for v in row]
        assert f"| {100 * gap:g} percentage points | {' | '.join(cells)} |" in page
        for share, expected in zip((10, 20, 30, 40), row, strict=True):
            if expected is not None:
                assert max(verdict._tasks_needed(share / 100, gap, 0.05).values()) == expected
