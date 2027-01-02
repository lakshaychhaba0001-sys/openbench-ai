"""``analyze``, ``rank`` and ``runs compare`` say when results are missing that could change what they show."""

from __future__ import annotations

import json
import random
from functools import cache
from itertools import product

import pytest

from _v040_helpers import correct_answers, evaluate, write_dataset
from openbench import ModelComparator
from openbench.cli import main
from openbench.evaluator import EvaluationResult
from openbench.gaps import MISSING_COULD_CHANGE, joined_warnings, warnings_once
from openbench.html_report import render_html, render_run_comparison_html
from openbench.paired import ComparisonArm, ComparisonPolicy, PairedComparisonEngine
from openbench.ranking import rank_arms
from openbench.reporting import ReportGenerator
from openbench.reporting_v040 import paired_markdown
from openbench.stats import adjust_p_values, mcnemar_exact, tost_paired_binary_exact

FAST = {"resamples": 50, "permutations": 199}
OPEN, FAILED, EMPTY = "open", "failed", "empty"


def _arm(name: str, *runs: list, metrics=("exact_match",)) -> ComparisonArm:
    """A model from its results: 1, 0, "open" (an answer without a mark), "failed" or "empty"."""
    evaluations = []
    for run in runs:
        items = []
        for i, value in enumerate(run):
            valid = value not in (FAILED, EMPTY)
            items.append({
                "id": f"i{i:03}", "category": "c", "difficulty": "easy", "prompt": "?", "expected_answer": "x",
                "model_response": None if value == FAILED else "" if value == EMPTY else "x",
                "status": "missing" if value == FAILED else "evaluated", "is_valid_response": valid,
                "metrics": {} if value in (OPEN, FAILED) else {
                    m: {"metric_name": m, "score": 1.0 if value == 1 else 0.0, "passed": value == 1} for m in metrics
                },
            })
        evaluations.append(EvaluationResult.from_dict({
            "project_version": "0", "evaluation_id": f"ev-{name}-{len(evaluations)}",
            "evaluation_timestamp": "2026-01-01T00:00:00+00:00", "dataset": {"name": "d"},
            "model": {"model_name": name, "model_version": "1", "model_provider": "p"},
            "metrics_used": [{"name": m, "version": "1"} for m in metrics],
            "aggregate_results": {
                m: {"metric_name": m, "score": 0.0, "total_items": len(run), "evaluated_items": len(run), "passed_items": 0}
                for m in metrics
            },
            "individual_results": items,
        }))
    return ComparisonArm(arm_id=name, label=name, evaluations=evaluations)


def _analyze(*arms: ComparisonArm, metrics=("exact_match",), **policy) -> dict:
    return PairedComparisonEngine().compare(list(arms), list(metrics), ComparisonPolicy(**{**FAST, **policy})).to_dict()


def _said(warnings: list[dict]) -> list[str]:
    return [w["message"] for w in warnings if w["code"] == MISSING_COULD_CHANGE]


def _rank(*arms: ComparisonArm, metric="exact_match", **options) -> dict:
    return rank_arms(list(arms), metric, **{**FAST, **options})


#: The reviewer's example: b gets 20 wrong, and the judge can't mark any of those.
A = [1] * 40 + [0] * 8 + [1] * 12
B = [OPEN] * 20 + [1] * 40


def test_the_wrong_winner_comes_with_a_warning() -> None:
    payload = _analyze(_arm("a", A), _arm("b", B))
    (pair,) = payload["comparisons"]
    assert pair["adjusted_p_value"] == pytest.approx(0.0078125) and pair["point_estimate"] > 0  # for b, as before
    text = (
        "20 of 60 items are left out, because b has no result for them. If those are the ones it got wrong, "
        "the result can turn around."
    )
    assert _said(pair["warnings"]) == [text]
    markdown, page = paired_markdown(payload), render_html(payload)
    assert markdown.count(text) == page.count(text) == 1
    assert markdown.index("Statistically significant difference") < markdown.index(text) < markdown.index("- Test:")

    ranked = _rank(_arm("a", A), _arm("b", B))
    assert ranked["models"][0]["model"] == "b" and ranked["models"][0]["rank_interval"] == [1, 1]
    (entry,) = [w for w in ranked["warnings"] if w["code"] == MISSING_COULD_CHANGE]
    assert entry["message"] == f"a and b: {text}" and entry["models"] == ["a", "b"]
    assert render_html(ranked).count(text) == 1


@pytest.mark.parametrize(
    "a, b, text",
    [
        pytest.param([0] * 8 + [OPEN] * 10 + [1] * 42, [1] * 8 + [0] * 3 + [1] * 49,
                     "10 of 60 items are left out, because a has no result for them. If those are the ones it got right, "
                     "the difference could be no more than chance.", id="the-loser-lacks-them"),
        pytest.param([0] * 8 + [FAILED] * 9 + [1] * 43, [1] * 8 + [1] * 43 + [FAILED] * 9,
                     "18 of 60 items are left out, because a or b has no result for them. Depending on those, the result can "
                     "turn around.", id="both"),
    ],
)
def test_the_words_fit_what_is_missing(a, b, text) -> None:
    (pair,) = _analyze(_arm("a", a), _arm("b", b))["comparisons"]
    assert _said(pair["warnings"]) == [text]
    assert _said(_rank(_arm("a", a), _arm("b", b))["warnings"]) == [f"a and b: {text}"]


def test_an_empty_reply_is_no_gap() -> None:
    """It counts as not solved (v0.6.1), so nothing is open: a is ahead, as the verdict has always said."""
    (pair,) = _analyze(_arm("a", A), _arm("b", [EMPTY] * 20 + [1] * 40))["comparisons"]
    assert (pair["sample_count"], pair["excluded_count"]) == (60, 0) and _said(pair["warnings"]) == []
    assert pair["counted_as_not_solved"] == {"a": 0, "b": 20} and pair["point_estimate"] == pytest.approx(-12 / 60)
    ranked = _rank(_arm("a", A), _arm("b", [EMPTY] * 20 + [1] * 40))
    assert ranked["models"][0]["model"] == "a" and ranked["items"] == 60 and _said(ranked["warnings"]) == []


def test_no_warning_where_the_gaps_cannot_change_it() -> None:
    far = _arm("far", [0] * 30 + [1] * 30)
    one_gap = _arm("near", [1] * 59 + [OPEN])
    not_shown = _arm("other", [1] * 28 + [0] * 2 + [1] * 29 + [OPEN])
    for pair in _analyze(far, one_gap, not_shown)["comparisons"]:
        assert _said(pair["warnings"]) == []  # near and other: no difference is named, so there is none to doubt
    assert _said(_rank(far, one_gap, not_shown)["warnings"]) == []
    # The user chose to count a failed request as wrong, so nothing is open.
    assert _said(_analyze(_arm("a", A), _arm("b", [FAILED] * 20 + [1] * 40), missing_policy="missing_as_failure")
                 ["comparisons"][0]["warnings"]) == []


def _alone(x: list, y: list) -> tuple[int, int]:
    """Items that only the second or only the first model got right."""
    pairs = list(zip(x, y, strict=True))
    return sum(q > p for p, q in pairs), sum(p > q for p, q in pairs)


@cache
def _p_difference(only_b: int, only_a: int) -> float:
    return mcnemar_exact(only_b, only_a).p_value


@cache
def _p_tie(only_b: int, only_a: int, n: int, margin: float) -> float:
    return tost_paired_binary_exact(only_b, only_a, n, margin, 0.05).p_tost


def test_an_item_that_nobody_answered_was_not_asked() -> None:
    a, b = [FAILED] * 20 + [0] * 8 + [1] * 32, [FAILED] * 20 + [1] * 40
    assert _said(_analyze(_arm("a", a), _arm("b", b))["comparisons"][0]["warnings"]) == []
    a[0] = 1  # one of them has an answer to the first
    assert _said(_analyze(_arm("a", a), _arm("b", b))["comparisons"][0]["warnings"]) == []


def _fills(a: list, b: list):
    """Every way in which the gaps of two models can turn out."""
    places = [(row, i) for row in (0, 1) for i, v in enumerate((a, b)[row]) if v in (OPEN, FAILED)]
    for values in product((0, 1), repeat=len(places)):
        rows = [[0 if v == EMPTY else v for v in a], [0 if v == EMPTY else v for v in b]]
        for (row, i), value in zip(places, values, strict=True):
            rows[row][i] = value
        yield rows


def _random_pair(rng: random.Random, n: int, lead: float) -> tuple[list, list]:
    a = [int(rng.random() < 0.95 - lead) for _ in range(n)]
    b = [int(rng.random() < 0.95) for _ in range(n)]
    for _ in range(rng.randint(1, 6)):
        (mine, other), i = rng.sample((a, b), 2), rng.randrange(n)
        # An item that no model has an answer for was most likely never asked, so it is no gap.
        mine[i] = rng.choice((OPEN, FAILED, EMPTY) if other[i] != FAILED else (OPEN, EMPTY))
    return a, b


def test_a_difference_is_doubted_exactly_when_some_way_to_fill_the_gaps_takes_it_away() -> None:
    rng = random.Random(7)
    seen = {True: 0, False: 0}
    for _ in range(250):
        a, b = _random_pair(rng, rng.choice([14, 24, 40]), rng.choice([0.0, 0.3, 0.5]))
        (pair,) = _analyze(_arm("a", a), _arm("b", b))["comparisons"]
        said = [bool(_said(pair["warnings"])), bool(_said(_rank(_arm("a", a), _arm("b", b))["warnings"]))]
        if pair["adjusted_p_value"] is None or pair["adjusted_p_value"] > 0.05:
            assert said == [False, False]
            continue
        ahead = pair["point_estimate"] > 0
        holds = all(
            (sum(y) > sum(x)) == ahead and sum(x) != sum(y) and _p_difference(*_alone(x, y)) <= 0.05
            for x, y in _fills(a, b)
        )
        assert said == [not holds, not holds]
        seen[holds] += 1
    assert min(seen.values()) >= 10


def test_equivalence_is_doubted_exactly_when_some_way_to_fill_the_gaps_takes_it_away() -> None:
    rng = random.Random(3)
    seen = {True: 0, False: 0}
    for _ in range(14):
        a, b = _random_pair(rng, 12, 0.0)
        (pair,) = _analyze(_arm("a", a), _arm("b", b), equivalence_margin=0.4)["comparisons"]
        said = _said(pair["warnings"])
        if pair["equivalence"]["familywise_result"] != "established":
            assert said == []
            continue
        holds = all(_p_tie(*_alone(x, y), 12, 0.4) <= 0.05 for x, y in _fills(a, b))
        assert bool(said) == (not holds) and all("Depending on those, the two may not be equivalent." in text for text in said)
        seen[holds] += 1
    assert min(seen.values()) >= 2


def test_a_third_model_that_lacks_results_can_hide_what_the_two_others_did() -> None:
    a, b = [0] * 8 + [1] * 32 + [1] * 20, [1] * 8 + [1] * 32 + [0] * 20
    c = [1] * 40 + [OPEN] * 20
    ranked = _rank(_arm("a", a), _arm("b", b), _arm("c", c), baseline="a")
    assert ranked["pairwise_tests"][0]["significant"] and ranked["models"][-1]["model"] == "a"
    said = _said(ranked["warnings"])
    assert "a and b: 20 of 60 items are left out, because another model has no result for them. Depending on those, the result can turn around." in said
    assert len(said) == len({text.partition(":")[0] for text in said})  # each pair once, though b also stands in the baseline table
    # analyze compares two models on all that both have, so it doesn't need c.
    pair = next(p for p in _analyze(_arm("a", a), _arm("b", b), _arm("c", c))["comparisons"] if {p["baseline"], p["challenger"]} == {"a", "b"})
    assert pair["sample_count"] == 60 and _said(pair["warnings"]) == []


def test_repetitions_groups_and_other_scores() -> None:
    half = [_arm("a", [0] * 10 + [1] * 30, [0] * 10 + [1] * 30), _arm("b", [1] * 40, [1] * 10 + [OPEN] * 30)]
    (pair,) = _analyze(*half)["comparisons"]
    assert _said(pair["warnings"]) == [
        "For 30 of 40 items, b has a result for only some repetitions. If those are the ones it got wrong, the result can turn around."
    ]
    metric = "keyword_coverage"
    (pair,) = _analyze(_arm("a", A, metrics=(metric,)), _arm("b", B, metrics=(metric,)), metrics=(metric,))["comparisons"]
    assert "If its scores there are low, the result can turn around." in _said(pair["warnings"])[0]
    three = _analyze(_arm("a", A), _arm("b", B), _arm("c", [1] * 60))
    assert [bool(_said(p["warnings"])) for p in three["comparisons"]] == [True, False, False]


def test_the_numbers_stay_as_they_are() -> None:
    """A warning is added, and nothing else: p-values are those of the items that both have."""
    payload = _analyze(_arm("a", A), _arm("b", B), _arm("c", [0] * 30 + [1] * 30))
    raw = [mcnemar_exact(c["wins_losses_ties"]["challenger_better"], c["wins_losses_ties"]["baseline_better"]).p_value for c in payload["comparisons"]]
    assert [c["p_value"] for c in payload["comparisons"]] == raw
    assert [c["adjusted_p_value"] for c in payload["comparisons"]] == list(adjust_p_values(raw, "holm").adjusted)
    assert not any(key.startswith("_") for c in payload["comparisons"] for key in c)
    json.dumps(payload, allow_nan=False)


def test_the_terminal_says_it_when_the_page_goes_to_a_file(tmp_path, capsys) -> None:
    files = []
    for arm in (_arm("a", A), _arm("b", B)):
        files.append(str(tmp_path / f"{arm.arm_id}.json"))
        (tmp_path / f"{arm.arm_id}.json").write_text(json.dumps(arm.evaluations[0].to_dict()), encoding="utf-8")
    text = "20 of 60 items are left out, because b has no result for them."
    few = ["--resamples", "50"]
    assert main(["analyze", "--results", *files, *few, "--output", str(tmp_path / "p.md")]) == 0
    assert f"Warning: exact_match, a and b: {text}" in capsys.readouterr().err
    assert main(["rank", "--results", *files, "--metric", "exact_match", *few, "--format", "csv"]) == 0
    captured = capsys.readouterr()
    assert f"Warning: a and b: {text}" in captured.err
    assert captured.out.splitlines()[0] == 'Rank,Rank interval,Model,Mean,95% CI,Tied with top,"p(best), bootstrap"'
    for command in (["analyze"], ["rank", "--metric", "exact_match"]):
        assert main([*command, "--results", *files, *few, "--format", "markdown"]) == 0
        captured = capsys.readouterr()
        assert captured.out.count(text) == 1 and text not in captured.err  # once is enough


def test_rank_does_not_call_two_models_tied_that_it_cannot_tell_apart(capsys) -> None:
    ranked = _rank(_arm("a", [1] * 36 + [0] * 4), _arm("b", [1] * 38 + [0] * 2), _arm("c", [0] * 30 + [1] * 10))
    (note,) = [w["message"] for w in ranked["warnings"] if w["code"] == "no_clear_winner"]
    assert note == "1 model can't be told apart from the top model, b: a. That doesn't show that they are equally good."
    assert [m["tied_with_top"] for m in ranked["models"]] == [True, True, False]  # the field stays
    from openbench.reporting_v050 import render_ranking

    for page in (render_ranking(ranked, "markdown"), render_html(ranked)):
        assert "Not told apart from the top" in page and "tied with" not in page.lower()
    rows = [line.split(" | ") for line in render_ranking(ranked, "markdown").splitlines() if line.startswith(("| 1.0", "| 2.0", "| 3.0"))]
    assert [(row[2], row[5]) for row in rows] == [("b", "top"), ("a", "yes"), ("c", "no")]


def test_analyze_says_that_it_tested_two_metrics() -> None:
    both = ("exact_match", "keyword_coverage")
    arms = [_arm("a", A, metrics=both), _arm("b", [1] * 60, metrics=both)]
    note = "2 metrics were tested, so each p-value was adjusted for that. `openbench verdict` tests one."
    payload = _analyze(*arms, metrics=both)
    assert payload["families"]["difference"]["note"] == note
    assert note in paired_markdown(payload)
    assert "adjusted for that. <code>openbench verdict</code> tests one." in render_html(payload)
    for other in (_analyze(*arms), _analyze(*arms, metrics=both, correction="none")):
        assert "note" not in other["families"]["difference"] and "were tested" not in paired_markdown(other)


def test_runs_compare_shows_what_has_no_result(tmp_path) -> None:
    data = write_dataset(tmp_path / "d.jsonl", 8)
    results = []
    for name, answers in (("a", correct_answers(8, missing=(1, 2))), ("b", correct_answers(8))):
        path = evaluate(data, answers, name, tmp_path / f"{name}.json", ("exact_match",))
        results.append(EvaluationResult.from_dict(json.loads(path.read_text(encoding="utf-8"))))
    before = ModelComparator.compare(results)
    assert before.warnings == [
        "a has no answer for 2 of 8 items. They count as 0 here. `openbench analyze` and `openbench rank` leave them out."
    ]
    assert "Without a result" not in ReportGenerator.comparison_to_markdown(before)

    results[1].aggregate_results["exact_match"].details["unscored_items"] = 3
    after = ModelComparator.compare(results)
    assert after.warnings[1] == (
        "b has no exact_match result for 3 of 8 items. Its exact_match score covers the other 5 only, so it can be too high or too low."
    )
    usage = [("run_1", "-", "-"), ("run_2", "-", "-")]
    markdown, page = ReportGenerator.comparison_to_markdown(after), render_run_comparison_html(after, usage)
    (row,) = [line for line in markdown.splitlines() if line.startswith("| `b`")]
    assert "| 8 / 8 | 0 |" in row and row.endswith("| exact\\_match: 3 |")
    assert "Without a result" in page and "exact_match: 3" in page and after.warnings[1] in page.replace("&#x27;", "'")
    assert {k: v for k, v in after.to_dict()["models"][0].items()} == before.to_dict()["models"][0]




CHECKLIST = ("checklist", "checklist_solved")


def test_what_is_missing_is_said_once_for_both_scores_of_a_checklist(tmp_path, capsys) -> None:
    arms = [_arm("a", A, metrics=CHECKLIST), _arm("b", B, metrics=CHECKLIST)]
    payload = _analyze(*arms, metrics=CHECKLIST)
    assert all(len(_said(c["warnings"])) == 1 for c in payload["comparisons"])  # the JSON has it with each result
    missing = "20 of 60 items are left out, because b has no result for them."
    for page in (paired_markdown(payload), render_html(payload)):
        assert page.count(missing) == 1
        assert page.replace("<code>", "").count("Because of the missing results named under checklist, the result can turn around here.") == 1

    files = [str(tmp_path / f"{arm.arm_id}.json") for arm in arms]
    for path, arm in zip(files, arms, strict=True):
        ReportGenerator.save_json(arm.evaluations[0], path)
    assert main(["analyze", "--results", *files, "--resamples", "50", "--output", str(tmp_path / "p.md")]) == 0
    err = capsys.readouterr().err
    assert err.count("Warning:") == 1 and f"Warning: checklist and checklist_solved, a and b: {missing}" in err


def test_joined_warnings_keep_what_differs() -> None:
    def comparison(metric: str, message: str, pair: tuple[str, str] = ("a", "b")) -> dict:
        return {"metric": {"name": metric}, "baseline": pair[0], "challenger": pair[1], "baseline_label": pair[0].upper(),
                "challenger_label": pair[1].upper(), "warnings": [{"code": MISSING_COULD_CHANGE, "message": message}]}

    gap = "9 of 60 items are left out, because B has no result for them."
    low = f"{gap} If its scores there are low, the difference could be no more than chance."
    wrong = f"{gap} If those are the ones it got wrong, the result can turn around. `openbench verdict` takes that into account."
    other = f"8{gap[1:]} Depending on those, the two may not be equivalent."
    found = [comparison("checklist", low), comparison("checklist_solved", wrong), comparison("f1", other), comparison("f1", low, ("a", "c"))]
    assert joined_warnings(found) == [
        f"checklist and checklist_solved, A and B: {wrong} For checklist, the difference could be no more than chance.",
        f"f1, A and B: {other}",
        f"f1, A and C: {low}",
    ]
    assert warnings_once(found) == [
        [low],
        ["Because of the missing results named under checklist, the result can turn around here. "
         "`openbench verdict` takes that into account."],
        [other],
        [low],
    ]
    assert joined_warnings([]) == warnings_once([]) == []
