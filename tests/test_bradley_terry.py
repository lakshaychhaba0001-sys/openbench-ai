"""Bradley-Terry ratings for preferences analyze (#91, v0.6.0).

The MM maximum-likelihood fit is checked against hand-computed reference cases
(known strengths/odds), plus ties, 'neither' exclusion, disconnected graphs,
all-win/all-loss pairs with no finite fit, and unchanged default output.
"""

from __future__ import annotations

import json
import math
import re

import pytest

from openbench import preferences as prefs
from openbench.cli import build_parser, main
from openbench.exceptions import ConfigurationError
from openbench.html_report import render_html
from openbench.reporting_v040 import render_preferences


def _fit(models, comparisons, **kw):
    return prefs.fit_bradley_terry(models, comparisons, **kw)


def _odds(fit, a, b):
    return math.exp(fit["ratings"][a] - fit["ratings"][b])


# -- reference cases (known strengths / odds) --------------------------------


def test_two_model_reference_case_odds_are_win_ratio():
    # A beats B 3-1 (no ties): MLE strengths are proportional to 3:1.
    fit = _fit(["B", "A"], [("A", "B", 1.0)] * 3 + [("A", "B", 0.0)])
    assert fit["available"] and fit["problems"] == []
    assert _odds(fit, "A", "B") == pytest.approx(3.0, rel=1e-6)
    assert fit["strengths"]["A"] == pytest.approx(0.75)
    assert fit["ratings"]["A"] == pytest.approx(math.log(3) / 2, rel=1e-6)
    assert fit["ranks"] == {"A": 1, "B": 2}
    assert fit["order"] == ["A", "B"]
    assert fit["convergence"]["converged"] is True
    assert fit["convergence"]["tolerance"] == prefs.BRADLEY_TERRY_TOLERANCE
    assert fit["convergence"]["max_iterations"] == prefs.BRADLEY_TERRY_MAX_ITERATIONS


def test_three_model_reference_case_recovers_known_strengths():
    # True strengths proportional to 3:2:1. Pair counts are chosen so each pair's
    # win share equals its true Bradley-Terry probability, making 3:2:1 the MLE:
    # A-B 30/50 (3/5), A-C 30/40 (3/4), B-C 20/30 (2/3).
    comparisons = (
        [("A", "B", 1.0)] * 30 + [("A", "B", 0.0)] * 20
        + [("A", "C", 1.0)] * 30 + [("A", "C", 0.0)] * 10
        + [("B", "C", 1.0)] * 20 + [("B", "C", 0.0)] * 10
    )
    fit = _fit(["C", "A", "B"], comparisons)
    assert fit["available"]
    assert fit["strengths"]["A"] == pytest.approx(1 / 2, rel=1e-6)
    assert fit["strengths"]["B"] == pytest.approx(1 / 3, rel=1e-6)
    assert fit["strengths"]["C"] == pytest.approx(1 / 6, rel=1e-6)
    assert _odds(fit, "A", "B") == pytest.approx(1.5, rel=1e-6)
    assert _odds(fit, "A", "C") == pytest.approx(3.0, rel=1e-6)
    assert _odds(fit, "B", "C") == pytest.approx(2.0, rel=1e-6)
    assert fit["order"] == ["A", "B", "C"]


def test_result_is_independent_of_input_order():
    comparisons = [("A", "B", 1.0), ("A", "B", 0.0), ("B", "C", 0.5),
                   ("A", "C", 1.0), ("B", "C", 1.0), ("A", "C", 0.0)]
    forward = _fit(["A", "B", "C"], comparisons)
    shuffled = _fit(["C", "B", "A"], list(reversed(comparisons)))
    assert forward["available"] and shuffled["available"]
    assert forward["ratings"] == shuffled["ratings"]


def test_analytically_equal_top_strengths_share_rank():
    # Strengths are analytically 2:2:1 (A and B both beat C 2:1 in differently
    # sized samples and split their own games). Stopping error leaves A and B
    # slightly apart numerically, so ranking uses the documented tolerance.
    comparisons = (
        [("A", "C", 1.0)] * 20 + [("A", "C", 0.0)] * 10
        + [("B", "C", 1.0)] * 2 + [("B", "C", 0.0)]
        + [("A", "B", 1.0), ("A", "B", 0.0)]
    )
    fit = _fit(["A", "B", "C"], comparisons)
    assert fit["available"]
    assert fit["strengths"]["A"] == pytest.approx(0.4, rel=1e-6)
    assert fit["strengths"]["B"] == pytest.approx(0.4, rel=1e-6)
    assert fit["strengths"]["C"] == pytest.approx(0.2, rel=1e-6)
    assert fit["ranks"] == {"A": 1, "B": 1, "C": 3}


def test_loose_convergence_tolerance_does_not_tie_distinct_strengths():
    comparisons = [("A", "B", 1.0)] * 3 + [("A", "B", 0.0)]
    fit = _fit(["A", "B"], comparisons, tolerance=0.2)
    assert fit["ranks"] == {"A": 1, "B": 2}


# -- ties and 'neither' -------------------------------------------------------


def test_ties_count_as_half_a_win_for_each_side():
    # 2 wins for A plus 2 ties: A score 3, B score 1 -> odds 3.
    fit = _fit(["A", "B"], [("A", "B", 1.0)] * 2 + [("A", "B", 0.5)] * 2)
    assert fit["available"]
    assert _odds(fit, "A", "B") == pytest.approx(3.0, rel=1e-6)
    assert fit["win_scores_per_model"] == {"A": 3.0, "B": 1.0}


def test_all_ties_give_equal_strengths():
    fit = _fit(["A", "B"], [("A", "B", 0.5)] * 4)
    assert fit["available"]
    assert fit["ratings"]["A"] == pytest.approx(fit["ratings"]["B"])
    assert fit["ranks"] == {"A": 1, "B": 1}


# -- degenerate cases: reported, not ranked -----------------------------------


def test_all_win_pair_has_no_finite_fit():
    fit = _fit(["A", "B"], [("A", "B", 1.0)] * 3)
    assert not fit["available"]
    codes = {p["code"] for p in fit["problems"]}
    assert "no_finite_fit" in codes
    assert "model_with_no_wins" in codes  # B never won
    assert "model_with_no_losses" in codes  # A never lost
    assert fit["ratings"] == {"A": None, "B": None}
    assert fit["ranks"] == {"A": None, "B": None}
    assert fit["order"] == []


def test_all_loss_pair_is_the_same_degenerate_case():
    fit = _fit(["A", "B"], [("A", "B", 0.0)] * 2)
    assert not fit["available"]
    assert {p["code"] for p in fit["problems"]} >= {"no_finite_fit"}


def test_group_that_never_loses_to_the_rest_has_no_finite_fit():
    # A and B always beat C and D, but split their own games (and C/D split theirs),
    # so no single model is winless or unbeaten, yet the {A,B} subset never concedes
    # a win to {C,D}: strengths would still diverge.
    comparisons = (
        [("A", "B", 1.0), ("A", "B", 0.0), ("C", "D", 1.0), ("C", "D", 0.0)]
        + [("A", "C", 1.0), ("A", "D", 1.0), ("B", "C", 1.0), ("B", "D", 1.0)]
    )
    fit = _fit(["A", "B", "C", "D"], comparisons)
    assert not fit["available"]
    assert {p["code"] for p in fit["problems"]} == {"no_finite_fit"}
    assert all(v is None for v in fit["ranks"].values())


def test_disconnected_graph_is_reported_with_components():
    comparisons = [("A", "B", 1.0), ("A", "B", 0.0), ("C", "D", 1.0), ("C", "D", 0.0)]
    fit = _fit(["D", "C", "B", "A"], comparisons)
    assert not fit["available"]
    assert {p["code"] for p in fit["problems"]} == {"disconnected_graph"}
    assert fit["components"] == [["A", "B"], ["C", "D"]]
    assert fit["ratings"] == {m: None for m in ("A", "B", "C", "D")}


def test_no_usable_comparisons_and_invalid_inputs():
    fit = _fit(["A", "B"], [])
    assert not fit["available"]
    assert {p["code"] for p in fit["problems"]} == {"no_usable_comparisons"}
    with pytest.raises(ValueError):
        _fit(["A", "A"], [])
    with pytest.raises(ValueError):
        _fit(["A", "B"], [("A", "A", 1.0)])
    with pytest.raises(ValueError):
        _fit(["A", "B"], [("A", "Z", 1.0)])
    with pytest.raises(ValueError):
        _fit(["A", "B"], [("A", "B", 0.25)])
    with pytest.raises(ValueError):
        _fit(["A", "B"], [], tolerance=0)


def test_non_convergence_is_reported_not_ranked():
    fit = _fit(["A", "B"], [("A", "B", 1.0)] * 3 + [("A", "B", 0.0)], max_iterations=1)
    assert not fit["available"]
    assert {p["code"] for p in fit["problems"]} == {"did_not_converge"}
    assert fit["convergence"]["iterations"] == 1


def test_near_degenerate_split_reports_did_not_converge_at_default_limits():
    # A-B and C-D each split 500-500, and B beats C 2-1. The analytic strengths
    # are 2:2:1:1 (1/3, 1/3, 1/6, 1/6), but convergence is slow.
    comparisons = (
        [("A", "B", 1.0)] * 500 + [("A", "B", 0.0)] * 500
        + [("C", "D", 1.0)] * 500 + [("C", "D", 0.0)] * 500
        + [("B", "C", 1.0)] * 2 + [("B", "C", 0.0)]
    )
    fit = _fit(["A", "B", "C", "D"], comparisons)
    assert not fit["available"]
    assert {p["code"] for p in fit["problems"]} == {"did_not_converge"}
    assert fit["convergence"]["converged"] is False
    assert fit["convergence"]["iterations"] == prefs.BRADLEY_TERRY_MAX_ITERATIONS
    assert fit["ratings"] == {m: None for m in ("A", "B", "C", "D")}
    assert fit["strengths"] == {m: None for m in ("A", "B", "C", "D")}
    assert fit["ranks"] == {m: None for m in ("A", "B", "C", "D")}
    assert fit["order"] == []

    larger = _fit(["A", "B", "C", "D"], comparisons, max_iterations=20_000)
    assert larger["available"] and larger["convergence"]["converged"] is True
    assert larger["convergence"]["iterations"] > prefs.BRADLEY_TERRY_MAX_ITERATIONS
    assert larger["ranks"] == {"A": 1, "B": 1, "C": 3, "D": 3}
    expected = {"A": 1 / 3, "B": 1 / 3, "C": 1 / 6, "D": 1 / 6}
    for model, strength in expected.items():
        assert larger["strengths"][model] == pytest.approx(strength, rel=1e-6)


# -- analyzer integration -----------------------------------------------------


def _source(source_id, name):
    items = {
        f"rec_{i:02d}": {
            "prompt": f"Prompt {i}?",
            "response": f"{name} answer {i}",
            "reference": f"reference {i}",
            "category": "c1",
            "difficulty": "easy",
            "valid": True,
        }
        for i in range(1, 7)
    }
    return prefs.PreferenceSource(source_id, name, "v1", "mock", items)


def _display_outcome(key, task_id, model_outcome):
    order = next(t["display_order"] for t in key["tasks"] if t["task_id"] == task_id)
    if model_outcome in ("tie", "neither"):
        return model_outcome
    return {"AB": {"A": "response_1", "B": "response_2"},
            "BA": {"A": "response_2", "B": "response_1"}}[order][model_outcome]


def _two_model_key(seed=0):
    a = _source("model-a", "alpha-model")
    b = _source("model-b", "beta-model")
    return prefs.PreferenceTaskBuilder(seed).build(a, b).key


def _annotations(key, plan):
    return [
        prefs.PreferenceAnnotation(
            annotation_id=f"ann-{i}", task_id=tid, annotator_id=ann,
            outcome=_display_outcome(key, tid, outcome),
        )
        for i, (tid, ann, outcome) in enumerate(plan)
    ]


def _analyzer(key):
    return prefs.PreferenceAnalyzer([key], resamples=200)


def test_analyzer_excludes_neither_from_fit_but_keeps_it_in_summary():
    key = _two_model_key()
    t = [x["task_id"] for x in key["tasks"]]
    plan = [
        (t[0], "r1", "A"), (t[1], "r1", "A"), (t[2], "r1", "tie"),
        (t[3], "r1", "neither"), (t[3], "r2", "neither"),
    ]
    with_bt = _analyzer(key).analyze(_annotations(key, plan), ratings="bradley-terry")
    without_neither = _analyzer(key).analyze(
        _annotations(key, plan[:3]), ratings="bradley-terry")
    bt = with_bt["bradley_terry"]
    # The two 'neither' judgements do not move the fit...
    assert bt["ratings"] == without_neither["bradley_terry"]["ratings"]
    assert bt["excluded_neither"] == 2
    assert bt["ties"] == 1
    assert bt["comparisons"] == 3
    # ...A score 2.5 vs B score 0.5 -> odds 5...
    assert _odds(bt, "model-a", "model-b") == pytest.approx(5.0, rel=1e-6)
    # ...but they stay in the existing summary.
    assert with_bt["pairs"][0]["overall"]["outcome_counts"] == {"A": 2, "B": 0, "tie": 1, "neither": 2}
    assert with_bt["pairs"][0]["overall"]["neither_rate"] == pytest.approx(2 / 5)
    json.dumps(with_bt, allow_nan=False)


def test_analyzer_all_win_pair_reports_unavailable_without_ranks():
    key = _two_model_key()
    t = [x["task_id"] for x in key["tasks"]]
    anns = _annotations(key, [(tid, "r1", "A") for tid in t[:3]])
    bt = _analyzer(key).analyze(anns, ratings="bradley-terry")["bradley_terry"]
    assert not bt["available"]
    assert "no_finite_fit" in {p["code"] for p in bt["problems"]}
    assert bt["order"] == []


def test_analyzer_all_neither_reports_no_usable_comparisons():
    key = _two_model_key()
    t = [x["task_id"] for x in key["tasks"]]
    anns = _annotations(key, [(t[0], "r1", "neither")])
    bt = _analyzer(key).analyze(anns, ratings="bradley-terry")["bradley_terry"]
    assert not bt["available"]
    assert {p["code"] for p in bt["problems"]} == {"no_usable_comparisons"}
    assert bt["excluded_neither"] == 1


def test_default_output_has_no_bradley_terry_key_and_is_unchanged():
    key = _two_model_key()
    t = [x["task_id"] for x in key["tasks"]]
    anns = _annotations(key, [(t[0], "r1", "A"), (t[1], "r1", "tie"), (t[2], "r1", "B")])
    default = _analyzer(key).analyze(anns)
    flagged = _analyzer(key).analyze(anns, ratings="bradley-terry")
    assert "bradley_terry" not in default
    assert default["elo"] is None
    for field in ("pairs", "agreement", "per_annotator", "position_bias", "methodology", "warnings"):
        assert flagged[field] == default[field], field
    assert flagged["bradley_terry"]["available"] is True
    assert render_preferences(flagged, "csv") == render_preferences(default, "csv")
    with pytest.raises(ConfigurationError):
        _analyzer(key).analyze(anns, ratings="elo")


def test_help_text_starts_with_v060():
    parser = build_parser()
    sub = next(a for a in parser._actions if type(a).__name__ == "_SubParsersAction")  # noqa: SLF001
    analyze = sub.choices["preferences"]._actions  # noqa: SLF001
    pref_sub = next(a for a in analyze if type(a).__name__ == "_SubParsersAction")
    ratings_action = next(a for a in pref_sub.choices["analyze"]._actions if "--ratings" in a.option_strings)  # noqa: SLF001
    assert ratings_action.help.startswith("v0.6.0:")
    assert "JSON, Markdown and HTML" in ratings_action.help
    assert "not CSV" in ratings_action.help
    assert ratings_action.choices == ["bradley-terry"]


def test_reports_render_disconnected_components_without_ranks():
    a, b = _source("model-a", "alpha-model"), _source("model-b", "beta-model")
    c, d = _source("model-c", "gamma-model"), _source("model-d", "delta-model")
    key_ab = prefs.PreferenceTaskBuilder(0).build(a, b).key
    key_cd = prefs.PreferenceTaskBuilder(0).build(c, d).key
    annotations = []
    for key, prefix in ((key_ab, "ab"), (key_cd, "cd")):
        ids = [t["task_id"] for t in key["tasks"]]
        for i, model_outcome in enumerate(("A", "B")):
            tid = ids[i]
            annotations.append(prefs.PreferenceAnnotation(
                annotation_id=f"{prefix}-{i}", task_id=tid, annotator_id="r1",
                outcome=_display_outcome(key, tid, model_outcome),
            ))
    report = prefs.PreferenceAnalyzer([key_ab, key_cd], resamples=200).analyze(
        annotations, ratings="bradley-terry")
    bt = report["bradley_terry"]
    assert not bt["available"]
    assert {p["code"] for p in bt["problems"]} == {"disconnected_graph"}
    assert bt["components"] == [["model-a", "model-b"], ["model-c", "model-d"]]
    markdown = render_preferences(report, "markdown")
    assert "- Comparison graph components:\n  - model-a, model-b\n  - model-c, model-d" in markdown
    assert "Comparison graph components: [[" not in markdown
    # JSON structure is unchanged: components stays a list of model lists.
    json_report = json.loads(render_preferences(report, "json"))
    assert json_report["bradley_terry"]["components"] == bt["components"]
    page = render_preferences(report, "html")
    assert "unavailable" in page and "disconnected_graph" in page
    assert "model-a, model-b" in page and "model-c, model-d" in page
    assert "Log strength" not in page


def test_preferences_html_escapes_model_and_annotator_identities():
    a = _source("a<script>", 'Alpha<script>&"')
    b = _source("b", "Beta")
    key = prefs.PreferenceTaskBuilder(0).build(a, b).key
    # File imports restrict IDs, but the Python API accepts arbitrary annotator names.
    anns = _annotations(key, [
        (task["task_id"], rater, outcome)
        for task, outcome in zip(key["tasks"][:2], ("A", "B"), strict=True)
        for rater in ("r<script>&", "r2")
    ])
    report = _analyzer(key).analyze(anns, ratings="bradley-terry")
    page = render_preferences(report, "html")
    assert "<script" not in page.lower()
    assert "Alpha&lt;script&gt;&amp;&quot;" in page and "a&lt;script&gt;" in page
    assert page.count("r&lt;script&gt;&amp;") >= 3  # both agreement spaces and annotators
    assert render_html(json.loads(render_preferences(report, "json"))) == page


def test_html_keeps_model_names_with_their_pairs():
    # Separate keys can use the same source ID with different display names.
    builder = prefs.PreferenceTaskBuilder(0)
    ab = builder.build(_source("a", "First <A>"), _source("b", "Beta")).key
    ca = builder.build(_source("c", "Gamma"), _source("a", "Second <A>")).key
    report = prefs.PreferenceAnalyzer([ab, ca], resamples=200).analyze([])
    page = render_preferences(report, "html")
    rows = [re.findall(r"<td[^>]*>(.*?)</td>", r) for r in re.findall(r"<tr>(.*?)</tr>", page)]
    assert ["a", "First &lt;A&gt;", "b", "Beta"] in rows
    assert ["c", "Gamma", "a", "Second &lt;A&gt;"] in rows


def test_html_without_usable_comparisons():
    key = _two_model_key()
    anns = _annotations(key, [(key["tasks"][0]["task_id"], "r", "neither")])
    report = _analyzer(key).analyze(anns, ratings="bradley-terry")
    page = render_preferences(report, "html")
    assert "[n/a, n/a]" in page
    assert "no_usable_comparisons" in page and "Log strength" not in page


# -- CLI end to end -------------------------------------------------------------


def _write_cli_fixture(tmp_path):
    key = {
        "schema_version": "0.4.0",
        "kind": "preference_task_key",
        "models": {
            "A": {"source_id": "model-a", "model_name": "alpha-model", "model_version": "v1", "model_provider": "mock"},
            "B": {"source_id": "model-b", "model_name": "beta-model", "model_version": "v1", "model_provider": "mock"},
        },
        "tasks": [
            {
                "task_id": f"task-{i}", "record_id": f"rec_{i:02d}", "category": "c1",
                "difficulty": "easy", "model_a_id": "model-a", "model_b_id": "model-b",
                "display_order": "AB",
            }
            for i in range(1, 5)
        ],
    }
    key_path = tmp_path / "tasks.key.json"
    key_path.write_text(json.dumps(key))
    ann_path = tmp_path / "ann.jsonl"
    rows = [
        {"annotation_id": "a1", "task_id": "task-1", "annotator_id": "r1", "outcome": "response_1"},
        {"annotation_id": "a2", "task_id": "task-2", "annotator_id": "r1", "outcome": "response_1"},
        {"annotation_id": "a3", "task_id": "task-3", "annotator_id": "r1", "outcome": "tie"},
        {"annotation_id": "a4", "task_id": "task-4", "annotator_id": "r1", "outcome": "neither"},
    ]
    ann_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return key_path, ann_path


def test_cli_with_and_without_ratings_flag(tmp_path, capsys):
    key_path, ann_path = _write_cli_fixture(tmp_path)
    base = ["preferences", "analyze", "--key", str(key_path), "--annotations", str(ann_path),
            "--resamples", "200"]
    assert main([*base]) == 0
    default_out = json.loads(capsys.readouterr().out)
    assert "bradley_terry" not in default_out

    assert main([*base, "--ratings", "bradley-terry"]) == 0
    flagged_out = json.loads(capsys.readouterr().out)
    bt = flagged_out["bradley_terry"]
    assert bt["available"] is True
    assert _odds(bt, "model-a", "model-b") == pytest.approx(5.0, rel=1e-6)
    assert bt["excluded_neither"] == 1 and bt["ties"] == 1
    for field in ("pairs", "agreement", "per_annotator", "position_bias", "methodology"):
        assert flagged_out[field] == default_out[field], field

    md_path = tmp_path / "report.md"
    assert main([*base, "--ratings", "bradley-terry", "--format", "markdown",
                 "--output", str(md_path)]) == 0
    capsys.readouterr()
    markdown = md_path.read_text()
    assert "## Bradley-Terry ratings" in markdown
    assert "model-a" in markdown and "model-b" in markdown

    assert main([*base, "--ratings", "bradley-terry", "--format", "html"]) == 0
    page = capsys.readouterr().out
    table = page.split("Bradley-Terry ratings", 1)[1].split("</table>", 1)[0]
    rows = [
        re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r) for r in re.findall(r"<tr>(.*?)</tr>", table)
    ]
    md_table = markdown.split("## Bradley-Terry ratings", 1)[1].split("\n\n")[1]
    assert rows == [
        line.strip("| ").split(" | ")
        for line in md_table.splitlines() if not line.startswith("|---")
    ]
    assert "MM converged" in page
