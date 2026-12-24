"""Why an answer passed or failed: points in reports and in ``runs show --item`` (fake judge only)."""

from __future__ import annotations

import json

import pytest

from openbench.cache import ResponseCache
from openbench.checklist import parse_checklist, score_checklist
from openbench.cli import main
from openbench.comparison import ModelComparator
from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import EvaluationConfig, EvaluationResult
from openbench.experiments import ExperimentManager
from openbench.html_report import render_run_comparison_html
from openbench.metrics.base import AggregateMetricResult, MetricResult
from openbench.points import (
    evidence,
    marks_by_metric,
    marks_needed,
    point_label,
    point_summary,
    task_list,
)
from openbench.reporting import ReportGenerator

POINTS = [
    {"id": "p1", "text": "Says the extra payment will be returned", "marks": 3},
    {"id": "p2", "text": "Gives the time as 5 to 7 working days", "marks": 2},
    {"id": "p3", "text": "Polite and easy to read", "marks": 1, "quote": False},
    {"id": "p4", "text": "Promises something the policy doesn't allow", "must_pass": True, "avoid": True},
]
MADE_UP = "words that the judge made up"


def _marks(found: dict[str, bool | None], quotes=None, reasons=None, points=None) -> dict:
    """Marks as a checklist metric stores them."""
    marks = score_checklist(parse_checklist(points or POINTS), found)
    for row in marks["points"]:
        row["quote"] = (quotes or {}).get(row["id"])
        row["reason"] = (reasons or {}).get(row["id"], "ok" if row["found"] is not None else "no_line")
    return marks


SOLVED = _marks({"p1": True, "p2": True, "p3": True, "p4": False}, {"p1": "we will return it", "p2": "5 to 7 working days"})
FEW = _marks({"p1": False, "p2": True, "p3": True, "p4": False}, {"p2": "5 to 7 working days"})
BROKEN = _marks({"p1": True, "p2": True, "p3": True, "p4": True}, {"p1": "return it", "p4": "you get $50 | today"})
OPEN = _marks({"p1": None, "p2": True, "p3": True, "p4": False}, {"p1": MADE_UP}, {"p1": "quote_not_found"})
EMPTY = {
    "judged": False, "reason": "response not sent to the judge (empty or invalid)", "solved": False, "marks_share": 0.0,
    "marks_earned": 0, "marks_available": 6, "pass_mark": 0.7, "must_pass_broken": [], "unscored_points": [], "points": [],
}


def _evaluated(tmp_path, answers: dict[str, str], marks: dict[str, dict] | None = None, *, model="m", judge="judge-x"):
    """Store a mock run and give it these marks under both checklist metrics."""
    from openbench.adapters.mock import MockModelProvider

    records = [DatasetRecord(task, "support", f"Question {task}?", "yes") for task in answers]
    manager = ExperimentManager(tmp_path / "exp")
    record, result, _ = manager.execute_and_record(
        dataset=Dataset(name="ds", records=records, source_path="memory://ds"),
        provider=MockModelProvider(model_name=model, response_map=answers),
        evaluation_config=EvaluationConfig(metric_names=["exact_match"]),
        cache=ResponseCache(cache_dir=tmp_path / "cache", enabled=False),
    )
    if marks is not None:
        _give_marks(result, marks, judge)
        path = tmp_path / "exp" / record.run_id / "evaluation.json"
        path.write_text(ReportGenerator.to_json(result), encoding="utf-8")
        result = manager.load_evaluation(record.run_id)
    return record.run_id, result


def _give_marks(result: EvaluationResult, marks: dict[str, dict], judge: str, names=("checklist_solved", "checklist")) -> None:
    for name in names:
        unscored = {}
        for item in result.individual_results:
            details = marks.get(item.id)
            if details is None:
                continue
            score = details["solved"] if name == "checklist_solved" else details["marks_share"]
            if score is None:
                unscored[item.id] = details
            else:
                item.metrics[name] = MetricResult(name, float(score), details["solved"] is True, details)
        details = {"judge": {"model_name": judge}, **({"unscored_results": unscored} if unscored else {})}
        result.aggregate_results[name] = AggregateMetricResult(name, "0.1.0", 0.5, len(marks), len(marks), 1, details)


def _show(tmp_path, capsys, run_id: str, task: str, *extra: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = main(["runs", "show", run_id, "--item", task, "--experiments-dir", str(tmp_path / "exp"), *extra])
    out = capsys.readouterr()
    return code, out.out, out.err


ANSWERS = {"few": "5 to 7 working days", "ok": "we will return it in 5 to 7 working days", "bad": "you get $50 | today", "open": "ok"}
MARKS = {"few": FEW, "ok": SOLVED, "bad": BROKEN, "open": OPEN}


# -- runs show --item --------------------------------------------------------------------------


def test_item_shows_why_an_answer_failed(tmp_path, capsys) -> None:
    run_id, _ = _evaluated(tmp_path, ANSWERS, MARKS)
    code, out, _ = _show(tmp_path, capsys, run_id, "bad")
    assert code == 0
    assert out == (
        f"Task bad in {run_id}\n"
        "  Model         : m (v0.3.0)\n"
        "  Category      : support\n"
        "  Scores        : exact_match 0.0000 (not passed)\n"
        "                  checklist_solved 0.0000 (not passed)\n"
        "                  checklist 1.0000 (not passed)\n"
        "\nPrompt:\n  Question bad?\n"
        "\nSample answer:\n  yes\n"
        "\nAnswer:\n  you get $50 | today\n"
        "\nPoints (checklist_solved, checklist, marked by judge-x):\n"
        "  Not solved: 1 must-pass point broken (6 of 6 marks, 5 needed).\n\n"
        "  kept        3 of 3      Says the extra payment will be returned\n"
        '                          In the answer: "return it"\n'
        "  kept        2 of 2      Gives the time as 5 to 7 working days\n"
        "  kept        1 of 1      Polite and easy to read\n"
        "  broken                  Must not: Promises something the policy doesn't allow\n"
        '                          In the answer: "you get $50 | today"\n'
    )


@pytest.mark.parametrize(
    ("task", "verdict"),
    [
        ("ok", "Solved: 6 of 6 marks, 5 needed."),
        ("few", "Not solved: too few marks (3 of 6 marks, 5 needed)."),
        ("open", "No result: the points that couldn't be marked would decide it (3 of 6 marks, 5 needed, 3 not marked)."),
    ],
)
def test_item_says_the_result_first(tmp_path, capsys, task, verdict) -> None:
    run_id, _ = _evaluated(tmp_path, ANSWERS, MARKS)
    code, out, _ = _show(tmp_path, capsys, run_id, task)
    assert code == 0 and out.split("marked by judge-x):\n  ")[1].splitlines()[0] == verdict


def test_a_quote_that_isnt_in_the_answer_is_never_shown_as_evidence(tmp_path, capsys) -> None:
    run_id, result = _evaluated(tmp_path, ANSWERS, MARKS)
    code, out, _ = _show(tmp_path, capsys, run_id, "open")
    assert code == 0 and MADE_UP not in out
    assert "Not marked: the judge's quote isn't in the answer" in out
    assert "  checklist_solved no result\n" in out
    assert MADE_UP not in ReportGenerator.to_markdown(result)
    assert evidence({"found": None, "reason": "quote_not_found", "quote": MADE_UP}) is None
    # The stored entry stays whole in JSON, with the reason beside the claim.
    code, out, _ = _show(tmp_path, capsys, run_id, "open", "--format", "json")
    payload = json.loads(out)
    assert code == 0 and "checklist" not in payload["item"]["metrics"]
    assert payload["unscored_results"]["checklist_solved"] == OPEN
    assert (payload["run_id"], payload["model_name"], payload["item"]["id"]) == (run_id, "m", "open")


def test_a_quote_that_is_too_short_is_shown_as_such(tmp_path, capsys) -> None:
    short = _marks({"p1": None, "p2": True, "p3": True, "p4": False}, {"p1": "we"}, {"p1": "quote_too_short"})
    run_id, result = _evaluated(tmp_path, ANSWERS, {**MARKS, "open": short})
    code, out, _ = _show(tmp_path, capsys, run_id, "open")
    assert code == 0 and 'Not marked: the judge\'s quote is too short to prove anything: "we"' in out
    assert "(the judge's quote is too short to prove anything)" in ReportGenerator.to_markdown(result)
    assert evidence({"found": None, "reason": "quote_too_short", "quote": "we"}) is None


def test_item_works_without_a_checklist(tmp_path, capsys) -> None:
    run_id, _ = _evaluated(tmp_path, {"a": "yes"})
    code, out, _ = _show(tmp_path, capsys, run_id, "a")
    assert code == 0 and "exact_match 1.0000 (passed)" in out and "Points" not in out
    code, out, _ = _show(tmp_path, capsys, run_id, "a", "--format", "json")
    assert code == 0 and "unscored_results" not in json.loads(out)


def test_item_with_an_empty_or_missing_answer(tmp_path, capsys) -> None:
    run_id, result = _evaluated(tmp_path, {"a": "yes", "b": "yes"}, {"a": EMPTY})
    result.individual_results[0].model_response = ""
    result.individual_results[1].model_response = None
    result.individual_results[1].metrics = {}
    (tmp_path / "exp" / run_id / "evaluation.json").write_text(ReportGenerator.to_json(result), encoding="utf-8")
    _, out, _ = _show(tmp_path, capsys, run_id, "a")
    assert "Answer:\n  (empty)\n" in out and "Not solved: the answer is empty or invalid" in out
    _, out, _ = _show(tmp_path, capsys, run_id, "b")
    assert "none, because the run has no answer for this task" in out and "Answer:" not in out.replace("Sample answer:", "")


def test_unknown_task_run_and_group(tmp_path, capsys) -> None:
    run_id, _ = _evaluated(tmp_path, {f"t{n}": "yes" for n in range(7)})
    code, out, err = _show(tmp_path, capsys, run_id, "nope")
    assert (code, out) == (1, "")
    assert f"run '{run_id}' has no task 'nope'. It has 7 task(s): 't0', 't1', 't2', 't3', 't4', ..." in err
    code, _, err = _show(tmp_path, capsys, "run_000000000000", "t0")
    assert code == 1 and err.startswith("Error: ")
    code, _, err = _show(tmp_path, capsys, "grp_000000000000", "t0")
    assert code == 1 and err.startswith("Error: ")


def test_a_repeat_group_names_its_runs(tmp_path, capsys) -> None:
    data = tmp_path / "d.jsonl"
    data.write_text('{"id": "a", "category": "c", "prompt": "q", "expected_answer": "x"}\n', encoding="utf-8")
    exp = str(tmp_path / "exp")
    assert main(["run", "--dataset", str(data), "--provider", "mock", "--model", "m", "--repetitions", "2",
                 "--experiments-dir", exp, "--cache-dir", str(tmp_path / "c")]) == 0
    group = next((tmp_path / "exp").glob("grp_*.json")).stem
    code, _, err = _show(tmp_path, capsys, group, "a")
    runs = sorted(path.name for path in (tmp_path / "exp").glob("run_*"))
    assert code == 2 and "needs the ID of one run" in err and all(run in err for run in runs)


def test_a_model_cannot_steer_the_terminal(tmp_path, capsys) -> None:
    run_id, _ = _evaluated(tmp_path, {"a": "red \x1b[31m\x07 back\rwards \u202e end\r\nnext"})
    _, out, _ = _show(tmp_path, capsys, run_id, "a")
    assert "  red \\x1b[31m\\x07 back\\x0dwards \\x202e end\n  next\n" in out


# -- evaluation Markdown -----------------------------------------------------------------------


def test_markdown_has_the_points_missed_most_and_every_answer(tmp_path) -> None:
    _, result = _evaluated(tmp_path, ANSWERS, MARKS)
    text = ReportGenerator.to_markdown(result)
    section = text[text.index("## Points\n"):text.index("## Warnings" if "## Warnings" in text else "## Limitations")]
    assert section == (
        "## Points\n\n"
        "Marked by `judge-x`. Of 4 task(s): 1 solved, 2 not solved, 1 with no result, because a point that decides it "
        "couldn't be marked.\n\n"
        "### Points missed most often\n\n"
        "| Point | Missed | Not marked | Marks lost | Missed in |\n"
        "| :--- | ---: | ---: | ---: | :--- |\n"
        "| Must not: Promises something the policy doesn't allow | 1 of 4 | 0 | 0 | bad |\n"
        "| Says the extra payment will be returned | 1 of 3 | 1 | 3 | few |\n\n"
        "### Each answer\n\n"
        "| Task | Result | Marks | Why |\n"
        "| :--- | :--- | ---: | :--- |\n"
        "| `few` | Not solved | 3 of 6 | Missed: Says the extra payment will be returned |\n"
        "| `bad` | Not solved | 6 of 6 | **Broken:** Must not: Promises something the policy doesn't allow "
        '(in the answer: "you get $50 \\| today") |\n'
        "| `open` | No result | 3 of 6 | Not marked: Says the extra payment will be returned "
        "(the judge's quote isn't in the answer) |\n"
        "| `ok` | Solved | 6 of 6 | Every point kept |\n\n"
        "For a stored run, `openbench runs show RUN_ID --item TASK_ID` shows one answer with all its points.\n\n"
    )


def test_markdown_cannot_be_broken_by_a_point_or_an_answer(tmp_path) -> None:
    hostile = [{"id": "x", "text": "Says <b>hi</b> | [link](http://a.example) `code`\nnew *line*", "avoid": True, "marks": 1}]
    marks = _marks({"x": True}, {"x": "<img src=x> | ![i](u) password=hunter2hunter2"}, points=hostile)
    _, result = _evaluated(tmp_path, {"a": "x"}, {"a": marks})
    rows = [line for line in ReportGenerator.to_markdown(result).splitlines() if "Says" in line and line.startswith("|")]
    assert len(rows) == 2
    for row in rows:
        assert "\\<b\\>hi\\</b\\> \\| \\[link\\](http://a.example) \\`code\\` new \\*line\\*" in row
    assert "\\<img src=x\\> \\| !\\[i\\](u)" in rows[1] and "hunter2" not in rows[1]


def test_long_reports_are_cut_and_say_so(tmp_path) -> None:
    answers = {f"t{n:02d}": "x" for n in range(60)}
    marks = {
        task: _marks({"x": n % 2 == 0}, {"x": "x"}, points=[{"id": "x", "text": f"Point of {task}"}])
        for n, task in enumerate(answers)
    }
    _, result = _evaluated(tmp_path, answers, marks)
    text = ReportGenerator.to_markdown(result)
    assert "The first 10 of 30 missed points are shown." in text
    assert "The first 50 of 60 answers are shown, unsolved ones first." in text
    assert text.count("| Not solved |") == 30 and text.count("| Solved |") == 20


def test_nothing_missed_and_answers_without_marks(tmp_path) -> None:
    _, result = _evaluated(tmp_path, {"a": "x", "b": "y", "c": "z"}, {"a": SOLVED, "b": EMPTY})
    text = ReportGenerator.to_markdown(result)
    assert "Of 3 task(s): 1 solved, 1 not solved, 1 with no answer." in text
    assert "No marked answer missed a point." in text
    assert "1 empty or invalid answer(s) had no point marked and aren't in these counts." in text
    assert "| `b` | Not solved | 0 of 6 | Empty or invalid answer |" in text


# -- the same point in several tasks, and several models ----------------------------------------


def test_points_are_counted_by_their_text_and_not_by_their_id(tmp_path) -> None:
    one = [{"id": "p1", "text": "Is polite"}, {"id": "p2", "text": "Gives the time"}]
    two = [{"id": "p1", "text": "Gives  the time"}, {"id": "p2", "text": "Is polite", "avoid": True}]
    _, result = _evaluated(
        tmp_path, {"a": "x", "b": "y"},
        {"a": _marks({"p1": True, "p2": False}, points=one), "b": _marks({"p1": False, "p2": False}, points=two)},
    )
    summary = point_summary(result)
    assert [(row["text"], row["avoid"], row["missed"], row["marked"]) for row in summary["points"]] == [
        ("Gives the time", False, 2, 2), ("Is polite", False, 0, 1), ("Is polite", True, 0, 1),
    ]
    assert summary["points"][0]["missed_in"] == ["a", "b"]
    assert task_list(["a", "b", "c"]) == "a, b, c" and task_list(["a", "b", "c", "d", "e"]) == "a, b, c and 2 more"
    assert (summary["metric"], summary["judge"], summary["tasks"]) == ("checklist_solved", "judge-x", 2)


def test_comparison_shows_each_model_side_by_side(tmp_path) -> None:
    _, a = _evaluated(tmp_path, {"t": "x", "u": "x"}, {"t": FEW, "u": BROKEN}, model="model-a")
    _, b = _evaluated(tmp_path, {"t": "x", "u": "x"}, {"t": SOLVED, "u": OPEN}, model="<b>|b")
    _, c = _evaluated(tmp_path, {"t": "x", "u": "x"}, model="plain")
    comparison = ModelComparator.compare([a, b, c])
    text = ReportGenerator.comparison_to_markdown(comparison)
    assert (
        "## Points Missed Most Often\n\nEach cell says how many of the marked answers missed the point.\n\n"
        "| Point | model-a | \\<b\\>\\|b | plain | Missed in |\n"
        "| :--- | ---: | ---: | ---: | :--- |\n"
        "| Must not: Promises something the policy doesn't allow | 1 of 2 | 0 of 2 | not marked | u |\n"
        "| Says the extra payment will be returned | 1 of 2 | 0 of 1 | not marked | t |\n"
    ) in text
    page = render_run_comparison_html(comparison, [(r, "", "") for r in ("run_a", "run_b", "run_c")])
    assert "<h2>Points Missed Most Often</h2>" in page and "<th>&lt;b&gt;|b</th>" in page and "<b>" not in page
    assert '<td>Says the extra payment will be returned</td><td class="num">1 of 2</td><td class="num">0 of 1</td>' in page
    models = json.loads(ReportGenerator.to_json(comparison))["models"]
    assert models[0]["checklist_points"]["not_solved"] == 2 and "checklist_points" not in models[2]


def test_a_saved_comparison_keeps_its_points_when_exported(tmp_path) -> None:
    _, a = _evaluated(tmp_path, {"t": "x"}, {"t": FEW}, model="model-a")
    _, b = _evaluated(tmp_path, {"t": "x"}, {"t": SOLVED}, model="model-b")
    saved, out = tmp_path / "saved.json", tmp_path / "out.md"
    ReportGenerator.save_json(ModelComparator.compare([a, b]), saved)
    assert main(["export", "--input", str(saved), "--format", "markdown", "--output", str(out)]) == 0
    assert "| Says the extra payment will be returned | 1 of 1 | 0 of 1 | t |" in out.read_text(encoding="utf-8")


def test_comparison_warns_about_different_judges_and_numbers_equal_names(tmp_path) -> None:
    _, a = _evaluated(tmp_path, {"t": "x"}, {"t": FEW})
    _, b = _evaluated(tmp_path, {"t": "x"}, {"t": SOLVED}, judge="judge-y")
    text = ReportGenerator.comparison_to_markdown(ModelComparator.compare([a, b]))
    assert "Different judges marked these runs (judge-x, judge-y)" in text and "| Point | 1. m | 2. m | Missed in |" in text
    _, c = _evaluated(tmp_path, {"t": "x"}, {"t": SOLVED})
    text = ReportGenerator.comparison_to_markdown(ModelComparator.compare([c, c]))
    assert "No marked answer missed a point." in text and "| Point |" not in text


# -- runs without checklists -------------------------------------------------------------------


def test_nothing_is_added_without_checklists(tmp_path) -> None:
    _, result = _evaluated(tmp_path, {"a": "yes", "b": "no"})
    # A custom metric may use the same words for something else.
    result.individual_results[0].metrics["exact_match"].details.update(points=3, solved=True, marks_available=1)
    result.aggregate_results["exact_match"].details["unscored_results"] = ["a"]
    assert marks_by_metric(result) == {} and point_summary(result) is None
    comparison = ModelComparator.compare([result, result])
    page = render_run_comparison_html(comparison, [("run_a", "", ""), ("run_b", "", "")])
    for report in (ReportGenerator.to_markdown(result), ReportGenerator.comparison_to_markdown(comparison), page):
        assert "Points" not in report
    assert "checklist_points" not in ReportGenerator.to_json(comparison)


def test_labels_and_marks_needed() -> None:
    assert point_label({"text": "a\n b", "must_pass": True}) == "Must: a b"
    assert point_label({"text": "a", "avoid": True}) == "Avoid: a"
    assert point_label({"text": "x" * 100}, 10) == "x" * 9 + "…"
    assert marks_needed({"pass_mark": 0.7, "marks_available": 6}) == 5
    assert 0.07 * 100 > 7  # floating point must not ask for one mark more
    assert marks_needed({"pass_mark": 0.07, "marks_available": 100}) == 7
