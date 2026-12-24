"""Scores of stored runs say how many answers they rest on, and ``run`` says what has no mark (offline)."""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
from pathlib import Path

import pytest

from openbench.adapters.base import PROVIDER_REGISTRY
from openbench.cli import main
from openbench.experiments import ExperimentManager
from openbench.run_marks import ScoredAnswers, run_time, scored_answers, scores_text
from openbench.shell import command_line
from test_missing_marks import PRICES, _again, _run, _tasks, fakes  # noqa: F401

OLD_RUN = Path(__file__).parent / "data" / "v031_run_fixture"
DOWN = RuntimeError("HTTP 401: judge refused the key")


def _output(capsys, *args: str, code: int = 0) -> str:
    capsys.readouterr()
    assert main(list(args)) == code
    return capsys.readouterr().out


def _command_run(*extra: str, metrics=("checklist_solved", "checklist"), root="experiments", judge=None) -> list[str]:
    """The arguments of a run with the fake judge."""
    options = {"provider": "fake_judge", "model": "judge-x", "cache_dir": "judge-cache", **(judge or {})}
    names = {m.partition("_solved")[0] for m in metrics if m.startswith(("checklist", "llm"))}
    Path("p.json").write_text(json.dumps({"name": "p", "metric_options": {n: options for n in names}}), encoding="utf-8")
    return ["run", "--dataset", "tasks.jsonl", "--provider", "fake_model", "--model", "strong", "--config", "p.json",
            "--metrics", *metrics, "--experiments-dir", root, "--cache-dir", "answers", *extra]


def _only_run(root="experiments") -> str:
    (record,) = ExperimentManager(root).list_runs()
    return record.run_id


# -- run and runs resume ------------------------------------------------------------------------


def test_run_says_what_has_no_mark_and_ends_with_1(fakes, capsys) -> None:  # noqa: F811
    _tasks(10)
    fakes.trouble = {f"t{i:02}": DOWN for i in range(1, 10)}
    assert main(_command_run(root="my runs", judge={"api_key_env": "JUDGE_KEY"})) == 1
    out, err = capsys.readouterr()
    run = _only_run("my runs")
    assert (f"Run '{run}' [completed]: 10/10 completed (provider=fake_model, model=strong, scores="
            "{'checklist_solved': 1.0 (1 of 10 marked), 'checklist': 1.0 (1 of 10 marked)}) -> ") in out
    assert "  9 answered but not scored. First error: HTTP 401: judge refused the key\n" in err
    command = command_line(["openbench", "runs", "resume", run, "--missing-marks", "--judge-api-key-env", "JUDGE_KEY",
                            "--experiments-dir", "my runs"])
    assert f"To ask the judge for the missing marks: {command}\n" in err

    # The plain resume of a complete run asks nobody, and says the same.
    fakes.judged.clear()
    capsys.readouterr()
    assert main(["runs", "resume", run, "--experiments-dir", "my runs"]) == 1
    out, err = capsys.readouterr()
    assert fakes.judged == [] and "(10/10 completed, scores={'checklist_solved': 1.0 (1 of 10 marked)" in out
    assert "  9 answered but not scored. First error: HTTP 401: judge refused the key\n" in err

    # The printed command works, and then nothing is missing.
    fakes.trouble = {}
    assert main(["runs", "resume", run, "--missing-marks", "--judge-api-key-env", "JUDGE_KEY", "--experiments-dir", "my runs"]) == 0
    capsys.readouterr()
    assert main(["runs", "resume", run, "--experiments-dir", "my runs"]) == 0
    out, err = capsys.readouterr()
    assert "scores={'checklist_solved': 1.0, 'checklist': 1.0})" in out and "not scored" not in err


def test_replies_that_say_nothing_clear(fakes, capsys) -> None:  # noqa: F811
    _tasks(4)
    fakes.trouble = {"t01": "No idea, sorry."}
    assert main(_command_run(metrics=("llm_judge", "exact_match"))) == 1
    out, err = capsys.readouterr()
    assert "'llm_judge': 1.0 (3 of 4 marked), 'exact_match': 0.0}" in out
    assert "  1 answered but not scored: the judge gave no clear result.\n" in err


def test_a_run_with_every_mark_prints_what_it_did_before(fakes, capsys) -> None:  # noqa: F811
    _tasks(4)
    assert main(_command_run()) == 0
    out, err = capsys.readouterr()
    assert "scores={'checklist_solved': 1.0, 'checklist': 1.0})" in out and "not scored" not in err + out
    assert scores_text(ExperimentManager("experiments").list_runs()[0]) == "{'checklist_solved': 1.0, 'checklist': 1.0}"


def test_a_group_names_each_run_and_one_command(fakes, capsys) -> None:  # noqa: F811
    _tasks(4)
    fakes.vary = True
    fakes.trouble = {"t01": DOWN}
    assert main(_command_run("--repetitions", "2")) == 1
    out, err = capsys.readouterr()
    group = ExperimentManager("experiments").list_runs()[0].repeat_group_id
    assert out.count("1.0 (3 of 4 marked)") == 4 and err.count("  1 answered but not scored. First error:") == 2
    assert err.count(f"openbench runs resume {group} --missing-marks") == 1
    capsys.readouterr()
    assert main(["runs", "resume", group]) == 1
    out, err = capsys.readouterr()
    assert out.count("1.0 (3 of 4 marked)") == 4 and err.count("  1 answered but not scored. First error:") == 2
    shown = _output(capsys, "runs", "show", group)
    assert shown.count("1.0 (3 of 4 marked)") == 4 and re.search(r"\n  Date          : 20\d\d-\d\d-\d\d \d\d:\d\d UTC\n", shown)
    members = json.loads(_output(capsys, "runs", "show", group, "--format", "json"))["members"]
    assert members[0]["scored_answers"]["checklist"] == {"scored": 3, "answered": 4}
    fakes.trouble = {}
    assert _again(group) == 0 and main(["runs", "resume", group]) == 0


def test_a_cost_limit_that_stopped_the_judge_is_named(fakes, capsys) -> None:  # noqa: F811
    _tasks(4)
    prices = ("--prompt-cost-per-1k", "0", "--completion-cost-per-1k", "0", "--max-cost")
    assert main(_command_run(*prices, "100", judge=PRICES, metrics=("checklist_solved",))) == 0
    ceiling = 100.0
    shutil.rmtree("experiments")
    shutil.rmtree("judge-cache")
    for line in capsys.readouterr().err.splitlines():
        found = re.search(r"ceiling.*?: ([\d.]+) USD", line)
        ceiling = float(found.group(1)) if found else ceiling
    fakes.trouble = {f"t{i:02}": DOWN for i in range(4)}  # failed tries count at the most they can cost
    assert main(_command_run(*prices, str(ceiling), judge=PRICES, metrics=("checklist_solved",))) == 1
    out, err = capsys.readouterr()
    assert "'checklist_solved': no marks" in out
    assert "  4 answered but not scored: the cost limit stopped the judge.\n" in err
    assert "Stopped by --max-cost" in err and "To ask the judge" not in err


def test_resume_says_why_answers_are_still_missing(fakes, capsys, monkeypatch) -> None:  # noqa: F811
    _tasks(4)
    model = PROVIDER_REGISTRY["fake_model"]
    answer = model.generate_one
    monkeypatch.setattr(
        model, "generate_one",
        lambda self, record: answer(self, record) if record.id != "t02" else (_ for _ in ()).throw(RuntimeError("HTTP 401: no key")),
    )
    run = _run("strong", "--no-cache", metrics=("exact_match",))
    group = _run("strong", "--no-cache", "--repetitions", "2", metrics=("exact_match",))
    for target, times in ((run, 1), (group, 2)):
        capsys.readouterr()
        assert main(["runs", "resume", target]) == 1
        err = capsys.readouterr().err
        assert len(re.findall(r"  1 item\(s\) failed\. First error: \[\w+\] .*HTTP 401: no key", err)) == times
    monkeypatch.setattr(model, "generate_one", answer)
    capsys.readouterr()
    assert main(["runs", "resume", run]) == 0
    assert "First error" not in capsys.readouterr().err


# -- runs list and runs show ----------------------------------------------------------------------


def _strip_marks(run: str, keep: int, metric: str = "checklist") -> None:
    """Leave the stored run with this many marks, as after a stop."""
    path = Path("experiments") / run / "evaluation.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for item in data["individual_results"][keep:]:
        item["metrics"].pop(metric, None)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_list_and_show_have_the_marks_beside_the_score(fakes, capsys) -> None:  # noqa: F811
    _tasks(4)
    full = _run("strong", metrics=("checklist",))
    some, none = _run("strong", metrics=("checklist",)), _run("strong", metrics=("checklist",))
    _strip_marks(some, 1)
    _strip_marks(none, 0)

    lines = {line.split()[0]: line for line in _output(capsys, "runs", "list").splitlines()[1:]}
    today = ExperimentManager("experiments").load_run_record(full).created_at[:10]
    assert lines["RUN"].split()[:4] == ["RUN", "ID", "DATE", "STATUS"]
    assert "checklist=1.000 " in lines[full] and "marked" not in lines[full] and lines[full].split()[1] == today
    assert "checklist=1.000 (1 of 4 marked)" in lines[some] and "checklist=no marks" in lines[none]

    wide = {line.split()[1]: line for line in _output(capsys, "runs", "list", "--wide").splitlines()[1:]}
    assert "| scores={'checklist': 1.0} | date=" in wide[full]
    assert "| scores={'checklist': 1.0 (1 of 4 marked)} | date=" in wide[some]
    assert "| scores={'checklist': no marks} | date=" in wide[none]

    assert "  Scores        : {'checklist': 1.0 (1 of 4 marked)}\n" in _output(capsys, "runs", "show", some)
    shown = _output(capsys, "runs", "show", none)
    assert "  Scores        : {'checklist': no marks}\n" in shown
    assert f"  Date          : {today} " in shown and " UTC\n" in shown

    # JSON keeps its fields and its numbers.
    rows = {row["run_id"]: row for row in json.loads(_output(capsys, "runs", "list", "--format", "json"))}
    stored = ExperimentManager().load_run_record(some).to_dict()
    assert rows[some] == {**stored, "scored_answers": {"checklist": {"scored": 1, "answered": 4}}}
    assert json.loads(_output(capsys, "runs", "show", some, "--format", "json"))["experiment"] == rows[some]
    assert rows[none]["aggregate_scores"] == {"checklist": 1.0} and rows[none]["scored_answers"]["checklist"]["scored"] == 0

    # In a table for a program, a score without a mark is empty and never 0.
    table = {row["RUN ID"]: row for row in csv.DictReader(io.StringIO(_output(capsys, "runs", "list", "--wide", "--format", "csv")))}
    assert (table[some]["checklist"], table[none]["checklist"]) == ("1.0", "")


def test_the_count_is_never_cut_off(fakes, capsys) -> None:  # noqa: F811
    _tasks(4)
    run = _run("strong", metrics=("checklist_solved",))
    _strip_marks(run, 3, "checklist_solved")
    assert "checklist_solved=1.000 (3 of 4 marked)" in _output(capsys, "runs", "list")
    _strip_marks(run, 0, "checklist_solved")
    assert "checklist_solved=no marks  " in _output(capsys, "runs", "list")


def test_a_metric_without_a_judge_that_leaves_tasks_out(tmp_path, capsys, monkeypatch) -> None:
    """``number_match`` leaves out a task without a number. That isn't a fault, so the exit code stays 0."""
    monkeypatch.chdir(tmp_path)
    rows = [{"id": f"t{i}", "category": "c", "prompt": "q", "expected_answer": a} for i, a in enumerate(["8.75", "no number"])]
    Path("tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    run = ["run", "--dataset", "tasks.jsonl", "--provider", "mock", "--model", "m", "--metrics", "number_match", "--no-cache"]
    capsys.readouterr()
    assert main(run) == 0
    out, err = capsys.readouterr()
    assert "'number_match': 1.0 (1 of 2 scored)" in out and "not scored" not in err


def test_runs_of_older_versions_list_and_show_as_before(tmp_path, capsys) -> None:
    root = tmp_path / "exp"
    source = next(OLD_RUN.rglob("config.json")).parent
    old = json.loads((source / "config.json").read_text(encoding="utf-8"))
    shutil.copytree(source, root / old["run_id"])
    where = ["--experiments-dir", str(root)]
    assert old["created_at"][:10] in _output(capsys, "runs", "list", *where)
    shown = _output(capsys, "runs", "show", old["run_id"], *where)
    assert f"  Scores        : {old['aggregate_scores']}\n" in shown and f"  Date          : {old['created_at'][:10]} " in shown
    (row,) = json.loads(_output(capsys, "runs", "list", *where, "--format", "json"))
    assert "scored_answers" not in row
    (root / old["run_id"] / "evaluation.json").unlink()
    assert old["run_id"] in _output(capsys, "runs", "list", *where)


# -- the counts -----------------------------------------------------------------------------------


@pytest.mark.parametrize("content", [None, "", "[]", "{}", '{"individual_results": [1], "aggregate_results": {}}',
                                     '{"individual_results": [], "aggregate_results": {}}'], ids=range(6))
def test_an_evaluation_that_cannot_be_read_has_no_counts(fakes, capsys, content) -> None:  # noqa: F811
    _tasks(2)
    run = _run("strong", metrics=("checklist",))
    path = Path("experiments") / run / "evaluation.json"
    path.unlink() if content is None else path.write_text(content, encoding="utf-8")
    record = ExperimentManager("experiments").load_run_record(run)
    assert scored_answers(record) == {} and scores_text(record) == "{'checklist': 1.0}"
    assert "checklist=1.000" in _output(capsys, "runs", "list")


def test_wording_of_a_count() -> None:
    assert ScoredAnswers("checklist", 5, 60).text("1.000") == "1.000 (5 of 60 marked)"
    assert ScoredAnswers("checklist", 60, 60).text(0.5) == "0.5"
    assert ScoredAnswers("checklist", 0, 0).text(0.0) == "no marks"  # no answer, so nothing to mark
    assert ScoredAnswers("number_match", 0, 3).text(0.0) == "nothing scored"
    assert ScoredAnswers("number_match", 0, 0).text(0.0) == "0.0"  # every answer is missing, which counts as 0


def test_the_date_is_utc_and_never_an_error(fakes) -> None:  # noqa: F811
    _tasks(1)
    record = ExperimentManager("experiments").load_run_record(_run("strong", metrics=("exact_match",)))
    for stored, shown in (
        ("2026-12-24T01:28:15+00:00", "2026-12-24 01:28 UTC"), ("2026-12-24T01:28:15Z", "2026-12-24 01:28 UTC"),
        ("2026-12-24T03:00:00+05:30", "2026-12-23 21:30 UTC"), ("some day", "some day"),
    ):
        record.created_at = stored
        assert run_time(record) == shown
