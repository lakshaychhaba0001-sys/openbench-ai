"""Runs side by side that weren't marked in the same way: every format says so, and nothing else changes."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from openbench import ModelComparator
from openbench.cli import main
from openbench.compare_notes import (
    CSV_COLUMN,
    HIGHEST_NOTE,
    MAYBE_HIGHEST_NOTE,
    MAYBE_UNFAIR,
    UNFAIR,
    unfair_notes,
)
from openbench.evaluator import EvaluationResult
from openbench.history import ResultHistoryStore
from openbench.reporting import ReportGenerator

TASKS = [
    {"id": f"t{i}", "category": "math", "difficulty": "easy", "prompt": f"What is {i} + 1?", "expected_answer": str(i + 1)}
    for i in range(8)
]
VERSIONS = (
    "Not a fair comparison: exact_match was marked by different versions of the metric (version 0.1.0 for model-a; "
    "version 9.9.9 for model-b). A difference can come from the marking and not from the model."
)


def _tasks(folder: Path, tasks: list[dict]) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "sums.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")
    return str(path)


def _run(root: Path, model: str, tasks: list[dict] = TASKS, *extra: str) -> str:
    before = set(root.glob("experiments/run_*"))
    path = _tasks(root / "files", tasks)
    command = ["run", "--dataset", path, "--provider", "mock", "--model", model, "--metrics", "exact_match", "f1"]
    assert main([*command, "--no-cache", "--experiments-dir", str(root / "experiments"), *extra]) == 0
    return (set(root.glob("experiments/run_*")) - before).pop().name


def _edit(root: Path, run_id: str, change) -> None:
    path = root / "experiments" / run_id / "evaluation.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _set_version(name: str, version: str | None):
    def change(payload: dict) -> None:
        for entry in payload["metrics_used"]:
            if entry["name"] == name:
                entry["version"] = version
    return change


def _compare(capsys, root: Path, runs: list[str], output_format: str = "json") -> str:
    capsys.readouterr()
    command = ["runs", "compare", *runs, "--experiments-dir", str(root / "experiments"), "--format", output_format]
    assert main(command) == 0
    return capsys.readouterr().out


def _notes(capsys, root: Path, runs: list[str]) -> list[str]:
    return unfair_notes(json.loads(_compare(capsys, root, runs))["warnings"])


@pytest.fixture
def two(tmp_path: Path) -> list[str]:
    return [_run(tmp_path, "model-a"), _run(tmp_path, "model-b")]


def test_runs_that_are_alike_look_as_before(tmp_path, capsys, two) -> None:
    for output_format in ("text", "markdown", "json", "csv", "html"):
        out = _compare(capsys, tmp_path, two, output_format)
        assert UNFAIR not in out and CSV_COLUMN not in out and "compare fairly" not in out


def test_every_format_says_that_the_metric_had_another_version(tmp_path, capsys, two) -> None:
    before = list(csv.reader(io.StringIO(_compare(capsys, tmp_path, two, "csv"))))
    _edit(tmp_path, two[1], _set_version("exact_match", "9.9.9"))

    payload = json.loads(_compare(capsys, tmp_path, two))
    assert payload["warnings"][0] == VERSIONS and unfair_notes(payload["warnings"]) == [VERSIONS]
    for output_format in ("text", "markdown", "html"):
        out = _compare(capsys, tmp_path, two, output_format)
        assert out.count(VERSIONS) == 1
        assert out.index(VERSIONS) < out.index("Model Comparison Table") < out.index("Highest Score by Metric</h2>" if output_format == "html" else "## Highest Score by Metric")
        assert HIGHEST_NOTE in out.replace("&#x27;", "'")
    # The table is there all the same, and the columns it had stay where they were.
    after = list(csv.reader(io.StringIO(_compare(capsys, tmp_path, two, "csv"))))
    assert [row[:-1] for row in after][0] == before[0] and [row[-1] for row in after] == [CSV_COLUMN, VERSIONS, VERSIONS]
    latency = [i for i, name in enumerate(before[0]) if "latency" in name]
    assert [[c for i, c in enumerate(r[:-1]) if i not in latency] for r in after] == [
        [c for i, c in enumerate(r) if i not in latency] for r in before
    ]


def test_metrics_with_the_same_split_share_a_sentence(tmp_path, capsys, two) -> None:
    three = [*two, _run(tmp_path, "model-b")]
    _edit(tmp_path, three[0], _set_version("f1", "0.1.0"))
    for run in three[1:]:
        for name in ("exact_match", "f1"):
            _edit(tmp_path, run, _set_version(name, "9.9.9"))
    (note,) = _notes(capsys, tmp_path, three)
    # Two runs of one model are told apart by their run.
    assert note.startswith(f"{UNFAIR}exact_match and f1 were marked by different versions of the metric (version 0.1.0 for model-a;")
    assert f"version 9.9.9 for model-b ({three[1]}) and model-b ({three[2]})" in note
    _edit(tmp_path, three[0], _set_version("f1", None))
    assert any(
        n.startswith(f"{MAYBE_UNFAIR}f1 may have been marked by different versions of the metric (no version noted for model-a")
        for n in _notes(capsys, tmp_path, three)
    )


def test_a_version_that_is_not_noted_is_only_a_maybe_in_every_format(tmp_path, capsys, two) -> None:
    _edit(tmp_path, two[0], _set_version("f1", None))
    (note,) = _notes(capsys, tmp_path, two)
    assert note.startswith(MAYBE_UNFAIR)
    for output_format in ("markdown", "html"):
        out = _compare(capsys, tmp_path, two, output_format).replace("&#x27;", "'")
        assert out.count(note) == 1 and out.index(note) < out.index("Model Comparison Table")
        assert MAYBE_HIGHEST_NOTE in out and HIGHEST_NOTE not in out and UNFAIR not in out
    rows = list(csv.reader(io.StringIO(_compare(capsys, tmp_path, two, "csv"))))
    assert [row[-1] for row in rows] == [CSV_COLUMN, note, note]
    _edit(tmp_path, two[1], _set_version("exact_match", "9.9.9"))  # one that is known decides what is said
    out = _compare(capsys, tmp_path, two, "markdown")
    assert HIGHEST_NOTE in out and MAYBE_HIGHEST_NOTE not in out


def test_a_changed_task_file(tmp_path, capsys) -> None:
    changed = [{**t, "expected_answer": "7"} if t["id"] in ("t2", "t5") else t for t in TASKS]
    checklists = [{**t, "metadata": {"checklist": [{"id": "why", "text": "Says why."}]}} if t["id"] == "t1" else t for t in TASKS]
    a, b, c = _run(tmp_path, "model-a"), _run(tmp_path, "model-b", changed), _run(tmp_path, "model-c", checklists)
    assert _notes(capsys, tmp_path, [a, b]) == [
        f"{UNFAIR}2 tasks aren't the same in every run, because the task file was changed in between: t2, t5."
    ]
    # Anything in a task counts, not only the question.
    assert _notes(capsys, tmp_path, [a, c]) == [
        f"{UNFAIR}1 task isn't the same in every run, because the task file was changed in between: t1."
    ]
    (note,) = _notes(capsys, tmp_path, [a, b, a])
    assert note.endswith(f"Alike are: model-a ({a}) and model-a ({a}); model-b.")


def test_the_same_tasks_in_another_order_or_fewer_of_them_are_no_other_state(tmp_path, capsys) -> None:
    a = _run(tmp_path, "model-a")
    assert _notes(capsys, tmp_path, [a, _run(tmp_path, "model-b", TASKS[::-1])]) == []
    fewer = _run(tmp_path, "model-c", TASKS, "--limit", "4")
    assert _notes(capsys, tmp_path, [a, fewer]) == []  # "differing item counts" says it already
    assert "differing item counts" in _compare(capsys, tmp_path, [a, fewer])
    other = _run(tmp_path, "model-d", TASKS[4:])
    assert _notes(capsys, tmp_path, [fewer, other]) == [
        f"{UNFAIR}the runs weren't given the same tasks. Only 0 of 4 are in all of them."
    ]


def test_other_settings_of_a_metric_are_named_without_their_values(tmp_path, capsys, two) -> None:
    def judge(**options):
        def change(payload: dict) -> None:
            payload["configuration"]["metric_options"] = {"exact_match": options}
        return change

    _edit(tmp_path, two[0], judge(model="judge-one", timeout_seconds=5, currency="USD", api_key_env="ONE"))
    _edit(tmp_path, two[1], judge(model="judge-one", timeout_seconds=9, api_key_env="TWO"))
    assert _notes(capsys, tmp_path, two) == []  # neither the pace, the price nor the key changes a mark
    _edit(tmp_path, two[1], judge(model="judge-two", scale=5))
    (note,) = _notes(capsys, tmp_path, two)
    assert note == f"{UNFAIR}exact_match was marked with different settings (model and scale). Alike are: model-a; model-b."

    _edit(tmp_path, two[1], judge(model="judge-one"))
    _edit(tmp_path, two[1], lambda p: p["configuration"]["normalization"].update(case_sensitive=True))
    (note,) = _notes(capsys, tmp_path, two)
    assert "cleaned up in different ways" in note


def test_a_run_without_a_readable_config(tmp_path, capsys, two) -> None:
    """The questions and the expected answers are in the results, so a change there still shows."""
    (tmp_path / "experiments" / two[1] / "config.json").write_text("{", encoding="utf-8")
    assert _notes(capsys, tmp_path, two) == []
    _edit(tmp_path, two[1], lambda p: p["dataset"].update(checksum="other"))
    (note,) = _notes(capsys, tmp_path, two)
    assert note.startswith(MAYBE_UNFAIR) and "such as a checklist or the order. Another order alone is still fair." in note
    _edit(tmp_path, two[1], lambda p: p["individual_results"][3].update(expected_answer="0"))
    (note,) = _notes(capsys, tmp_path, two)
    assert note.startswith(UNFAIR) and "1 task isn't the same in every run (the question or the expected answer)" in note and note.endswith(": t3.")


def test_compare_and_export_say_it_too(tmp_path, capsys, two) -> None:
    _edit(tmp_path, two[1], _set_version("exact_match", "9.9.9"))
    files = [str(tmp_path / "experiments" / run / "evaluation.json") for run in two]
    for name in ("c.json", "c.csv", "c.md"):
        assert main(["compare", "--results", *files, "--output", str(tmp_path / name)]) == 0
        assert (tmp_path / name).read_text(encoding="utf-8").count(VERSIONS) == {"c.csv": 2}.get(name, 1)
    for name, kind in (("e.csv", "csv"), ("e.md", "markdown")):  # made from the saved JSON
        assert main(["export", "--format", kind, "--input", str(tmp_path / "c.json"), "--output", str(tmp_path / name)]) == 0
        assert VERSIONS in (tmp_path / name).read_text(encoding="utf-8")


def test_other_datasets_keep_their_own_warning() -> None:
    def result(name: str, checksum: str) -> EvaluationResult:
        return EvaluationResult.from_dict({
            "project_version": "0", "evaluation_id": f"ev-{name}", "evaluation_timestamp": "2026-01-01T00:00:00+00:00",
            "dataset": {"name": name, "checksum": checksum}, "model": {"model_name": name, "model_version": "1"},
            "metrics_used": [], "aggregate_results": {}, "individual_results": [],
        })

    comparison = ModelComparator.compare([result("one", "1"), result("two", "2")])
    assert len(comparison.warnings) == 1 and "different dataset names" in comparison.warnings[0]
    assert CSV_COLUMN not in ReportGenerator.to_csv(comparison)


# -- history compare ------------------------------------------------------------------------------


@pytest.fixture
def history(tmp_path: Path, two) -> ResultHistoryStore:
    store = ResultHistoryStore(tmp_path / "history.jsonl")
    for run in two:
        payload = json.loads((tmp_path / "experiments" / run / "evaluation.json").read_text(encoding="utf-8"))
        store.record(EvaluationResult.from_dict(payload))
    return store


def _history(capsys, store: ResultHistoryStore, output_format: str = "json", **latest) -> str:
    lines = [json.loads(line) for line in store.path.read_text(encoding="utf-8").splitlines()]
    lines[1].update(latest)
    lines = [{k: v for k, v in line.items() if v is not None} for line in lines]
    store.path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    capsys.readouterr()
    ids = [line["evaluation_id"] for line in lines]
    assert main(["history", "compare", *ids, "--store", str(store.path), "--format", output_format]) == 0
    return capsys.readouterr().out


def test_the_history_notes_the_versions_and_every_format_says_when_they_differ(capsys, history) -> None:
    assert history.list_entries()[0].metric_versions == {"exact_match": "0.1.0", "f1": "0.2.0"}
    assert "warnings" not in json.loads(_history(capsys, history))
    text = "exact_match was marked by different versions of the metric (version 0.1.0 for the baseline; version 9.9.9 for the latest)"
    changed = {"exact_match": "9.9.9", "f1": "0.2.0"}
    (note,) = json.loads(_history(capsys, history, metric_versions=changed))["warnings"]
    assert note.startswith(f"{UNFAIR}{text}")
    for output_format, table in (("text", "Metrics  :"), ("markdown", "| Metric |"), ("html", "<h2>Metrics</h2>")):
        out = _history(capsys, history, output_format)
        assert out.count(text) == 1 and out.index(text) < out.index(table)


@pytest.mark.parametrize("output_format", ["text", "markdown", "json", "html"])
def test_an_entry_of_0_5_2_against_one_of_0_6_0_is_only_a_maybe(capsys, history, output_format) -> None:
    """Metrics, tasks and scores are the same, but the older entry doesn't say which versions marked it."""
    old, new = (json.loads(line) for line in history.path.read_text(encoding="utf-8").splitlines())
    old.pop("metric_versions")
    old["openbench_version"] = "0.5.2"
    history.path.write_text(json.dumps(old) + "\n" + json.dumps(new) + "\n", encoding="utf-8")
    out = _history(capsys, history, output_format, openbench_version="0.6.0").replace("&#x27;", "'")
    assert UNFAIR not in out and out.count(
        f"{MAYBE_UNFAIR}the baseline was marked by OpenBench 0.5.2 and the latest by 0.6.0, and the history doesn't say "
        "whether the versions of the metrics were the same. If they weren't, a change can come from the marking and not "
        "from the model."
    ) == 1


@pytest.mark.parametrize(
    "latest, begins, said",
    [
        pytest.param({"dataset_checksum": "other"}, MAYBE_UNFAIR, "the tasks of files/sums weren't the same or came in another order", id="tasks"),
        pytest.param({"total_items": 3, "dataset_checksum": "other"}, UNFAIR, "the baseline has 8 tasks of files/sums and the latest 3.", id="fewer"),
        pytest.param({"dataset_name": "words", "dataset_checksum": "other"}, UNFAIR, "from different datasets, files/sums and words", id="dataset"),
        pytest.param({"metric_configuration": {"metric_options": {"f1": {"model": "x"}}}}, UNFAIR, "f1 was marked with different settings (model)", id="settings"),
    ],
)
def test_what_else_the_history_can_tell(capsys, history, latest, begins, said) -> None:
    (note,) = json.loads(_history(capsys, history, **latest))["warnings"]
    assert note.startswith(begins) and said in note
    for output_format in ("text", "markdown", "html"):
        assert said.split("'")[0] in _history(capsys, history, output_format, **latest)


def test_older_entries_of_one_release_or_without_a_checksum_say_nothing(capsys, history) -> None:
    assert "warnings" not in json.loads(_history(capsys, history, metric_versions=None, dataset_checksum="unknown"))
    # A copy of the file in another folder has another name and the same tasks.
    checksum = history.list_entries()[0].dataset_checksum
    assert "warnings" not in json.loads(_history(capsys, history, dataset_name="copy/sums", dataset_checksum=checksum))
