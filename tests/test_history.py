"""Unit tests for local evaluation result history store and historical comparisons."""

from __future__ import annotations

from pathlib import Path

import pytest

from openbench.comparison import ModelComparator
from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import Evaluator, ModelResponseSet, ResponseItem
from openbench.history import ResultHistoryStore


def test_result_history_store_record_list_and_show(tmp_path: Path) -> None:
    """ResultHistoryStore records runs to JSONL, filters by model/dataset, and retrieves by ID."""
    ds = Dataset(
        name="hist_ds",
        source_path="memory://hist_ds",
        records=[
            DatasetRecord(
                id="h1",
                category="reasoning",
                prompt="2 + 2?",
                expected_answer="4",
            ),
            DatasetRecord(
                id="h2",
                category="reasoning",
                prompt="3 + 3?",
                expected_answer="6",
            ),
        ],
    )
    evaluator = Evaluator()
    run1 = evaluator.evaluate(
        ds,
        ModelResponseSet(
            model_name="TrackedModel",
            model_version="1.0",
            responses=[
                ResponseItem(id="h1", response="4"),
                ResponseItem(id="h2", response="0"),
            ],
        ),
    )
    run2 = evaluator.evaluate(
        ds,
        ModelResponseSet(
            model_name="TrackedModel",
            model_version="1.1",
            responses=[
                ResponseItem(id="h1", response="4"),
                ResponseItem(id="h2", response="6"),
            ],
        ),
    )

    store_path = tmp_path / "history.jsonl"
    store = ResultHistoryStore(store_path)
    store.record(run1, report_path=tmp_path / "run1.json")
    store.record(run2, report_path=tmp_path / "run2.json")

    entries = store.list_entries(model_name="TrackedModel")
    assert len(entries) == 2
    fetched = store.get_entry(run1.evaluation_id)
    assert fetched.evaluation_id == run1.evaluation_id
    assert fetched.result_summary["exact_match"] == 0.5

    with pytest.raises(KeyError):
        store.get_entry("eval_nonexistent")

    hist_cmp = ModelComparator.compare_history([run1, run2])
    assert hist_cmp["total_runs_compared"] == 2
    assert hist_cmp["metric_deltas"]["exact_match"]["delta"] == 0.5


def _write_history(path: Path, rows: list[tuple[str, str, dict[str, float]]]) -> None:
    import json

    lines = []
    for i, (model, dataset, scores) in enumerate(rows):
        lines.append(
            json.dumps(
                {
                    "evaluation_id": f"eval_{i}",
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "model_name": model,
                    "model_version": "1.0",
                    "dataset_name": dataset,
                    "dataset_version": "1",
                    "dataset_checksum": "x",
                    "metric_configuration": {},
                    "openbench_version": "0.4.0",
                    "result_summary": scores,
                    "total_items": 1,
                    "evaluated_items": 1,
                    "missing_responses_count": 0,
                    "report_path": None,
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_history_list_csv_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from openbench.cli import main

    store = tmp_path / "h.jsonl"
    _write_history(store, [("a,b|c", "ds", {"exact_match": 0.5}), ("m2", "ds", {"f1": 1.0})])
    assert main(["history", "list", "--store", str(store), "--format", "csv"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "evaluation_id,timestamp,model,model_version,dataset,exact_match,f1"
    assert '"a,b|c"' in lines[1]
    assert lines[1].endswith(",0.5000,")
    assert lines[2].endswith(",,1.0000")


def test_history_list_markdown_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from openbench.cli import main

    store = tmp_path / "h.jsonl"
    _write_history(store, [("a,b|c", "ds", {"exact_match": 0.5})])
    assert main(["history", "list", "--store", str(store), "--format", "markdown"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("| evaluation_id | timestamp | model |")
    assert lines[1].startswith("| ---")
    assert r"a,b\|c" in lines[2]


def test_history_list_export_empty_prints_header_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from openbench.cli import main

    store = tmp_path / "empty.jsonl"
    store.write_text("", encoding="utf-8")
    assert main(["history", "list", "--store", str(store), "--format", "csv"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "evaluation_id,timestamp,model,model_version,dataset"
    ]


def test_history_compare_text_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from openbench.cli import main

    store = tmp_path / "h.jsonl"
    _write_history(
        store,
        [
            ("m1", "ds", {"exact_match": 0.5, "f1": 0.25}),
            ("m1", "ds", {"exact_match": 0.75, "f1": 0.25}),
        ],
    )
    assert main(["history", "compare", "eval_0", "eval_1", "--store", str(store)]) == 0
    out = capsys.readouterr().out
    assert "History comparison: eval_0 -> eval_1" in out
    assert "exact_match: baseline=0.5000 latest=0.7500 change=+0.2500" in out
    assert "f1: baseline=0.2500 latest=0.2500 change=+0.0000" in out
    assert "not a significance test" in out
    assert "openbench analyze" in out


def test_history_compare_json_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from openbench.cli import main

    store = tmp_path / "h.jsonl"
    _write_history(
        store,
        [("m1", "ds", {"exact_match": 0.5}), ("m2", "ds", {"exact_match": 0.25})],
    )
    assert main(["history", "compare", "eval_0", "eval_1", "--store", str(store), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["baseline"]["evaluation_id"] == "eval_0"
    assert payload["latest"]["evaluation_id"] == "eval_1"
    assert payload["metrics"] == [
        {"metric": "exact_match", "baseline": 0.5, "latest": 0.25, "change": -0.25}
    ]
    assert payload["only_in_baseline"] == {}
    assert payload["only_in_latest"] == {}
    assert "not a significance test" in payload["note"]


def test_history_compare_markdown_format_escapes_cells(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from openbench.cli import main

    store = tmp_path / "h.jsonl"
    _write_history(
        store,
        [("a|b", "ds", {"exact_match": 0.5, "pipe|metric": 0.5}), ("m2", "ds", {"exact_match": 0.75, "pipe|metric": 0.5})],
    )
    assert main(["history", "compare", "eval_0", "eval_1", "--store", str(store), "--format", "markdown"]) == 0
    out = capsys.readouterr().out
    assert "| Metric | Baseline | Latest | Change |" in out
    assert "| exact_match | 0.5000 | 0.7500 | +0.2500 |" in out
    assert r"| pipe\|metric | 0.5000 | 0.5000 | +0.0000 |" in out
    assert r"a\|b" in out
    assert "not a significance test" in out


def test_history_compare_lists_metrics_only_one_entry_has(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from openbench.cli import main

    store = tmp_path / "h.jsonl"
    _write_history(
        store,
        [("m1", "ds", {"exact_match": 0.5, "f1": 0.5}), ("m1", "ds", {"exact_match": 0.5, "rouge_l": 0.75})],
    )
    assert main(["history", "compare", "eval_0", "eval_1", "--store", str(store)]) == 0
    out = capsys.readouterr().out
    assert "Only in baseline: f1=0.5000" in out
    assert "Only in latest  : rouge_l=0.7500" in out
    assert "f1: baseline" not in out
    assert "rouge_l: baseline" not in out

    assert main(["history", "compare", "eval_0", "eval_1", "--store", str(store), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [row["metric"] for row in payload["metrics"]] == ["exact_match"]
    assert payload["only_in_baseline"] == {"f1": 0.5}
    assert payload["only_in_latest"] == {"rouge_l": 0.75}


def test_history_compare_unknown_id_exits_with_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from openbench.cli import main

    store = tmp_path / "h.jsonl"
    _write_history(store, [("m1", "ds", {"exact_match": 0.5})])
    assert main(["history", "compare", "eval_0", "missing", "--store", str(store)]) == 1
    assert "missing" in capsys.readouterr().err
    assert main(["history", "compare", "missing", "eval_0", "--store", str(store)]) == 1
    assert "missing" in capsys.readouterr().err


def test_history_compare_entry_with_itself_shows_zero_changes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from openbench.cli import main

    store = tmp_path / "h.jsonl"
    _write_history(store, [("m1", "ds", {"exact_match": 0.5, "f1": 0.25})])
    assert main(["history", "compare", "eval_0", "eval_0", "--store", str(store)]) == 0
    out = capsys.readouterr().out
    assert "change=+0.0000" in out
    assert out.count("change=+0.0000") == 2


def test_history_list_entries_keeps_unicode_line_separators(tmp_path: Path) -> None:
    import json

    store_path = tmp_path / "history.jsonl"
    row = {
        "evaluation_id": "eval_u2028",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "model_name": "model\u2028name",
        "model_version": "1.0",
        "dataset_name": "ds",
        "result_summary": {"exact_match": 1.0},
    }
    store_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    entries = ResultHistoryStore(store_path).list_entries()
    assert len(entries) == 1
    assert entries[0].model_name == "model\u2028name"


def test_history_compare_html_shows_escaped_comparison(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from openbench.cli import main
    from openbench.html_report import CSP, esc

    model = '<script>alert("model")</script>'
    dataset = '<dataset & "quoted">'
    shared = '<shared & metric>'
    only_baseline = '<baseline & metric>'
    only_latest = '<latest & metric>'
    store = tmp_path / "history.jsonl"
    _write_history(store, [
        (model, dataset, {shared: 0.5, "f1": 0.75, "same": 0.25, only_baseline: 0.1}),
        ("model-two", "dataset-two", {shared: 0.75, "f1": 0.25, "same": 0.25, only_latest: 0.2}),
    ])
    original = store.read_bytes()
    assert main(["history", "compare", "eval_0", "eval_1", "--store", str(store), "--format", "html"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("<!doctype html>")
    assert CSP in out
    assert "<script" not in out.lower()
    assert esc(model) in out
    assert esc(dataset) in out
    assert "eval_0" in out and "eval_1" in out
    assert "model-two" in out and "dataset-two" in out
    for metric, baseline, latest, change in [(shared, "0.5000", "0.7500", "+0.2500"),
                                              ("f1", "0.7500", "0.2500", "-0.5000"),
                                              ("same", "0.2500", "0.2500", "+0.0000")]:
        cells = "".join(f'<td class="num">{v}</td>' for v in (baseline, latest, change))
        assert f"<tr><td>{esc(metric)}</td>{cells}</tr>" in out
    assert f'<td>{esc(only_baseline)}</td><td class="num">0.1000</td>' in out
    assert f'<td>{esc(only_latest)}</td><td class="num">0.2000</td>' in out
    assert "only in" in out.lower()
    assert "not a significance test" in out
    assert "openbench analyze" in out
    assert store.read_bytes() == original


@pytest.mark.parametrize(("suffix", "explicit", "expected"), [
    (".html", None, "html"), (".htm", None, "html"), (".HTML", None, "html"),
    (".json", None, "json"), (".md", None, "markdown"), (".markdown", None, "markdown"),
    (".txt", None, "text"), ("", None, "text"),
    (".html", "markdown", "markdown"), (".html", "text", "text"),
    (".html", "json", "json"), (".json", "html", "html"),
])
def test_history_compare_output_matches_terminal_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str,
    explicit: str | None, expected: str,
) -> None:
    from openbench.cli import main

    store = tmp_path / "history.jsonl"
    _write_history(store, [("m1", "ds", {"exact_match": 0.5}), ("m2", "ds", {"exact_match": 0.75})])
    cmd = ["history", "compare", "eval_0", "eval_1", "--store", str(store)]
    assert main([*cmd, "--format", expected]) == 0
    expected_text = capsys.readouterr().out
    target = tmp_path / "reports" / f"compare{suffix}"
    args = [*cmd, "--output", str(target)]
    if explicit is not None:
        args += ["--format", explicit]
    assert main(args) == 0
    output = capsys.readouterr()
    assert output.out == f"History comparison ({expected}) written to: {target}\n"
    assert output.err == ""
    assert target.read_text(encoding="utf-8") == expected_text


def test_history_compare_html_no_common_metrics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from openbench.cli import main

    store = tmp_path / "history.jsonl"
    _write_history(store, [("m1", "ds", {"f1": 0.2}), ("m2", "ds", {"exact_match": 0.75})])
    assert main(["history", "compare", "eval_0", "eval_1", "--store", str(store), "--format", "html"]) == 0
    out = capsys.readouterr().out
    assert "none in common" in out.lower()
    assert '<td>f1</td><td class="num">0.2000</td>' in out
    assert '<td>exact_match</td><td class="num">0.7500</td>' in out


def test_history_compare_unknown_id_does_not_create_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from openbench.cli import main

    store = tmp_path / "history.jsonl"
    _write_history(store, [("m1", "ds", {"f1": 0.2})])
    target = tmp_path / "missing" / "report.html"
    assert main(["history", "compare", "eval_0", "missing", "--store", str(store), "--output", str(target)]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "missing" in output.err
    assert not target.parent.exists()
