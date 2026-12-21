"""Cost and request latency in paired reports for stored runs."""

import json
from pathlib import Path

import pytest

from _v040_helpers import write_dataset
from openbench import (
    DatasetLoader,
    EvaluationConfig,
    ExecutionConfig,
    ExperimentManager,
    MockModelProvider,
)
from openbench.cli import main


@pytest.fixture
def runs(tmp_path):
    data = DatasetLoader.load(str(write_dataset(tmp_path / "items.jsonl", 4)))
    manager = ExperimentManager(tmp_path / "exp")
    config = EvaluationConfig(metric_names=["exact_match"])
    execution = ExecutionConfig(use_cache=False)
    single, _, _ = manager.execute_and_record(data, MockModelProvider("a"), config, execution)
    group = manager.execute_repeated(
        data, MockModelProvider("b"), 3, evaluation_config=config, execution_config=execution
    )
    return single, group


def _performance(run, amount, median, currency="USD"):
    record = {
        "estimated_cost": {"estimated_total_cost": amount, "currency": currency}
        if amount is not None
        else None,
        "latency_summary": {
            "median_ms": median,
            "average_ms": 999,
            "available": median is not None,
        },
    }
    (Path(run.run_dir) / "performance.json").write_text(json.dumps(record), encoding="utf-8")


def _analyze(tmp_path, *ids, fmt="json"):
    report = tmp_path / f"comparison.{fmt}"
    assert (
        main(
            [
                "analyze",
                "--runs",
                *ids,
                "--experiments-dir",
                str(tmp_path / "exp"),
                "--resamples",
                "100",
                "--format",
                fmt,
                "--output",
                str(report),
            ]
        )
        == 0
    )
    text = report.read_text(encoding="utf-8")
    return json.loads(text) if fmt == "json" else text


def test_stored_runs_show_performance_without_changing_comparison(tmp_path, runs):
    a, group = runs
    b = group.records[0]
    ids = a.run_id, b.run_id
    before = _analyze(tmp_path, *ids)
    _performance(a, 0.00005, 12.5)
    _performance(b, 0, 0, "EUR")
    after = _analyze(tmp_path, *ids)
    assert after["analysis_id"] == before["analysis_id"]
    assert after["comparisons"] == before["comparisons"]
    assert [
        (arm["estimated_cost"], arm["cost_currency"], arm["median_latency_ms"])
        for arm in after["arms"]
    ] == [(0.00005, "USD", 12.5), (0, "EUR", 0)]
    md = _analyze(tmp_path, *ids, fmt="markdown")
    assert "| Est. cost | Median latency (ms) |" in md
    assert "| 0.00005 USD | 12.5 |" in md
    assert "| 0 EUR | 0 |" in md
    html = _analyze(tmp_path, *ids, fmt="html")
    assert "<th>Est. cost</th><th>Median latency (ms)</th>" in html
    assert ">0.00005 USD</td>" in html and ">12.5</td>" in html
    assert ">0 EUR</td>" in html


def test_group_sums_costs_and_takes_median_of_run_medians(tmp_path, runs):
    single, group = runs
    for run, amount, median in zip(group.records, [0.1, 0.2, 0.4], [100, 10, 20], strict=True):
        _performance(run, amount, median)
    _performance(single, None, 7)
    ids = group.repeat_group_id, single.run_id
    repeated, unpriced = _analyze(tmp_path, *ids)["arms"]
    assert repeated["estimated_cost"] == 0.7
    assert repeated["median_latency_ms"] == 20
    assert unpriced["estimated_cost"] is None
    md = _analyze(tmp_path, *ids, fmt="markdown")
    assert "| 0.7 USD | 20 |" in md
    assert "| - | 7 |" in md


def test_missing_performance_and_mixed_currencies(tmp_path, runs):
    single, group = runs
    (Path(single.run_dir) / "performance.json").unlink()
    a, b, c = group.records
    _performance(a, 0.1, 0.1)
    _performance(b, 0.2, 0.2, "EUR")
    _performance(c, None, None)
    ids = single.run_id, group.repeat_group_id
    missing, mixed = _analyze(tmp_path, *ids)["arms"]
    assert missing["estimated_cost"] is None and missing["median_latency_ms"] is None
    assert mixed["estimated_cost"] is None
    assert mixed["median_latency_ms"] == 0.15
    md = _analyze(tmp_path, *ids, fmt="markdown")
    assert "| - | - |" in md and "| - | 0.15 |" in md


def test_partial_cost_is_labelled_and_bad_measurements_do_not_break_json(tmp_path, runs):
    single, group = runs
    a, b, c = group.records
    _performance(a, 0.1, 2)
    _performance(b, None, 4)
    _performance(c, float("inf"), float("nan"))
    _performance(single, 1, None, "<b>EUR</b>")
    ids = group.repeat_group_id, single.run_id
    repeated, priced = _analyze(tmp_path, *ids)["arms"]
    assert repeated["estimated_cost"] == 0.1 and repeated["median_latency_ms"] == 3
    assert priced["median_latency_ms"] is None
    html = _analyze(tmp_path, *ids, fmt="html")
    assert "0.1 USD (1/3 runs)" in html
    assert "1 &lt;b&gt;EUR&lt;/b&gt;" in html and "<b>EUR</b>" not in html


def test_evaluation_files_keep_original_arms_table(tmp_path, runs, capsys):
    single, group = runs
    paths = [str(Path(r.run_dir) / "evaluation.json") for r in (single, group.records[0])]
    args = ["analyze", "--results", *paths, "--resamples", "100"]
    assert main([*args, "--format", "json"]) == 0
    for arm in json.loads(capsys.readouterr().out)["arms"]:
        assert "estimated_cost" not in arm and "median_latency_ms" not in arm
    for fmt in ("markdown", "html"):
        assert main([*args, "--format", fmt]) == 0
        report = capsys.readouterr().out
        assert "Est. cost" not in report and "Median latency" not in report
