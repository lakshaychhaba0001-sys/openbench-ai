"""HTML output for a single repeat group analysed with openbench analyze."""

import json
import re
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.html_report import render_html
from openbench.reporting_v040 import fmt, fmt_ci, render_analysis

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "reasoning" / "sample.jsonl"


def _rows(page):
    return [
        re.findall(r"<td[^>]*>(.*?)</td>", row)
        for row in re.findall(r"<tr>(.*?)</tr>", page)
    ]


@pytest.fixture
def repeat_group(tmp_path):
    exp = tmp_path / "exp"
    assert main([
        "run", "--dataset", str(DATASET), "--provider", "mock", "--model", "mock-<script>&",
        "--metrics", "exact_match", "keyword_coverage", "--repetitions", "2",
        "--experiments-dir", str(exp), "--no-cache",
    ]) == 0
    group = next(exp.glob("grp_*.json")).stem
    args = ["analyze", "--runs", group, "--experiments-dir", str(exp), "--resamples", "200"]
    report = tmp_path / "analysis.json"
    assert main([*args, "--output", str(report)]) == 0
    return args, json.loads(report.read_text(encoding="utf-8"))


def test_variability_html_matches_group_analysis(repeat_group, tmp_path):
    args, payload = repeat_group
    report = tmp_path / "report"
    assert main([*args, "--format", "html", "--output", str(report)]) == 0
    page = report.read_text(encoding="utf-8")
    assert "<pre>" not in page and "<script" not in page
    assert "mock-&lt;script&gt;&amp;" in page
    assert "Content-Security-Policy" in page
    assert "Question-level CI" in page and "Pairwise agreement" in page
    assert set(payload["metrics"]) == {"exact_match", "keyword_coverage"}
    rows = _rows(page)
    for name, metric in payload["metrics"].items():
        item = metric["item_variation"]
        gen = metric["generation_variability"]
        run = metric["run_distribution"]["headline_summary"]
        assert [
            name, str(metric["items_with_valid_values"]), fmt(item["mean_of_item_means"]),
            fmt_ci(item["question_level_confidence_interval"]), fmt(item["item_spread_sd"]),
            fmt(gen["within_item_variance_mean"]), fmt(gen["items_with_any_change_rate"]),
            fmt(gen.get("mean_pairwise_agreement")), fmt(run["mean"]), fmt(run["sd"]),
            f"{fmt(run['min'])} to {fmt(run['max'])}",
        ] in rows
    identity = payload["response_identity"]
    identical = identity["items_with_identical_responses"]
    complete = identity["items_with_response_in_every_repetition"]
    assert "Exact response identity" in page and f"{identical}/{complete} items" in page
    assert "Mean latency (ms)" in page
    assert "Provenance" in page and payload["provenance"]["parameters_sha256"] in page

    inferred = tmp_path / "variability.html"
    assert main([*args, "--output", str(inferred)]) == 0
    assert "Question-level CI" in inferred.read_text(encoding="utf-8")


def test_variability_html_handles_partial_latency_and_escapes_notes(repeat_group):
    _, payload = repeat_group
    payload.pop("arm")  # Direct decompose_variability results have no CLI arm metadata.
    payload["latency_and_tokens"]["latency_ms"]["per_repetition_mean"] = [None, 3.25]
    failures = payload["failures"]
    failures["per_repetition"][0].update(missing=2, invalid=1)
    failures["items_failing_in_some_repetitions"] = ["item<&>"]
    payload["interpretation"] = "Read <this>"
    payload["limitations"] = ["<script>"]
    page = render_html(payload)
    assert "<script" not in page and "&lt;script&gt;" in page
    assert "item&lt;&amp;&gt;" in page and "Read &lt;this&gt;" in page
    rows = _rows(page)
    assert ["#0", "2", "1", "n/a"] in rows
    assert ["#1", "0", "0", "3.25"] in rows
    payload["latency_and_tokens"]["latency_ms"]["available"] = False
    assert "Mean latency (ms)" not in render_html(payload)
    payload.pop("latency_and_tokens")
    assert ["#0", "2", "1"] in _rows(render_html(payload))


def test_variability_html_preserves_other_formats(repeat_group):
    _, payload = repeat_group
    original = render_analysis(payload, "json")
    render_html(payload)
    assert render_analysis(payload, "json") == original
    markdown = render_analysis(payload, "markdown")
    items = payload["metrics"]["exact_match"]["items_with_valid_values"]
    assert (
        f"| exact_match | {items} | 1.0000 | [1.0000, 1.0000] | 0.0000 | 0.0000 | "
        "0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 to 1.0000 |"
    ) in markdown
    assert render_analysis(payload, "csv").splitlines()[0] == (
        "metric,record_id,category,difficulty,repetitions_used,mean,sd,min,max,changed,"
        "repetition_values,repetition_statuses"
    )
