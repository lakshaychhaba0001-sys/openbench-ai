"""`openbench serve` renders token usage and estimated cost from performance.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.serve import Dashboard

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "reasoning" / "sample.jsonl"


def _make_run(tmp_path: Path, *extra: str) -> tuple[Path, Path, str]:
    exp = tmp_path / "exp"
    assert main(["run", "--dataset", str(DATASET), "--provider", "mock", "--model", "m",
                 "--experiments-dir", str(exp), "--cache-dir", str(tmp_path / "c"), *extra]) == 0
    run_dir = next(d for d in exp.iterdir() if d.is_dir())
    return exp, run_dir, run_dir.name


def _run_cost_cell(html: str, run_id: str) -> str:
    row_match = re.search(rf'<tr><td><a href="/runs/{re.escape(run_id)}">.*?</tr>', html, re.DOTALL)
    if row_match is not None:
        cells = re.findall(r'<td(?: [^>]*)?>.*?</td>', row_match.group(), re.DOTALL)
        headers = re.findall(r"<th>(.*?)</th>", html.partition("</thead>")[0])
        assert len(cells) == len(headers)
        return cells[headers.index("Est. cost")]
    detail_match = re.search(r'<td>Estimated cost</td><td>(.*?)</td>', html)
    assert detail_match is not None
    return detail_match.group(1)


def test_serve_run_page_shows_tokens_and_estimated_cost(tmp_path):
    exp, run_dir, run_id = _make_run(tmp_path)
    perf = json.loads((run_dir / "performance.json").read_text(encoding="utf-8"))
    perf["token_usage_summary"].update(
        source="provider_reported",
        total_tokens=45,
        total_prompt_tokens=30,
        total_completion_tokens=15,
    )
    perf["estimated_cost"] = {"currency": "USD", "estimated_total_cost": 0.0246}
    (run_dir / "performance.json").write_text(json.dumps(perf), encoding="utf-8")

    html = Dashboard(exp).run(run_id)
    assert html is not None
    assert "<td>Tokens</td><td>45 total, 30 prompt, 15 completion (source: provider_reported)</td>" in html
    assert "<td>Estimated cost</td><td>0.0246 USD</td>" in html

    cost_cell = _run_cost_cell(html, run_id)
    assert cost_cell == "0.0246 USD"

    perf["estimated_cost"] = None
    (run_dir / "performance.json").write_text(json.dumps(perf), encoding="utf-8")
    html_no_price = Dashboard(exp).run(run_id)
    assert html_no_price is not None
    assert "<td>Tokens</td><td>45 total, 30 prompt, 15 completion (source: provider_reported)</td>" in html_no_price
    assert "<td>Estimated cost</td><td>not estimated (no prices given)</td>" in html_no_price


def test_serve_run_page_handles_missing_and_corrupt_performance_json(tmp_path):
    exp, run_dir, run_id = _make_run(tmp_path)
    perf_path = run_dir / "performance.json"

    perf_path.unlink()
    html_missing = Dashboard(exp).run(run_id)
    assert html_missing is not None
    assert "<td>Tokens</td><td>unavailable</td>" in html_missing
    assert "<td>Estimated cost</td><td>unavailable</td>" in html_missing

    perf_path.write_text("{not valid json", encoding="utf-8")
    html_corrupt = Dashboard(exp).run(run_id)
    assert html_corrupt is not None
    assert "<td>Tokens</td><td>unavailable</td>" in html_corrupt
    assert "<td>Estimated cost</td><td>unavailable</td>" in html_corrupt

    perf_path.write_bytes(b"\xff\xfe\x00 not text")
    html_not_text = Dashboard(exp).run(run_id)
    assert html_not_text is not None
    assert "<td>Tokens</td><td>unavailable</td>" in html_not_text
    assert "<td>Estimated cost</td><td>unavailable</td>" in html_not_text


def test_serve_run_page_escapes_performance_values(tmp_path):
    exp, run_dir, run_id = _make_run(tmp_path)
    perf = json.loads((run_dir / "performance.json").read_text(encoding="utf-8"))
    perf["token_usage_summary"].update(
        source="<script>alert(1)</script>",
        total_tokens=10,
        total_prompt_tokens=6,
        total_completion_tokens=4,
    )
    perf["estimated_cost"] = {"currency": "<b>USD</b>", "estimated_total_cost": 0.01}
    (run_dir / "performance.json").write_text(json.dumps(perf), encoding="utf-8")

    html = Dashboard(exp).run(run_id)
    assert html is not None
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;b&gt;USD&lt;/b&gt;" in html


def test_serve_index_shows_estimated_cost_column(tmp_path):
    exp, run_dir, run_id = _make_run(tmp_path)
    perf = json.loads((run_dir / "performance.json").read_text(encoding="utf-8"))
    perf["estimated_cost"] = {"currency": "USD", "estimated_total_cost": 0.0246}
    (run_dir / "performance.json").write_text(json.dumps(perf), encoding="utf-8")

    html = Dashboard(exp).index()
    assert "<th>Scores</th><th>Est. cost</th>" in html
    assert f"/runs/{run_id}" in html
    assert _run_cost_cell(html, run_id) == "<td>0.0246 USD</td>"


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ({"source": "provider_reported", "total_tokens": 45}, "45"),
        ({"source": "provider_reported", "total_tokens": 0}, "0"),
        ({"source": "locally_estimated", "total_tokens": 32}, "32 (est.)"),
        ({"source": "mixed_provider_and_estimated", "total_tokens": 57}, "57 (est.)"),
        ({"source": "unavailable", "total_tokens": None}, "-"),
        ({"total_tokens": "<b>42</b>"}, "&lt;b&gt;42&lt;/b&gt;"),
    ],
)
def test_serve_index_shows_token_totals_next_to_cost(tmp_path, usage, expected):
    exp, run_dir, _ = _make_run(tmp_path)
    perf = {
        "token_usage_summary": usage,
        "estimated_cost": {"estimated_total_cost": 0.125, "currency": "USD"},
    }
    (run_dir / "performance.json").write_text(json.dumps(perf), encoding="utf-8")

    html = Dashboard(exp).index()
    assert "<th>Est. cost</th><th>Tokens</th><th>Group</th>" in html
    assert f"<td>0.125 USD</td><td>{expected}</td>" in html


def test_serve_index_keeps_group_link_when_performance_file_is_missing(tmp_path):
    exp, run_dir, run_id = _make_run(tmp_path, "--repetitions", "2")
    (run_dir / "performance.json").unlink()

    dashboard = Dashboard(exp)
    group = dashboard.manager.load_run_record(run_id).repeat_group_id
    html = dashboard.index()
    assert "<th>Est. cost</th><th>Tokens</th>" in html
    assert f'<td>-</td><td>-</td><td><a href="/groups/{group}">{group}</a></td>' in html


def test_serve_index_shows_dash_without_prices_or_invalid_performance(tmp_path):
    exp, run_dir, run_id = _make_run(tmp_path)
    perf_path = run_dir / "performance.json"

    assert _run_cost_cell(Dashboard(exp).index(), run_id) == "<td>-</td>"

    perf_path.write_text(json.dumps({"estimated_cost": None}), encoding="utf-8")
    assert _run_cost_cell(Dashboard(exp).index(), run_id) == "<td>-</td>"

    perf_path.write_text("{not valid json", encoding="utf-8")
    assert _run_cost_cell(Dashboard(exp).index(), run_id) == "<td>-</td>"

    perf_path.write_bytes(b"\xff\xfe\x00 not text")
    assert _run_cost_cell(Dashboard(exp).index(), run_id) == "<td>-</td>"


def test_serve_index_escapes_estimated_cost(tmp_path):
    exp, run_dir, run_id = _make_run(tmp_path)
    perf = json.loads((run_dir / "performance.json").read_text(encoding="utf-8"))
    perf["estimated_cost"] = {"currency": "<b>USD</b>", "estimated_total_cost": 0.00005}
    (run_dir / "performance.json").write_text(json.dumps(perf), encoding="utf-8")

    html = Dashboard(exp).index()
    assert "<td>0.00005 &lt;b&gt;USD&lt;/b&gt;</td>" in html
    assert "<b>USD</b>" not in html

    cost_cell = _run_cost_cell(html, run_id)
    assert cost_cell == "<td>0.00005 &lt;b&gt;USD&lt;/b&gt;</td>"
