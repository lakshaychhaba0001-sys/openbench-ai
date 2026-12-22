"""`openbench runs compare` prints token usage and estimated cost in terminal and HTML reports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.experiments import ExperimentManager

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "reasoning" / "sample.jsonl"


def _make_run(
    exp_dir: Path,
    cache_dir: Path,
    model: str,
    *extra: str,
) -> tuple[Path, str]:
    existing = {d.name for d in exp_dir.iterdir() if d.is_dir()} if exp_dir.exists() else set()
    assert main([
        "run",
        "--dataset", str(DATASET),
        "--provider", "mock",
        "--model", model,
        "--experiments-dir", str(exp_dir),
        "--cache-dir", str(cache_dir),
        "--no-cache",
        *extra,
    ]) == 0
    new_dirs = [d for d in exp_dir.iterdir() if d.is_dir() and d.name not in existing]
    assert len(new_dirs) == 1
    return new_dirs[0], new_dirs[0].name


def _compare_out(exp_dir: Path, run_ids: list[str], capsys: pytest.CaptureFixture[str], *extra: str) -> str:
    capsys.readouterr()
    assert main(["runs", "compare", *run_ids, "--experiments-dir", str(exp_dir), *extra]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("fmt_args", [[], ["--format", "text"], ["--format", "markdown"]])
def test_runs_compare_prints_tokens_and_cost_section(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fmt_args: list[str],
) -> None:
    exp_dir = tmp_path / "exp"
    cache_dir = tmp_path / "cache"

    _, priced_id = _make_run(
        exp_dir, cache_dir, "mock-priced",
        "--prompt-cost-per-1k", "0.5",
        "--completion-cost-per-1k", "1.5",
    )
    _, unpriced_id = _make_run(exp_dir, cache_dir, "mock-unpriced")
    missing_dir, missing_id = _make_run(exp_dir, cache_dir, "mock-missing")
    (missing_dir / "performance.json").unlink()

    out = _compare_out(exp_dir, [priced_id, unpriced_id, missing_id], capsys, *fmt_args)
    assert "## Tokens and estimated cost" in out

    lines_by_id = {
        rid: next(line for line in out.splitlines() if f"`{rid}`" in line)
        for rid in (priced_id, unpriced_id, missing_id)
    }
    assert "total," in lines_by_id[priced_id]
    assert "USD" in lines_by_id[priced_id]
    assert "not estimated (no prices given)" in lines_by_id[unpriced_id]
    assert "Tokens: unavailable" in lines_by_id[missing_id]
    assert "Estimated cost: unavailable" in lines_by_id[missing_id]


def test_runs_compare_unreadable_performance_json_shows_unavailable(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exp_dir = tmp_path / "exp"
    cache_dir = tmp_path / "cache"

    dir_a, id_a = _make_run(exp_dir, cache_dir, "mock-a")
    dir_b, id_b = _make_run(exp_dir, cache_dir, "mock-b")
    (dir_a / "performance.json").write_text("{bad json", encoding="utf-8")
    (dir_b / "performance.json").write_bytes(b"\xff\xfe\x00")

    out = _compare_out(exp_dir, [id_a, id_b], capsys)
    for rid in (id_a, id_b):
        line = next(ln for ln in out.splitlines() if f"`{rid}`" in ln)
        assert "Tokens: unavailable" in line
        assert "Estimated cost: unavailable" in line


def test_runs_compare_json_csv_and_output_file_unchanged(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exp_dir = tmp_path / "exp"
    cache_dir = tmp_path / "cache"

    _, id_a = _make_run(
        exp_dir, cache_dir, "mock-a",
        "--prompt-cost-per-1k", "0.5",
        "--completion-cost-per-1k", "1.5",
    )
    _, id_b = _make_run(exp_dir, cache_dir, "mock-b")

    json_out = _compare_out(exp_dir, [id_a, id_b], capsys, "--format", "json")
    payload = json.loads(json_out)
    assert "Tokens and estimated cost" not in json_out
    assert len(payload["models"]) == 2

    csv_out = _compare_out(exp_dir, [id_a, id_b], capsys, "--format", "csv")
    assert "Tokens and estimated cost" not in csv_out
    assert csv_out.splitlines()[0].startswith("model_name,")
    assert len(csv_out.splitlines()) == 3

    md_path = tmp_path / "compare.md"
    capsys.readouterr()
    assert main([
        "runs", "compare", id_a, id_b,
        "--experiments-dir", str(exp_dir),
        "--output", str(md_path),
    ]) == 0
    saved = md_path.read_text(encoding="utf-8")
    assert "## Tokens and estimated cost" in saved
    assert "## Model Comparison Table" in saved
    assert len(ExperimentManager(experiments_root=str(exp_dir)).list_runs()) == 2

    for suffix in ("json", "csv"):
        path = tmp_path / f"compare.{suffix}"
        _compare_out(exp_dir, [id_a, id_b], capsys, "--output", str(path))
        saved = path.read_text(encoding="utf-8")
        if suffix == "json":
            assert json.loads(saved)["models"] == payload["models"]
        else:
            assert saved.splitlines() == csv_out.splitlines()


def test_runs_compare_html(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exp_dir = tmp_path / "exp"
    cache = tmp_path / "cache"
    _, priced = _make_run(
        exp_dir, cache, "mock-<script>&",
        "--prompt-cost-per-1k", "0.5", "--completion-cost-per-1k", "1.5",
    )
    _, unpriced = _make_run(exp_dir, cache, "mock-b")
    ids = [priced, unpriced]
    markdown = _compare_out(exp_dir, ids, capsys, "--format", "markdown")
    page = _compare_out(exp_dir, ids, capsys, "--format", "html")
    assert page.startswith("<!doctype html>")
    assert "Content-Security-Policy" in page and "default-src 'none'" in page
    assert "mock-&lt;script&gt;&amp;" in page and "mock-b" in page
    assert "<script" not in page.lower() and " src=" not in page.lower()
    assert "Tokens and estimated cost" in page
    assert "<th>Cost / item</th>" in page
    assert "<th>Median latency</th>" in page
    assert "<th>p95 latency</th>" in page
    comparison = ExperimentManager(experiments_root=str(exp_dir)).compare_runs(ids)
    for rid, model in zip(ids, comparison.models, strict=True):
        line = next(line for line in markdown.splitlines() if f"`{rid}`" in line)
        tokens, rest = line.split("Tokens: ")[1].split(" | Estimated cost: ")
        cost = rest.split(" | Cost/item: ")[0]
        assert f"<td>{rid}</td><td>{tokens}</td><td>{cost}</td>" in page
        row = page.split(f"<td>{rid}</td>", 1)[1].split("</tr>", 1)[0]
        assert model.metric_scores
        for score in model.metric_scores.values():
            assert f"{score * 100:.2f}% ({score:.4f})" in row

    for name in ("compare.html", "compare.htm", "compare.HTM"):
        path = tmp_path / "reports" / name
        _compare_out(exp_dir, ids, capsys, "--output", str(path))
        saved = path.read_text(encoding="utf-8")
        assert saved.startswith("<!doctype html>")
        assert "mock-&lt;script&gt;&amp;" in saved and "USD" in saved

    path = tmp_path / "report"
    _compare_out(exp_dir, ids, capsys, "--format", "html", "--output", str(path))
    assert path.read_text(encoding="utf-8").startswith("<!doctype html>")


def test_runs_compare_latency_percentiles_and_cost_per_item_all_formats(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import csv
    import io

    exp_dir = tmp_path / "exp"
    cache = tmp_path / "cache"
    dir_a, id_a = _make_run(
        exp_dir, cache, "mock-a",
        "--prompt-cost-per-1k", "1.0", "--completion-cost-per-1k", "2.0",
    )
    dir_b, id_b = _make_run(
        exp_dir, cache, "mock-b",
        "--prompt-cost-per-1k", "0.5", "--completion-cost-per-1k", "1.5",
    )

    # Pin deterministic latency percentiles and total cost in performance.json
    for run_dir, med, p95, total_cost in (
        (dir_a, 12.5, 48.25, 0.025),
        (dir_b, 30.0, 95.125, 0.01),
    ):
        perf_path = run_dir / "performance.json"
        perf = json.loads(perf_path.read_text(encoding="utf-8"))
        perf["latency_summary"]["available"] = True
        perf["latency_summary"]["median_ms"] = med
        perf["latency_summary"]["p95_ms"] = p95
        perf["estimated_cost"]["estimated_total_cost"] = total_cost
        perf["estimated_cost"]["currency"] = "USD"
        perf_path.write_text(json.dumps(perf, indent=2), encoding="utf-8")

    manager = ExperimentManager(experiments_root=str(exp_dir))
    comparison = manager.compare_runs([id_a, id_b])
    count_a = comparison.models[0].evaluated_items
    count_b = comparison.models[1].evaluated_items
    expected_cpi_a = 0.025 / count_a
    expected_cpi_b = 0.01 / count_b

    # JSON
    payload = json.loads(_compare_out(exp_dir, [id_a, id_b], capsys, "--format", "json"))
    m_a, m_b = payload["models"]
    assert m_a["median_latency_ms"] == 12.5
    assert m_a["p95_latency_ms"] == 48.25
    assert m_a["cost_per_item"] == pytest.approx(expected_cpi_a)
    assert m_a["cost_per_item_currency"] == "USD"
    assert m_b["median_latency_ms"] == 30.0
    assert m_b["p95_latency_ms"] == 95.125
    assert m_b["cost_per_item"] == pytest.approx(expected_cpi_b)

    # CSV
    csv_text = _compare_out(exp_dir, [id_a, id_b], capsys, "--format", "csv")
    csv_rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(csv_rows) == 2
    assert csv_rows[0]["median_latency_ms"] == "12.5"
    assert csv_rows[0]["p95_latency_ms"] == "48.25"
    assert float(csv_rows[0]["cost_per_item"]) == pytest.approx(expected_cpi_a)
    assert csv_rows[0]["cost_per_item_currency"] == "USD"
    assert csv_rows[1]["median_latency_ms"] == "30"
    assert csv_rows[1]["p95_latency_ms"] == "95.125"
    assert float(csv_rows[1]["cost_per_item"]) == pytest.approx(expected_cpi_b)
    assert csv_rows[1]["cost_per_item_currency"] == "USD"

    # Text and Markdown (stdout and --output .md)
    for fmt_args in ([], ["--format", "text"], ["--format", "markdown"]):
        out = _compare_out(exp_dir, [id_a, id_b], capsys, *fmt_args)
        line_a = next(ln for ln in out.splitlines() if f"`{id_a}`" in ln)
        line_b = next(ln for ln in out.splitlines() if f"`{id_b}`" in ln)
        assert "Median latency: 12.5 ms" in line_a
        assert "p95 latency: 48.25 ms" in line_a
        assert "Cost/item:" in line_a and "USD" in line_a
        assert "Median latency: 30 ms" in line_b
        assert "p95 latency: 95.125 ms" in line_b

    # HTML (inside existing Tokens and estimated cost table)
    html_out = _compare_out(exp_dir, [id_a, id_b], capsys, "--format", "html")
    table_html = html_out.split("<h2>Tokens and estimated cost</h2>", 1)[1].split("</table>", 1)[0]
    assert "12.5 ms" in table_html and "48.25 ms" in table_html
    assert "30 ms" in table_html and "95.125 ms" in table_html
    assert "Cost / item" in table_html


def test_runs_compare_unpriced_and_missing_latency_show_na(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import csv
    import io

    exp_dir = tmp_path / "exp"
    cache = tmp_path / "cache"
    dir_unpriced, id_unpriced = _make_run(exp_dir, cache, "mock-unpriced")
    dir_nolat, id_nolat = _make_run(
        exp_dir, cache, "mock-nolat",
        "--prompt-cost-per-1k", "1.0", "--completion-cost-per-1k", "2.0",
    )

    perf_unpriced_path = dir_unpriced / "performance.json"
    perf_unpriced = json.loads(perf_unpriced_path.read_text(encoding="utf-8"))
    perf_unpriced["latency_summary"]["available"] = True
    perf_unpriced["latency_summary"]["median_ms"] = 14.2
    perf_unpriced["latency_summary"]["p95_ms"] = 27.8
    perf_unpriced_path.write_text(json.dumps(perf_unpriced, indent=2), encoding="utf-8")

    perf_nolat_path = dir_nolat / "performance.json"
    perf_nolat = json.loads(perf_nolat_path.read_text(encoding="utf-8"))
    perf_nolat["latency_summary"] = {"available": False, "measured_requests": 0}
    perf_nolat_path.write_text(json.dumps(perf_nolat, indent=2), encoding="utf-8")

    # JSON
    payload = json.loads(_compare_out(exp_dir, [id_unpriced, id_nolat], capsys, "--format", "json"))
    m_unpriced, m_nolat = payload["models"]
    assert m_unpriced["cost_per_item"] is None
    assert m_unpriced["median_latency_ms"] == 14.2
    assert m_unpriced["p95_latency_ms"] == 27.8
    assert m_nolat["median_latency_ms"] is None
    assert m_nolat["p95_latency_ms"] is None
    assert isinstance(m_nolat["cost_per_item"], float)

    # CSV
    csv_text = _compare_out(exp_dir, [id_unpriced, id_nolat], capsys, "--format", "csv")
    csv_rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert csv_rows[0]["cost_per_item"] == "n/a"
    assert csv_rows[0]["cost_per_item_currency"] == "n/a"
    assert csv_rows[0]["median_latency_ms"] == "14.2"
    assert csv_rows[0]["p95_latency_ms"] == "27.8"
    assert csv_rows[1]["median_latency_ms"] == "n/a"
    assert csv_rows[1]["p95_latency_ms"] == "n/a"
    assert float(csv_rows[1]["cost_per_item"]) > 0
    assert csv_rows[1]["cost_per_item_currency"] == "USD"

    # Text / Markdown
    out = _compare_out(exp_dir, [id_unpriced, id_nolat], capsys, "--format", "text")
    line_unpriced = next(ln for ln in out.splitlines() if f"`{id_unpriced}`" in ln)
    line_nolat = next(ln for ln in out.splitlines() if f"`{id_nolat}`" in ln)
    assert "Cost/item: n/a" in line_unpriced
    assert "Median latency: 14.2 ms" in line_unpriced
    assert "p95 latency: 27.8 ms" in line_unpriced
    assert "Median latency: n/a" in line_nolat
    assert "p95 latency: n/a" in line_nolat

    # HTML
    html_out = _compare_out(exp_dir, [id_unpriced, id_nolat], capsys, "--format", "html")
    table_html = html_out.split("<h2>Tokens and estimated cost</h2>", 1)[1].split("</table>", 1)[0]
    row_unpriced = table_html.split(f"<td>{id_unpriced}</td>", 1)[1].split("</tr>", 1)[0]
    row_nolat = table_html.split(f"<td>{id_nolat}</td>", 1)[1].split("</tr>", 1)[0]
    assert ">n/a</td>" in row_unpriced and "14.2 ms" in row_unpriced and "27.8 ms" in row_unpriced
    assert row_nolat.count(">n/a</td>") == 2
