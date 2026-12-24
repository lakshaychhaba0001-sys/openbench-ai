"""`openbench serve` shows median and p95 request latency on a run's page."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.dashboard_messages import MESSAGES
from openbench.serve import Dashboard

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "reasoning" / "sample.jsonl"


def _make_run(tmp_path: Path) -> tuple[Path, Path, str]:
    exp = tmp_path / "exp"
    assert main(["run", "--dataset", str(DATASET), "--provider", "mock", "--model", "m",
                 "--experiments-dir", str(exp), "--cache-dir", str(tmp_path / "c")]) == 0
    run_dir = next(d for d in exp.iterdir() if d.is_dir())
    return exp, run_dir, run_dir.name


def _write_latency(run_dir: Path, latency_summary: dict) -> None:
    perf = json.loads((run_dir / "performance.json").read_text(encoding="utf-8"))
    perf["latency_summary"] = latency_summary
    (run_dir / "performance.json").write_text(json.dumps(perf), encoding="utf-8")


def _assert_latency(html: str, lang: str, median: str, p95: str) -> None:
    for key, value in (("median_latency", median), ("p95_latency", p95)):
        label = MESSAGES[lang][key]
        assert f"<div><span>{label}</span><b>{value}</b></div>" in html
        assert f"<tr><td>{label}</td><td>{value}</td></tr>" in html


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_serve_run_page_shows_median_and_p95_latency(tmp_path, lang):
    exp, run_dir, run_id = _make_run(tmp_path)
    _write_latency(run_dir, {"available": True, "median_ms": 12.5, "p95_ms": 48.25})

    html = Dashboard(exp).run(run_id, lang=lang)
    assert html is not None
    _assert_latency(html, lang, "12.5 ms", "48.25 ms")


@pytest.mark.parametrize(
    "latency_summary",
    [{"available": False, "measured_requests": 0}, {"available": True}, None],
)
def test_serve_run_page_shows_latency_unavailable(tmp_path, latency_summary):
    exp, run_dir, run_id = _make_run(tmp_path)
    _write_latency(run_dir, latency_summary)

    html = Dashboard(exp).run(run_id)
    assert html is not None
    _assert_latency(html, "en", "unavailable", "unavailable")


def test_serve_run_page_latency_unavailable_without_performance_json(tmp_path):
    exp, run_dir, run_id = _make_run(tmp_path)
    (run_dir / "performance.json").unlink()

    html = Dashboard(exp).run(run_id)
    assert html is not None
    _assert_latency(html, "en", "unavailable", "unavailable")


def test_serve_run_page_latency_with_only_median(tmp_path):
    exp, run_dir, run_id = _make_run(tmp_path)
    _write_latency(run_dir, {"available": True, "median_ms": 3.0})

    html = Dashboard(exp).run(run_id)
    assert html is not None
    _assert_latency(html, "en", "3 ms", "n/a")


def test_dashboard_message_tables_have_the_same_keys():
    assert MESSAGES["en"].keys() == MESSAGES["zh"].keys()
