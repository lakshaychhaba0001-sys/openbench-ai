"""`openbench runs show` prints median and p95 request latency in text output."""

from __future__ import annotations

import json
from pathlib import Path

from openbench.cli import main

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "reasoning" / "sample.jsonl"


def _make_run(tmp_path: Path) -> tuple[Path, Path, str]:
    exp = tmp_path / "exp"
    assert main(["run", "--dataset", str(DATASET), "--provider", "mock", "--model", "m",
                 "--experiments-dir", str(exp), "--cache-dir", str(tmp_path / "c")]) == 0
    run_dir = next(d for d in exp.iterdir() if d.is_dir())
    return exp, run_dir, run_dir.name


def _show(exp: Path, run_id: str, capsys, *extra: str) -> str:
    capsys.readouterr()
    assert main(["runs", "show", run_id, "--experiments-dir", str(exp), *extra]) == 0
    return capsys.readouterr().out


def _write_latency(run_dir: Path, latency_summary: dict) -> dict:
    perf = json.loads((run_dir / "performance.json").read_text(encoding="utf-8"))
    perf["latency_summary"] = latency_summary
    (run_dir / "performance.json").write_text(json.dumps(perf), encoding="utf-8")
    return perf


def test_runs_show_prints_median_and_p95_latency(tmp_path, capsys):
    exp, run_dir, run_id = _make_run(tmp_path)
    _write_latency(run_dir, {"available": True, "median_ms": 12.5, "p95_ms": 48.25})
    out = _show(exp, run_id, capsys)
    assert "Latency       : median 12.5 ms, p95 48.25 ms" in out
    lines = out.splitlines()
    cost_index = next(i for i, line in enumerate(lines) if line.startswith("  Est. cost"))
    assert lines[cost_index + 1].startswith("  Latency       :")


def test_runs_show_latency_matches_runs_compare_helper(tmp_path, capsys):
    from openbench.performance import extract_run_latency_and_cost_per_item

    exp, run_dir, run_id = _make_run(tmp_path)
    perf = _write_latency(run_dir, {"available": True, "median_ms": 7.0, "p95_ms": 9.125})
    stats = extract_run_latency_and_cost_per_item(perf, 1)
    expected = f"median {stats['median_latency_text']}, p95 {stats['p95_latency_text']}"
    assert f"Latency       : {expected}" in _show(exp, run_id, capsys)


def test_runs_show_latency_unavailable_when_not_measured(tmp_path, capsys):
    exp, run_dir, run_id = _make_run(tmp_path)
    _write_latency(run_dir, {"available": False, "measured_requests": 0})
    assert "Latency       : unavailable" in _show(exp, run_id, capsys)


def test_runs_show_latency_unavailable_without_performance_json(tmp_path, capsys):
    exp, run_dir, run_id = _make_run(tmp_path)
    (run_dir / "performance.json").unlink()
    assert "Latency       : unavailable" in _show(exp, run_id, capsys)


def test_runs_show_latency_with_only_median(tmp_path, capsys):
    exp, run_dir, run_id = _make_run(tmp_path)
    _write_latency(run_dir, {"available": True, "median_ms": 3.0})
    assert "Latency       : median 3 ms, p95 n/a" in _show(exp, run_id, capsys)


def test_runs_show_json_output_is_unchanged(tmp_path, capsys):
    from openbench.experiments import ExperimentManager

    exp, run_dir, run_id = _make_run(tmp_path)
    perf = _write_latency(run_dir, {"available": True, "median_ms": 12.5, "p95_ms": 48.25})
    out = _show(exp, run_id, capsys, "--format", "json")
    details = ExperimentManager(experiments_root=exp).inspect_run(run_id)
    assert out == json.dumps(details, indent=2) + "\n"
    payload = json.loads(out)
    assert set(payload) == {"experiment", "integrity", "performance", "reproducibility"}
    assert payload["performance"] == perf
