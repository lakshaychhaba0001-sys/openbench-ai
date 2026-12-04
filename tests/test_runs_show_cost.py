"""`openbench runs show` prints token usage and estimated cost in text output."""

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


def _show(exp: Path, run_id: str, capsys) -> str:
    capsys.readouterr()
    assert main(["runs", "show", run_id, "--experiments-dir", str(exp)]) == 0
    return capsys.readouterr().out


def test_runs_show_prints_token_and_cost_lines(tmp_path, capsys):
    exp, _, run_id = _make_run(tmp_path)
    out = _show(exp, run_id, capsys)
    assert "Tokens        :" in out
    assert "Est. cost     :" in out


def test_runs_show_prints_stored_tokens_and_cost(tmp_path, capsys):
    exp, run_dir, run_id = _make_run(tmp_path)
    perf = json.loads((run_dir / "performance.json").read_text(encoding="utf-8"))
    perf["token_usage_summary"].update(
        source="provider_reported",
        total_tokens=30,
        total_prompt_tokens=20,
        total_completion_tokens=10,
    )
    perf["estimated_cost"] = {"currency": "USD", "estimated_total_cost": 0.0123}
    (run_dir / "performance.json").write_text(json.dumps(perf), encoding="utf-8")
    out = _show(exp, run_id, capsys)
    assert "30 total, 20 prompt, 10 completion (source: provider_reported)" in out
    assert "Est. cost     : 0.0123 USD" in out

    perf["estimated_cost"] = None
    (run_dir / "performance.json").write_text(json.dumps(perf), encoding="utf-8")
    assert "not estimated (no prices given)" in _show(exp, run_id, capsys)


def test_runs_show_without_performance_json(tmp_path, capsys):
    exp, run_dir, run_id = _make_run(tmp_path)
    (run_dir / "performance.json").unlink()
    out = _show(exp, run_id, capsys)
    assert "Tokens        : unavailable" in out
    assert "Est. cost     : unavailable" in out


def test_runs_show_with_corrupt_performance_json(tmp_path, capsys):
    exp, run_dir, run_id = _make_run(tmp_path)
    (run_dir / "performance.json").write_text("{not json", encoding="utf-8")
    assert "Tokens        : unavailable" in _show(exp, run_id, capsys)
