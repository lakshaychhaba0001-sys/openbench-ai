"""`openbench runs compare` prints token usage and estimated cost in text/markdown terminal output."""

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
    assert "Tokens and estimated cost" not in saved
    assert "## Model Comparison Table" in saved
    assert len(ExperimentManager(experiments_root=str(exp_dir)).list_runs()) == 2
