"""Tests for `openbench run --limit`."""

from __future__ import annotations

import json
from pathlib import Path

from openbench.cli import main

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "datasets" / "reasoning" / "sample.jsonl"


def _write_dataset(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_limit_applies_after_filters_in_dry_run_and_real_run(tmp_path: Path, capsys) -> None:
    ds_path = _write_dataset(
        tmp_path / "ds.jsonl",
        [
            {"id": "1", "prompt": "p1", "expected_answer": "a1", "category": "other", "difficulty": "easy"},
            {"id": "2", "prompt": "p2", "expected_answer": "a2", "category": "math", "difficulty": "easy"},
            {"id": "3", "prompt": "p3", "expected_answer": "a3", "category": "math", "difficulty": "easy"},
            {"id": "4", "prompt": "p4", "expected_answer": "a4", "category": "math", "difficulty": "easy"},
        ],
    )
    cfg_path = tmp_path / "profile.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "filtered",
                "dataset": {"path": str(ds_path), "categories": ["math"]},
                "provider": {"name": "mock", "model": "mock-model"},
                "metrics": ["accuracy"],
            }
        ),
        encoding="utf-8",
    )

    dry = main(
        [
            "run",
            "--config", str(cfg_path),
            "--repetitions", "2",
            "--limit", "2",
            "--dry-run",
        ]
    )
    assert dry == 0
    dry_out = capsys.readouterr().out
    assert "Items: 2" in dry_out
    assert "Total requests: 4" in dry_out

    exp_dir = tmp_path / "experiments"
    real = main(
        [
            "run",
            "--config", str(cfg_path),
            "--repetitions", "2",
            "--limit", "2",
            "--no-cache",
            "--experiments-dir", str(exp_dir),
        ]
    )
    assert real == 0
    real_out = capsys.readouterr().out
    assert "repetition 1/2]: 2/2 completed" in real_out
    assert "repetition 2/2]: 2/2 completed" in real_out


def test_limit_above_dataset_size_runs_all_items(capsys) -> None:
    item_count = sum(1 for line in SAMPLE.read_text(encoding="utf-8").splitlines() if line.strip())
    result = main(
        [
            "run",
            "--dataset", str(SAMPLE),
            "--provider", "mock",
            "--model", "mock-model",
            "--limit", str(item_count + 50),
            "--dry-run",
        ]
    )
    assert result == 0
    assert f"Items: {item_count}" in capsys.readouterr().out


def test_limit_rejects_non_positive_values(capsys) -> None:
    for bad in ("0", "-3"):
        result = main(
            [
                "run",
                "--dataset", str(SAMPLE),
                "--provider", "mock",
                "--model", "mock-model",
                "--limit", bad,
                "--dry-run",
            ]
        )
        assert result == 2
        assert "--limit must be >= 1" in capsys.readouterr().err
