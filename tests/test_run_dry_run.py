"""Tests for `openbench run --dry-run` (#217)."""

from __future__ import annotations

from pathlib import Path

import pytest

from openbench.adapters.mock import MockModelProvider
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.experiments import ExperimentManager

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "datasets" / "reasoning" / "sample.jsonl"


def test_run_dry_run_prints_count_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    experiments_dir = tmp_path / "experiments"
    cache_dir = tmp_path / "cache"
    item_count = len(DatasetLoader.load(str(SAMPLE)))

    exit_code = main(
        [
            "run",
            "--dataset", str(SAMPLE),
            "--provider", "mock",
            "--model", "m",
            "--repetitions", "3",
            "--experiments-dir", str(experiments_dir),
            "--cache-dir", str(cache_dir),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "mock" in out
    assert "m" in out
    assert str(SAMPLE) in out
    assert f"{item_count} items" in out
    assert "repetitions=3" in out
    assert f"total_requests={item_count * 3}" in out
    assert "cached" in out.lower()
    assert not experiments_dir.exists()
    assert not cache_dir.exists()


def test_run_dry_run_does_not_call_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*_args, **_kwargs):
        raise AssertionError("dry-run must not call the model")

    monkeypatch.setattr(MockModelProvider, "generate_one", _fail)

    experiments_dir = tmp_path / "experiments"
    cache_dir = tmp_path / "cache"
    exit_code = main(
        [
            "run",
            "--dataset", str(SAMPLE),
            "--provider", "mock",
            "--model", "m",
            "--experiments-dir", str(experiments_dir),
            "--cache-dir", str(cache_dir),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert not experiments_dir.exists()
    assert not cache_dir.exists()


def test_normal_run_is_unchanged(tmp_path: Path) -> None:
    experiments_dir = tmp_path / "experiments"
    cache_dir = tmp_path / "cache"

    exit_code = main(
        [
            "run",
            "--dataset", str(SAMPLE),
            "--provider", "mock",
            "--model", "m",
            "--experiments-dir", str(experiments_dir),
            "--cache-dir", str(cache_dir),
        ]
    )

    assert exit_code == 0
    assert experiments_dir.exists()
    assert cache_dir.exists()
    runs = ExperimentManager(experiments_root=str(experiments_dir)).list_runs()
    assert len(runs) == 1
