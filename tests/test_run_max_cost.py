"""Tests for `openbench run --max-cost` pre-run cost ceiling guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openbench.cli import main


def _write_mini_dataset(path: Path) -> Path:
    rows = [
        {
            "id": "q1",
            "category": "math",
            "prompt": "one two three four five six seven eight nine ten",
            "expected_answer": "10",
        },
        {
            "id": "q2",
            "category": "math",
            "prompt": "alpha beta gamma delta",
            "expected_answer": "4",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _base_run_args(tmp_path: Path, dataset_path: Path) -> list[str]:
    return [
        "run",
        "--dataset", str(dataset_path),
        "--provider", "mock",
        "--model", "mock-model",
        "--repetitions", "2",
        "--max-tokens", "100",
        "--cache-dir", str(tmp_path / "cache"),
        "--experiments-dir", str(tmp_path / "experiments"),
    ]


def test_max_cost_above_ceiling_runs_normally(tmp_path: Path, capsys) -> None:
    """When estimated cost ceiling (0.49 USD) is at or below --max-cost, run proceeds."""
    dataset_path = _write_mini_dataset(tmp_path / "mini.jsonl")
    rc = main([
        *_base_run_args(tmp_path, dataset_path),
        "--prompt-cost-per-1k", "2.5",
        "--completion-cost-per-1k", "1.0",
        "--max-cost", "0.50",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "completed" in out


def test_max_cost_below_ceiling_exits_2_without_requests(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """When estimated cost ceiling exceeds --max-cost, exit 2 without instantiating provider."""
    def unexpected_provider_setup(**_kwargs):
        raise AssertionError("provider must not be instantiated when --max-cost is exceeded")

    monkeypatch.setattr(
        "openbench.cli._instantiate_provider_from_args_or_profile",
        unexpected_provider_setup,
    )
    dataset_path = _write_mini_dataset(tmp_path / "mini.jsonl")
    rc = main([
        *_base_run_args(tmp_path, dataset_path),
        "--prompt-cost-per-1k", "2.5",
        "--completion-cost-per-1k", "1.0",
        "--max-cost", "0.25",
    ])
    assert rc == 2
    err = capsys.readouterr().err
    assert "0.49" in err
    assert "0.25" in err
    assert "judge calls not included" in err


def test_max_cost_without_pricing_exits_2(tmp_path: Path, capsys, monkeypatch) -> None:
    """--max-cost without any configured pricing exits 2 before instantiating provider."""
    def unexpected_provider_setup(**_kwargs):
        raise AssertionError("provider must not be instantiated without pricing")

    monkeypatch.setattr(
        "openbench.cli._instantiate_provider_from_args_or_profile",
        unexpected_provider_setup,
    )
    dataset_path = _write_mini_dataset(tmp_path / "mini.jsonl")
    rc = main([
        *_base_run_args(tmp_path, dataset_path),
        "--max-cost", "1.0",
    ])
    assert rc == 2
    err = capsys.readouterr().err
    assert "--max-cost requires" in err


@pytest.mark.parametrize("bad_value", ["-0.01", "nan", "inf", "-inf"])
def test_max_cost_rejects_negative_or_non_finite(
    tmp_path: Path, capsys, bad_value: str
) -> None:
    """Negative, NaN, or infinite --max-cost values exit 2."""
    dataset_path = _write_mini_dataset(tmp_path / "mini.jsonl")
    rc = main([
        *_base_run_args(tmp_path, dataset_path),
        "--prompt-cost-per-1k", "2.5",
        "--completion-cost-per-1k", "1.0",
        f"--max-cost={bad_value}",
    ])
    assert rc == 2
    assert "finite number of 0 or more" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("limit", "expected_phrase"),
    [
        ("0.50", "would pass"),
        ("0.25", "would fail"),
    ],
)
def test_max_cost_with_dry_run_reports_pass_or_fail(
    tmp_path: Path, capsys, monkeypatch, limit: str, expected_phrase: str
) -> None:
    """--dry-run with --max-cost prints whether the run would pass the limit."""
    def unexpected_provider_setup(**_kwargs):
        raise AssertionError("a dry run must not instantiate the provider")

    monkeypatch.setattr(
        "openbench.cli._instantiate_provider_from_args_or_profile",
        unexpected_provider_setup,
    )
    dataset_path = _write_mini_dataset(tmp_path / "mini.jsonl")
    rc = main([
        *_base_run_args(tmp_path, dataset_path),
        "--prompt-cost-per-1k", "2.5",
        "--completion-cost-per-1k", "1.0",
        "--max-cost", limit,
        "--dry-run",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Estimated cost ceiling: 0.49 USD" in out
    assert expected_phrase in out
