"""Tests for the `openbench run` generation overrides (#206)."""

from __future__ import annotations

from pathlib import Path

import pytest

from openbench.cli import main
from openbench.experiments import ExperimentManager

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "datasets" / "reasoning" / "sample.jsonl"


def _run_command(experiments_dir: Path, *extra: str) -> list[str]:
    return [
        "run",
        "--dataset", str(SAMPLE),
        "--provider", "mock",
        "--model", "mock-model",
        "--experiments-dir", str(experiments_dir),
        "--no-cache",
        *extra,
    ]


def _single_run(experiments_dir: Path):
    runs = ExperimentManager(experiments_root=str(experiments_dir)).list_runs()
    assert len(runs) == 1
    return runs[0]


@pytest.mark.parametrize(
    ("flag", "value", "key"),
    [
        ("--temperature", "0.7", "temperature"),
        ("--max-tokens", "512", "max_tokens"),
        ("--top-p", "0.9", "top_p"),
        ("--top-p", "1.0", "top_p"),
        ("--top-p", "0.1", "top_p"),
    ],
)
def test_run_flag_is_recorded_in_generation_configuration(
    tmp_path: Path, flag: str, value: str, key: str
) -> None:
    experiments_dir = tmp_path / "experiments"
    assert main(_run_command(experiments_dir, flag, value)) == 0

    record = _single_run(experiments_dir)
    expected = int(value) if key == "max_tokens" else float(value)
    assert record.generation_configuration[key] == expected


def test_run_flags_override_profile_generation_values(tmp_path: Path) -> None:
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        "\n".join(
            [
                "name: generation-flags",
                f"dataset:\n  path: {SAMPLE}",
                "provider:\n  name: mock\n  model: mock-model",
                "generation:\n  temperature: 0.2\n  max_tokens: 64\n  top_p: 0.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    experiments_dir = tmp_path / "experiments"

    assert main(
        [
            "run",
            "--config", str(profile),
            "--experiments-dir", str(experiments_dir),
            "--no-cache",
            "--temperature", "0.9",
            "--max-tokens", "128",
            "--top-p", "0.85",
        ]
    ) == 0

    generation = _single_run(experiments_dir).generation_configuration
    assert generation["temperature"] == 0.9
    assert generation["max_tokens"] == 128
    assert generation["top_p"] == 0.85


def test_run_without_flags_keeps_profile_generation_values(tmp_path: Path) -> None:
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        "\n".join(
            [
                "name: generation-defaults",
                f"dataset:\n  path: {SAMPLE}",
                "provider:\n  name: mock\n  model: mock-model",
                "generation:\n  temperature: 0.2\n  max_tokens: 64\n  top_p: 0.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    experiments_dir = tmp_path / "experiments"

    assert main(
        [
            "run",
            "--config", str(profile),
            "--experiments-dir", str(experiments_dir),
            "--no-cache",
        ]
    ) == 0

    generation = _single_run(experiments_dir).generation_configuration
    assert generation["temperature"] == 0.2
    assert generation["max_tokens"] == 64
    assert generation["top_p"] == 0.5


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--temperature", "-0.1", "--temperature must be a finite number >= 0"),
        ("--temperature", "nan", "--temperature must be a finite number >= 0"),
        ("--max-tokens", "0", "--max-tokens must be >= 1"),
        ("--max-tokens", "-3", "--max-tokens must be >= 1"),
        ("--top-p", "0", "--top-p must be a finite number in (0, 1]"),
        ("--top-p", "-0.5", "--top-p must be a finite number in (0, 1]"),
        ("--top-p", "1.5", "--top-p must be a finite number in (0, 1]"),
        ("--top-p", "nan", "--top-p must be a finite number in (0, 1]"),
        ("--top-p", "inf", "--top-p must be a finite number in (0, 1]"),
    ],
)
def test_invalid_generation_flags_exit_2_before_running(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flag: str,
    value: str,
    message: str,
) -> None:
    experiments_dir = tmp_path / "experiments"
    assert main(_run_command(experiments_dir, flag, value)) == 2

    captured = capsys.readouterr()
    assert message in captured.err
    assert not experiments_dir.exists()
