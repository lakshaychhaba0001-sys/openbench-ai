"""Tests for the `openbench run` CLI token pricing flags (#212)."""

from __future__ import annotations

import json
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
        "--model", "m",
        "--experiments-dir", str(experiments_dir),
        "--no-cache",
        *extra,
    ]


def _single_run(experiments_dir: Path):
    runs = ExperimentManager(experiments_root=str(experiments_dir)).list_runs()
    assert len(runs) == 1
    return runs[0]


def test_run_pricing_flags_store_pricing_and_estimate_cost(tmp_path: Path) -> None:
    experiments_dir = tmp_path / "experiments"
    assert main(
        _run_command(
            experiments_dir,
            "--prompt-cost-per-1k", "0.5",
            "--completion-cost-per-1k", "1.5",
        )
    ) == 0

    record = _single_run(experiments_dir)
    pricing = record.execution_configuration["pricing"]
    assert pricing == {
        "prompt_cost_per_1k_tokens": 0.5,
        "completion_cost_per_1k_tokens": 1.5,
        "currency": "USD",
    }

    perf = json.loads((Path(record.run_dir) / "performance.json").read_text(encoding="utf-8"))
    usage = perf["token_usage_summary"]
    cost = perf["estimated_cost"]
    assert cost is not None
    assert cost["currency"] == "USD"
    expected_total = round(
        (usage["total_prompt_tokens"] / 1000.0) * 0.5
        + (usage["total_completion_tokens"] / 1000.0) * 1.5,
        6,
    )
    assert cost["estimated_total_cost"] == pytest.approx(expected_total)


def test_run_pricing_flags_override_profile_pricing(tmp_path: Path) -> None:
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        "\n".join(
            [
                "name: pricing-override",
                f"dataset:\n  path: {SAMPLE}",
                "provider:\n  name: mock\n  model: m",
                "performance:",
                "  pricing:",
                "    prompt_cost_per_1k_tokens: 0.1",
                "    completion_cost_per_1k_tokens: 0.2",
                "    currency: EUR",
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
            "--prompt-cost-per-1k", "0.5",
            "--completion-cost-per-1k", "1.5",
            "--currency", "GBP",
        ]
    ) == 0

    record = _single_run(experiments_dir)
    assert record.execution_configuration["pricing"] == {
        "prompt_cost_per_1k_tokens": 0.5,
        "completion_cost_per_1k_tokens": 1.5,
        "currency": "GBP",
    }
    perf = json.loads((Path(record.run_dir) / "performance.json").read_text(encoding="utf-8"))
    assert perf["estimated_cost"]["currency"] == "GBP"
    assert perf["estimated_cost"]["prompt_cost_per_1k_tokens"] == 0.5
    assert perf["estimated_cost"]["completion_cost_per_1k_tokens"] == 1.5


def test_run_without_pricing_flags_preserves_profile_pricing(tmp_path: Path) -> None:
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        "\n".join(
            [
                "name: pricing-profile",
                f"dataset:\n  path: {SAMPLE}",
                "provider:\n  name: mock\n  model: m",
                "performance:",
                "  pricing:",
                "    prompt_cost_per_1k_tokens: 0.1",
                "    completion_cost_per_1k_tokens: 0.2",
                "    currency: EUR",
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

    record = _single_run(experiments_dir)
    assert record.execution_configuration["pricing"] == {
        "prompt_cost_per_1k_tokens": 0.1,
        "completion_cost_per_1k_tokens": 0.2,
        "currency": "EUR",
    }


def test_run_without_any_pricing_keeps_pricing_none(tmp_path: Path) -> None:
    experiments_dir = tmp_path / "experiments"
    assert main(_run_command(experiments_dir)) == 0

    record = _single_run(experiments_dir)
    assert record.execution_configuration["pricing"] is None
    perf = json.loads((Path(record.run_dir) / "performance.json").read_text(encoding="utf-8"))
    assert perf["estimated_cost"] is None


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (["--prompt-cost-per-1k", "0.5"], "Specify both --prompt-cost-per-1k and --completion-cost-per-1k"),
        (["--completion-cost-per-1k", "1.5"], "Specify both --prompt-cost-per-1k and --completion-cost-per-1k"),
        (["--prompt-cost-per-1k", "-0.1", "--completion-cost-per-1k", "1.5"], "non-negative"),
        (["--prompt-cost-per-1k", "0.5", "--completion-cost-per-1k", "-1.0"], "non-negative"),
        (["--prompt-cost-per-1k", "nan", "--completion-cost-per-1k", "1.5"], "finite"),
        (["--prompt-cost-per-1k", "0.5", "--completion-cost-per-1k", "inf"], "finite"),
        (["--currency", "EUR"], "--currency requires both"),
        (["--currency", "USD"], "--currency requires both"),
        (["--prompt-cost-per-1k", "0.5", "--completion-cost-per-1k", "1.5", "--currency", "  "], "--currency must be a non-empty"),
    ],
)
def test_invalid_pricing_flags_exit_2_before_running(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
    message: str,
) -> None:
    experiments_dir = tmp_path / "experiments"
    assert main(_run_command(experiments_dir, *extra_args)) == 2

    captured = capsys.readouterr()
    assert message in captured.err
    assert not experiments_dir.exists()
