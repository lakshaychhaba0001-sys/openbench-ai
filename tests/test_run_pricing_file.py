"""Tests for `openbench run --pricing-file` (#280)."""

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
        "--dataset",
        str(SAMPLE),
        "--provider",
        "mock",
        "--model",
        "m",
        "--experiments-dir",
        str(experiments_dir),
        "--no-cache",
        *extra,
    ]


def _single_run(experiments_dir: Path):
    runs = ExperimentManager(experiments_root=str(experiments_dir)).list_runs()
    assert len(runs) == 1
    return runs[0]


def _write_pricing(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_pricing_file_sets_prices_and_estimates_cost(tmp_path: Path) -> None:
    pricing_file = _write_pricing(
        tmp_path / "prices.json",
        {"m": {"prompt_cost_per_1k_tokens": 0.25, "completion_cost_per_1k_tokens": 0.75}},
    )
    experiments_dir = tmp_path / "experiments"

    assert main(_run_command(experiments_dir, "--pricing-file", str(pricing_file))) == 0

    record = _single_run(experiments_dir)
    assert record.execution_configuration["pricing"] == {
        "prompt_cost_per_1k_tokens": 0.25,
        "completion_cost_per_1k_tokens": 0.75,
        "currency": "USD",
    }
    perf = json.loads((Path(record.run_dir) / "performance.json").read_text(encoding="utf-8"))
    usage = perf["token_usage_summary"]
    cost = perf["estimated_cost"]
    assert cost is not None
    expected_total = round(
        (usage["total_prompt_tokens"] / 1000.0) * 0.25
        + (usage["total_completion_tokens"] / 1000.0) * 0.75,
        6,
    )
    assert cost["estimated_total_cost"] == pytest.approx(expected_total)


def test_pricing_file_uses_its_currency_and_overrides_profile_pricing(tmp_path: Path) -> None:
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        "\n".join(
            [
                "name: pricing-file",
                f"dataset:\n  path: {SAMPLE}",
                "provider:\n  name: mock\n  model: m",
                "performance:",
                "  pricing:",
                "    prompt_cost_per_1k_tokens: 0.1",
                "    completion_cost_per_1k_tokens: 0.2",
                "    currency: USD",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pricing_file = _write_pricing(
        tmp_path / "prices.json",
        {
            "m": {
                "prompt_cost_per_1k_tokens": 0.3,
                "completion_cost_per_1k_tokens": 0.4,
                "currency": "EUR",
            }
        },
    )
    experiments_dir = tmp_path / "experiments"

    assert (
        main(
            [
                "run",
                "--config",
                str(profile),
                "--experiments-dir",
                str(experiments_dir),
                "--no-cache",
                "--pricing-file",
                str(pricing_file),
            ]
        )
        == 0
    )

    record = _single_run(experiments_dir)
    assert record.execution_configuration["pricing"] == {
        "prompt_cost_per_1k_tokens": 0.3,
        "completion_cost_per_1k_tokens": 0.4,
        "currency": "EUR",
    }


def test_cost_flags_win_over_pricing_file(tmp_path: Path) -> None:
    # The file is not even read when both cost flags are given, so a missing path is harmless.
    experiments_dir = tmp_path / "experiments"
    assert (
        main(
            _run_command(
                experiments_dir,
                "--prompt-cost-per-1k",
                "0.5",
                "--completion-cost-per-1k",
                "1.5",
                "--currency",
                "GBP",
                "--pricing-file",
                str(tmp_path / "missing.json"),
            )
        )
        == 0
    )

    record = _single_run(experiments_dir)
    assert record.execution_configuration["pricing"] == {
        "prompt_cost_per_1k_tokens": 0.5,
        "completion_cost_per_1k_tokens": 1.5,
        "currency": "GBP",
    }


def test_pricing_file_prices_the_dry_run_ceiling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pricing_file = _write_pricing(
        tmp_path / "prices.json",
        {"m": {"prompt_cost_per_1k_tokens": 0.5, "completion_cost_per_1k_tokens": 1.5}},
    )
    experiments_dir = tmp_path / "experiments"

    assert (
        main(_run_command(experiments_dir, "--pricing-file", str(pricing_file), "--dry-run")) == 0
    )

    out = capsys.readouterr().out
    assert "Dry run summary:" in out
    ceiling = [line for line in out.splitlines() if line.startswith("Estimated cost ceiling:")]
    assert len(ceiling) == 1
    assert ceiling[0].endswith(
        "USD (prompt tokens estimated locally; completions counted at max_tokens)"
    )
    assert not experiments_dir.exists()


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (["not", "an", "object"], "must be a JSON object keyed by model name"),
        ({"m": [0.5, 1.5]}, "the entry for model 'm' must be an object"),
        (
            {"other": {"prompt_cost_per_1k_tokens": 0.5, "completion_cost_per_1k_tokens": 1.5}},
            "has no entry for model 'm'",
        ),
        (
            {"m": {"prompt_cost_per_1k_tokens": 0.5}},
            "model 'm' has no completion_cost_per_1k_tokens",
        ),
        (
            {"m": {"completion_cost_per_1k_tokens": 1.5}},
            "model 'm' has no prompt_cost_per_1k_tokens",
        ),
        (
            {"m": {"prompt_cost_per_1k_tokens": "0.5", "completion_cost_per_1k_tokens": 1.5}},
            "prompt_cost_per_1k_tokens for model 'm' must be a number",
        ),
        (
            {"m": {"prompt_cost_per_1k_tokens": -0.1, "completion_cost_per_1k_tokens": 1.5}},
            "prompt_cost_per_1k_tokens for model 'm' must be a finite number >= 0",
        ),
        (
            {"m": {"prompt_cost_per_1k_tokens": 0.5, "completion_cost_per_1k_tokens": -1.0}},
            "completion_cost_per_1k_tokens for model 'm' must be a finite number >= 0",
        ),
        (
            {
                "m": {
                    "prompt_cost_per_1k_tokens": 0.5,
                    "completion_cost_per_1k_tokens": 1.5,
                    "currncy": "EUR",
                }
            },
            "unknown key(s) for model 'm': currncy",
        ),
        (
            {
                "m": {
                    "prompt_cost_per_1k_tokens": 0.5,
                    "completion_cost_per_1k_tokens": 1.5,
                    "currency": "",
                }
            },
            "currency for model 'm' must be a non-empty string",
        ),
    ],
)
def test_invalid_pricing_file_exits_2_before_running(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    payload: object,
    message: str,
) -> None:
    pricing_file = _write_pricing(tmp_path / "prices.json", payload)
    experiments_dir = tmp_path / "experiments"

    assert main(_run_command(experiments_dir, "--pricing-file", str(pricing_file))) == 2

    captured = capsys.readouterr()
    assert message in captured.err
    assert not experiments_dir.exists()


def test_missing_pricing_file_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    experiments_dir = tmp_path / "experiments"
    missing = tmp_path / "nope.json"

    assert main(_run_command(experiments_dir, "--pricing-file", str(missing))) == 2

    assert f"pricing file not found: {missing}" in capsys.readouterr().err
    assert not experiments_dir.exists()


def test_pricing_file_that_is_not_json_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pricing_file = tmp_path / "prices.json"
    pricing_file.write_text('{"m": {"prompt_cost_per_1k_tokens": 0.5,', encoding="utf-8")
    experiments_dir = tmp_path / "experiments"

    assert main(_run_command(experiments_dir, "--pricing-file", str(pricing_file))) == 2

    err = capsys.readouterr().err
    assert "is not valid JSON" in err
    assert not experiments_dir.exists()


def test_pricing_file_with_nan_rate_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # JSON allows the bare literals NaN and Infinity, and Python's json module accepts them.
    pricing_file = tmp_path / "prices.json"
    pricing_file.write_text(
        '{"m": {"prompt_cost_per_1k_tokens": NaN, "completion_cost_per_1k_tokens": 1.5}}',
        encoding="utf-8",
    )
    experiments_dir = tmp_path / "experiments"

    assert main(_run_command(experiments_dir, "--pricing-file", str(pricing_file))) == 2

    assert "must be a finite number >= 0" in capsys.readouterr().err
    assert not experiments_dir.exists()


@pytest.mark.parametrize(
    ("text", "repeated"),
    [
        (
            '{"m": {"prompt_cost_per_1k_tokens": 0.5, "completion_cost_per_1k_tokens": 1.5},'
            ' "m": {"prompt_cost_per_1k_tokens": 9, "completion_cost_per_1k_tokens": 9}}',
            "'m'",
        ),
        (
            '{"m": {"prompt_cost_per_1k_tokens": 0.5, "prompt_cost_per_1k_tokens": 9,'
            ' "completion_cost_per_1k_tokens": 1.5}}',
            "'prompt_cost_per_1k_tokens'",
        ),
    ],
)
def test_pricing_file_with_a_repeated_key_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, repeated: str
) -> None:
    # Python's json module keeps the last of two equal keys; a repeated price would
    # otherwise replace the first one without a word.
    pricing_file = tmp_path / "prices.json"
    pricing_file.write_text(text, encoding="utf-8")
    experiments_dir = tmp_path / "experiments"

    assert main(_run_command(experiments_dir, "--pricing-file", str(pricing_file))) == 2

    assert f"repeats the key {repeated}" in capsys.readouterr().err
    assert not experiments_dir.exists()
