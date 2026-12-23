"""Tests for the request-count-only `openbench run --dry-run` mode."""

from __future__ import annotations

import json
from pathlib import Path

from openbench.cli import main
from openbench.performance import estimate_local_tokens

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "datasets" / "reasoning" / "sample.jsonl"


def test_dry_run_prints_request_count_without_provider_or_writes(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    def unexpected_provider_setup(**_kwargs):
        raise AssertionError("a dry run must not instantiate the provider")

    monkeypatch.setattr("openbench.cli._instantiate_provider_from_args_or_profile", unexpected_provider_setup)
    cache_dir = tmp_path / "cache"
    experiments_dir = tmp_path / "experiments"
    output_dir = tmp_path / "output"

    result = main(
        [
            "run",
            "--dataset", str(SAMPLE),
            "--provider", "mock",
            "--model", "mock-model",
            "--repetitions", "3",
            "--dry-run",
            "--cache-dir", str(cache_dir),
            "--experiments-dir", str(experiments_dir),
            "--output", str(output_dir),
        ]
    )

    assert result == 0
    item_count = sum(1 for line in SAMPLE.read_text(encoding="utf-8").splitlines() if line.strip())
    out = capsys.readouterr().out
    assert "Provider: mock" in out
    assert "Model: mock-model" in out
    assert f"Dataset: {SAMPLE}" in out
    assert f"Items: {item_count}" in out
    assert "Repetitions: 3" in out
    assert f"Total requests: {item_count * 3}" in out
    assert "Cached answers are not looked up" in out
    assert "Estimated cost ceiling" not in out
    assert not cache_dir.exists()
    assert not experiments_dir.exists()
    assert not output_dir.exists()


def test_normal_run_still_writes_an_experiment(tmp_path: Path) -> None:
    experiments_dir = tmp_path / "experiments"

    result = main(
        [
            "run",
            "--dataset", str(SAMPLE),
            "--provider", "mock",
            "--model", "mock-model",
            "--repetitions", "1",
            "--no-cache",
            "--experiments-dir", str(experiments_dir),
        ]
    )

    assert result == 0
    assert experiments_dir.is_dir()


def test_dry_run_prints_cost_ceiling_with_price_flags(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    def unexpected_provider_setup(**_kwargs):
        raise AssertionError("a dry run must not instantiate the provider")

    monkeypatch.setattr(
        "openbench.cli._instantiate_provider_from_args_or_profile",
        unexpected_provider_setup,
    )
    dataset_path = tmp_path / "mini.jsonl"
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
    dataset_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    cache_dir = tmp_path / "cache"
    experiments_dir = tmp_path / "experiments"
    output_dir = tmp_path / "output"

    result = main(
        [
            "run",
            "--dataset", str(dataset_path),
            "--provider", "mock",
            "--model", "mock-model",
            "--repetitions", "2",
            "--max-tokens", "100",
            "--prompt-cost-per-1k", "2.5",
            "--completion-cost-per-1k", "1.0",
            "--dry-run",
            "--cache-dir", str(cache_dir),
            "--experiments-dir", str(experiments_dir),
            "--output", str(output_dir),
        ]
    )

    # Hand calculation:
    # A ceiling counts a word as one token for every three letters it has or begins, and 8 more
    # for each prompt. q1: 1+1+2+2+2+1+2+2+2+1 = 16, so 24 tokens; q2: 4 words of 2, so 16.
    # 2 repetitions -> (24 + 16) * 2 = 80 prompt tokens -> (80 / 1000) * 2.5 = 0.20 USD
    # 4 total requests * 100 max_tokens = 400 completion tokens -> (400 / 1000) * 1.0 = 0.40 USD
    # Total ceiling = 0.20 + 0.40 = 0.60 USD
    assert result == 0
    out = capsys.readouterr().out
    expected_line = (
        "Estimated cost ceiling: 0.6 USD "
        "(prompt tokens estimated locally; completions counted at max_tokens)"
    )
    assert "Total requests: 4" in out
    assert expected_line in out
    assert out.index("Total requests: 4") < out.index(expected_line)
    assert not cache_dir.exists()
    assert not experiments_dir.exists()
    assert not output_dir.exists()


def test_estimate_local_tokens_uses_minimum_of_one() -> None:
    assert estimate_local_tokens("") == 1
    assert estimate_local_tokens("one two three four five six seven eight nine ten") == 13


def test_dry_run_cost_ceiling_counts_the_system_prompt(tmp_path: Path, capsys) -> None:
    dataset_path = tmp_path / "dataset.jsonl"
    rows = [
        {
            "id": "q1",
            "category": "math",
            "prompt": "one two three four five six seven eight nine ten",
            "expected_answer": "10",
        },
        {"id": "q2", "category": "math", "prompt": "alpha beta gamma delta", "expected_answer": "4"},
    ]
    dataset_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    result = main(
        [
            "run",
            "--dataset", str(dataset_path),
            "--provider", "openai_compatible",
            "--model", "any-model",
            "--system-prompt", "be brief please",
            "--max-tokens", "100",
            "--prompt-cost-per-1k", "2.5",
            "--completion-cost-per-1k", "1.0",
            "--dry-run",
            "--experiments-dir", str(tmp_path / "experiments"),
        ]
    )

    # Item prompts: 24 + 16 = 40 tokens. System prompt: 1 + 2 + 2 = 5, and 8 more, so 13 tokens on
    # each of the 2 requests = 26. Prompt cost: (66 / 1000) * 2.5 = 0.165. Completions: 2 * 100 =
    # 200 tokens -> 0.2. Total: 0.365.
    assert result == 0
    out = capsys.readouterr().out
    assert (
        "Estimated cost ceiling: 0.365 USD "
        "(prompt tokens estimated locally, system prompt included; completions counted at max_tokens)"
    ) in out
    assert not (tmp_path / "experiments").exists()


def test_dry_run_counts_judge_calls_after_filters_without_a_judge(tmp_path: Path, capsys, monkeypatch) -> None:
    def unexpected_judge(*_args, **_kwargs):
        raise AssertionError("a dry run must not create the judge")

    monkeypatch.setattr("openbench.metrics.llm_judge.LLMJudgeMetric.__init__", unexpected_judge)
    dataset_path = tmp_path / "dataset.jsonl"
    rows = [
        {"id": "q1", "category": "math", "prompt": "one", "expected_answer": "1"},
        {"id": "q2", "category": "math", "prompt": "two", "expected_answer": "2"},
        {"id": "q3", "category": "logic", "prompt": "three", "expected_answer": "3"},
    ]
    dataset_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    config_path = tmp_path / "profile.json"
    config_path.write_text(
        json.dumps(
            {
                "name": "judged",
                "dataset": {"path": str(dataset_path), "categories": ["math"]},
                "provider": {"name": "mock", "model": "mock-model"},
                "metrics": ["accuracy", "llm_judge"],
                "metric_options": {"llm_judge": {"model": "judge-x"}},
                "performance": {
                    "pricing": {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 1.0}
                },
            }
        ),
        encoding="utf-8",
    )

    assert main(["run", "--config", str(config_path), "--repetitions", "2", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Items: 2" in out
    assert "Total requests: 4" in out
    assert "Judge calls (llm_judge): up to 4 (openai_compatible/judge-x)" in out
    assert "judge calls not included" in out


def test_dry_run_says_when_the_judge_model_is_missing(capsys) -> None:
    args = ["run", "--dataset", str(SAMPLE), "--provider", "mock", "--model", "m", "--dry-run"]

    assert main(args) == 0
    assert "Judge calls" not in capsys.readouterr().out

    assert main([*args, "--metrics", "llm_judge"]) == 0
    assert "metric_options.llm_judge.model is not set" in capsys.readouterr().out
