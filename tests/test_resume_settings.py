"""`runs resume` keeps a run's prices and rate limit, and never guesses the API key variable."""

from __future__ import annotations

from pathlib import Path

import pytest

from openbench.adapters.mock import MockModelProvider
from openbench.cli import (
    _provider_from_stored_run,
    _resume_key_variable,
    _ResumeKeyVariableError,
    main,
)
from openbench.dataset import DatasetLoader
from openbench.evaluator import EvaluationConfig
from openbench.execution import ExecutionConfig, RetryPolicy
from openbench.experiments import ExperimentManager, execution_config_from_record
from openbench.performance import PricingConfig

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "reasoning" / "sample.jsonl"


def _stored(provider: str, endpoint: str | None) -> dict:
    gen = {"endpoint": endpoint} if endpoint else {}
    return {
        "model_provider": provider,
        "model_name": "m",
        "model_version": "1",
        "generation_configuration": gen,
        "execution_configuration": {"timeout_seconds": 5.0},
    }


def test_resume_keeps_prices_rate_limit_and_retry_after_cap(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    config = ExecutionConfig(
        use_cache=False,
        retry_policy=RetryPolicy(max_attempts=1),
        pricing=PricingConfig(
            prompt_cost_per_1k_tokens=2.0, completion_cost_per_1k_tokens=4.0, currency="EUR"
        ),
        max_requests_per_minute=60000.0,
        max_retry_after_seconds=5.0,
    )
    rec, _, _ = manager.execute_and_record(
        DatasetLoader.load(str(DATASET)),
        MockModelProvider(fail_on_ids=["reasoning_002"], simulated_latency_ms=0.5),
        evaluation_config=EvaluationConfig(metric_names=["exact_match"]),
        execution_config=config,
    )
    assert rec.status == "partial"

    rebuilt = execution_config_from_record(rec, MockModelProvider())
    assert rebuilt.pricing == config.pricing
    assert rebuilt.max_requests_per_minute == 60000.0
    assert rebuilt.max_retry_after_seconds == 5.0

    resumed, _, perf = manager.resume_run(
        rec.run_id, provider=MockModelProvider(simulated_latency_ms=0.5)
    )
    assert resumed.status == "completed"
    stored = resumed.execution_configuration
    assert stored["pricing"] == {
        "prompt_cost_per_1k_tokens": 2.0,
        "completion_cost_per_1k_tokens": 4.0,
        "currency": "EUR",
    }
    assert stored["max_requests_per_minute"] == 60000.0
    assert stored["max_retry_after_seconds"] == 5.0
    assert perf.estimated_cost is not None
    assert perf.estimated_cost["currency"] == "EUR"


def test_rebuilt_configuration_without_prices_or_limit_keeps_defaults(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    rec, _, _ = manager.execute_and_record(
        DatasetLoader.load(str(DATASET)),
        MockModelProvider(simulated_latency_ms=0.5),
        evaluation_config=EvaluationConfig(metric_names=["exact_match"]),
        execution_config=ExecutionConfig(use_cache=False),
    )
    rebuilt = execution_config_from_record(rec, MockModelProvider())
    assert rebuilt.pricing is None
    assert rebuilt.max_requests_per_minute is None
    assert rebuilt.max_retry_after_seconds == 60.0


@pytest.mark.parametrize(
    "endpoint",
    ["http://localhost:8000/v1", "http://127.0.0.1:1234/v1", "https://api.openai.com/v1", None],
)
def test_local_and_default_endpoints_keep_the_default_key_variable(endpoint):
    assert _resume_key_variable(_stored("openai_compatible", endpoint), None) is None


def test_remote_endpoint_needs_the_key_variable_name():
    info = _stored("openai_compatible", "https://openrouter.ai/api/v1")
    with pytest.raises(_ResumeKeyVariableError) as excinfo:
        _resume_key_variable(info, None)
    message = str(excinfo.value)
    assert "openrouter.ai" in message and "--api-key-env" in message
    assert _resume_key_variable(info, " ROUTER_VARIABLE ") == "ROUTER_VARIABLE"


def test_blank_key_variable_name_is_refused():
    with pytest.raises(_ResumeKeyVariableError):
        _resume_key_variable(_stored("openai_compatible", "https://openrouter.ai/api/v1"), "  ")


def test_other_providers_ignore_the_key_variable():
    assert _resume_key_variable(_stored("mock", None), "ROUTER_VARIABLE") is None
    assert _resume_key_variable(_stored("ollama", "http://localhost:11434"), None) is None


def test_resumed_provider_reads_the_named_variable(monkeypatch):
    monkeypatch.setenv("ROUTER_VARIABLE", "value-for-the-router")
    monkeypatch.setenv("OPENAI_API_KEY", "value-for-another-provider")
    info = _stored("openai_compatible", "https://openrouter.ai/api/v1")
    provider = _provider_from_stored_run(info, "ROUTER_VARIABLE")
    assert provider._headers()["Authorization"] == "Bearer value-for-the-router"


def test_cli_resume_refuses_a_remote_run_without_the_key_variable(tmp_path, monkeypatch, capsys):
    info = _stored("openai_compatible", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(ExperimentManager, "inspect_run", lambda self, run_id: {"experiment": info})

    def fail(*args, **kwargs):
        raise AssertionError("resume must not start without the key variable name")

    monkeypatch.setattr(ExperimentManager, "resume_run", fail)
    code = main(["runs", "resume", "run_remote", "--experiments-dir", str(tmp_path / "exp")])
    assert code == 2
    err = capsys.readouterr().err
    assert "openrouter.ai" in err and "--api-key-env NAME" in err
