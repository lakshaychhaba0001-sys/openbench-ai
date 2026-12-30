"""Unit tests for the native Anthropic Messages API adapter (#282) using fake transport_fn only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from openbench.adapters import (
    DEFAULT_ANTHROPIC_API_KEY_ENV,
    DEFAULT_ANTHROPIC_ENDPOINT,
    DEFAULT_ANTHROPIC_VERSION,
    AnthropicAdapter,
    AnthropicConnectionError,
    GenerationConfig,
    create_provider,
    list_registered_providers,
)
from openbench.cli import _instantiate_provider_from_args_or_profile, _resume_key_variable
from openbench.dataset import Dataset, DatasetRecord
from openbench.exceptions import ConfigurationError, ProviderRateLimitError
from openbench.execution import ExecutionConfig, ExecutionEngine, RetryPolicy
from openbench.performance import PricingConfig


def _record(i: int = 1, prompt: str = "What is 2+2?") -> DatasetRecord:
    return DatasetRecord(
        id=f"q{i}",
        prompt=prompt,
        expected_answer="4",
        category="math",
        metadata={"difficulty": "easy"},
    )


class _FakeTransport:
    def __init__(self, responses: list[tuple[int, dict[str, str], str]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None,
        headers: dict[str, str],
        timeout: float,
    ) -> tuple[int, dict[str, str], str]:
        self.calls.append(
            {
                "method": method,
                "url": url,
                "payload": payload,
                "headers": dict(headers),
                "timeout": timeout,
            }
        )
        return self.responses.pop(0)


def _anthropic_ok(
    blocks: list[dict[str, Any]] | None = None,
    *,
    input_tokens: int = 14,
    output_tokens: int = 5,
    include_usage: bool = True,
) -> tuple[int, dict[str, str], str]:
    body: dict[str, Any] = {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "content": blocks if blocks is not None else [{"type": "text", "text": "4"}],
    }
    if include_usage:
        body["usage"] = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    return 200, {}, json.dumps(body)


def _model_page(model_id: str, *, has_more: bool) -> tuple[int, dict[str, str], str]:
    return 200, {}, json.dumps({
        "data": [{"id": model_id}],
        "has_more": has_more,
        "last_id": model_id,
    })


def test_anthropic_adapter_is_registered() -> None:
    names = [p["provider_name"] for p in list_registered_providers()]
    assert "anthropic" in names
    inst = create_provider("anthropic", model_name="claude-sonnet-4-20250514")
    assert isinstance(inst, AnthropicAdapter)
    assert inst.endpoint == DEFAULT_ANTHROPIC_ENDPOINT


def test_anthropic_successful_call_shape_headers_text_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTOM_ANTHROPIC_KEY", "sk-ant-secret-123")
    transport = _FakeTransport(
        [
            _anthropic_ok(
                blocks=[
                    {"type": "text", "text": "Hello "},
                    {"type": "thinking", "thinking": "ignored"},
                    {"type": "text", "text": "world!"},
                ],
                input_tokens=21,
                output_tokens=9,
            )
        ]
    )
    adapter = AnthropicAdapter(
        model_name="claude-sonnet-4-20250514",
        api_key_env="CUSTOM_ANTHROPIC_KEY",
        generation_config=GenerationConfig(
            temperature=0.3,
            max_tokens=128,
            stop_sequences=["END"],
        ),
        transport_fn=transport,
    )

    item = adapter.generate_one(_record(prompt="Say hello."))
    assert item.response == "Hello world!"
    assert item.token_usage == {
        "prompt_tokens": 21,
        "completion_tokens": 9,
        "total_tokens": 30,
    }

    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == f"{DEFAULT_ANTHROPIC_ENDPOINT}/messages"
    assert call["headers"]["x-api-key"] == "sk-ant-secret-123"
    assert call["headers"]["anthropic-version"] == DEFAULT_ANTHROPIC_VERSION
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["payload"] == {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 128,
        "temperature": 0.3,
        "messages": [{"role": "user", "content": "Say hello."}],
        "stop_sequences": ["END"],
    }
    assert "system" not in call["payload"]

    # Secret value and env var name must never leak into stored metadata.
    stored = json.dumps([adapter.inference_config, adapter.reproducibility_metadata()])
    assert "sk-ant-secret-123" not in stored
    assert "CUSTOM_ANTHROPIC_KEY" not in stored


def test_anthropic_system_prompt_goes_to_top_level_system_field(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEFAULT_ANTHROPIC_API_KEY_ENV, "sk-ant-default")
    transport = _FakeTransport([_anthropic_ok()])
    adapter = AnthropicAdapter(
        model_name="claude-sonnet-4-20250514",
        system_prompt="Answer concisely.",
        transport_fn=transport,
    )

    item = adapter.generate_one(_record())
    assert item.response == "4"
    payload = transport.calls[0]["payload"]
    assert payload["system"] == "Answer concisely."
    assert payload["messages"] == [{"role": "user", "content": "What is 2+2?"}]
    assert all(m["role"] != "system" for m in payload["messages"])


def test_anthropic_missing_api_key_env_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_ANTHROPIC_KEY", raising=False)
    transport = _FakeTransport([_anthropic_ok()])
    adapter = AnthropicAdapter(
        model_name="claude-sonnet-4-20250514",
        api_key_env="MISSING_ANTHROPIC_KEY",
        transport_fn=transport,
    )

    with pytest.raises(ConfigurationError, match="MISSING_ANTHROPIC_KEY"):
        adapter.generate_one(_record())
    assert transport.calls == []


def test_anthropic_error_responses_and_empty_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-key")
    transport = _FakeTransport(
        [
            (401, {}, '{"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}'),
            (500, {}, '{"error": {"message": "internal server error"}}'),
            (200, {}, '{"id": "msg_2", "content": []}'),
            (200, {}, '{"id": "msg_3", "content": [{"type": "tool_use", "id": "t1"}]}'),
            (200, {}, "not json"),
        ]
    )
    adapter = AnthropicAdapter(model_name="claude-sonnet-4-20250514", transport_fn=transport)

    with pytest.raises(AnthropicConnectionError, match="ANTHROPIC_API_KEY"):
        adapter.generate_one(_record())
    with pytest.raises(AnthropicConnectionError, match="HTTP 500"):
        adapter.generate_one(_record())
    for _ in range(2):  # v0.6.1: an answer without text is an empty answer, as with every other provider
        answer = adapter.generate_one(_record())
        assert (answer.response, answer.empty_reason) == ("", "the answer has no text")
    with pytest.raises(AnthropicConnectionError, match="not valid JSON"):
        adapter.generate_one(_record())


def test_anthropic_rate_limit_retries_and_cost_estimation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-key")
    transport = _FakeTransport(
        [
            (429, {"Retry-After": "2"}, '{"error": {"message": "rate limited"}}'),
            _anthropic_ok(blocks=[{"type": "text", "text": "4"}], input_tokens=100, output_tokens=50),
        ]
    )
    adapter = AnthropicAdapter(model_name="claude-sonnet-4-20250514", transport_fn=transport)

    # Direct call surfaces ProviderRateLimitError with parsed Retry-After.
    with pytest.raises(ProviderRateLimitError) as exc_info:
        adapter.generate_one(_record())
    assert exc_info.value.retry_after_seconds == 2.0

    # ExecutionEngine honours max_requests_per_minute, retries 429, and computes cost from token_usage.
    transport.responses = [
        (429, {"Retry-After": "2"}, '{"error": {"message": "rate limited"}}'),
        _anthropic_ok(blocks=[{"type": "text", "text": "4"}], input_tokens=100, output_tokens=50),
    ]
    sleeps: list[float] = []
    now = [10.0]

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    ds = Dataset(name="tiny", version="1.0", records=[_record()], source_path="memory")
    cfg = ExecutionConfig(
        retry_policy=RetryPolicy(max_attempts=3),
        use_cache=False,
        max_requests_per_minute=60,
        max_retry_after_seconds=5.0,
        pricing=PricingConfig(prompt_cost_per_1k_tokens=0.003, completion_cost_per_1k_tokens=0.015),
    )
    outcome = ExecutionEngine(adapter, cfg, sleep_fn=fake_sleep, clock_fn=fake_clock).execute_dataset(ds)
    assert outcome.completed_record_ids == ["q1"]
    assert outcome.rate_limited_retries == 1
    assert 2.0 in sleeps
    perf = outcome.performance_report.to_dict()
    assert perf["token_usage_summary"]["total_prompt_tokens"] == 100
    assert perf["token_usage_summary"]["total_completion_tokens"] == 50
    assert perf["estimated_cost"]["estimated_total_cost"] == pytest.approx(0.00105)


def test_anthropic_check_connection_and_cli_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-key")
    transport = _FakeTransport(
        [(200, {}, json.dumps({"data": [{"id": "claude-sonnet-4-20250514"}]}))]
    )
    health = AnthropicAdapter(model_name="claude-sonnet-4-20250514", transport_fn=transport).check_connection()
    assert health.available is True
    assert health.details["model_listed"] is True
    assert health.details["available_models"] == ["claude-sonnet-4-20250514"]
    assert len(transport.calls) == 1
    assert transport.calls[0]["method"] == "GET"
    assert transport.calls[0]["url"] == f"{DEFAULT_ANTHROPIC_ENDPOINT}/models?limit=1000"

    inst = _instantiate_provider_from_args_or_profile(
        provider_name="anthropic",
        model_name="claude-sonnet-4-20250514",
        model_version="latest",
        endpoint=None,
        gen_cfg=GenerationConfig(temperature=0.0, max_tokens=64),
        timeout_seconds=15.0,
        extra_prov_cfg={"api_key_env": "MY_ANT_KEY", "system_prompt": "Be concise."},
    )
    assert isinstance(inst, AnthropicAdapter)
    assert inst.system_prompt == "Be concise."
    assert inst._api_key_env == "MY_ANT_KEY"

    assert _resume_key_variable(
        {"model_provider": "anthropic", "generation_configuration": {"endpoint": DEFAULT_ANTHROPIC_ENDPOINT}},
        None,
    ) is None
    with pytest.raises(ConfigurationError, match="proxy.example.com"):
        _resume_key_variable(
            {"model_provider": "anthropic", "generation_configuration": {"endpoint": "https://proxy.example.com/v1"}},
            None,
        )


def test_anthropic_check_connection_finds_model_on_second_page() -> None:
    transport = _FakeTransport([
        _model_page("first+page", has_more=True),
        _model_page("wanted-model", has_more=True),
    ])
    adapter = AnthropicAdapter(
        model_name="wanted-model", api_key_env=None, transport_fn=transport
    )

    health = adapter.check_connection()

    assert health.available is True
    assert health.details["model_listed"] is True
    assert health.details["available_models"] == ["first+page", "wanted-model"]
    assert [call["url"] for call in transport.calls] == [
        f"{DEFAULT_ANTHROPIC_ENDPOINT}/models?limit=1000",
        f"{DEFAULT_ANTHROPIC_ENDPOINT}/models?limit=1000&after_id=first%2Bpage",
    ]


def test_anthropic_check_connection_exhausts_pages_for_missing_model() -> None:
    transport = _FakeTransport([
        _model_page("first-model", has_more=True),
        _model_page("last-model", has_more=False),
    ])
    adapter = AnthropicAdapter(
        model_name="missing-model", api_key_env=None, transport_fn=transport
    )

    health = adapter.check_connection()

    assert health.available is True
    assert health.details["model_listed"] is False
    assert health.details["available_models"] == ["first-model", "last-model"]
    assert "not in its model list" in health.message
    assert len(transport.calls) == 2


@pytest.mark.parametrize("repeated_cursor", [False, True])
def test_anthropic_check_connection_reports_an_incomplete_listing(
    repeated_cursor: bool,
) -> None:
    model_ids = ["same-model"] * 2 if repeated_cursor else [f"model-{i}" for i in range(10)]
    transport = _FakeTransport([_model_page(model_id, has_more=True) for model_id in model_ids])
    adapter = AnthropicAdapter(
        model_name="missing-model", api_key_env=None, transport_fn=transport
    )

    health = adapter.check_connection()

    assert health.available is True
    assert health.details["model_listed"] is False
    assert health.details["available_models"] == model_ids
    assert "model list is incomplete" in health.message
    assert len(transport.calls) == len(model_ids)
