"""Unit tests for the native Google Gemini API adapter (#285) using fake transport_fn only."""

from __future__ import annotations

import json
from typing import Any

import pytest

from openbench.adapters import (
    DEFAULT_GEMINI_API_KEY_ENV,
    DEFAULT_GEMINI_ENDPOINT,
    GeminiAdapter,
    GeminiConnectionError,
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


def _gemini_ok(
    parts: list[dict[str, Any]] | None = None,
    *,
    prompt_tokens: int = 12,
    candidates_tokens: int = 4,
    total_tokens: int = 16,
    include_usage: bool = True,
) -> tuple[int, dict[str, str], str]:
    body: dict[str, Any] = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": parts if parts is not None else [{"text": "4"}],
                },
                "finishReason": "STOP",
            }
        ]
    }
    if include_usage:
        body["usageMetadata"] = {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": candidates_tokens,
            "totalTokenCount": total_tokens,
        }
    return 200, {}, json.dumps(body)


def test_gemini_adapter_is_registered() -> None:
    names = [p["provider_name"] for p in list_registered_providers()]
    assert "gemini" in names
    inst = create_provider("gemini", model_name="gemini-2.5-flash")
    assert isinstance(inst, GeminiAdapter)
    assert inst.endpoint == DEFAULT_GEMINI_ENDPOINT


def test_gemini_successful_call_shape_headers_text_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTOM_GEMINI_KEY", "AIza-secret-123")
    transport = _FakeTransport(
        [
            _gemini_ok(
                parts=[{"text": "Hello "}, {"text": "world!"}],
                prompt_tokens=18,
                candidates_tokens=7,
                total_tokens=25,
            )
        ]
    )
    adapter = GeminiAdapter(
        model_name="gemini-2.5-flash",
        api_key_env="CUSTOM_GEMINI_KEY",
        generation_config=GenerationConfig(
            temperature=0.2,
            max_tokens=128,
            stop_sequences=["STOP"],
        ),
        transport_fn=transport,
    )

    item = adapter.generate_one(_record(prompt="Say hello."))
    assert item.response == "Hello world!"
    assert item.token_usage == {
        "prompt_tokens": 18,
        "completion_tokens": 7,
        "total_tokens": 25,
    }

    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == f"{DEFAULT_GEMINI_ENDPOINT}/models/gemini-2.5-flash:generateContent"
    assert "AIza-secret-123" not in call["url"]
    assert "key=" not in call["url"]
    assert call["headers"]["x-goog-api-key"] == "AIza-secret-123"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["payload"] == {
        "contents": [{"role": "user", "parts": [{"text": "Say hello."}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 128,
            "stopSequences": ["STOP"],
        },
    }
    assert "systemInstruction" not in call["payload"]

    # Secret value and env var name must never leak into stored metadata.
    stored = json.dumps([adapter.inference_config, adapter.reproducibility_metadata()])
    assert "AIza-secret-123" not in stored
    assert "CUSTOM_GEMINI_KEY" not in stored


def test_gemini_system_prompt_goes_to_system_instruction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DEFAULT_GEMINI_API_KEY_ENV, "AIza-default")
    transport = _FakeTransport([_gemini_ok()])
    adapter = GeminiAdapter(
        model_name="gemini-2.5-flash",
        system_prompt="Answer concisely.",
        transport_fn=transport,
    )

    item = adapter.generate_one(_record())
    assert item.response == "4"
    payload = transport.calls[0]["payload"]
    assert payload["systemInstruction"] == {"parts": [{"text": "Answer concisely."}]}
    assert payload["contents"] == [{"role": "user", "parts": [{"text": "What is 2+2?"}]}]


def test_gemini_missing_api_key_env_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_GEMINI_KEY", raising=False)
    transport = _FakeTransport([_gemini_ok()])
    adapter = GeminiAdapter(
        model_name="gemini-2.5-flash",
        api_key_env="MISSING_GEMINI_KEY",
        transport_fn=transport,
    )

    with pytest.raises(ConfigurationError, match="MISSING_GEMINI_KEY"):
        adapter.generate_one(_record())
    assert transport.calls == []


def test_gemini_error_blocked_and_empty_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-key")
    transport = _FakeTransport(
        [
            (403, {}, '{"error": {"code": 403, "message": "API key not valid"}}'),
            (500, {}, '{"error": {"message": "backend failure"}}'),
            (200, {}, '{"promptFeedback": {"blockReason": "SAFETY"}}'),
            (200, {}, '{"candidates": []}'),
            (200, {}, '{"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}'),
            (200, {}, '{"candidates": [{"finishReason": "STOP", "content": {"parts": []}}]}'),
            (200, {}, "not json"),
        ]
    )
    adapter = GeminiAdapter(model_name="gemini-2.5-flash", transport_fn=transport)

    with pytest.raises(GeminiConnectionError, match="GEMINI_API_KEY"):
        adapter.generate_one(_record())
    with pytest.raises(GeminiConnectionError, match="HTTP 500"):
        adapter.generate_one(_record())
    # v0.6.1: a blocked prompt and an answer without text are empty answers, as with every other provider.
    blocked = adapter.generate_one(_record())
    assert (blocked.response, blocked.empty_reason) == ("", "the provider blocked the prompt (SAFETY)")
    with pytest.raises(GeminiConnectionError, match="no candidates"):
        adapter.generate_one(_record())
    assert adapter.generate_one(_record()).empty_reason == "the answer has no text (SAFETY)"
    assert adapter.generate_one(_record()).empty_reason == "the answer has no text (STOP)"
    with pytest.raises(GeminiConnectionError, match="not valid JSON"):
        adapter.generate_one(_record())


def test_gemini_rate_limit_retries_and_cost_estimation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-key")
    transport = _FakeTransport(
        [
            (429, {"Retry-After": "2"}, '{"error": {"message": "quota exceeded"}}'),
            _gemini_ok(parts=[{"text": "4"}], prompt_tokens=100, candidates_tokens=50, total_tokens=150),
        ]
    )
    adapter = GeminiAdapter(model_name="gemini-2.5-flash", transport_fn=transport)

    with pytest.raises(ProviderRateLimitError) as exc_info:
        adapter.generate_one(_record())
    assert exc_info.value.retry_after_seconds == 2.0

    transport.responses = [
        (429, {"Retry-After": "2"}, '{"error": {"message": "quota exceeded"}}'),
        _gemini_ok(parts=[{"text": "4"}], prompt_tokens=100, candidates_tokens=50, total_tokens=150),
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
        pricing=PricingConfig(prompt_cost_per_1k_tokens=0.001, completion_cost_per_1k_tokens=0.004),
    )
    outcome = ExecutionEngine(adapter, cfg, sleep_fn=fake_sleep, clock_fn=fake_clock).execute_dataset(ds)
    assert outcome.completed_record_ids == ["q1"]
    assert outcome.rate_limited_retries == 1
    assert 2.0 in sleeps
    perf = outcome.performance_report.to_dict()
    assert perf["token_usage_summary"]["total_prompt_tokens"] == 100
    assert perf["token_usage_summary"]["total_completion_tokens"] == 50
    assert perf["estimated_cost"]["estimated_total_cost"] == pytest.approx(0.0003)


def test_gemini_check_connection_and_cli_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-key")
    transport = _FakeTransport(
        [(200, {}, json.dumps({"models": [{"name": "models/gemini-2.5-flash"}]}))]
    )
    health = GeminiAdapter(model_name="gemini-2.5-flash", transport_fn=transport).check_connection()
    assert health.available is True
    assert health.details["model_listed"] is True
    assert health.details["available_models"] == ["gemini-2.5-flash"]
    assert transport.calls[0]["method"] == "GET"
    assert transport.calls[0]["url"] == f"{DEFAULT_GEMINI_ENDPOINT}/models?pageSize=1000"

    inst = _instantiate_provider_from_args_or_profile(
        provider_name="gemini",
        model_name="gemini-2.5-flash",
        model_version="latest",
        endpoint=None,
        gen_cfg=GenerationConfig(temperature=0.0, max_tokens=64),
        timeout_seconds=15.0,
        extra_prov_cfg={"api_key_env": "MY_GEM_KEY", "system_prompt": "Be concise."},
    )
    assert isinstance(inst, GeminiAdapter)
    assert inst.system_prompt == "Be concise."
    assert inst._api_key_env == "MY_GEM_KEY"

    assert _resume_key_variable(
        {"model_provider": "gemini", "generation_configuration": {"endpoint": DEFAULT_GEMINI_ENDPOINT}},
        None,
    ) is None
    with pytest.raises(ConfigurationError, match="proxy.example.com"):
        _resume_key_variable(
            {"model_provider": "gemini", "generation_configuration": {"endpoint": "https://proxy.example.com/v1beta"}},
            None,
        )


def _gemini_model_page(model_id: str, next_page_token: str | None = None) -> tuple[int, dict[str, str], str]:
    body: dict[str, Any] = {"models": [{"name": f"models/{model_id}"}]}
    if next_page_token is not None:
        body["nextPageToken"] = next_page_token
    return 200, {}, json.dumps(body)


def test_gemini_check_connection_finds_model_on_second_page() -> None:
    transport = _FakeTransport([
        _gemini_model_page("first-model", next_page_token="page+2"),
        _gemini_model_page("wanted-model", next_page_token="page+3"),
    ])
    adapter = GeminiAdapter(model_name="wanted-model", api_key_env=None, transport_fn=transport)

    health = adapter.check_connection()

    assert health.available is True
    assert health.details["model_listed"] is True
    assert health.details["available_models"] == ["first-model", "wanted-model"]
    assert [call["url"] for call in transport.calls] == [
        f"{DEFAULT_GEMINI_ENDPOINT}/models?pageSize=1000",
        f"{DEFAULT_GEMINI_ENDPOINT}/models?pageSize=1000&pageToken=page%2B2",
    ]


def test_gemini_check_connection_exhausts_pages_for_missing_model() -> None:
    transport = _FakeTransport([
        _gemini_model_page("first-model", next_page_token="page-2"),
        _gemini_model_page("last-model", next_page_token=None),
    ])
    adapter = GeminiAdapter(model_name="missing-model", api_key_env=None, transport_fn=transport)

    health = adapter.check_connection()

    assert health.available is True
    assert health.details["model_listed"] is False
    assert health.details["available_models"] == ["first-model", "last-model"]
    assert "not in its model list" in health.message
    assert len(transport.calls) == 2


@pytest.mark.parametrize("repeated_token", [False, True])
def test_gemini_check_connection_reports_an_incomplete_listing(repeated_token: bool) -> None:
    pages = (
        [_gemini_model_page("m1", "tok"), _gemini_model_page("m2", "tok")]
        if repeated_token
        else [_gemini_model_page(f"model-{i}", f"tok-{i}") for i in range(10)]
    )
    transport = _FakeTransport(pages)
    adapter = GeminiAdapter(model_name="missing-model", api_key_env=None, transport_fn=transport)

    health = adapter.check_connection()

    assert health.available is True
    assert health.details["model_listed"] is False
    assert "model list is incomplete" in health.message
    assert len(transport.calls) == len(pages)


@pytest.mark.parametrize("thoughts", [0, 3, -1, True, None])
def test_gemini_reasoning_tokens_are_optional(thoughts: Any) -> None:
    usage: dict[str, Any] = {
        "promptTokenCount": 10,
        "candidatesTokenCount": 5,
        "totalTokenCount": 15 + (thoughts if thoughts in (0, 3) else 0),
    }
    if thoughts is not None:
        usage["thoughtsTokenCount"] = thoughts
    body = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "4"}]}, "finishReason": "STOP"}],
        "usageMetadata": usage,
    }
    adapter = GeminiAdapter(
        model_name="gemini-2.5-flash",
        api_key_env=None,
        transport_fn=_FakeTransport([(200, {}, json.dumps(body))]),
    )
    item = adapter.generate_one(_record())
    if thoughts in (0, 3):
        assert item.token_usage == {
            "prompt_tokens": 10,
            "completion_tokens": 5 + thoughts,
            "total_tokens": 15 + thoughts,
            "reasoning_tokens": thoughts,
        }
    else:
        assert item.token_usage == {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }
