"""Models that don't take a temperature: it is left out, and everything that is stored says so (v0.6.0)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openbench.adapters import (
    AnthropicAdapter,
    GeminiAdapter,
    GenerationConfig,
    OpenAICompatibleAdapter,
)
from openbench.adapters._http import refused_settings
from openbench.cache import ResponseCache
from openbench.cli import _generation_config_from_stored
from openbench.dataset import Dataset, DatasetLoader, DatasetRecord
from openbench.evaluator import EvaluationConfig
from openbench.exceptions import OpenBenchError
from openbench.execution import ExecutionConfig, ExecutionEngine, RetryPolicy
from openbench.experiments import ExperimentManager
from openbench.look_history import model_key
from openbench.performance import PricingConfig
from openbench.reuse import _what_differs
from openbench.spend_guard import SpendGuard

ENDPOINT = "http://127.0.0.1:9/v1"


def _tasks(count: int = 4) -> Dataset:
    return Dataset(name="t", source_path="memory://t", version="1", records=[
        DatasetRecord(id=f"t{i}", category="c", prompt=f"{i}?", expected_answer="yes") for i in range(count)
    ])


class Server:
    """Answers "yes", unless the request has a setting that the model doesn't take."""

    def __init__(self, *refuses: str, style: str = "openai") -> None:
        self.refuses, self.style = refuses, style
        self.requests: list[dict] = []
        self.answered = 0

    def __call__(self, method, url, payload, headers, timeout):
        self.requests.append(payload)
        for name in self.refuses:
            if name in payload and not (name == "temperature" and payload[name] == 1):
                return 400, {}, json.dumps({"error": self.error(name)})
        self.answered += 1
        if self.style == "anthropic":
            return 200, {}, json.dumps({
                "content": [{"type": "text", "text": "yes"}], "usage": {"input_tokens": 10, "output_tokens": 5},
            })
        return 200, {}, json.dumps({
            "choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })

    def error(self, name: str) -> dict:
        if self.style == "anthropic":
            return {"type": "invalid_request_error", "message": f"`{name}` is deprecated for this model."}
        if name == "max_tokens":
            return {
                "message": "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
                "param": name, "code": "unsupported_parameter",
            }
        return {
            "message": f"Unsupported value: '{name}' does not support 0.0 with this model. Only the default (1) value is supported.",
            "param": name, "code": "unsupported_value",
        }


def _anthropic(server: Server, monkeypatch, **settings) -> AnthropicAdapter:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    return AnthropicAdapter("new", transport_fn=server, generation_config=GenerationConfig(**settings))


def _openai(server: Server, **settings) -> OpenAICompatibleAdapter:
    return OpenAICompatibleAdapter("new", endpoint=ENDPOINT, transport_fn=server, generation_config=GenerationConfig(**settings))


def _run(adapter, tasks: Dataset, folder: Path, **options):
    config = ExecutionConfig(retry_policy=RetryPolicy(max_attempts=3, initial_backoff_seconds=0.0), **options)
    return ExecutionEngine(adapter, config, ResponseCache(cache_dir=folder)).execute_dataset(tasks)


def test_a_refused_temperature_is_left_out_once_and_the_run_says_so(tmp_path, monkeypatch, capsys):
    server = Server("temperature", style="anthropic")
    outcome = _run(_anthropic(server, monkeypatch), _tasks(), tmp_path)
    assert outcome.failed_record_ids == [] and (server.answered, len(server.requests)) == (4, 5)
    assert outcome.performance_report.retry_count == 0
    stored = outcome.response_set.inference_config
    assert stored["temperature"] is None and stored["left_out"] == {"temperature": 0.0}
    assert capsys.readouterr().err.count("takes no temperature of 0") == 1


def test_gemini_goes_without_a_temperature_too(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    asked = []

    def transport(method, url, payload, headers, timeout):
        asked.append(payload["generationConfig"])
        if "temperature" in asked[-1]:
            return 400, {}, json.dumps({"error": {"code": 400, "message": "temperature is not supported by this model."}})
        return 200, {}, json.dumps({"candidates": [{"content": {"parts": [{"text": "yes"}]}, "finishReason": "STOP"}]})

    outcome = _run(GeminiAdapter("new", transport_fn=transport), _tasks(), tmp_path)
    assert outcome.failed_record_ids == [] and len(asked) == 5
    assert outcome.response_set.inference_config["temperature"] is None


def test_everything_that_a_reasoning_model_refuses_at_once(tmp_path):
    server = Server("max_tokens", "temperature", "top_p")
    outcome = _run(_openai(server, max_tokens=700), _tasks(), tmp_path)
    assert outcome.failed_record_ids == [] and (server.answered, len(server.requests)) == (4, 7)
    last = server.requests[-1]
    assert last["max_completion_tokens"] == 700 and not {"max_tokens", "temperature", "top_p"} & set(last)
    assert set(outcome.response_set.inference_config["left_out"]) == {"temperature", "top_p"}


def test_the_same_question_is_answered_from_the_cache_and_still_says_so(tmp_path, monkeypatch, capsys):
    server = Server("temperature", style="anthropic")
    _run(_anthropic(server, monkeypatch), _tasks(), tmp_path)
    capsys.readouterr()
    server.requests.clear()
    outcome = _run(_anthropic(server, monkeypatch), _tasks(6), tmp_path)
    # Two new tasks, and not one request with a temperature.
    assert [r.get("temperature") for r in server.requests] == [None, None]
    assert outcome.response_set.inference_config["temperature"] is None
    assert "takes no temperature" in capsys.readouterr().err
    # Another temperature is another question.
    server.requests.clear()
    outcome = _run(_anthropic(server, monkeypatch, temperature=1.0), _tasks(), tmp_path)
    assert len(server.requests) == 4 and outcome.response_set.inference_config["temperature"] == 1.0


def test_a_temperature_that_somebody_chose_is_never_left_out(tmp_path, monkeypatch):
    server = Server("temperature", style="anthropic")
    outcome = _run(_anthropic(server, monkeypatch, temperature=0.7), _tasks(1), tmp_path)
    assert outcome.failed_record_ids == ["t0"] and all(r["temperature"] == 0.7 for r in server.requests)
    outcome = _run(_anthropic(server, monkeypatch, extra_options={"temperature": 0.0}), _tasks(1), tmp_path)
    assert outcome.failed_record_ids == ["t0"]


def test_one_run_never_mixes_answers_with_and_without_a_temperature(tmp_path, monkeypatch):
    server = Server(style="anthropic")
    _run(_anthropic(server, monkeypatch), _tasks(2), tmp_path)
    server.refuses = ("temperature",)
    outcome = _run(_anthropic(server, monkeypatch), _tasks(3), tmp_path)
    assert outcome.failed_record_ids == ["t2"]
    assert "--fresh" in outcome.execution_logs[-1]["error_message"]
    assert outcome.response_set.inference_config["temperature"] == 0.0


def test_several_requests_at_once(tmp_path):
    server = Server("temperature")
    outcome = _run(_openai(server), _tasks(40), tmp_path, concurrency=8)
    assert outcome.failed_record_ids == [] and server.answered == 40 and len(server.requests) <= 48


def test_a_refused_request_costs_nothing_and_the_limit_holds(tmp_path):
    prices = PricingConfig(prompt_cost_per_1k_tokens=1000.0, completion_cost_per_1k_tokens=1000.0)
    server = Server("temperature")
    guard = SpendGuard(limit=60.0, currency=prices.currency)
    engine = ExecutionEngine(
        _openai(server, max_tokens=10), ExecutionConfig(pricing=prices), ResponseCache(cache_dir=tmp_path), spend_guard=guard
    )
    engine.execute_dataset(_tasks(10))
    assert guard.stopped and guard.spent == 15.0 * server.answered <= 60.0
    assert len(server.requests) == server.answered + 1


@pytest.mark.parametrize(("message", "expected"), [
    ("`temperature` is deprecated for this model.", ("temperature",)),
    ("temperature: Extra inputs are not permitted", ("temperature",)),
    ("`temperature` may only be set to 1 when thinking is enabled.", ("temperature",)),
    ("Unsupported parameter: 'top_p' is not supported with this model.", ("top_p",)),
    ("`temperature` and `top_p` cannot both be specified for this model.", ("temperature", "top_p")),
    ("temperature must be 1 for this model", ("temperature",)),
    ("`temperature` must be strictly positive", ("temperature",)),
    ("`top_p` must be > 0.0 and < 1.0", ("top_p",)),
    ("temperature is not available for this model", ("temperature",)),
    ("temperature is fixed at 1", ("temperature",)),
    ("temperature: range: 0..1", ()),
    ("temperature must be between 0 and 1", ()),
    ("temperature must be 1 or less", ()),
    ("max_tokens is too large: 9000. This model supports at most 4096 completion tokens", ()),
    ("max_tokens: 9000 > 4096, which is not allowed", ()),
    ("The model `x` has been deprecated", ()),
    ("reasoning_temperature is not supported", ()),
])
def test_which_errors_are_about_a_setting_that_the_model_doesnt_take(message, expected):
    assert refused_settings(json.dumps({"error": {"message": message}})) == expected
    assert refused_settings(message) == expected


def test_a_model_without_room_to_answer_is_asked_only_once(tmp_path, monkeypatch):
    calls = []

    def thinks_only(method, url, payload, headers, timeout):
        calls.append(payload)
        return 200, {}, json.dumps({"content": [{"type": "thinking", "thinking": "hm"}], "stop_reason": "max_tokens"})

    outcome = _run(_anthropic(thinks_only, monkeypatch), _tasks(1), tmp_path)
    assert outcome.failed_record_ids == ["t0"] and len(calls) == 1
    assert "all 256 output tokens" in outcome.execution_logs[0]["error_message"]


def test_the_error_of_a_plain_call_stands(monkeypatch):
    with pytest.raises(OpenBenchError, match="deprecated"):
        _anthropic(Server("temperature", style="anthropic"), monkeypatch).generate_one(_tasks(1).records[0])


@pytest.mark.parametrize("answered_before", [2, 0])
def test_a_resumed_run_goes_on_in_the_same_way(tmp_path, answered_before):
    path = tmp_path / "t.jsonl"
    path.write_text("".join(
        json.dumps({"id": f"t{i}", "category": "c", "prompt": f"{i}?", "expected_answer": "yes"}) + "\n" for i in range(4)
    ), encoding="utf-8")
    tasks = DatasetLoader.load(path)
    server = Server("temperature", "top_p")

    def breaks(method, url, payload, headers, timeout):
        if server.answered >= answered_before:
            return 500, {}, "{}"
        return server(method, url, payload, headers, timeout)

    manager = ExperimentManager(experiments_root=tmp_path / "runs")
    once = ExecutionConfig(use_cache=False, retry_policy=RetryPolicy(max_attempts=1))
    adapter = OpenAICompatibleAdapter("new", endpoint=ENDPOINT, transport_fn=breaks)
    record, _, _ = manager.execute_and_record(tasks, adapter, EvaluationConfig(metric_names=["accuracy"]), once)
    assert record.completed_items == answered_before
    server.requests.clear()
    adapter = OpenAICompatibleAdapter(
        "new", endpoint=ENDPOINT, transport_fn=server,
        generation_config=_generation_config_from_stored(record.generation_configuration),
    )
    resumed, _, _ = manager.resume_run(record.run_id, provider=adapter)
    assert (resumed.completed_items, server.answered) == (4, 4)
    assert resumed.generation_configuration["left_out"] == {"temperature": 0.0, "top_p": 1.0}
    if answered_before:
        assert not any("temperature" in request for request in server.requests)
    # A new test of the same model with the same settings finds these answers.
    fresh = OpenAICompatibleAdapter("new", endpoint=ENDPOINT, transport_fn=server)
    differences = _what_differs([resumed], fresh, resumed.lineage["record_content_sha256"], 1, None, None)
    assert not any("settings" in difference for difference in differences)
    assert model_key("p", "new", "1", fresh.inference_config) == model_key("p", "new", "1", adapter.inference_config)
