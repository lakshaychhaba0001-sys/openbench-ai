"""Unit tests for v0.3.0 model providers: MockModelProvider, OllamaAdapter, HuggingFaceAdapter, and provider registry."""

from __future__ import annotations

import json
from typing import Any

import pytest

from openbench.adapters import (
    GenerationConfig,
    HuggingFaceAdapter,
    MockModelProvider,
    OllamaAdapter,
    OllamaConnectionError,
    create_provider,
    list_registered_providers,
)
from openbench.adapters.base import format_registered_providers
from openbench.cli import main
from openbench.configuration import ProfileLoader
from openbench.dataset import DatasetRecord
from openbench.exceptions import ConfigurationError


def _sample_record() -> DatasetRecord:
    return DatasetRecord(
        id="prov_001",
        category="reasoning",
        prompt="What is 15 multiplied by 12?",
        expected_answer="180",
    )


def test_provider_registry_lists_builtin_providers_and_creates_instances() -> None:
    """list_registered_providers lists mock, ollama, huggingface_transformers, local_callable, and local_lookup."""
    providers = list_registered_providers()
    names = {p["provider_name"] for p in providers}
    assert {
        "mock",
        "ollama",
        "huggingface_transformers",
        "local_callable",
        "local_lookup",
    }.issubset(names)

    mock_inst = create_provider("mock", model_name="unit-mock")
    assert mock_inst.is_mock is True
    assert mock_inst.model_name == "unit-mock"

    with pytest.raises(ConfigurationError, match="Unknown model provider") as exc:
        create_provider("non_existent_provider_xyz")
    assert str(exc.value).endswith(f"Registered providers: {format_registered_providers()}")


def test_format_registered_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = {
        "ollama": OllamaAdapter,
        "z": OllamaAdapter,
        "mock": MockModelProvider,
        "a": OllamaAdapter,
    }
    monkeypatch.setattr("openbench.adapters.base.PROVIDER_REGISTRY", registry)
    assert format_registered_providers() == "mock, ollama (aliases: a, z)"


def test_unknown_profile_provider_lists_aliases() -> None:
    with pytest.raises(ConfigurationError) as exc:
        ProfileLoader.validate_dict({"name": "test", "provider": {"name": "missing"}})
    assert str(exc.value).endswith(f"Registered providers: {format_registered_providers()}")


def test_mock_provider_deterministic_and_explicitly_labeled_mock() -> None:
    """MockModelProvider generates deterministic outputs and permanently marks is_mock=True."""
    rec = _sample_record()
    mock = MockModelProvider(
        model_name="mock-v1",
        use_expected_answer=True,
        simulated_latency_ms=1.0,
    )
    resp = mock.generate_one(rec)
    assert resp.id == "prov_001"
    assert resp.response == "180"
    assert resp.token_usage is not None
    assert mock.reproducibility_metadata()["is_mock"] is True
    assert mock.check_connection().available is True


def test_ollama_adapter_non_streaming_and_streaming_with_mock_transport() -> None:
    """OllamaAdapter normalizes both non-streaming JSON and streaming NDJSON responses and extracts tokens."""
    rec = _sample_record()

    # 1. Non-streaming transport
    def mock_transport_sync(url: str, payload: dict[str, Any] | None, timeout: float) -> Any:
        if url.endswith("/api/tags"):
            return {"models": [{"name": "llama3.2:latest"}]}
        assert payload is not None
        assert payload["model"] == "llama3.2"
        return {
            "response": "180",
            "done": True,
            "prompt_eval_count": 9,
            "eval_count": 2,
        }

    adapter = OllamaAdapter(
        model_name="llama3.2",
        endpoint="http://localhost:11434",
        transport_fn=mock_transport_sync,
    )
    health = adapter.check_connection()
    assert health.available is True
    assert health.details["model_installed"] is True

    item = adapter.generate_one(rec)
    assert item.response == "180"
    assert item.token_usage == {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}

    # 2. Streaming NDJSON transport
    def mock_transport_stream(url: str, payload: dict[str, Any] | None, timeout: float) -> Any:
        return [
            json.dumps({"response": "1", "done": False}),
            json.dumps({"response": "80", "done": True, "prompt_eval_count": 9, "eval_count": 2}),
        ]

    stream_adapter = OllamaAdapter(
        model_name="llama3.2",
        generation_config=GenerationConfig(stream=True),
        transport_fn=mock_transport_stream,
    )
    stream_item = stream_adapter.generate_one(rec)
    assert stream_item.response == "180"
    assert stream_item.token_usage == {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}


def test_ollama_adapter_clear_connection_error_when_server_unreachable() -> None:
    """OllamaAdapter returns available=False on check_connection and raises OllamaConnectionError when server is down."""
    rec = _sample_record()
    # Port 19999 on localhost is unused. Linux and macOS refuse the connection at once, but Windows
    # retries a refused connection for about two seconds, so a short timeout would turn the
    # refusal into a timeout there.
    adapter = OllamaAdapter(
        model_name="llama3.2",
        endpoint="http://127.0.0.1:19999",
        timeout_seconds=10,
    )
    health = adapter.check_connection()
    assert health.available is False
    assert "127.0.0.1:19999" in health.message

    with pytest.raises(OllamaConnectionError, match="Could not connect to Ollama server"):
        adapter.generate_one(rec)


def test_huggingface_adapter_check_connection_and_no_auto_download() -> None:
    """HuggingFaceAdapter enforces local_files_only=True by default and reports missing dependency cleanly."""
    hf = HuggingFaceAdapter(model_id="gpt2", revision="main")
    assert hf.inference_config["local_files_only"] is True
    health = hf.check_connection()
    assert health.available is False
    assert "transformers" in health.message


def test_provider_list_exposes_aliases_in_text_and_json(capsys):
    import json

    from openbench.cli import main

    assert main(["providers", "list", "--format", "json"]) == 0
    providers = {p["provider_name"]: p for p in json.loads(capsys.readouterr().out)}
    assert providers["openai_compatible"]["aliases"] == ["openai", "openai-compatible"]
    assert providers["mock"]["aliases"] == []
    assert main(["providers", "list"]) == 0
    assert "openai_compatible (aliases: openai, openai-compatible)" in capsys.readouterr().out


def test_a_provider_that_needs_a_function_says_that_it_is_for_python(tmp_path, capsys) -> None:
    """A command and a test file can't give it one. Python code that expects a TypeError still gets it."""
    for expected in (ConfigurationError, TypeError):
        with pytest.raises(expected, match="'local_callable' can only be used from Python, because it needs generate_fn"):
            create_provider("local_callable", model_name="x")
    with pytest.raises(TypeError, match="model_name"):
        create_provider("local_callable")  # this one is a slip in the code that calls it

    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "q1.md").write_text("What is 1 plus 1?\n", encoding="utf-8")
    (tmp_path / "tasks" / "q1.answer.md").write_text("2\n", encoding="utf-8")
    test = {
        "suite_version": 1, "name": "t", "tasks": "tasks/", "gap": 0.2, "metrics": ["accuracy"],
        "models": [{"id": "a", "provider": "local_callable", "model": "a"}, {"id": "b", "provider": "mock", "model": "b"}],
    }
    (tmp_path / "test.json").write_text(json.dumps(test), encoding="utf-8")
    assert main(["suite", "run", str(tmp_path / "test.json"), "--dry-run"]) == 2
    error = capsys.readouterr().err
    assert "'local_callable' can only be used from Python" in error and "Unexpected" not in error
