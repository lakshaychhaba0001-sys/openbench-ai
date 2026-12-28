"""Unit tests for security & privacy controls: token redaction, URL validation, privacy mode, and path checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openbench.exceptions import ConfigurationError
from openbench.security import (
    redact_prompt_if_private,
    redact_sensitive_data,
    sanitize_error_message,
    validate_endpoint_url,
    validate_safe_output_path,
)


def test_redact_sensitive_data_and_sanitize_error_messages() -> None:
    """API keys, bearer tokens, and URL credentials are scrubbed from dicts and error strings."""
    raw_cfg = {
        "model": "llama3",
        "api_key": "sk-1234567890abcdef123456",
        "nested": {"auth_token": "hf_secret9876543210"},
    }
    cleaned = redact_sensitive_data(raw_cfg)
    assert cleaned["api_key"] == "[REDACTED]"
    assert cleaned["nested"]["auth_token"] == "[REDACTED]"

    raw_err = "Request to https://user:my_pass@example.com failed with Bearer eyJhbGciOiJIUzI1NiJ9 and key sk-abcdef1234567890"
    sanitized = sanitize_error_message(raw_err)
    assert "my_pass" not in sanitized
    assert "eyJhbGciOiJIUzI1NiJ9" not in sanitized
    assert "sk-abcdef1234567890" not in sanitized
    assert "[REDACTED]" in sanitized


def test_validate_endpoint_url_blocks_unsafe_schemes_and_remote_plain_http() -> None:
    """validate_endpoint_url permits localhost HTTP and remote HTTPS, but blocks file://, credentials, and remote HTTP."""
    assert validate_endpoint_url("http://localhost:11434/") == "http://localhost:11434"
    assert validate_endpoint_url("https://api.example.org/v1") == "https://api.example.org/v1"

    with pytest.raises(ConfigurationError, match="Unsupported URL scheme"):
        validate_endpoint_url("file:///etc/passwd")

    with pytest.raises(ConfigurationError, match="Embedding credentials"):
        validate_endpoint_url("https://admin:secret@example.org")

    with pytest.raises(ConfigurationError, match="Plain HTTP is only allowed for loopback"):
        validate_endpoint_url("http://remote-llm.example.org:11434")


def test_privacy_mode_redacts_prompt_content() -> None:
    """redact_prompt_if_private replaces sensitive prompt text with a SHA-256 fingerprint when enabled."""
    sensitive_prompt = "Patient SSN 000-11-2222 clinical note"
    assert redact_prompt_if_private(sensitive_prompt, privacy_mode=False) == sensitive_prompt

    masked = redact_prompt_if_private(sensitive_prompt, privacy_mode=True)
    assert "000-11-2222" not in masked
    assert masked.startswith("[REDACTED_CONTENT sha256=")


def test_validate_safe_output_path_prevents_workspace_escape(tmp_path: Path) -> None:
    """validate_safe_output_path rejects paths escaping allowed_root or containing null bytes."""
    safe_child = tmp_path / "results" / "out.json"
    assert validate_safe_output_path(safe_child, allowed_root=tmp_path) == safe_child

    with pytest.raises(ConfigurationError, match="escapes restricted workspace root"):
        validate_safe_output_path(tmp_path.parent / "outside.json", allowed_root=tmp_path)


def test_bare_auth_scheme_words_in_prose_are_not_redacted() -> None:
    """Regression: ordinary prose such as 'bearer tokens' must survive; real credentials must not."""
    from openbench.security import sanitize_error_message

    assert sanitize_error_message("Never log API keys or bearer tokens.") == (
        "Never log API keys or bearer tokens."
    )
    assert sanitize_error_message("This covers basic refusal patterns.") == (
        "This covers basic refusal patterns."
    )
    assert "[REDACTED]" in sanitize_error_message("Authorization: Bearer abcdef")
    assert "[REDACTED]" in sanitize_error_message("Bearer eyJhbGciOiJIUzI1NiJ9.e30.sig")
    assert "[REDACTED]" in sanitize_error_message("header was Basic dXNlcjpwYXNz")


def test_a_key_is_taken_out_of_every_error(monkeypatch):
    from openbench.adapters._http import handle_json_response
    from openbench.adapters.openai_compatible import OpenAICompatibleConnectionError

    key = 'made up "key" with spaces'
    monkeypatch.setenv("SOME_KEY", key)
    for status, body in (
        (200, f"not JSON {key}"),
        (500, json.dumps({"error": {"message": f"key {key}"}})),
        (401, json.dumps({"error": {"message": json.dumps({"key": key})}})),
        (400, key),
    ):
        with pytest.raises(OpenAICompatibleConnectionError) as error:
            handle_json_response(
                "https://example.com", status, {}, body,
                connection_error_cls=OpenAICompatibleConnectionError, api_key_env="SOME_KEY",
            )
        assert "made up" not in str(error.value)


def test_a_key_with_a_line_break_isnt_repeated(monkeypatch):
    from openbench.adapters.openai_compatible import OpenAICompatibleAdapter
    from openbench.exceptions import ConfigurationError

    monkeypatch.setenv("SOME_KEY", "plain\nword")
    adapter = OpenAICompatibleAdapter("m", endpoint="http://127.0.0.1:1/v1", api_key_env="SOME_KEY")
    with pytest.raises(ConfigurationError) as error:
        adapter._request("GET", "/models")
    assert "plain\nword" not in str(error.value) and "word'" not in str(error.value)


def test_a_schema_cant_make_openbench_fetch_anything(monkeypatch):
    pytest.importorskip("jsonschema")
    import urllib.request

    from openbench.dataset import DatasetRecord
    from openbench.metrics.structured_output import StructuredOutputMetric

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: pytest.fail("something was fetched"))
    for place in ("https://example.com/schema.json", "file:///etc/hosts"):
        record = DatasetRecord(
            id="a", category="c", prompt="p", expected_answer="{}", metadata={"expected_schema": {"$ref": place}}
        )
        result = StructuredOutputMetric().compute_item(record, "{}")
        assert "isn't fetched" in str(result)
