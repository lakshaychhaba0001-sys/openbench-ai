"""Native Anthropic Messages API adapter (standard library only).

Connects to Anthropic's ``POST {endpoint}/messages`` and ``GET {endpoint}/models``
endpoints using only Python's standard ``urllib.request`` and ``json`` modules.

Security:
- The API key is read from an environment variable at request time. Only the variable
  name is accepted; the key value is never stored on the adapter, in ``inference_config``,
  in caches, logs, run directories, or reports.
- Endpoints are validated with :func:`openbench.security.validate_endpoint_url`.
"""

from __future__ import annotations

import os
import time
from typing import Any
from urllib.parse import urlencode

from openbench.adapters._http import TransportFn, request_json
from openbench.adapters.base import BaseModelAdapter, GenerationConfig, ProviderHealthStatus
from openbench.dataset import DatasetRecord
from openbench.empty_answers import ANSWER_BLOCKED, blocked_halfway, empty_reason
from openbench.evaluator import ResponseItem
from openbench.exceptions import ConfigurationError, NoRoomForAnswerError, OpenBenchError
from openbench.security import sanitize_error_message, validate_endpoint_url

DEFAULT_ANTHROPIC_ENDPOINT = "https://api.anthropic.com/v1"
DEFAULT_ANTHROPIC_API_KEY_ENV = "ANTHROPIC_API_KEY"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
_MAX_MODEL_PAGES = 10


class AnthropicConnectionError(OpenBenchError):
    """Raised when the Anthropic API cannot be reached or returns an error."""


class AnthropicAdapter(BaseModelAdapter):
    """Adapter for Anthropic's native ``/v1/messages`` API."""

    provider_name = "anthropic"
    description = "Native Anthropic Messages API (/v1/messages, standard library only)."
    is_experimental = False
    is_mock = False
    supports_generation_seed = False
    can_leave_out = ("temperature",)

    def __init__(
        self,
        model_name: str,
        model_version: str = "latest",
        endpoint: str = DEFAULT_ANTHROPIC_ENDPOINT,
        api_key_env: str | None = DEFAULT_ANTHROPIC_API_KEY_ENV,
        generation_config: GenerationConfig | None = None,
        timeout_seconds: float = 30.0,
        allow_remote_http: bool = False,
        system_prompt: str | None = None,
        anthropic_version: str = DEFAULT_ANTHROPIC_VERSION,
        transport_fn: TransportFn | None = None,
    ) -> None:
        validated = validate_endpoint_url(endpoint, allow_remote_http=allow_remote_http)
        if not isinstance(anthropic_version, str) or not anthropic_version.strip():
            raise ConfigurationError("anthropic_version must be a non-empty string")
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env.strip()):
            raise ConfigurationError("api_key_env must be a non-empty environment variable name or None")

        inference: dict[str, Any] = {"endpoint": validated, "api": "messages"}
        if system_prompt:
            inference["system_prompt"] = system_prompt
        super().__init__(
            model_name=model_name,
            model_version=model_version,
            generation_config=generation_config,
            timeout_seconds=timeout_seconds,
            inference_config=inference,
        )
        self.endpoint = validated
        # Only the variable *name* is kept; the value is read per request and never stored.
        self._api_key_env = api_key_env.strip() if api_key_env else None
        self.system_prompt = system_prompt
        self.anthropic_version = anthropic_version.strip()
        self._transport_fn = transport_fn

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "anthropic-version": self.anthropic_version,
        }
        if self._api_key_env:
            key = os.environ.get(self._api_key_env, "").strip()
            if not key:
                raise ConfigurationError(
                    f"Missing API key for provider '{self.provider_name}': "
                    f"set the {self._api_key_env} environment variable "
                    "(or pass --api-key-env NAME)."
                )
            headers["x-api-key"] = key
        return headers

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self.endpoint}{path}"
        headers = self._headers()
        return request_json(
            method,
            url,
            headers,
            payload,
            timeout_seconds=self.timeout_seconds,
            transport_fn=self._transport_fn,
            connection_error_cls=AnthropicConnectionError,
            unreachable_template=(
                f"Could not connect to the Anthropic API at {self.endpoint} ({{reason}})."
            ),
            api_key_env=self._api_key_env,
        )

    def _list_models(self) -> tuple[list[str], bool]:
        """Collect model IDs and indicate whether the listing was exhausted."""
        names: list[str] = []
        params = {"limit": "1000"}
        seen_cursors: set[str] = set()
        for _ in range(_MAX_MODEL_PAGES):
            payload = self._request("GET", f"/models?{urlencode(params)}")
            if not isinstance(payload, dict):
                return names, True
            data = payload.get("data", [])
            page_names = [str(model.get("id", "")) for model in data if isinstance(model, dict)]
            names.extend(page_names)

            if not payload.get("has_more"):
                return names, True
            if self.model_name in page_names:
                break

            cursor = payload.get("last_id")
            if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
                break
            seen_cursors.add(cursor)
            params["after_id"] = cursor

        return names, False

    def check_connection(self) -> ProviderHealthStatus:
        """Check connectivity via ``GET {endpoint}/models`` and verify the configured model."""
        details: dict[str, Any] = {"endpoint": self.endpoint, "model_name": self.model_name}
        try:
            names, complete = self._list_models()
        except Exception as exc:
            return ProviderHealthStatus(
                provider_name=self.provider_name,
                available=False,
                message=sanitize_error_message(str(exc)),
                details=details,
            )
        found = self.model_name in names
        details.update({"model_listed": found, "available_models": names})
        if found:
            msg = f"Connected to {self.endpoint}; model '{self.model_name}' is available."
        elif complete:
            msg = f"Connected to {self.endpoint}, but model '{self.model_name}' is not in its model list ({names})."
        else:
            msg = (
                f"Connected to {self.endpoint}. Could not confirm model '{self.model_name}' "
                "because the model list is incomplete."
            )
        return ProviderHealthStatus(provider_name=self.provider_name, available=True, message=msg, details=details)

    def build_payload(self, record: DatasetRecord) -> dict[str, Any]:
        """Return the Anthropic Messages API JSON request body for ``record`` (no credentials)."""
        cfg = self.generation_config
        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": cfg.max_tokens,
            "messages": [{"role": "user", "content": record.prompt}],
        }
        if "temperature" not in cfg.left_out:
            payload["temperature"] = cfg.temperature
        if self.system_prompt:
            payload["system"] = self.system_prompt
        if cfg.stop_sequences:
            payload["stop_sequences"] = list(cfg.stop_sequences)
        payload.update(cfg.extra_options)
        return payload

    def generate_one(self, record: DatasetRecord) -> ResponseItem:
        payload = self.build_payload(record)
        start = time.perf_counter()
        raw = self._request("POST", "/messages", payload)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if not isinstance(raw, dict):
            raise ConfigurationError(f"Unexpected response format: {type(raw).__name__}")

        content = raw.get("content")
        if not isinstance(content, list):
            raise AnthropicConnectionError("Response contained no content blocks")
        text_parts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        ]
        if raw.get("stop_reason") == "max_tokens" and not "".join(text_parts).strip():
            raise NoRoomForAnswerError(self.generation_config.max_tokens)
        text = "".join(text_parts)
        # v0.6.1: a refusal and an answer without text are answers, as with every other provider.
        why = None
        if not text.strip():
            stop = raw.get("stop_reason")
            # Anthropic's safety classifiers send "refusal". A model that declines does so in words.
            why = empty_reason(ANSWER_BLOCKED if stop == "refusal" else "the answer has no text", stop)

        token_usage: dict[str, int] | None = None
        usage = raw.get("usage")
        if isinstance(usage, dict):
            inp = usage.get("input_tokens")
            out = usage.get("output_tokens")
            if isinstance(inp, int) and isinstance(out, int) and not isinstance(inp, bool) and not isinstance(out, bool):
                token_usage = {
                    "prompt_tokens": inp,
                    "completion_tokens": out,
                    "total_tokens": inp + out,
                }
        return ResponseItem(
            id=record.id, response=text, latency_ms=round(elapsed_ms, 3), token_usage=token_usage,
            cut_off=raw.get("stop_reason") == "max_tokens", empty_reason=why, asked_once=True,
            blocked_reason=blocked_halfway(raw.get("stop_reason")) if text.strip() else None,
        )
