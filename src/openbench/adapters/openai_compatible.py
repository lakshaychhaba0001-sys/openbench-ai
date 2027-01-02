"""Adapter for OpenAI-compatible chat completion servers (v0.5.0).

Works with any server that exposes ``POST {base_url}/chat/completions`` and, optionally,
``GET {base_url}/models``: vLLM, LM Studio, llama.cpp server, Ollama's OpenAI-compatible
endpoint, and hosted APIs that follow the same format.

Security:
- The API key is read from an environment variable at request time. It is never stored on the
  adapter, in ``inference_config``, in caches, logs, run directories or reports.
- Endpoints are validated with :func:`openbench.security.validate_endpoint_url`; plain HTTP is
  only allowed for loopback hosts unless ``allow_remote_http=True``.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any
from urllib.parse import urlparse

from openbench.adapters._http import (
    TransportFn,
    extract_error_detail,
    parse_retry_after,
    request_json,
)
from openbench.adapters.base import BaseModelAdapter, GenerationConfig, ProviderHealthStatus
from openbench.dataset import DatasetRecord
from openbench.empty_answers import MODEL_REFUSED, blocked_halfway, empty_reason
from openbench.evaluator import ResponseItem
from openbench.exceptions import ConfigurationError, NoRoomForAnswerError, OpenBenchError
from openbench.security import sanitize_error_message, validate_endpoint_url

DEFAULT_OPENAI_COMPATIBLE_ENDPOINT = "http://localhost:8000/v1"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"

__all__ = [
    "DEFAULT_API_KEY_ENV",
    "DEFAULT_OPENAI_COMPATIBLE_ENDPOINT",
    "OpenAICompatibleAdapter",
    "OpenAICompatibleConnectionError",
    "TransportFn",
    "parse_retry_after",
]


#: Hosts whose OpenAI-compatible endpoint is documented to ignore ``reasoning_effort``.
_IGNORES_REASONING_EFFORT = frozenset({"api.anthropic.com"})


def check_reasoning_effort_endpoint(endpoint: str | None) -> None:
    """Refuse an endpoint that would drop the reasoning effort without a word (v0.6.0).

    Two efforts compared there would look like a tie between two settings, and be one setting.
    """
    host = (urlparse(str(endpoint)).hostname or "") if endpoint else ""
    if host in _IGNORES_REASONING_EFFORT:
        raise ConfigurationError(
            f"the OpenAI-compatible endpoint at {host} ignores reasoning_effort, so the setting would change nothing"
        )


class OpenAICompatibleConnectionError(OpenBenchError):
    """Raised when an OpenAI-compatible server cannot be reached or returns an error."""


class OpenAICompatibleAdapter(BaseModelAdapter):
    """Adapter for servers implementing the OpenAI ``/v1/chat/completions`` API."""

    provider_name = "openai_compatible"
    description = (
        "OpenAI-compatible chat completions API (vLLM, LM Studio, llama.cpp server, hosted APIs)."
    )
    is_experimental = False
    is_mock = False
    supports_generation_seed = True
    supports_reasoning_effort = True
    can_leave_out = ("temperature", "top_p")

    def __init__(
        self,
        model_name: str,
        model_version: str = "latest",
        endpoint: str = DEFAULT_OPENAI_COMPATIBLE_ENDPOINT,
        api_key_env: str | None = DEFAULT_API_KEY_ENV,
        generation_config: GenerationConfig | None = None,
        timeout_seconds: float = 30.0,
        allow_remote_http: bool = False,
        system_prompt: str | None = None,
        transport_fn: TransportFn | None = None,
    ) -> None:
        validated = validate_endpoint_url(endpoint, allow_remote_http=allow_remote_http)
        inference: dict[str, Any] = {"endpoint": validated, "api": "chat.completions"}
        if system_prompt:
            inference["system_prompt"] = system_prompt
        super().__init__(
            model_name=model_name,
            model_version=model_version,
            generation_config=generation_config,
            timeout_seconds=timeout_seconds,
            inference_config=inference,
        )
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env.strip()):
            raise ConfigurationError("api_key_env must be a non-empty environment variable name or None")
        if self.generation_config.reasoning_effort is not None:
            check_reasoning_effort_endpoint(validated)
        self.endpoint = validated
        # Only the variable *name* is kept; the value is read per request and never stored.
        self._api_key_env = api_key_env.strip() if api_key_env else None
        self.system_prompt = system_prompt
        #: v0.6.0: OpenAI's reasoning models take the same limit only as ``max_completion_tokens``.
        self._limit_name = "max_tokens"
        self._transport_fn = transport_fn

    # -- HTTP ---------------------------------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key_env:
            key = os.environ.get(self._api_key_env, "").strip()
            if key:
                headers["Authorization"] = f"Bearer {key}"
        return headers

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self.endpoint}{path}"
        headers = self._headers()
        hosted = (
            " Nothing told OpenBench to look anywhere else: for OpenAI or another hosted service, give its address "
            f"with {self.endpoint_option}."
            if self.endpoint == DEFAULT_OPENAI_COMPATIBLE_ENDPOINT else ""
        )
        if hosted and self.endpoint_option == "--judge-endpoint":
            hosted += " In a test file, that is the endpoint under judge."
        return request_json(
            method,
            url,
            headers,
            payload,
            timeout_seconds=self.timeout_seconds,
            transport_fn=self._transport_fn,
            connection_error_cls=OpenAICompatibleConnectionError,
            unreachable_template=(
                f"Could not connect to the OpenAI-compatible server at {self.endpoint} ({{reason}}). "
                f"Check that the server is running and that {self.endpoint_option} includes the /v1 prefix if the server "
                "needs it."
                + hosted
            ),
            api_key_env=self._api_key_env,
        )

    @staticmethod
    def _error_detail(body: str) -> str:
        return extract_error_detail(body)

    # -- Provider interface ---------------------------------------------------------------------
    def check_connection(self) -> ProviderHealthStatus:
        """List models at ``GET {endpoint}/models`` and report whether the configured model is served."""
        details: dict[str, Any] = {"endpoint": self.endpoint, "model_name": self.model_name}
        try:
            payload = self._request("GET", "/models")
        except Exception as exc:
            return ProviderHealthStatus(
                provider_name=self.provider_name,
                available=False,
                message=sanitize_error_message(str(exc)),
                details=details,
            )
        data = payload.get("data", []) if isinstance(payload, dict) else []
        names = [str(m.get("id", "")) for m in data if isinstance(m, dict)]
        found = self.model_name in names
        details.update({"model_listed": found, "available_models": names})
        msg = (
            f"Connected to {self.endpoint}; model '{self.model_name}' is available."
            if found
            else f"Connected to {self.endpoint}, but model '{self.model_name}' is not in its model list ({names})."
        )
        return ProviderHealthStatus(provider_name=self.provider_name, available=True, message=msg, details=details)

    def build_payload(self, record: DatasetRecord) -> dict[str, Any]:
        """Return the JSON request body for ``record`` (no credentials)."""
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": record.prompt})
        cfg = self.generation_config
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": cfg.temperature,
            self._limit_name: cfg.max_tokens,
            "top_p": cfg.top_p,
            "stream": False,
        }
        for name in cfg.left_out:
            payload.pop(name, None)
        if cfg.seed is not None:
            payload["seed"] = cfg.seed
        if cfg.stop_sequences:
            payload["stop"] = list(cfg.stop_sequences)
        payload.update(cfg.extra_options)
        if cfg.reasoning_effort is not None:
            payload["reasoning_effort"] = cfg.reasoning_effort
        return payload

    def _chat(self, record: DatasetRecord, payload: dict[str, Any]) -> Any:
        try:
            return self._request("POST", "/chat/completions", payload)
        except OpenAICompatibleConnectionError as exc:
            if "max_tokens" not in exc.refused_settings or "max_tokens" not in payload or "max_tokens" in self.generation_config.extra_options:
                raise
            self._limit_name = "max_completion_tokens"  # the same limit under its new name
            return self._request("POST", "/chat/completions", self.build_payload(record))

    def generate_one(self, record: DatasetRecord) -> ResponseItem:
        payload = self.build_payload(record)
        if "seed" in payload:
            self.seed_forward_count += 1
        start = time.perf_counter()
        try:
            raw = self._chat(record, payload)
        except OpenAICompatibleConnectionError as exc:
            if not exc.prompt_blocked:
                raise
            # v0.6.1: an answer without text, as with every other provider.
            return ResponseItem(
                id=record.id, response="", latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
                empty_reason=exc.prompt_blocked, asked_once=True,
            )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if not isinstance(raw, dict):
            raise ConfigurationError(f"Unexpected response format: {type(raw).__name__}")
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise OpenAICompatibleConnectionError("Response contained no choices")
        first = choices[0]
        if first.get("finish_reason") == "error":  # v0.6.1: how a router passes on a fault of the server behind it
            raise OpenAICompatibleConnectionError(f"The server stopped with an error: {extract_error_detail(json.dumps(first))}")
        message = first.get("message")
        if isinstance(message, dict):
            content = message.get("content")
        else:
            content = first.get("text")
        text = "" if content is None else str(content)
        cut_off = first.get("finish_reason") == "length"
        if cut_off and not text.strip():
            raise NoRoomForAnswerError(self.generation_config.max_tokens)
        why = None
        if not text.strip():
            refused = isinstance(message, dict) and bool(message.get("refusal"))
            why = MODEL_REFUSED if refused else empty_reason("the answer has no text", first.get("finish_reason"))

        token_usage: dict[str, int] | None = None
        usage = raw.get("usage")
        if isinstance(usage, dict):
            p = usage.get("prompt_tokens")
            c = usage.get("completion_tokens")
            if isinstance(p, int) and isinstance(c, int) and not isinstance(p, bool) and not isinstance(c, bool):
                total = usage.get("total_tokens")
                token_usage = {
                    "prompt_tokens": p,
                    "completion_tokens": c,
                    "total_tokens": total if isinstance(total, int) and not isinstance(total, bool) else p + c,
                }
                details = usage.get("completion_tokens_details")
                if isinstance(details, dict):
                    reasoning = details.get("reasoning_tokens")
                    if (
                        isinstance(reasoning, int)
                        and not isinstance(reasoning, bool)
                        and reasoning >= 0
                    ):
                        token_usage["reasoning_tokens"] = reasoning
        return ResponseItem(
            id=record.id, response=text, latency_ms=round(elapsed_ms, 3), token_usage=token_usage,
            cut_off=cut_off, empty_reason=why, asked_once=True,
            blocked_reason=blocked_halfway(first.get("finish_reason")) if text.strip() else None,
        )

