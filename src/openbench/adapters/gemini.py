"""Native Google Gemini API adapter (standard library only).

Connects to Gemini's ``POST {endpoint}/models/{model}:generateContent`` and
``GET {endpoint}/models`` endpoints using only Python's standard ``urllib.request``
and ``json`` modules via :mod:`openbench.adapters._http`.

Security:
- The API key is read from an environment variable at request time and sent in the
  ``x-goog-api-key`` request header (never in the URL). Only the variable name is
  accepted; the key value is never stored on the adapter, in ``inference_config``,
  in caches, logs, run directories, or reports.
- Endpoints are validated with :func:`openbench.security.validate_endpoint_url`.
"""

from __future__ import annotations

import os
import time
from typing import Any
from urllib.parse import quote, urlencode

from openbench.adapters._http import TransportFn, request_json
from openbench.adapters.base import BaseModelAdapter, GenerationConfig, ProviderHealthStatus
from openbench.dataset import DatasetRecord
from openbench.empty_answers import PROMPT_BLOCKED, blocked_halfway, empty_reason
from openbench.evaluator import ResponseItem
from openbench.exceptions import ConfigurationError, NoRoomForAnswerError, OpenBenchError
from openbench.security import sanitize_error_message, validate_endpoint_url

DEFAULT_GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
_MAX_MODEL_PAGES = 10


class GeminiConnectionError(OpenBenchError):
    """Raised when the Google Gemini API cannot be reached or returns an error or blocked response."""


class GeminiAdapter(BaseModelAdapter):
    """Adapter for Google Gemini's native ``generateContent`` REST API."""

    provider_name = "gemini"
    description = "Native Google Gemini generateContent API (standard library only)."
    is_experimental = False
    is_mock = False
    supports_generation_seed = False
    can_leave_out = ("temperature",)

    def __init__(
        self,
        model_name: str,
        model_version: str = "latest",
        endpoint: str = DEFAULT_GEMINI_ENDPOINT,
        api_key_env: str | None = DEFAULT_GEMINI_API_KEY_ENV,
        generation_config: GenerationConfig | None = None,
        timeout_seconds: float = 30.0,
        allow_remote_http: bool = False,
        system_prompt: str | None = None,
        transport_fn: TransportFn | None = None,
    ) -> None:
        validated = validate_endpoint_url(endpoint, allow_remote_http=allow_remote_http)
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env.strip()):
            raise ConfigurationError("api_key_env must be a non-empty environment variable name or None")

        inference: dict[str, Any] = {"endpoint": validated, "api": "generateContent"}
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
        self._transport_fn = transport_fn

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key_env:
            key = os.environ.get(self._api_key_env, "").strip()
            if not key:
                raise ConfigurationError(
                    f"Missing API key for provider '{self.provider_name}': "
                    f"set the {self._api_key_env} environment variable "
                    "(or pass --api-key-env NAME)."
                )
            headers["x-goog-api-key"] = key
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
            connection_error_cls=GeminiConnectionError,
            unreachable_template=f"Could not connect to the Gemini API at {self.endpoint} ({{reason}}).",
            api_key_env=self._api_key_env,
        )

    def _generate_content_path(self) -> str:
        short_id = self.model_name.removeprefix("models/")
        encoded = quote(short_id, safe="")
        return f"/models/{encoded}:generateContent"

    def _list_models(self) -> tuple[list[str], bool]:
        """Collect model IDs across pages and indicate whether the listing was exhausted."""
        names: list[str] = []
        params = {"pageSize": "1000"}
        seen_tokens: set[str] = set()
        target = self.model_name.removeprefix("models/")
        for _ in range(_MAX_MODEL_PAGES):
            payload = self._request("GET", f"/models?{urlencode(params)}")
            if not isinstance(payload, dict):
                return names, True
            models = payload.get("models", [])
            raw_names = [str(m.get("name", "")) for m in models if isinstance(m, dict) and m.get("name")]
            short_names = [n.removeprefix("models/") for n in raw_names]
            names.extend(short_names)

            token = payload.get("nextPageToken")
            if not isinstance(token, str) or not token:
                return names, True
            if target in short_names or self.model_name in raw_names:
                break
            if token in seen_tokens:
                break
            seen_tokens.add(token)
            params["pageToken"] = token

        return names, False

    def check_connection(self) -> ProviderHealthStatus:
        """List models at ``GET {endpoint}/models`` and report whether the configured model is listed."""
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
        target = self.model_name.removeprefix("models/")
        found = target in names or self.model_name in names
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
        """Return the Gemini ``generateContent`` JSON request body for ``record`` (no credentials)."""
        cfg = self.generation_config
        gen_config: dict[str, Any] = {
            "maxOutputTokens": cfg.max_tokens,
        }
        if "temperature" not in cfg.left_out:
            gen_config["temperature"] = cfg.temperature
        if cfg.top_p != 1.0:
            gen_config["topP"] = cfg.top_p
        if cfg.stop_sequences:
            gen_config["stopSequences"] = list(cfg.stop_sequences)
        if cfg.extra_options:
            gen_config.update(cfg.extra_options)

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": record.prompt}]}],
            "generationConfig": gen_config,
        }
        if self.system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": self.system_prompt}]}
        return payload

    def generate_one(self, record: DatasetRecord) -> ResponseItem:
        payload = self.build_payload(record)
        start = time.perf_counter()
        raw = self._request("POST", self._generate_content_path(), payload)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if not isinstance(raw, dict):
            raise ConfigurationError(f"Unexpected response format: {type(raw).__name__}")

        # v0.6.1: a blocked prompt and an answer without text are answers, as with every other provider.
        prompt_feedback = raw.get("promptFeedback")
        block_reason = prompt_feedback.get("blockReason") if isinstance(prompt_feedback, dict) else None
        candidates = raw.get("candidates")
        if block_reason:
            first: dict[str, Any] = {}
        elif not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
            raise GeminiConnectionError("Response contained no candidates")
        else:
            first = candidates[0]
        finish_reason = first.get("finishReason")
        content = first.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        text_parts = (
            [p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]
            if isinstance(parts, list)
            else []
        )
        if finish_reason == "MAX_TOKENS" and not "".join(text_parts).strip():
            raise NoRoomForAnswerError(self.generation_config.max_tokens)
        text = "".join(text_parts)
        why = None
        if block_reason:
            why = empty_reason(PROMPT_BLOCKED, block_reason)
        elif not text.strip():
            why = empty_reason("the answer has no text", finish_reason)

        token_usage: dict[str, int] | None = None
        usage = raw.get("usageMetadata")
        if isinstance(usage, dict):
            p = usage.get("promptTokenCount")
            c = usage.get("candidatesTokenCount", None if text.strip() else 0)  # Gemini leaves a 0 out
            if isinstance(p, int) and isinstance(c, int) and not isinstance(p, bool) and not isinstance(c, bool):
                thoughts = usage.get("thoughtsTokenCount")
                reasoning_tokens = (
                    thoughts
                    if isinstance(thoughts, int) and not isinstance(thoughts, bool) and thoughts >= 0
                    else None
                )
                completion = c + reasoning_tokens if reasoning_tokens is not None else c
                total = usage.get("totalTokenCount")
                token_usage = {
                    "prompt_tokens": p,
                    "completion_tokens": completion,
                    "total_tokens": total if isinstance(total, int) and not isinstance(total, bool) else p + completion,
                }
                if reasoning_tokens is not None:
                    token_usage["reasoning_tokens"] = reasoning_tokens
        return ResponseItem(
            id=record.id, response=text, latency_ms=round(elapsed_ms, 3), token_usage=token_usage,
            cut_off=finish_reason == "MAX_TOKENS", empty_reason=why, asked_once=True,
            blocked_reason=blocked_halfway(finish_reason) if text.strip() else None,
        )
