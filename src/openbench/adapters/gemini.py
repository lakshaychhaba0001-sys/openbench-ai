"""Native Google Gemini API adapter (standard library only).

Connects to Gemini's ``POST {endpoint}/models/{model}:generateContent`` and
``GET {endpoint}/models`` endpoints using only Python's standard ``urllib.request``
and ``json`` modules.

Security:
- The API key is read from an environment variable at request time and sent in the
  ``x-goog-api-key`` request header (never in the URL). Only the variable name is
  accepted; the key value is never stored on the adapter, in ``inference_config``,
  in caches, logs, run directories, or reports.
- Endpoints are validated with :func:`openbench.security.validate_endpoint_url`.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from openbench.adapters.base import BaseModelAdapter, GenerationConfig, ProviderHealthStatus
from openbench.adapters.openai_compatible import TransportFn, parse_retry_after
from openbench.dataset import DatasetRecord
from openbench.evaluator import ResponseItem
from openbench.exceptions import ConfigurationError, OpenBenchError, ProviderRateLimitError
from openbench.security import sanitize_error_message, validate_endpoint_url

DEFAULT_GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_API_KEY_ENV = "GEMINI_API_KEY"


class GeminiConnectionError(OpenBenchError):
    """Raised when the Google Gemini API cannot be reached or returns an error or blocked response."""


class GeminiAdapter(BaseModelAdapter):
    """Adapter for Google Gemini's native ``generateContent`` REST API."""

    provider_name = "gemini"
    description = "Native Google Gemini generateContent API (standard library only)."
    is_experimental = False
    is_mock = False
    supports_generation_seed = False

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

    @staticmethod
    def _error_detail(body: str) -> str:
        try:
            parsed = json.loads(body)
        except (json.JSONDecodeError, TypeError):
            return sanitize_error_message(str(body)[:300])
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and err.get("message"):
                return sanitize_error_message(str(err["message"])[:300])
            if isinstance(err, str):
                return sanitize_error_message(err[:300])
        return sanitize_error_message(str(body)[:300])

    def _handle_response(self, url: str, status: int, headers: dict[str, str], body: str) -> Any:
        lower = {str(k).lower(): v for k, v in headers.items()}
        if status == 429:
            retry_after = parse_retry_after(lower.get("retry-after"))
            raise ProviderRateLimitError(
                f"Rate limited by {url} (HTTP 429): {self._error_detail(body)}",
                retry_after_seconds=retry_after,
            )
        if status in (401, 403):
            hint = (
                f" Set the API key in the {self._api_key_env} environment variable."
                if self._api_key_env
                else ""
            )
            raise GeminiConnectionError(
                f"Request to {url} was rejected (HTTP {status}): {self._error_detail(body)}.{hint}"
            )
        if status >= 400:
            raise GeminiConnectionError(
                f"Request to {url} failed with HTTP {status}: {self._error_detail(body)}"
            )
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise GeminiConnectionError(
                f"Response from {url} was not valid JSON: {sanitize_error_message(str(body)[:200])}"
            ) from exc

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self.endpoint}{path}"
        headers = self._headers()
        if self._transport_fn is not None:
            status, resp_headers, body = self._transport_fn(method, url, payload, headers, self.timeout_seconds)
            return self._handle_response(url, status, resp_headers or {}, body)
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = resp.read().decode("utf-8")
                return self._handle_response(url, resp.status, dict(resp.headers.items()), body)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = str(exc.reason)
            return self._handle_response(url, exc.code, dict(exc.headers.items()) if exc.headers else {}, body)
        except TimeoutError as exc:
            raise TimeoutError(f"Request to {url} timed out after {self.timeout_seconds}s") from exc
        except urllib.error.URLError as exc:
            reason = sanitize_error_message(str(exc.reason))
            if "timed out" in reason.lower():
                raise TimeoutError(f"Request to {url} timed out after {self.timeout_seconds}s") from exc
            raise GeminiConnectionError(
                f"Could not connect to the Gemini API at {self.endpoint} ({reason})."
            ) from exc

    def _generate_content_path(self) -> str:
        short_id = self.model_name.removeprefix("models/")
        encoded = urllib.parse.quote(short_id, safe="")
        return f"/models/{encoded}:generateContent"

    def check_connection(self) -> ProviderHealthStatus:
        """List models at ``GET {endpoint}/models`` and report whether the configured model is listed."""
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
        models = payload.get("models", []) if isinstance(payload, dict) else []
        raw_names = [str(m.get("name", "")) for m in models if isinstance(m, dict) and m.get("name")]
        short_names = [n.removeprefix("models/") for n in raw_names]
        target = self.model_name.removeprefix("models/")
        found = target in short_names or self.model_name in raw_names
        details.update({"model_listed": found, "available_models": short_names})
        msg = (
            f"Connected to {self.endpoint}; model '{self.model_name}' is available."
            if found
            else f"Connected to {self.endpoint}, but model '{self.model_name}' is not in its model list ({short_names})."
        )
        return ProviderHealthStatus(provider_name=self.provider_name, available=True, message=msg, details=details)

    def build_payload(self, record: DatasetRecord) -> dict[str, Any]:
        """Return the Gemini ``generateContent`` JSON request body for ``record`` (no credentials)."""
        cfg = self.generation_config
        gen_config: dict[str, Any] = {
            "temperature": cfg.temperature,
            "maxOutputTokens": cfg.max_tokens,
        }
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

        prompt_feedback = raw.get("promptFeedback")
        if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
            raise GeminiConnectionError(
                f"Gemini blocked the prompt (blockReason={prompt_feedback['blockReason']})"
            )

        candidates = raw.get("candidates")
        if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
            raise GeminiConnectionError("Response contained no candidates")
        first = candidates[0]
        finish_reason = first.get("finishReason")
        content = first.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        text_parts = (
            [p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]
            if isinstance(parts, list)
            else []
        )
        if not text_parts:
            if finish_reason and finish_reason != "STOP":
                raise GeminiConnectionError(
                    f"Response contained no text (finishReason={finish_reason})"
                )
            raise GeminiConnectionError("Response contained no text parts")
        text = "".join(text_parts)

        token_usage: dict[str, int] | None = None
        usage = raw.get("usageMetadata")
        if isinstance(usage, dict):
            p = usage.get("promptTokenCount")
            c = usage.get("candidatesTokenCount")
            if isinstance(p, int) and isinstance(c, int) and not isinstance(p, bool) and not isinstance(c, bool):
                total = usage.get("totalTokenCount")
                token_usage = {
                    "prompt_tokens": p,
                    "completion_tokens": c,
                    "total_tokens": total if isinstance(total, int) and not isinstance(total, bool) else p + c,
                }
        return ResponseItem(id=record.id, response=text, latency_ms=round(elapsed_ms, 3), token_usage=token_usage)
