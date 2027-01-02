"""Shared standard-library HTTP helpers for OpenBench HTTP model adapters."""

from __future__ import annotations

import email.utils
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import timezone
from typing import Any

from openbench.empty_answers import OPENAI_BLOCKED, PROMPT_BLOCKED, empty_reason
from openbench.exceptions import ConfigurationError, OpenBenchError, ProviderRateLimitError
from openbench.security import sanitize_error_message

#: Transport signature for tests: ``(method, url, payload, headers, timeout) -> (status, headers, body_text)``.
TransportFn = Callable[
    [str, str, "dict[str, Any] | None", "dict[str, str]", float],
    "tuple[int, dict[str, str], str]",
]


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    """Parse an HTTP ``Retry-After`` header (seconds or HTTP date) into seconds, or ``None``."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            parsed = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
        if parsed is None:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        reference = now if now is not None else time.time()
        seconds = parsed.timestamp() - reference
    if seconds != seconds or seconds < 0:  # NaN or in the past
        return 0.0
    return seconds


def extract_error_detail(body: str) -> str:
    """Extract a concise, sanitized error message from an HTTP error response body."""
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
        if parsed.get("message"):
            return sanitize_error_message(str(parsed["message"])[:300])
    return sanitize_error_message(str(body)[:300])


#: The provider didn't accept the request: wrong key, wrong model, bad or too large a request.
_REFUSED_STATUSES = frozenset({400, 401, 402, 403, 404, 405, 413, 415, 422})


_SETTING_NAMES = {"temperature": r"temperature", "top_p": r"top_?p", "max_tokens": r"max_tokens"}
#: How providers say that a model doesn't take a setting. A value out of range is something else.
_NOT_TAKEN = re.compile(
    r"deprecated|unsupported|not supported|(?:does not|doesn't|do not|don't|cannot|can't) support|not permitted|not allowed"
    r"|no longer|removed|only the default|may only be set to 1|can only be 1|only (?:a value of )?1(?:\.0)? is"
    r"|must be (?:set to |equal to )?1(?:\.0)?(?=[.,;]?(?:\s*$|\s+(?:for|when|on|with|in)\b))"
    r"|not available|fixed (?:at|to)|strictly positive|must be > 0(?:\.0)?(?: and < 1(?:\.0)?)?(?=\W*$)"
    r"|cannot both be|can't both be|unrecognized|unknown (?:parameter|argument|field|name)|unexpected keyword",
    re.IGNORECASE,
)


def refused_settings(body: str) -> tuple[str, ...]:
    """The settings that the model doesn't take, by the error of the provider (v0.6.0).

    ``max_tokens`` is only named if the error also says that ``max_completion_tokens`` takes its place.
    """
    text = str(body)
    try:
        error = json.loads(text)
        error = error.get("error", error) if isinstance(error, dict) else error
    except ValueError:
        error = None
    param = None
    if isinstance(error, dict):
        param, text = error.get("param"), str(error.get("message") or text)
        if error.get("code") not in ("unsupported_parameter", "unsupported_value"):
            param = None
    found = []
    for name, spelled in _SETTING_NAMES.items():
        named = re.search(rf"(?<![A-Za-z_]){spelled}(?![A-Za-z_])", text, re.IGNORECASE) and _NOT_TAKEN.search(text)
        if (param == name or named) and (name != "max_tokens" or "max_completion_tokens" in text):
            found.append(name)
    return tuple(found)


#: What OpenAI writes when its own safety check blocks a prompt. The code ``invalid_prompt`` alone can also mean
#: a faulty request, and OpenAI doesn't document these words, so any other wording stays an error.
_OPENAI_SAFETY_TEXT = re.compile(
    r"invalid prompt: (?:your prompt was flagged as potentially violating our usage policy"
    r"|we've limited access to this content for safety reasons)"
)


def _prompt_blocked(body: str) -> str | None:
    """Why a safety check in front of the model kept the prompt from it, if the error says so."""
    try:
        error = json.loads(body)["error"]
        code, message = error["code"], error.get("message")
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    if code == "content_filter":  # Azure OpenAI
        return empty_reason(PROMPT_BLOCKED, code)
    if code == "invalid_prompt" and isinstance(message, str):
        text = " ".join(message.lower().replace("\u2019", "'").split())
        if _OPENAI_SAFETY_TEXT.match(text):
            return empty_reason(OPENAI_BLOCKED, code)
    return None


def _refused(error: OpenBenchError) -> OpenBenchError:
    """Mark an error of a request that no answer was written for (v0.6.0)."""
    error.request_refused = True
    return error


def _without_key(text: str, key: str) -> str:
    """Take an API key out of a text, also where the text has it as JSON would write it."""
    if len(key) >= 4:
        for form in dict.fromkeys((key, json.dumps(key)[1:-1], json.dumps(key, ensure_ascii=False)[1:-1])):
            text = text.replace(form, "[REDACTED]")
    return text


def _check_header(name: str, value: str) -> None:
    """Refuse a key that can't be sent, without repeating it as Python's own message does."""
    if any(sign in "\r\n" or ord(sign) > 255 for sign in value):
        raise ConfigurationError(
            f"The API key can't be sent in the {name} header: it holds a line break or a character that a header "
            "can't hold. Copy the key again into its environment variable."
        )


def handle_json_response(
    url: str,
    status: int,
    headers: dict[str, str],
    body: str,
    *,
    connection_error_cls: type[OpenBenchError],
    api_key_env: str | None = None,
) -> Any:
    """Decode a JSON HTTP response or raise the appropriate OpenBench error."""
    lower = {str(k).lower(): v for k, v in headers.items()}
    key = os.environ.get(api_key_env, "").strip() if api_key_env else ""
    # Some servers repeat the key in their answer, and it isn't always one that looks like a key.
    error_body = _without_key(body, key)
    if status >= 400:
        body = error_body
    if status == 429:
        retry_after = parse_retry_after(lower.get("retry-after"))
        raise ProviderRateLimitError(
            f"Rate limited by {url} (HTTP 429): {_without_key(extract_error_detail(body), key)}",
            retry_after_seconds=retry_after,
        )
    if status in (401, 403):
        hint = (
            f" Set the API key in the {api_key_env} environment variable."
            if api_key_env
            else ""
        )
        error = _refused(
            connection_error_cls(f"Request to {url} was rejected (HTTP {status}): {_without_key(extract_error_detail(body), key)}.{hint}")
        )
        error.key_refused = status == 401  # a 403 can be about one request
        raise error
    if status >= 400:
        error = connection_error_cls(f"Request to {url} failed with HTTP {status}: {_without_key(extract_error_detail(body), key)}")
        if status in (400, 422):
            error.refused_settings = refused_settings(body)
        error.prompt_blocked = _prompt_blocked(body) if status == 400 else None
        raise _refused(error) if status in _REFUSED_STATUSES else error
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise connection_error_cls(
            f"Response from {url} was not valid JSON: {sanitize_error_message(str(error_body)[:200])}"
        ) from exc


def _is_key_header(name: str) -> bool:
    return name.lower() in {"authorization", "x-api-key", "x-goog-api-key"}


def _open(method: str, url: str, headers: dict[str, str], data: bytes | None, timeout_seconds: float) -> Any:
    """``urlopen``, without passing the API key on when the server redirects to another address.

    By default, ``urllib`` repeats every header at the new address, whoever that is.
    """
    req = urllib.request.Request(
        url, data=data, headers={k: v for k, v in headers.items() if not _is_key_header(k)}, method=method
    )
    for name, value in headers.items():
        if _is_key_header(name):
            _check_header(name, value)
            req.add_unredirected_header(name, value)
    return urllib.request.urlopen(req, timeout=timeout_seconds)


def _same_server(first: str, second: str) -> bool:
    one, other = (urllib.parse.urlparse(url) for url in (first, second))
    return (one.scheme, one.netloc.lower()) == (other.scheme, other.netloc.lower())


def request_json(
    method: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None = None,
    *,
    timeout_seconds: float,
    transport_fn: TransportFn | None,
    connection_error_cls: type[OpenBenchError],
    unreachable_template: str,
    api_key_env: str | None = None,
) -> Any:
    """Send an HTTP JSON request using ``transport_fn`` (if given) or ``urllib.request``."""
    if transport_fn is not None:
        status, resp_headers, body = transport_fn(method, url, payload, headers, timeout_seconds)
        return handle_json_response(
            url,
            status,
            resp_headers or {},
            body,
            connection_error_cls=connection_error_cls,
            api_key_env=api_key_env,
        )

    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    try:
        try:
            response = _open(method, url, headers, data, timeout_seconds)
        except urllib.error.HTTPError as exc:
            # Moved within the same server, which may have the key there too.
            moved = exc.geturl()
            if method != "GET" or exc.code not in (401, 403) or moved == url or not _same_server(moved, url):
                raise
            exc.close()
            response = _open(method, moved, headers, data, timeout_seconds)
        with response as resp:
            body = resp.read().decode("utf-8")
            return handle_json_response(
                url,
                resp.status,
                dict(resp.headers.items()),
                body,
                connection_error_cls=connection_error_cls,
                api_key_env=api_key_env,
            )
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            body = str(exc.reason)
        return handle_json_response(
            url,
            exc.code,
            dict(exc.headers.items()) if exc.headers else {},
            body,
            connection_error_cls=connection_error_cls,
            api_key_env=api_key_env,
        )
    except TimeoutError as exc:
        raise TimeoutError(f"Request to {url} timed out after {timeout_seconds}s") from exc
    except urllib.error.URLError as exc:
        reason = sanitize_error_message(str(exc.reason))
        if "timed out" in reason.lower():
            raise TimeoutError(f"Request to {url} timed out after {timeout_seconds}s") from exc
        error = connection_error_cls(unreachable_template.format(reason=reason))
        if isinstance(exc.reason, (ConnectionRefusedError, socket.gaierror)):
            _refused(error)  # nobody was there, so the request never arrived
        raise error from exc
