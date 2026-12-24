"""Performance monitoring, latency percentiles, token accounting, and optional cost estimation."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

from openbench.exceptions import ConfigurationError
from openbench.jsonread import read_json
from openbench.terminal import is_one_line


def compute_percentile(sorted_values: list[float], percentile: float) -> float:
    """Compute a percentile (0..100) from a non-empty sorted list of floats using linear interpolation."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (percentile / 100.0) * (len(sorted_values) - 1)
    lower = int(math.floor(pos))
    upper = int(math.ceil(pos))
    if lower == upper:
        return float(sorted_values[lower])
    weight = pos - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def estimate_local_tokens(text: str) -> int:
    """Estimate token count locally from whitespace-separated words."""
    return max(1, int(round(len(text.split()) * 1.3)))


#: Letters and digits, text outside ASCII, runs of spaces, and every other sign by itself.
_CEILING_PIECES = re.compile(r"[A-Za-z0-9]+|[^\x00-\x7f]+| +|.", re.DOTALL)
#: The parts of a word such as ``parseJSONReply``.
_CASE_PARTS = re.compile(r"[A-Z]?[a-z]+|[A-Z]+")
#: What a provider adds around each prompt, such as the marks for a message and its role.
_WRAPPING_TOKENS = 8


def ceiling_tokens(text: str) -> int:
    """Count the tokens of one prompt for a cost ceiling: an upper estimate (v0.6.0).

    :func:`estimate_local_tokens` is a middle estimate for what was used. A ceiling must not come
    out too low, so this one counts from above:

    * a word, one token for every three letters it has or begins;
    * a digit, a punctuation mark, a line break and a run of spaces, one each, and so is every
      character of a piece that mixes letters and digits, such as a key;
    * everything outside ASCII, one token for each byte. A token of a byte-level tokenizer never
      holds less, and scripts such as Tamil come close to that with some of them.

    Compared with seven real tokenizers, this was enough for prompts, code, tables of numbers,
    packed data and 21 scripts. Newer models need fewer: about half for English and code, and
    down to a ninth for Hindi (see ``docs/performance_monitoring.md``).
    """
    tokens = _WRAPPING_TOKENS
    for match in _CEILING_PIECES.finditer(text):
        piece = match.group()
        if not piece[0].isascii():
            tokens += len(piece.encode("utf-8", "surrogatepass"))
        elif piece[0] == " ":
            following = text[match.end() : match.end() + 1]
            # A single space is part of the word after it, but not of a number or a sign.
            if len(piece) > 1 or not (following.isascii() and following.isalpha()):
                tokens += 1
        elif piece.isalpha():
            tokens += sum((len(part) + 2) // 3 for part in _CASE_PARTS.findall(piece))
        else:
            tokens += len(piece)
    return tokens


def is_counted_high(texts: Iterable[str]) -> bool:
    """Whether most of the text is in a script that :func:`ceiling_tokens` counts far from above.

    That is every script but the Latin one: newer models need two to nine times fewer tokens.
    """
    high = other = 0
    for text in texts:
        for character in text:
            if character >= "\u0370" and not "\u2000" <= character <= "\u206f":
                high += 1
            elif not character.isspace():
                other += 1
    return high > other


def token_source_of(token_usage: dict[str, Any] | None, token_source: str | None) -> str:
    """Return the telemetry label for the token counts of a response (v0.6.0).

    ``token_source`` is the label kept with the response. Only ``"locally_estimated"`` is ever
    kept, so counts without it are the provider's own, or were stored before the label existed.
    """
    if not token_usage:
        return "unavailable"
    return "locally_estimated" if token_source == "locally_estimated" else "provider_reported"


#: Where the prices of a run can come from (v0.6.0).
PRICE_SOURCES = ("cli_flags", "pricing_file", "profile")


@dataclass(frozen=True)
class PricingConfig:
    """Optional user-supplied pricing configuration for estimated token cost calculation.

    Transparency Guarantee:
    OpenBench AI NEVER hardcodes claims about current commercial provider prices.
    Cost estimation is computed ONLY when the caller explicitly provides `PricingConfig`.

    ``source`` (one of ``PRICE_SOURCES``) and ``source_file`` say where the prices came from
    (v0.6.0). They travel with the prices into every cost estimate. They aren't part of the
    prices: two configurations with the same rates are equal, and ``to_dict`` holds the rates only.
    """

    prompt_cost_per_1k_tokens: float
    completion_cost_per_1k_tokens: float
    currency: str = "USD"
    source: str | None = field(default=None, compare=False)
    #: Name of the pricing file, without its folder.
    source_file: str | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.prompt_cost_per_1k_tokens < 0 or self.completion_cost_per_1k_tokens < 0:
            raise ConfigurationError("Token pricing rates must be non-negative")
        if not is_one_line(str(self.currency)):
            raise ConfigurationError("the currency of the prices must be one line, without control characters")
        if self.source is not None and self.source not in PRICE_SOURCES:
            raise ConfigurationError(
                f"Unknown price source {self.source!r}; choose from {', '.join(PRICE_SOURCES)}"
            )

    def source_fields(self) -> dict[str, str]:
        """``price_source`` and ``price_source_file`` as stored in a run; empty when not known."""
        if self.source is None:
            return {}
        fields = {"price_source": self.source}
        if self.source_file is not None:
            fields["price_source_file"] = self.source_file
        return fields

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
        prompt_cost = (prompt_tokens / 1000.0) * self.prompt_cost_per_1k_tokens
        completion_cost = (completion_tokens / 1000.0) * self.completion_cost_per_1k_tokens
        return {
            "currency": self.currency,
            "prompt_cost_per_1k_tokens": self.prompt_cost_per_1k_tokens,
            "completion_cost_per_1k_tokens": self.completion_cost_per_1k_tokens,
            "estimated_prompt_cost": round(prompt_cost, 6),
            "estimated_completion_cost": round(completion_cost, 6),
            "estimated_total_cost": round(prompt_cost + completion_cost, 6),
            "note": "Estimated cost calculated using user-supplied pricing rates; not a provider invoice.",
            **self.source_fields(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_cost_per_1k_tokens": self.prompt_cost_per_1k_tokens,
            "completion_cost_per_1k_tokens": self.completion_cost_per_1k_tokens,
            "currency": self.currency,
        }


PRICING_FILE_ENTRY_KEYS = frozenset(
    {"prompt_cost_per_1k_tokens", "completion_cost_per_1k_tokens", "currency"}
)


def _read_pricing_file(path: str | Path) -> tuple[Path, dict[str, Any]]:
    """Read a pricing file as a JSON object, or raise for a file-level problem.

    Unreadable, not UTF-8, not JSON, a repeated key and a top level that is not
    an object are problems with the file as a whole, so they raise here instead
    of being reported once per entry.
    """
    pricing_path = Path(path)
    try:
        raw = pricing_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigurationError(f"pricing file not found: {pricing_path}") from None
    except OSError as exc:
        raise ConfigurationError(f"cannot read pricing file {pricing_path}: {exc}") from exc
    except UnicodeDecodeError:
        raise ConfigurationError(f"pricing file {pricing_path} is not valid UTF-8") from None

    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ConfigurationError(
                    f"pricing file {pricing_path} repeats the key {key!r}; "
                    "each model and each field may appear only once"
                )
            result[key] = value
        return result

    try:
        data = read_json(raw, _reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            f"pricing file {pricing_path} is not valid JSON: {exc.msg} "
            f"(line {exc.lineno}, column {exc.colno})"
        ) from None

    if not isinstance(data, dict):
        raise ConfigurationError(
            f"pricing file {pricing_path} must be a JSON object keyed by model name"
        )
    return pricing_path, data


def load_pricing_file(path: str | Path, model: str) -> PricingConfig:
    """Read a JSON pricing file and return the `PricingConfig` of one model (v0.6.0).

    The file is a JSON object keyed by model name; each value is an object with
    `prompt_cost_per_1k_tokens`, `completion_cost_per_1k_tokens` and an optional `currency`
    (default `USD`). Every problem raises `ConfigurationError` with a message that names the
    file, the model and the key, so the CLI can print it and exit 2.
    """
    pricing_path, data = _read_pricing_file(path)
    for name, entry in data.items():
        if not isinstance(entry, dict):
            raise ConfigurationError(
                f"pricing file {pricing_path}: the entry for model {name!r} must be an object "
                "with the rate fields"
            )

    if model not in data:
        known = ", ".join(sorted(str(name) for name in data)) or "none"
        raise ConfigurationError(
            f"pricing file {pricing_path} has no entry for model {model!r} (the file has: {known})"
        )

    return _pricing_entry_config(pricing_path, model, data[model])


def _pricing_entry_config(pricing_path: Path, model: str, entry: Any) -> PricingConfig:
    """Validate one pricing-file entry, or raise naming the file, model and key."""
    if not isinstance(entry, dict):
        raise ConfigurationError(
            f"pricing file {pricing_path}: the entry for model {model!r} must be an object "
            "with the rate fields"
        )
    unknown = sorted(set(entry) - PRICING_FILE_ENTRY_KEYS)
    if unknown:
        raise ConfigurationError(
            f"pricing file {pricing_path}: unknown key(s) for model {model!r}: "
            f"{', '.join(unknown)}; allowed keys are "
            f"{', '.join(sorted(PRICING_FILE_ENTRY_KEYS))}"
        )

    rates: dict[str, float] = {}
    for key in ("prompt_cost_per_1k_tokens", "completion_cost_per_1k_tokens"):
        if key not in entry:
            raise ConfigurationError(f"pricing file {pricing_path}: model {model!r} has no {key}")
        value = entry[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigurationError(
                f"pricing file {pricing_path}: {key} for model {model!r} must be a number, "
                f"got {value!r}"
            )
        rate = float(value)
        if not math.isfinite(rate) or rate < 0:
            raise ConfigurationError(
                f"pricing file {pricing_path}: {key} for model {model!r} must be a finite "
                f"number >= 0, got {value!r}"
            )
        rates[key] = rate

    currency = entry.get("currency", "USD")
    if not isinstance(currency, str) or not currency.strip():
        raise ConfigurationError(
            f"pricing file {pricing_path}: currency for model {model!r} must be a non-empty "
            f"string, got {currency!r}"
        )

    return PricingConfig(
        prompt_cost_per_1k_tokens=rates["prompt_cost_per_1k_tokens"],
        completion_cost_per_1k_tokens=rates["completion_cost_per_1k_tokens"],
        currency=currency.strip(),
        source="pricing_file",
        source_file=pricing_path.name,
    )


def check_pricing_file_entries(path: str | Path) -> list[tuple[str, str | None]]:
    """Check every entry of a pricing file, for `doctor` without `--model` (#447).

    Returns one ``(model, error)`` pair per entry, with ``error`` None for a
    valid entry, so one bad entry never makes the good ones look invalid. A
    problem with the file as a whole (unreadable, not JSON, a repeated key, a
    top level that is not an object) raises `ConfigurationError` once instead.
    """
    pricing_path, data = _read_pricing_file(path)
    results: list[tuple[str, str | None]] = []
    for name, entry in data.items():
        try:
            _pricing_entry_config(pricing_path, name, entry)
        except ConfigurationError as exc:
            results.append((name, str(exc)))
        else:
            results.append((name, None))
    return results


@dataclass(frozen=True)
class RequestTelemetry:
    """Telemetry record for a single prompt execution attempt/item."""

    record_id: str
    category: str
    difficulty: str
    status: str  # "completed" | "cached" | "failed" | "timeout"
    latency_ms: float | None = None
    attempts: int = 1
    retries: int = 0
    timed_out: bool = False
    cache_hit: bool = False
    error_type: str | None = None
    error_message: str | None = None
    token_source: str = "unavailable"  # "provider_reported" | "locally_estimated" | "unavailable"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "record_id": self.record_id,
            "category": self.category,
            "difficulty": self.difficulty,
            "status": self.status,
            "latency_ms": round(self.latency_ms, 3) if self.latency_ms is not None else None,
            "attempts": self.attempts,
            "retries": self.retries,
            "timed_out": self.timed_out,
            "cache_hit": self.cache_hit,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "token_source": self.token_source,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }
        if self.reasoning_tokens is not None:
            data["reasoning_tokens"] = self.reasoning_tokens
        return data


@dataclass
class PerformanceReport:
    """Structured performance report for a model execution or evaluation run."""

    total_duration_ms: float | None
    total_requests: int
    completed_requests: int
    cached_requests: int
    failed_requests: int
    timeout_count: int
    retry_count: int
    latency_summary: dict[str, Any]
    throughput_requests_per_sec: float | None
    token_usage_summary: dict[str, Any]
    estimated_cost: dict[str, Any] | None
    per_request_telemetry: list[RequestTelemetry] = field(default_factory=list)
    category_latency: dict[str, dict[str, float]] = field(default_factory=dict)
    #: v0.6.0: what was used of the run's cost limit. ``None``, and not stored, without a limit.
    cost_limit: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "total_duration_ms": (
                round(self.total_duration_ms, 3) if self.total_duration_ms is not None else None
            ),
            "total_requests": self.total_requests,
            "completed_requests": self.completed_requests,
            "cached_requests": self.cached_requests,
            "failed_requests": self.failed_requests,
            "timeout_count": self.timeout_count,
            "retry_count": self.retry_count,
            "latency_summary": dict(self.latency_summary),
            "throughput_requests_per_sec": (
                round(self.throughput_requests_per_sec, 4)
                if self.throughput_requests_per_sec is not None
                else None
            ),
            "token_usage_summary": dict(self.token_usage_summary),
            "estimated_cost": dict(self.estimated_cost) if self.estimated_cost else None,
            "category_latency": dict(self.category_latency),
            "per_request_telemetry": [t.to_dict() for t in self.per_request_telemetry],
        }
        if self.cost_limit is not None:
            payload["cost_limit"] = dict(self.cost_limit)
        return payload


class PerformanceMonitor:
    """Aggregates request telemetry into a transparent, non-fabricated PerformanceReport.

    Measurement Integrity Rules:
    - Never fabricates latency or token counts when not supplied.
    - Explicitly distinguishes `provider_reported` token usage, `locally_estimated` token
      usage (only when `estimate_missing_tokens=True` is explicitly enabled), and
      `unavailable` token usage.
    """

    @staticmethod
    def summarize(
        telemetry_items: list[RequestTelemetry],
        total_duration_ms: float | None = None,
        pricing: PricingConfig | None = None,
    ) -> PerformanceReport:
        total_requests = len(telemetry_items)
        completed = sum(1 for t in telemetry_items if t.status in {"completed", "cached"})
        cached = sum(1 for t in telemetry_items if t.cache_hit)
        failed = sum(1 for t in telemetry_items if t.status in {"failed", "timeout"})
        timeouts = sum(1 for t in telemetry_items if t.timed_out)
        retries = sum(t.retries for t in telemetry_items)

        latencies = sorted(t.latency_ms for t in telemetry_items if t.latency_ms is not None)
        if latencies:
            latency_summary: dict[str, Any] = {
                "available": True,
                "measured_requests": len(latencies),
                "min_ms": round(latencies[0], 3),
                "max_ms": round(latencies[-1], 3),
                "average_ms": round(sum(latencies) / len(latencies), 3),
                "median_ms": round(compute_percentile(latencies, 50.0), 3),
                "p95_ms": round(compute_percentile(latencies, 95.0), 3),
                "p99_ms": round(compute_percentile(latencies, 99.0), 3),
            }
        else:
            latency_summary = {
                "available": False,
                "measured_requests": 0,
                "note": "No per-request latency measurements were supplied.",
            }

        cat_lat_lists: dict[str, list[float]] = {}
        for t in telemetry_items:
            if t.latency_ms is not None:
                cat_lat_lists.setdefault(t.category, []).append(t.latency_ms)

        category_latency: dict[str, dict[str, float]] = {}
        for cat, vals in sorted(cat_lat_lists.items()):
            s_vals = sorted(vals)
            category_latency[cat] = {
                "count": len(s_vals),
                "average_ms": round(sum(s_vals) / len(s_vals), 3),
                "median_ms": round(compute_percentile(s_vals, 50.0), 3),
                "p95_ms": round(compute_percentile(s_vals, 95.0), 3),
            }

        throughput: float | None = None
        if total_duration_ms is not None and total_duration_ms > 0 and completed > 0:
            throughput = completed / (total_duration_ms / 1000.0)

        provider_reported_items = [
            t
            for t in telemetry_items
            if t.token_source == "provider_reported" and t.total_tokens is not None
        ]
        estimated_items = [
            t
            for t in telemetry_items
            if t.token_source == "locally_estimated" and t.total_tokens is not None
        ]
        unavailable_count = total_requests - len(provider_reported_items) - len(estimated_items)

        total_prompt_tok = sum(
            (t.prompt_tokens or 0) for t in provider_reported_items + estimated_items
        )
        total_comp_tok = sum(
            (t.completion_tokens or 0) for t in provider_reported_items + estimated_items
        )
        total_tok = sum((t.total_tokens or 0) for t in provider_reported_items + estimated_items)

        if provider_reported_items and not estimated_items:
            overall_source = "provider_reported"
        elif estimated_items and not provider_reported_items:
            overall_source = "locally_estimated"
        elif provider_reported_items and estimated_items:
            overall_source = "mixed_provider_and_estimated"
        else:
            overall_source = "unavailable"

        tokens_per_sec: float | None = None
        if total_tok > 0 and total_duration_ms is not None and total_duration_ms > 0:
            tokens_per_sec = round(total_tok / (total_duration_ms / 1000.0), 3)

        token_usage_summary: dict[str, Any] = {
            "source": overall_source,
            "provider_reported_count": len(provider_reported_items),
            "locally_estimated_count": len(estimated_items),
            "unavailable_count": unavailable_count,
            "total_prompt_tokens": total_prompt_tok if overall_source != "unavailable" else None,
            "total_completion_tokens": total_comp_tok if overall_source != "unavailable" else None,
            "total_tokens": total_tok if overall_source != "unavailable" else None,
            "tokens_per_second": tokens_per_sec,
        }
        reasoning = [
            t.reasoning_tokens for t in provider_reported_items if t.reasoning_tokens is not None
        ]
        if reasoning:
            token_usage_summary["total_reasoning_tokens"] = sum(reasoning)
        if overall_source in {"locally_estimated", "mixed_provider_and_estimated"}:
            token_usage_summary["estimation_disclaimer"] = (
                "Contains locally estimated token counts (~1.3 tokens/word heuristic); "
                "estimates are NOT exact tokenizer measurements."
            )

        estimated_cost: dict[str, Any] | None = None
        if pricing is not None and overall_source != "unavailable":
            estimated_cost = pricing.estimate_cost(total_prompt_tok, total_comp_tok)
            estimated_cost["token_source"] = overall_source

        return PerformanceReport(
            total_duration_ms=total_duration_ms,
            total_requests=total_requests,
            completed_requests=completed,
            cached_requests=cached,
            failed_requests=failed,
            timeout_count=timeouts,
            retry_count=retries,
            latency_summary=latency_summary,
            throughput_requests_per_sec=throughput,
            token_usage_summary=token_usage_summary,
            estimated_cost=estimated_cost,
            per_request_telemetry=list(telemetry_items),
            category_latency=category_latency,
        )


def summarize_arm_performance(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Sum comparable run costs and take the median of the available run medians."""
    amounts: list[float] = []
    currencies: set[str] = set()
    medians: list[float] = []
    for record in records:
        cost = record.get("estimated_cost")
        if isinstance(cost, dict):
            amount = cost.get("estimated_total_cost")
            if type(amount) in (int, float) and 0 <= amount < math.inf:
                amounts.append(amount)
                currencies.add(str(cost.get("currency") or "").strip())
        latency = record.get("latency_summary")
        if isinstance(latency, dict) and latency.get("available", True):
            value = latency.get("median_ms")
            if type(value) in (int, float) and 0 <= value < math.inf:
                medians.append(value)

    # Costs have six decimal places. Averaging two millisecond medians can add a
    # fourth decimal place to the three stored by PerformanceMonitor.
    comparable = len(currencies) == 1
    return {
        "estimated_cost": round(sum(amounts), 6) if comparable else None,
        "cost_currency": next(iter(currencies)) if comparable else None,
        "priced_runs": len(amounts),
        "median_latency_ms": round(median(medians), 4) if medians else None,
    }


def format_cost_amount(value: Any) -> str:
    """Return a cost as plain decimal text, never in exponent form (``0.00005``, not ``5e-05``)."""
    text = str(value)
    if isinstance(value, float) and "e" in text.lower() and math.isfinite(value):
        text = f"{value:.6f}".rstrip("0").rstrip(".") or "0"
    return text


def _finite_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval):
            return fval
    return None


def _format_latency_number(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".") or "0"


def _format_cost_per_item_amount(value: float) -> str:
    if value == 0.0:
        return "0"
    if abs(value) >= 1e-6:
        return format_cost_amount(round(value, 6))
    return f"{value:.10f}".rstrip("0").rstrip(".") or "0"


def extract_run_latency_and_cost_per_item(
    perf: Any,
    scored_items: int,
) -> dict[str, Any]:
    """Return median/p95 latency (ms) and estimated cost per scored item from performance data.

    Missing values are ``None`` in the numeric keys (``median_latency_ms``, ``p95_latency_ms``,
    ``cost_per_item``) and ``"n/a"`` in the display keys (``median_latency_text``,
    ``p95_latency_text``, ``cost_per_item_text``) and CSV keys.
    """
    median_ms: float | None = None
    p95_ms: float | None = None
    if isinstance(perf, dict):
        lat = perf.get("latency_summary")
        if isinstance(lat, dict) and lat.get("available") is not False:
            median_ms = _finite_number(lat.get("median_ms"))
            p95_ms = _finite_number(lat.get("p95_ms"))

    cost_per_item: float | None = None
    currency = ""
    if (
        isinstance(perf, dict)
        and isinstance(scored_items, int)
        and not isinstance(scored_items, bool)
        and scored_items > 0
    ):
        cost = perf.get("estimated_cost")
        if isinstance(cost, dict):
            total_cost = _finite_number(cost.get("estimated_total_cost"))
            if total_cost is not None:
                cost_per_item = total_cost / scored_items
                currency = str(cost.get("currency", "")).strip()

    median_csv = _format_latency_number(median_ms) if median_ms is not None else "n/a"
    p95_csv = _format_latency_number(p95_ms) if p95_ms is not None else "n/a"
    median_text = f"{median_csv} ms" if median_ms is not None else "n/a"
    p95_text = f"{p95_csv} ms" if p95_ms is not None else "n/a"
    if cost_per_item is not None:
        amount = _format_cost_per_item_amount(cost_per_item)
        cost_csv = amount
        cost_currency_csv = currency or "n/a"
        cost_text = f"{amount} {currency}".strip()
    else:
        cost_csv = "n/a"
        cost_currency_csv = "n/a"
        cost_text = "n/a"

    return {
        "median_latency_ms": median_ms,
        "p95_latency_ms": p95_ms,
        "cost_per_item": cost_per_item,
        "currency": currency,
        "median_latency_csv": median_csv,
        "p95_latency_csv": p95_csv,
        "cost_per_item_csv": cost_csv,
        "cost_per_item_currency_csv": cost_currency_csv,
        "median_latency_text": median_text,
        "p95_latency_text": p95_text,
        "cost_per_item_text": cost_text,
    }


def stored_price_source(data: Any) -> tuple[str | None, str | None]:
    """Return ``(source, file name)`` stored in a cost block or execution configuration (v0.6.0).

    Both are ``None`` for data stored before the source was recorded, or with an unknown source.
    """
    source = data.get("price_source") if isinstance(data, dict) else None
    if source not in PRICE_SOURCES:
        return None, None
    name = data.get("price_source_file")
    return source, name if isinstance(name, str) and name else None


def price_source_columns(perf: Any) -> dict[str, str | None]:
    """``price_source`` and ``price_source_file`` of a stored run, for JSON and CSV reports.

    The source is ``None`` when the run has no cost estimate, and ``"not_recorded"`` when it has
    one that was stored before the source was recorded.
    """
    cost = perf.get("estimated_cost") if isinstance(perf, dict) else None
    if not isinstance(cost, dict) or cost.get("estimated_total_cost") is None:
        return {"price_source": None, "price_source_file": None}
    source, name = stored_price_source(cost)
    return {"price_source": source or "not_recorded", "price_source_file": name}


def format_cost_origin(perf: Any) -> str:
    """Say in words where a stored run's prices and token counts came from (v0.6.0).

    For example ``prices from prices.json; tokens reported by the provider``. Empty when the run
    has no cost estimate.
    """
    columns = price_source_columns(perf)
    source, name = columns["price_source"], columns["price_source_file"]
    if source is None:
        return ""
    if source == "pricing_file" and name:
        # A file name can hold line breaks and other control characters; a report line can't.
        prices = "prices from " + "".join(c if c.isprintable() else "?" for c in name)
    else:
        prices = {
            "pricing_file": "prices from a pricing file",
            "cli_flags": "prices from the command line",
            "profile": "prices from the profile",
            "not_recorded": "prices from: not recorded",
        }[source]
    tokens = {
        "provider_reported": "; tokens reported by the provider",
        "locally_estimated": "; tokens estimated locally",
        "mixed_provider_and_estimated": "; some tokens estimated locally",
    }.get(str(perf["estimated_cost"].get("token_source")), "")
    return prices + tokens


def format_performance_lines(perf: Any) -> tuple[str, str]:
    """Return ``(tokens_text, estimated_cost_text)`` for CLI and dashboard run views."""
    usage = perf.get("token_usage_summary") if isinstance(perf, dict) else None
    if not isinstance(usage, dict) or usage.get("total_tokens") is None:
        return "unavailable", "unavailable"
    tokens = (
        f"{usage['total_tokens']} total, {usage.get('total_prompt_tokens')} prompt, "
        f"{usage.get('total_completion_tokens')} completion"
    )
    reasoning = usage.get("total_reasoning_tokens")
    if reasoning is not None:
        tokens += f", of which {reasoning} reasoning"
    tokens += f" (source: {usage.get('source')})"
    without_data = usage.get("unavailable_count")
    if isinstance(without_data, int) and not isinstance(without_data, bool) and without_data > 0:
        tokens += f"; {without_data} request(s) had no token data and are not counted"
    cost = perf.get("estimated_cost")
    if not isinstance(cost, dict) or cost.get("estimated_total_cost") is None:
        return tokens, "not estimated (no prices given)"
    amount = format_cost_amount(cost["estimated_total_cost"])
    return tokens, f"{amount} {cost.get('currency', '')}".strip()
