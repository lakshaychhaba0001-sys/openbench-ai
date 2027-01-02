"""Provider-independent Model Execution Engine with retry, backoff, timeout, concurrency, and caching."""

from __future__ import annotations

import errno
import random
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from openbench.adapters.base import BaseModelAdapter, check_timeout
from openbench.cache import CacheRecord, ResponseCache
from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import SAY_WHEN_BLOCKED, ModelResponseSet, ResponseItem
from openbench.exceptions import ConfigurationError, OpenBenchError, ProviderRateLimitError
from openbench.interrupt import active_event, leave_open_requests
from openbench.performance import (
    PerformanceMonitor,
    PerformanceReport,
    PricingConfig,
    RequestTelemetry,
    estimate_local_tokens,
    token_source_of,
)
from openbench.security import redact_prompt_if_private, sanitize_error_message
from openbench.spend_guard import Reservation, SpendGuard, SpendLimitError

#: The errors of a disk that takes no more. Whatever is asked after that would be lost, too.
_DISK_FULL = {errno.ENOSPC, errno.EDQUOT}


@dataclass(frozen=True)
class RetryPolicy:
    """Configurable retry and exponential backoff policy for model execution."""

    max_attempts: int = 3
    initial_backoff_seconds: float = 0.05
    backoff_multiplier: float = 2.0
    max_backoff_seconds: float = 2.0
    retry_on_timeouts: bool = True

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ConfigurationError("RetryPolicy.max_attempts must be at least 1")
        if self.initial_backoff_seconds < 0 or self.backoff_multiplier < 1.0:
            raise ConfigurationError("Invalid backoff configuration in RetryPolicy")

    def compute_delay(self, attempt_number: int) -> float:
        """Compute exponential backoff delay in seconds before the next retry (`attempt_number` >= 1)."""
        if self.initial_backoff_seconds <= 0:
            return 0.0
        raw = self.initial_backoff_seconds * (self.backoff_multiplier ** (attempt_number - 1))
        return min(raw, self.max_backoff_seconds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_attempts": self.max_attempts,
            "initial_backoff_seconds": self.initial_backoff_seconds,
            "backoff_multiplier": self.backoff_multiplier,
            "max_backoff_seconds": self.max_backoff_seconds,
            "retry_on_timeouts": self.retry_on_timeouts,
        }


class RequestRateLimiter:
    """Thread-safe limiter spacing provider requests to at most ``max_requests_per_minute`` (v0.5.0).

    Requests are evenly spaced (one every ``60 / max_requests_per_minute`` seconds) across all
    concurrent workers, so the limit holds over any one-minute window. ``clock`` and ``sleep``
    can be injected for deterministic tests.
    """

    def __init__(
        self,
        max_requests_per_minute: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not max_requests_per_minute or max_requests_per_minute <= 0:
            raise ConfigurationError("max_requests_per_minute must be positive")
        self.interval = 60.0 / float(max_requests_per_minute)
        self._clock = clock
        self._sleep = sleep
        self._next_slot: float | None = None
        self._lock = threading.Lock()
        self.total_wait_seconds = 0.0

    def acquire(self) -> float:
        """Block until the next request slot; return the seconds waited."""
        with self._lock:
            now = self._clock()
            slot = now if self._next_slot is None or self._next_slot <= now else self._next_slot
            self._next_slot = slot + self.interval
            wait = slot - now
            self.total_wait_seconds += wait
        if wait > 0:
            self._sleep(wait)
        return wait


@dataclass(frozen=True)
class ExecutionConfig:
    """Configuration for the provider-independent ExecutionEngine."""

    timeout_seconds: float = 30.0
    concurrency: int = 1
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    use_cache: bool = True
    estimate_missing_tokens: bool = False
    privacy_mode: bool = False
    pricing: PricingConfig | None = None
    request_metadata: dict[str, Any] = field(default_factory=dict)
    #: v0.5.0: optional limit on provider requests per minute across all workers.
    max_requests_per_minute: float | None = None
    #: v0.5.0: longest wait honoured from a provider's ``Retry-After`` header.
    max_retry_after_seconds: float = 60.0
    #: v0.6.0: the most the run may cost, in the currency of ``pricing``. Stored with the run, so
    #: that resuming it keeps the limit. The engine itself goes by its ``spend_guard``.
    max_cost: float | None = None

    def __post_init__(self) -> None:
        check_timeout(self.timeout_seconds, "ExecutionConfig.timeout_seconds")
        if self.concurrency < 1:
            raise ConfigurationError("ExecutionConfig.concurrency must be at least 1")
        # Written so that NaN isn't positive.
        if self.max_requests_per_minute is not None and not self.max_requests_per_minute > 0:
            raise ConfigurationError("ExecutionConfig.max_requests_per_minute must be positive")
        if self.max_retry_after_seconds < 0:
            raise ConfigurationError("ExecutionConfig.max_retry_after_seconds must not be negative")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "timeout_seconds": self.timeout_seconds,
            "concurrency": self.concurrency,
            "retry_policy": self.retry_policy.to_dict(),
            "use_cache": self.use_cache,
            "estimate_missing_tokens": self.estimate_missing_tokens,
            "privacy_mode": self.privacy_mode,
            "pricing": self.pricing.to_dict() if self.pricing else None,
            "request_metadata": dict(self.request_metadata),
        }
        # v0.6.0: beside the prices, not inside them, and only when known.
        if self.pricing is not None:
            payload.update(self.pricing.source_fields())
        # v0.5.0 fields are written only when set, so v0.4.0 configurations serialise unchanged.
        if self.max_requests_per_minute is not None:
            payload["max_requests_per_minute"] = self.max_requests_per_minute
        if self.max_retry_after_seconds != 60.0:
            payload["max_retry_after_seconds"] = self.max_retry_after_seconds
        if self.max_cost is not None:
            payload["max_cost"] = self.max_cost
        return payload


def classify_execution_error(exc: BaseException) -> str:
    """Classify an exception raised during model generation into a standard failure category."""
    msg = str(exc).lower()
    if isinstance(exc, ProviderRateLimitError):
        return "rate_limit"
    if isinstance(exc, TimeoutError) or "timed out" in msg or "timeout" in msg:
        return "timeout"
    if "rate limit" in msg or "429" in msg:
        return "rate_limit"
    if isinstance(exc, ConnectionError) or "connect" in msg or "unreachable" in msg:
        return "connection_error"
    if isinstance(exc, (ValueError, ConfigurationError)):
        return "validation_error"
    return "provider_error"


@dataclass
class ExecutionOutcome:
    """Result of executing a dataset against a model provider."""

    response_set: ModelResponseSet
    performance_report: PerformanceReport
    execution_logs: list[dict[str, Any]]
    failed_record_ids: list[str]
    completed_record_ids: list[str]
    was_cancelled: bool = False
    started_at: str = ""
    completed_at: str = ""
    #: v0.5.0: retries made after a provider rate-limit response (HTTP 429).
    rate_limited_retries: int = 0
    #: v0.5.0: seconds spent waiting for the requests-per-minute limit.
    rate_limit_wait_seconds: float = 0.0
    #: v0.6.0: why the cost limit stopped the run, or ``None``. Records that weren't sent are in
    #: ``failed_record_ids`` and have no telemetry.
    stopped_by_limit: str | None = None
    #: v0.6.0: why no more was sent, if the engine was told to give up when nothing works.
    gave_up: str | None = None


class ExecutionEngine:
    """Provider-independent execution engine for running datasets against model adapters.

    Architectural Separation:
    `ExecutionEngine` handles prompt dispatch, concurrency, retries, timeouts, response
    caching, duplicate-request protection, and telemetry collection. It produces a standard
    `ModelResponseSet` that can then be passed to `Evaluator`, keeping model execution
    strictly decoupled from evaluation metrics.
    """

    def __init__(
        self,
        provider: BaseModelAdapter,
        config: ExecutionConfig | None = None,
        cache: ResponseCache | None = None,
        repetition_context: tuple[str, int] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock_fn: Callable[[], float] | None = None,
        spend_guard: SpendGuard | None = None,
        *,
        is_usable: Callable[[str, str], bool] | None = None,
        give_up_after: int | None = None,
        known_usable: bool = False,
    ) -> None:
        """``is_usable(record_id, response)`` (v0.6.0) says whether a reply is worth keeping: any other
        isn't put into the cache, so it is asked for again the next time.

        ``give_up_after`` (v0.6.0) sends nothing more if none of the first requests, that many, got a
        usable reply. It is for a judge: the requests that are left would most likely be paid for and
        fail in the same way. Those first ones are drawn from all over the dataset. Once a usable reply is
        there, or with ``known_usable``, nothing is given up any more, and neither is a small dataset.
        """
        self.provider = provider
        self.is_usable = is_usable
        self.give_up_after = give_up_after
        self.known_usable = known_usable
        # Resolved at call time so tests can patch ``time.sleep`` / ``time.monotonic``.
        self._sleep: Callable[[float], None] = sleep_fn or (lambda seconds: time.sleep(seconds))
        self._clock: Callable[[], float] = clock_fn or (lambda: time.monotonic())
        self.config = config or ExecutionConfig()
        #: ``(repeat_group_id, repetition_index)`` for repeat-group runs (v0.4.0); forwarded
        #: to the cache so repetitions never share cached responses.
        self.repetition_context = repetition_context
        self.cache = cache if cache is not None else ResponseCache(enabled=self.config.use_cache)
        if not self.config.use_cache:
            self.cache.enabled = False
        #: v0.6.0: checks the cost limit before every request. It can be shared with other engines.
        self.spend_guard = spend_guard
        if spend_guard is not None and not spend_guard.covers(self.config.pricing):
            raise ConfigurationError(
                f"A cost limit in {spend_guard.currency} needs token prices in {spend_guard.currency} for "
                f"{provider.provider_name}/{provider.model_name}"
            )

    def _from_cache(self, dataset: Dataset, record: DatasetRecord) -> CacheRecord | None:
        cached = self.cache.get(
            provider_name=self.provider.provider_name,
            model_name=self.provider.model_name,
            model_version=self.provider.model_version,
            dataset_name=dataset.name,
            dataset_version=dataset.version,
            record_id=record.id,
            prompt=record.prompt,
            generation_config=self.provider.inference_config,
            repetition_context=self.repetition_context,
        )
        left_out = getattr(getattr(self.provider, "generation_config", None), "left_out", ())
        if cached is not None and not set(left_out) <= set(cached.left_out):
            return None  # given with a setting that the model no longer takes
        if (
            cached is not None and record.refusal_is_right and not cached.response.strip() and not cached.asked_once
            and self.provider.provider_name in SAY_WHEN_BLOCKED
        ):
            return None  # from before v0.6.1, which didn't store whether it was a refusal: here that decides the score
        return cached

    def _settle_settings(self, dataset: Dataset) -> None:
        """Ask in the way in which the cached answers of this dataset were asked, so a run never mixes two."""
        if not self.cache.enabled or not getattr(self.provider, "can_leave_out", ()):
            return
        hits, misses = self.cache.hits, self.cache.misses
        found = [cached for record in dataset.records if (cached := self._from_cache(dataset, record)) is not None]
        self.cache.hits, self.cache.misses = hits, misses
        left_out = {name for cached in found for name in cached.left_out}
        if left_out:
            self.provider.leave_out(sorted(left_out))
        elif found:
            self.provider.keep_settings()

    def cached_answers(self, dataset: Dataset) -> dict[str, str]:
        """The answers that :meth:`execute_dataset` would take from the cache, by record ID (v0.6.0).

        Nothing is sent. Any other record needs a request, unless its answer is given.
        """
        return {record_id: cached.response for record_id, cached in self.cached_items(dataset).items()}

    def cached_items(self, dataset: Dataset) -> dict[str, CacheRecord]:
        """The same with what is stored about each answer (v0.6.1)."""
        found = ((record.id, self._from_cache(dataset, record)) for record in dataset.records)
        return {record_id: cached for record_id, cached in found if cached is not None}

    def execute_dataset(
        self,
        dataset: Dataset,
        existing_responses: dict[str, ResponseItem] | None = None,
        cancel_event: threading.Event | None = None,
        on_item_complete: Callable[[ResponseItem | None, RequestTelemetry], None] | None = None,
    ) -> ExecutionOutcome:
        """Execute all (or remaining) records in `dataset` against `self.provider`.

        Supports:
        - Resuming interrupted runs via `existing_responses`.
        - Duplicate request protection across dataset records.
        - Deterministic configuration-aware caching via `self.cache`.
        - Configurable thread-pool concurrency and exponential retry backoff.
        - Cooperative cancellation via `cancel_event`: no more requests are sent, and what was answered
          is returned. Inside `openbench.interrupt.finish_on_ctrl_c`, Ctrl+C does the same (v0.6.0).
        """
        cancel_event = cancel_event or active_event()

        def _cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        started_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        run_start_perf = time.perf_counter()

        preserved_map: dict[str, ResponseItem] = dict(existing_responses or {})
        responses_by_id: dict[str, ResponseItem] = dict(preserved_map)
        telemetry_by_id: dict[str, RequestTelemetry] = {}
        logs: list[dict[str, Any]] = []
        lock = threading.Lock()
        in_flight_ids: set[str] = set()
        was_cancelled = False
        limiter = (
            RequestRateLimiter(self.config.max_requests_per_minute, clock=self._clock, sleep=self._sleep)
            if self.config.max_requests_per_minute
            else None
        )
        rate_limited_retries = [0]

        # Identify records that already have responses from an earlier interrupted run
        pending_records: list[DatasetRecord] = []
        for rec in dataset.records:
            if rec.id in preserved_map:
                prev_item = preserved_map[rec.id]
                tok_src = token_source_of(prev_item.token_usage, prev_item.token_source)
                p_tok = prev_item.token_usage.get("prompt_tokens") if prev_item.token_usage else None
                c_tok = prev_item.token_usage.get("completion_tokens") if prev_item.token_usage else None
                t_tok = prev_item.token_usage.get("total_tokens") if prev_item.token_usage else None
                telemetry_by_id[rec.id] = RequestTelemetry(
                    record_id=rec.id,
                    category=rec.category,
                    difficulty=rec.difficulty,
                    status="completed",
                    latency_ms=prev_item.latency_ms,
                    attempts=1,
                    retries=0,
                    cache_hit=False,
                    token_source=tok_src,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    reasoning_tokens=(prev_item.token_usage or {}).get("reasoning_tokens"),
                )
            else:
                pending_records.append(rec)

        if pending_records:
            self.cache.note_uncacheable(
                self.provider.provider_name, self.provider.model_name, self.provider.inference_config
            )

        self._settle_settings(dataset)
        guard = self.spend_guard
        #: v0.6.0: the error of the first request whose API key wasn't accepted. No more are sent.
        key_error: list[BaseException] = []
        #: v0.6.0: set when an answer couldn't be cached because the disk is full. No more are sent.
        disk_full: list[BaseException] = []
        gave_up: list[str] = []
        # With only a few requests, giving up would save next to nothing.
        may_give_up = (
            self.give_up_after is not None and not self.known_usable and len(pending_records) > 2 * self.give_up_after
        )
        ended = {"failed": 0, "unusable": 0}
        any_usable = False
        # Requests that are on their way together fail together, so they count as one.
        enough = (self.give_up_after or 0) + self.config.concurrency - 1
        if may_give_up and self.give_up_after is not None:
            # The first ones are drawn from the whole dataset, the same each time. Hard tasks that stand
            # side by side, or in every second place, then don't look like a provider that fails on all.
            drawn = random.Random(1).sample(range(len(pending_records)), self.give_up_after)
            first = [pending_records[i] for i in drawn]
            pending_records = first + [rec for i, rec in enumerate(pending_records) if i not in drawn]

        def _count_for_giving_up(how: str | None) -> None:
            """Note how a request ended: ``"failed"``, ``"unusable"``, or ``None`` for a usable reply."""
            nonlocal any_usable
            if not may_give_up or key_error:
                return
            with lock:
                any_usable = any_usable or how is None
                if how is not None:
                    ended[how] += 1
                count = sum(ended.values())
                if any_usable or gave_up or count < enough:
                    return
                gave_up.append(
                    f"its first {count} requests failed" if not ended["unusable"]
                    else f"none of its first {count} replies could be read" if not ended["failed"]
                    else f"its first {count} requests failed or got a reply that can't be read"
                )

        def _process_one(
            record: DatasetRecord,
        ) -> tuple[ResponseItem | None, RequestTelemetry, dict[str, Any]] | None:
            """Answer one record. ``None`` means that it wasn't sent: the cost limit or a stop came first."""
            # Duplicate in-flight protection
            with lock:
                if record.id in in_flight_ids:
                    raise ConfigurationError(f"Duplicate concurrent request detected for ID '{record.id}'")
                in_flight_ids.add(record.id)

            try:
                # 1. Check response cache first
                cached_rec = self._from_cache(dataset, record)
                if cached_rec is not None:
                    item = ResponseItem(
                        id=record.id,
                        response=cached_rec.response,
                        latency_ms=0.0,
                        token_usage=cached_rec.token_usage,
                        token_source=cached_rec.token_source,
                        cut_off=cached_rec.cut_off,
                        empty_reason=cached_rec.empty_reason,
                        asked_once=cached_rec.asked_once,
                        blocked_reason=cached_rec.blocked_reason,
                    )
                    tok_src = token_source_of(cached_rec.token_usage, cached_rec.token_source)
                    p_tok = cached_rec.token_usage.get("prompt_tokens") if cached_rec.token_usage else None
                    c_tok = cached_rec.token_usage.get("completion_tokens") if cached_rec.token_usage else None
                    t_tok = cached_rec.token_usage.get("total_tokens") if cached_rec.token_usage else None
                    telem = RequestTelemetry(
                        record_id=record.id,
                        category=record.category,
                        difficulty=record.difficulty,
                        status="cached",
                        latency_ms=0.0,
                        attempts=1,
                        retries=0,
                        cache_hit=True,
                        token_source=tok_src,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=t_tok,
                        reasoning_tokens=(cached_rec.token_usage or {}).get("reasoning_tokens"),
                    )
                    log_entry: dict[str, Any] = {
                        "timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                        "record_id": record.id,
                        "event": "cache_hit",
                        "cache_key": cached_rec.cache_key,
                        # v0.6.0: when the model gave the answer, which may be long before this run.
                        "cached_at": cached_rec.cached_at,
                        "prompt": redact_prompt_if_private(record.prompt, self.config.privacy_mode),
                    }
                    _count_for_giving_up(None)  # the cache gives out no other
                    return item, telem, log_entry

                # 2. Execute with retry policy
                max_attempts = self.config.retry_policy.max_attempts
                last_error: BaseException | None = None
                last_error_type: str = "provider_error"
                timed_out = False
                sent = 0

                for attempt in range(1, max_attempts + 1):
                    if _cancelled() or gave_up:
                        break
                    if key_error or disk_full:
                        last_error = (key_error or disk_full)[0]
                        break
                    ticket: Reservation | None = None
                    if guard is not None:
                        try:
                            ticket = guard.reserve_for(self.provider, self.config.pricing, record.prompt)
                        except SpendLimitError:
                            break
                    if limiter is not None:
                        limiter.acquire()
                        if _cancelled() or gave_up or (guard is not None and guard.stopped):
                            if ticket is not None:
                                ticket.not_sent()  # stopped while this one waited
                            break
                    sent = attempt
                    call_start = time.perf_counter()
                    try:
                        if getattr(self.provider, "can_leave_out", ()):
                            resp_item = self.provider.ask(record, limiter.acquire if limiter is not None else None)
                        else:
                            resp_item = self.provider.generate_one(record)
                        if ticket is not None:
                            ticket.answered(resp_item.token_usage)
                        measured_ms = (time.perf_counter() - call_start) * 1000.0
                        latency_val = (
                            resp_item.latency_ms
                            if resp_item.latency_ms is not None
                            else round(measured_ms, 3)
                        )

                        # Determine token usage source
                        tok_usage = resp_item.token_usage
                        if tok_usage is not None and tok_usage.get("completion_tokens") == 0 and resp_item.response.strip():
                            tok_usage = None  # an answer can't have 0 tokens: the server doesn't report them
                        if tok_usage is not None:
                            tok_source = "provider_reported"
                            p_tok = tok_usage.get("prompt_tokens")
                            c_tok = tok_usage.get("completion_tokens")
                            t_tok = tok_usage.get("total_tokens")
                        elif self.config.estimate_missing_tokens:
                            tok_source = "locally_estimated"
                            p_tok = estimate_local_tokens(record.prompt)
                            c_tok = estimate_local_tokens(resp_item.response)
                            t_tok = p_tok + c_tok
                            tok_usage = {
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                                "total_tokens": t_tok,
                            }
                        else:
                            tok_source = "unavailable"
                            p_tok = None
                            c_tok = None
                            t_tok = None

                        final_item = ResponseItem(
                            id=record.id,
                            response=resp_item.response,
                            latency_ms=latency_val,
                            token_usage=tok_usage,
                            token_source="locally_estimated" if tok_source == "locally_estimated" else None,
                            cut_off=resp_item.cut_off,
                            empty_reason=resp_item.empty_reason,
                            asked_once=resp_item.asked_once,
                            blocked_reason=resp_item.blocked_reason,
                        )

                        # Store in cache
                        usable = self.is_usable is None or self.is_usable(record.id, final_item.response)
                        if usable:
                            try:
                                self.cache.put(
                                    provider_name=self.provider.provider_name,
                                    model_name=self.provider.model_name,
                                    model_version=self.provider.model_version,
                                    dataset_name=dataset.name,
                                    dataset_version=dataset.version,
                                    record_id=record.id,
                                    prompt=record.prompt,
                                    response_item=final_item,
                                    generation_config=self.provider.inference_config,
                                    repetition_context=self.repetition_context,
                                )
                            except (OSError, OpenBenchError) as exc:
                                # The answer came and is paid for, so it counts and isn't asked for again.
                                if getattr(exc, "errno", None) in _DISK_FULL:
                                    disk_full.append(OpenBenchError(
                                        "Not asked, because the disk is full and the answer couldn't be kept"
                                    ))
                                self.cache.note_not_stored(exc, stopped=bool(disk_full))
                        _count_for_giving_up(None if usable else "unusable")

                        telem = RequestTelemetry(
                            record_id=record.id,
                            category=record.category,
                            difficulty=record.difficulty,
                            status="completed",
                            latency_ms=latency_val,
                            attempts=attempt,
                            retries=attempt - 1,
                            timed_out=False,
                            cache_hit=False,
                            token_source=tok_source,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            total_tokens=t_tok,
                            reasoning_tokens=(tok_usage or {}).get("reasoning_tokens"),
                        )
                        log_entry = {
                            "timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                            "record_id": record.id,
                            "event": "completed",
                            "attempts": attempt,
                            "latency_ms": latency_val,
                            **({"empty_reason": resp_item.empty_reason} if resp_item.empty_reason else {}),
                            **({"blocked_reason": resp_item.blocked_reason} if resp_item.blocked_reason else {}),
                            "prompt": redact_prompt_if_private(record.prompt, self.config.privacy_mode),
                        }
                        return final_item, telem, log_entry

                    except KeyboardInterrupt:
                        if ticket is not None and active_event() is not None:
                            ticket.failed()  # the run goes on without the answer, but it may be billed
                        raise
                    except Exception as exc:
                        if ticket is not None:
                            ticket.failed(exc)
                        last_error = exc
                        last_error_type = classify_execution_error(exc)
                        if getattr(exc, "key_refused", False) is True:
                            key_error.append(exc)
                            break
                        if last_error_type == "timeout":
                            timed_out = True
                            if not self.config.retry_policy.retry_on_timeouts:
                                break
                        if last_error_type == "validation_error":
                            break
                        if attempt < max_attempts:
                            delay = self.config.retry_policy.compute_delay(attempt)
                            if isinstance(exc, ProviderRateLimitError):
                                with lock:
                                    rate_limited_retries[0] += 1
                                if exc.retry_after_seconds is not None:
                                    # Honour the provider's Retry-After, capped (v0.5.0).
                                    delay = min(
                                        max(exc.retry_after_seconds, 0.0),
                                        self.config.max_retry_after_seconds,
                                    )
                            if delay > 0:
                                self._sleep(delay)

                if not sent and not key_error and not disk_full and (guard is not None or gave_up or _cancelled()):
                    return None
                _count_for_giving_up("failed")
                clean_err_msg = sanitize_error_message(str(last_error)) if last_error else "Unknown error"
                attempts = max_attempts if last_error_type != "validation_error" else 1
                if guard is not None or key_error or disk_full or gave_up or _cancelled():
                    attempts = sent
                telem = RequestTelemetry(
                    record_id=record.id,
                    category=record.category,
                    difficulty=record.difficulty,
                    status="timeout" if timed_out else "failed",
                    latency_ms=None,
                    attempts=attempts,
                    retries=max(attempts - 1, 0),
                    timed_out=timed_out,
                    cache_hit=False,
                    error_type=last_error_type,
                    error_message=clean_err_msg,
                    token_source="unavailable",
                )
                log_entry = {
                    "timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    "record_id": record.id,
                    "event": "failed",
                    "error_type": last_error_type,
                    "error_message": clean_err_msg,
                    **({"key_refused": True} if key_error else {}),
                    "prompt": redact_prompt_if_private(record.prompt, self.config.privacy_mode),
                }
                return None, telem, log_entry
            finally:
                with lock:
                    in_flight_ids.discard(record.id)

        def _keep(
            rec: DatasetRecord, answered: tuple[ResponseItem | None, RequestTelemetry, dict[str, Any]] | None
        ) -> None:
            if answered is None:
                return
            item, telem, log_entry = answered
            with lock:
                telemetry_by_id[rec.id] = telem
                logs.append(log_entry)
                if item is not None:
                    responses_by_id[rec.id] = item
                if on_item_complete is not None:
                    on_item_complete(item, telem)

        def _stopped_at_once() -> bool:
            """A second Ctrl+C: keep what is there. Without `finish_on_ctrl_c` it isn't ours to handle."""
            stop = active_event()
            if stop is not None:
                stop.set()
            return stop is not None

        if self.config.concurrency == 1:
            for rec in pending_records:
                if _cancelled():
                    was_cancelled = True
                    break
                try:
                    answered = _process_one(rec)
                except KeyboardInterrupt:
                    if not _stopped_at_once():
                        raise
                    was_cancelled = True
                    break
                _keep(rec, answered)
        else:
            pool = ThreadPoolExecutor(max_workers=self.config.concurrency)
            future_to_rec = {pool.submit(_process_one, rec): rec for rec in pending_records}
            wait = True
            try:
                for fut in as_completed(future_to_rec):
                    answered = fut.result()
                    was_cancelled = was_cancelled or (answered is None and _cancelled())
                    _keep(future_to_rec[fut], answered)
            except KeyboardInterrupt:
                if not _stopped_at_once():
                    raise
                was_cancelled, wait = True, False
                leave_open_requests()
                if guard is not None:
                    guard.count_open_requests()  # they may still be billed
                for fut, rec in future_to_rec.items():
                    if rec.id not in telemetry_by_id and fut.done() and not fut.cancelled():
                        _keep(rec, fut.result())
            finally:
                pool.shutdown(wait=wait, cancel_futures=not wait)

        total_duration_ms = (time.perf_counter() - run_start_perf) * 1000.0
        completed_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

        ordered_responses = [
            responses_by_id[rec.id]
            for rec in dataset.records
            if rec.id in responses_by_id
        ]
        ordered_telemetry = [
            telemetry_by_id[rec.id]
            for rec in dataset.records
            if rec.id in telemetry_by_id
        ]
        failed_ids = [
            rec.id
            for rec in dataset.records
            if rec.id not in responses_by_id
        ]
        completed_ids = [rec.id for rec in ordered_responses]

        response_set = ModelResponseSet(
            model_name=self.provider.model_name,
            model_version=self.provider.model_version,
            responses=ordered_responses,
            model_provider=self.provider.provider_name,
            inference_config=self.provider.reproducibility_metadata(),
        )
        perf_report = PerformanceMonitor.summarize(
            ordered_telemetry,
            total_duration_ms=total_duration_ms,
            pricing=self.config.pricing,
        )

        return ExecutionOutcome(
            response_set=response_set,
            performance_report=perf_report,
            execution_logs=logs,
            failed_record_ids=failed_ids,
            completed_record_ids=completed_ids,
            was_cancelled=was_cancelled,
            started_at=started_at,
            completed_at=completed_at,
            rate_limited_retries=rate_limited_retries[0],
            rate_limit_wait_seconds=round(limiter.total_wait_seconds, 6) if limiter else 0.0,
            stopped_by_limit=guard.reason if guard is not None else None,
            gave_up=gave_up[0] if gave_up else None,
        )
