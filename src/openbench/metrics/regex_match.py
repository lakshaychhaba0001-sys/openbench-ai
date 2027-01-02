from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Sequence
from typing import Any

from openbench.dataset import DatasetRecord
from openbench.exceptions import MetricError
from openbench.metrics.base import BaseMetric, MetricResult
from openbench.metrics.normalization import NormalizationConfig, normalize_text
from openbench.timed_match import PatternTimeoutError, match_span

#: Seconds that a pattern may take for one answer. A usual pattern needs less than a thousandth of one.
TIME_LIMIT_SECONDS = 10.0
#: A pattern that ran out of time this often isn't tried on the other answers, so a run always ends.
MAX_TIMEOUTS = 3
#: After this many times the limit, all patterns together have only a second left for each other answer.
MAX_LIMITS_USED = 10


class RegexMatchMetric(BaseMetric):
    name = "regex_match"
    version = "0.1.0"
    score_kind = "binary"
    description = "Binary regex match against metadata answer_pattern with exact-match fallback."
    limitation_note = "Falls back to normalized exact match when no answer_pattern is provided in metadata."
    #: v0.6.1: an answer on which the pattern takes too long has no result. It may or may not fit.
    allows_missing_item_result = True

    def __init__(
        self,
        normalization: NormalizationConfig | None = None,
        fullmatch: bool = False,
        ignore_case: bool = False,
        time_limit: float = TIME_LIMIT_SECONDS,
    ) -> None:
        if isinstance(time_limit, bool) or not isinstance(time_limit, (int, float)) or not 0 < time_limit <= 3600:
            raise MetricError(f"regex_match: time_limit must be a number of seconds from above 0 to 3600, got {time_limit!r}")
        self.normalization = normalization or NormalizationConfig()
        self.fullmatch = fullmatch
        self.ignore_case = ignore_case
        self.time_limit = time_limit
        self._compiled_cache: dict[str, re.Pattern[str]] = {}
        self._timeouts: Counter[str] = Counter()
        self._without_result: list[str] = []
        self._used = 0.0

    def _compile_pattern(self, pattern: str, item_id: str) -> re.Pattern[str]:
        compiled = self._compiled_cache.get(pattern)
        if compiled is None:
            flags = re.IGNORECASE if self.ignore_case else 0
            try:
                compiled = re.compile(pattern, flags)
            except re.error as exc:
                raise MetricError(
                    f"Invalid answer_pattern regex for item {item_id!r}: {exc}"
                ) from exc
            self._compiled_cache[pattern] = compiled
        return compiled

    def has_own_reference(self, record: DatasetRecord) -> bool:
        return bool((record.metadata or {}).get("answer_pattern"))

    def check_records(self, records: Sequence[DatasetRecord]) -> None:
        super().check_records(records)
        # v0.6.1: an answer without text fits no pattern. Only tasks whose pattern would let one through
        # are scored in a new way, so runs on all others can still be compared with older ones.
        patterns = {str(p) for r in records if (p := (r.metadata or {}).get("answer_pattern"))}
        self.version = "0.2.0" if any(map(self._fits_no_text, patterns)) else type(self).version

    def _fits_no_text(self, pattern: str) -> bool:
        try:
            compiled = self._compile_pattern(pattern, "")
        except MetricError:
            return False  # compute_item names the task
        try:
            return any(self._match(compiled, text) is not None for text in ("", " ", "\n"))
        except PatternTimeoutError:
            return False  # then no older run can have counted an empty answer as right: it would never have ended

    def _seconds(self) -> float:
        return self.time_limit if self._used < MAX_LIMITS_USED * self.time_limit else min(self.time_limit, 1.0)

    def _match(self, compiled: re.Pattern[str], text: str) -> tuple[int, int] | None:
        start = time.monotonic()
        try:
            return match_span(compiled, text, fullmatch=self.fullmatch, seconds=self._seconds())
        finally:
            self._used += time.monotonic() - start

    def _span(self, compiled: re.Pattern[str], record: DatasetRecord, text: str) -> tuple[int, int] | None:
        """Where the pattern fits, or ``None``. Raises ``PatternTimeoutError`` if it takes too long."""
        if not text.strip():
            return None  # a pattern for what must not be said would fit an answer without text
        try:
            if self._timeouts[compiled.pattern] >= MAX_TIMEOUTS:
                raise PatternTimeoutError
            return self._match(compiled, text)
        except PatternTimeoutError:
            self._timeouts[compiled.pattern] += 1
            self._without_result.append(record.id)
            raise

    def prepare_items(self, items: list[tuple[DatasetRecord, str]]) -> None:
        self._timeouts.clear()
        self._without_result.clear()
        self._used = 0.0

    def evaluation_warnings(self, model_name: str) -> list[str]:
        """Name the tasks whose pattern ran out of time (v0.6.1)."""
        ids = list(dict.fromkeys(self._without_result))
        if not ids:
            return []
        shown = ", ".join(ids[:5]) + (f" and {len(ids) - 5} more" if len(ids) > 5 else "")
        later = ", or than 1 second after many slow ones," if self._seconds() < self.time_limit else ""
        return [
            f"The answer_pattern of {len(ids)} task(s) took longer than {self.time_limit:g} seconds{later} or too much "
            f"memory on an answer of '{model_name}', so regex_match has no result there: {shown}. Such a pattern often repeats something "
            "that is itself repeated, such as (a+)+. Write it in a simpler way, then score the answers again."
        ]

    def compute_item(self, record: DatasetRecord, response_text: str) -> MetricResult | None:
        metadata = record.metadata or {}
        pattern = metadata.get("answer_pattern")

        if not pattern:
            norm_response = normalize_text(response_text, self.normalization)
            norm_expected = normalize_text(record.expected_answer, self.normalization)
            matched = norm_expected == norm_response
            return MetricResult(
                metric_name=self.name,
                score=1.0 if matched else 0.0,
                passed=matched,
                details={
                    "fallback": "exact_match",
                    "fallback_reason": "No answer_pattern present in metadata",
                    "normalized_expected": norm_expected,
                    "normalized_response": norm_response,
                },
            )

        compiled = self._compile_pattern(str(pattern), record.id)
        try:
            span = self._span(compiled, record, response_text)
        except PatternTimeoutError:
            return None
        matched = span is not None
        return MetricResult(
            metric_name=self.name,
            score=1.0 if matched else 0.0,
            passed=matched,
            details={
                "pattern": str(pattern),
                "fullmatch": self.fullmatch,
                "ignore_case": self.ignore_case,
                "matched_text": response_text[slice(*span)] if span is not None else None,
            },
        )

    def config_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "fullmatch": self.fullmatch,
            "ignore_case": self.ignore_case,
            "normalization": self.normalization.to_dict(),
        }
