from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from openbench.dataset import DatasetRecord
from openbench.exceptions import MetricError
from openbench.metrics.base import BaseMetric, MetricResult
from openbench.metrics.normalization import NormalizationConfig, normalize_text


class RegexMatchMetric(BaseMetric):
    name = "regex_match"
    version = "0.1.0"
    score_kind = "binary"
    description = "Binary regex match against metadata answer_pattern with exact-match fallback."
    limitation_note = "Falls back to normalized exact match when no answer_pattern is provided in metadata."

    def __init__(
        self,
        normalization: NormalizationConfig | None = None,
        fullmatch: bool = False,
        ignore_case: bool = False,
    ) -> None:
        self.normalization = normalization or NormalizationConfig()
        self.fullmatch = fullmatch
        self.ignore_case = ignore_case
        self._compiled_cache: dict[str, re.Pattern[str]] = {}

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
        return any((compiled.fullmatch if self.fullmatch else compiled.search)(text) for text in ("", " ", "\n"))

    def compute_item(self, record: DatasetRecord, response_text: str) -> MetricResult:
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
        match_obj = (
            None  # a pattern for what must not be said would fit an answer without text
            if not response_text.strip()
            else compiled.fullmatch(response_text)
            if self.fullmatch
            else compiled.search(response_text)
        )
        matched = match_obj is not None
        return MetricResult(
            metric_name=self.name,
            score=1.0 if matched else 0.0,
            passed=matched,
            details={
                "pattern": str(pattern),
                "fullmatch": self.fullmatch,
                "ignore_case": self.ignore_case,
                "matched_text": match_obj.group(0) if match_obj is not None else None,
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
