"""Accuracy metric implementation with deterministic correctness rules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from openbench.dataset import DatasetRecord
from openbench.exceptions import MetricError
from openbench.metrics._numbers import (
    NUMBERS_GUESSED,
    NUMBERS_UNCLEAR,
    Reading,
    begins_or_ends_with_number,
    contains,
    join_groups,
    joined_groups,
    read,
)
from openbench.metrics.base import BaseMetric, MetricResult
from openbench.metrics.normalization import NormalizationConfig, normalize_text

ALLOWED_CORRECTNESS_RULES = {"exact_or_substring", "exact_only", "word_boundary"}


class AccuracyMetric(BaseMetric):
    """Calculates proportion of correctly answered items under a deterministic rule.

    Try the expected answer first, then each accepted alternative in order,
    using the same normalization and rule for every answer.

    Supported deterministic correctness rules (`rule` parameter):
    - `"exact_or_substring"` (default): An item is marked correct (1.0) if:
      1. The normalized response equals the normalized expected answer, OR
      2. If `record.metadata` specifies `"disallow_substring": true`, only exact match counts;
         otherwise, the normalized expected answer appears as a token/phrase match within
         the normalized response (using word boundaries when the expected answer starts/ends
         with alphanumeric characters, preventing false matches like `'18'` inside `'180'`).
    - `"exact_only"`: Requires exact match after normalization.
    - `"word_boundary"`: Requires the normalized expected answer to appear with word boundaries
      inside the normalized response.
    """

    name = "accuracy"
    version = "0.1.0"
    score_kind = "binary"
    description = (
        "Calculates the proportion of evaluation items answered correctly according "
        "to a deterministic correctness rule (default: exact match or bounded answer containment)."
    )
    limitation_note = (
        "Deterministic accuracy verifies whether the expected answer appears in the response "
        "using string/boundary rules; it does not parse negation or complex semantic equivalence."
    )

    def __init__(
        self,
        rule: str = "exact_or_substring",
        normalization: NormalizationConfig | None = None,
    ) -> None:
        if rule not in ALLOWED_CORRECTNESS_RULES:
            raise MetricError(
                f"Invalid accuracy correctness rule '{rule}'. "
                f"Allowed rules: {sorted(ALLOWED_CORRECTNESS_RULES)}"
            )
        self.rule = rule
        self.normalization = normalization or NormalizationConfig()

    def check_records(self, records: Sequence[DatasetRecord]) -> None:
        super().check_records(records)
        # v0.6.0 added accepted answers. Tasks without any are scored as before and keep the version,
        # so a run on them can still be compared with an older one.
        self.version = "0.2.0" if any(r.accepted_answers for r in records) else type(self).version
        # v0.6.0 also stopped finding a number inside another one, such as 12 in 12.5 (0.3.0), and v0.6.1
        # reads numbers such as 12,5 (0.4.0). So tasks whose answer begins or ends with a number are
        # scored in a new way, unless only a full match counts.
        texts = (
            normalize_text(text, self.normalization)
            for r in records if self.rule != "exact_only" and not r.metadata.get("disallow_substring", False)
            for text in (r.expected_answer or "", *r.accepted_answers)
        )
        if any(map(begins_or_ends_with_number, texts)):
            self.version = "0.4.0"

    def compute_item(self, record: DatasetRecord, response_text: str) -> MetricResult:
        """Evaluate whether a response is correct according to the configured rule."""
        norm_expected = normalize_text(record.expected_answer, self.normalization)
        norm_response = normalize_text(response_text, self.normalization)

        if not norm_expected:
            raise MetricError(f"Expected answer for record '{record.id}' normalized to empty string")

        disallow_substring = bool(record.metadata.get("disallow_substring", False))
        joined = normalize_text(join_groups(response_text), self.normalization)
        readings: list[Reading] = []

        def match_mode(answer: str) -> str | None:
            if self.rule == "exact_only" or disallow_substring:
                return "exact" if answer == norm_response else None
            if self.rule != "word_boundary" and answer == norm_response:
                return "exact"
            reading = read(answer, joined)
            if joined != norm_response and not reading.guessed and contains(answer, norm_response, whole_words=True) != reading.found:
                reading.guessed.update(joined_groups(response_text))
            if reading.found:
                readings.clear()
            readings.append(reading)
            return None if not reading.found else "word_boundary" if self.rule == "word_boundary" else "bounded_substring"

        mode = match_mode(norm_expected)
        accepted = record.accepted_answers
        matched_answer = record.expected_answer if mode else None
        if mode is None:
            for candidate in accepted:
                normalized = normalize_text(candidate, self.normalization)
                if not normalized:
                    continue
                mode = match_mode(normalized)
                if mode is not None:
                    matched_answer = candidate
                    break

        details: dict[str, Any] = {
            "rule": self.rule,
            "match_mode": mode or "none",
            "normalized_expected": norm_expected,
            "normalized_response": norm_response,
        }
        if accepted:
            details["matched_answer"] = matched_answer
        if mode != "exact":
            guessed = {written: meant for reading in readings for written, meant in reading.guessed.items()}
            unclear = list(dict.fromkeys(number for reading in readings for number in reading.unclear if number not in guessed))
            if guessed:
                details[NUMBERS_GUESSED] = guessed
            if unclear:
                details[NUMBERS_UNCLEAR] = unclear

        is_correct = mode is not None
        return MetricResult(
            metric_name=self.name,
            score=1.0 if is_correct else 0.0,
            passed=is_correct,
            details=details,
        )

    @staticmethod
    def _bounded_contains(expected: str, response: str) -> bool:
        """Check whether `expected` appears inside `response` respecting word boundaries.

        If `expected` starts or ends with an alphanumeric character, require a word
        boundary on that side so `'18'` does not falsely match `'180'` and `'cat'`
        does not falsely match `'category'`. A number also has to stand on its own: `'18'` does not
        match `'18.5'`, `'18,000'`, `'-18'` or `'18/20'`, but it does match `'18.0'` and `'$18'`.
        """
        return contains(expected, response, whole_words=True)

    def config_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "rule": self.rule,
            "normalization": self.normalization.to_dict(),
        }
