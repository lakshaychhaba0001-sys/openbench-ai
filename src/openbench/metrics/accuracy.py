"""Accuracy metric implementation with deterministic correctness rules."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from openbench.dataset import DatasetRecord
from openbench.exceptions import MetricError
from openbench.metrics.base import BaseMetric, MetricResult
from openbench.metrics.normalization import NormalizationConfig, normalize_text

ALLOWED_CORRECTNESS_RULES = {"exact_or_substring", "exact_only", "word_boundary"}

#: Hyphens, the en dash and the minus sign, which all stand for a minus.
_MINUS = dict.fromkeys((0x2010, 0x2011, 0x2012, 0x2013, 0x2212), "-")
#: 1,234,567 or, in the Indian way, 12,34,567. Anything else with commas is a list, such as 1,2,12.
_GROUPED = re.compile(r"(?<!\d)(?<!\d,)(?!0)\d{1,3}(?:(?:,\d{3})+|(?:,\d{2})+,\d{3})(?!\d)(?!,\d)")
#: Whether an answer begins or ends with a number, such as "-$5", "5 km" and "GPT-4".
_STARTS_WITH_NUMBER = re.compile(r"[-\u2010-\u2013\u2212]?[$\u20ac\u00a3\u20b9]?\.?\d")
_ENDS_WITH_NUMBER = re.compile(r"(\d+)\.?\Z")
#: How much of the text on each side is looked at.
_AROUND = 40
#: "0." and " ." before a number make it the decimals of another one.
_POINT_BEFORE = re.compile(r"(?:\d|^|[^\w.])\.\Z")
#: "-" and "-$" before a number, but not in "10-", "10%-", "x-" and "--".
_MINUS_BEFORE = re.compile(r"(?:^|[^\w)\]%\u00b0-])-[$\u20ac\u00a3\u20b9]?\Z")
#: What makes the minus of an answer such as -5 a dash: the 10 in "10-5".
_JOINED_BEFORE = re.compile(r"[\w)\]%\u00b0]\Z")
_POINT_AFTER = re.compile(r"\.(\d+)")
#: 3/4 is a fraction, so it has no 3 and no 4.
_SLASH_BEFORE = re.compile(r"(?:^|[^\d/])(\d+)/\Z")
_SLASH_AFTER = re.compile(r"/(\d+)(?![\d/])")
#: The 3 of "3 1/2".
_MIXED_NUMBER_BEFORE = re.compile(r"(?:^|[^\d/.,])\d+ \Z")
#: 24.12.2024 and 3.1.2 are no numbers, so their parts stand alone. 12.000.000 is one, in the German way.
_DOTTED = re.compile(r"\d+(?:\.\d+){2,}")
_DOTTED_THOUSANDS = re.compile(r"\d{1,3}(?:\.\d{3})+")


def _stands_alone(expected: str, before: str, after: str) -> bool:
    """Whether ``expected``, found between these texts, isn't only a piece of another number."""
    starts, ends = _STARTS_WITH_NUMBER.match(expected), _ENDS_WITH_NUMBER.search(expected)
    if starts and (_JOINED_BEFORE if expected[0] == "-" else _MINUS_BEFORE).search(before):
        return False
    left, right = re.search(r"[\d.]*\Z", before), re.match(r"[\d.]*", after)
    whole = f"{left.group() if left else ''}{expected}{right.group() if right else ''}".strip(".")
    if not _DOTTED.fullmatch(whole) or _DOTTED_THOUSANDS.fullmatch(whole):
        if starts and _POINT_BEFORE.search(before):
            return False
        decimals = _POINT_AFTER.match(after) if ends else None
        if decimals:  # 12.0 is 12, but 12.000,50 and 12.000.000 aren't
            rest = after[decimals.end():]
            if int(decimals.group(1)) or re.match(r"\.\d", rest) or (len(decimals.group(1)) == 3 and re.match(r",\d", rest)):
                return False
    if _MIXED_NUMBER_BEFORE.search(before) and re.match(r"\d+/\d", expected):
        return False
    # A "/" on both sides is the middle of a date. The same number twice, as in 5/5, is a count.
    bottom = _SLASH_BEFORE.search(before) if starts else None
    top = _SLASH_AFTER.match(after) if ends else None
    if bottom and not top:
        number = re.match(r"\d+", expected)
        return number is not None and number.group() == bottom.group(1)
    if ends and top and not bottom:
        return ends.group(1) == top.group(1)
    return True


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
        # v0.6.0 also stopped finding a number inside another one, such as 12 in 12.5. So tasks whose
        # answer begins or ends with a number are scored in a new way, unless only a full match counts.
        texts = (
            normalize_text(text, self.normalization)
            for r in records if self.rule != "exact_only" and not r.metadata.get("disallow_substring", False)
            for text in (r.expected_answer or "", *r.accepted_answers)
        )
        if any(_STARTS_WITH_NUMBER.match(text) or _ENDS_WITH_NUMBER.search(text) for text in texts):
            self.version = "0.3.0"

    def compute_item(self, record: DatasetRecord, response_text: str) -> MetricResult:
        """Evaluate whether a response is correct according to the configured rule."""
        norm_expected = normalize_text(record.expected_answer, self.normalization)
        norm_response = normalize_text(response_text, self.normalization)

        if not norm_expected:
            raise MetricError(f"Expected answer for record '{record.id}' normalized to empty string")

        disallow_substring = bool(record.metadata.get("disallow_substring", False))

        def match_mode(answer: str) -> str | None:
            if self.rule == "exact_only" or disallow_substring:
                return "exact" if answer == norm_response else None
            if self.rule == "word_boundary":
                return "word_boundary" if self._bounded_contains(answer, norm_response) else None
            if answer == norm_response:
                return "exact"
            return "bounded_substring" if self._bounded_contains(answer, norm_response) else None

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
        if not expected or not response:
            return False
        if _STARTS_WITH_NUMBER.match(expected) or _ENDS_WITH_NUMBER.search(expected):
            # 1,234 and 1234 are the same number, and so are -5 with a hyphen and with a minus sign.
            expected, response = (
                _GROUPED.sub(lambda match: match.group().replace(",", ""), text.translate(_MINUS))
                for text in (expected, response)
            )
        prefix = r"\b" if expected[0].isalnum() else r"(?<!\d)" if expected[0] == "." else ""
        # A sample answer such as "5." ends a sentence, so it isn't in "5.5", but it is in "5.0".
        suffix = r"\b" if expected[-1].isalnum() else r"(?!\d*[1-9]|\d+[.,]\d)" if _ENDS_WITH_NUMBER.search(expected) else ""
        return any(
            _stands_alone(
                expected,
                response[max(0, found.start() - _AROUND):found.start()],
                response[found.end():found.end() + _AROUND],
            )
            for found in re.finditer(f"{prefix}{re.escape(expected)}{suffix}", response)
        )

    def config_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "rule": self.rule,
            "normalization": self.normalization.to_dict(),
        }
