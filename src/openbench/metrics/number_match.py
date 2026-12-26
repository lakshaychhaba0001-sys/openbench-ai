"""Number match metric: compares numbers by value, not by the way they are written."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any

from openbench.dataset import DatasetRecord
from openbench.exceptions import MetricError
from openbench.metrics.base import BaseMetric, MetricResult

#: Longer numbers are not read. This keeps the work small for a reply that repeats one digit
#: for pages, and stays below the limit of 4,300 digits that newer Python versions set.
MAX_NUMBER_LENGTH = 1000
MAX_EXPONENT_DIGITS = 3

# Typographic minus, en dash, hyphen. The hyphen stays last: these go into a character class.
_MINUS_SIGNS = "\u2212\u2013-"
_CURRENCY_SIGNS = "$\u20ac\u00a3\u20b9"

# "{,}" is how LaTeX writes a comma between thousands.
_COMMA = r"(?:,|\{,\})"
# 1,00,000 and 12,34,567, as in India: groups of two, then one of three. It has to be the whole run
# of groups, because a piece of 1,00,000,000 is not a number that anyone wrote.
_INDIAN_GROUPS = (
    rf"(?<![0-9],)(?<![0-9]\{{,\}})[1-9][0-9]?(?:{_COMMA}[0-9]{{2}})+{_COMMA}[0-9]{{3}}(?!{_COMMA}?[0-9])"
)
# 1250, 1,250, 1,00,000, 8.75, .5 and 1.5e3.
_NUMBER = (
    rf"(?:(?:[1-9][0-9]{{0,2}}(?:{_COMMA}[0-9]{{3}})+(?![0-9])|{_INDIAN_GROUPS}|[0-9]+)(?:\.[0-9]+)?"
    r"|(?<!\.)\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
)
_LATEX_FRACTION = (
    rf"\\[dt]?frac\{{\s*(?P<latex_top>[-\u2212]?{_NUMBER})\s*\}}"
    rf"\{{\s*(?P<latex_bottom>[-\u2212]?{_NUMBER})\s*\}}"
)
# "3 1/2" is matched as one piece so that it is not mistaken for 3 or for 1/2.
_MIXED = (
    r"(?P<mixed>[0-9]+(?:[ \t]+[0-9]+/[0-9]+|[ \t]*\\[dt]?frac\{[^{}]*\}\{[^{}]*\}"
    r"|[ \t]*[\u00bc-\u00be\u2150-\u215e]))"
)
_PLAIN = rf"(?P<top>{_NUMBER})(?:[ \t]*/[ \t]*(?P<bottom>{_NUMBER}))?"
# Digits that belong to a name (R2, x_1) or are an exponent (m^2) are not numbers of their own.
_NOT_INSIDE_A_NAME = r"(?<![A-Za-z0-9])(?<![A-Za-z0-9]_)(?<!\^)(?<![_^]\{)"
_NUMBER_IN_TEXT = re.compile(rf"{_LATEX_FRACTION}|{_NOT_INSIDE_A_NAME}(?:{_MIXED}|{_PLAIN})")
_WHOLE_NUMBER = re.compile(
    rf"(?P<sign>[+{_MINUS_SIGNS}]?)[ \t]*(?:{_MIXED}|{_LATEX_FRACTION}|{_PLAIN})"
)

_BOX = re.compile(r"\\boxed\s*\{")
_EQUALS = re.compile(r"(?<![!<>])=")
# "answer is" and "answer:" (also "**Answer**:"), but not "answer is not".
_PHRASE = r"\banswer\s+is\b(?![\s*_]+not\b)|\banswer[\s*_]*:"
_ANSWER_PHRASE = re.compile(_PHRASE, re.IGNORECASE)
# The same or "=", but not "!=", "<=" or ">=".
_ANSWER_MARKER = re.compile(rf"{_PHRASE}|(?<![!<>])=", re.IGNORECASE)
# What may stand between the phrase and the number that it gives: "**", "$", "x =", a sign.
_LEAD = re.compile(
    rf"[\s:*_$(]*(?:\\[(\[]\s*)?(?:[A-Za-z][A-Za-z0-9_]{{0,2}}\s*=\s*)?"
    rf"[+*_ \t{_CURRENCY_SIGNS}{_MINUS_SIGNS}]*"
)
# The number starts a calculation ("3 \u00d7 4 = 12", "60 km * 3", "5x = 45"), so it is not the answer.
_CALCULATION = re.compile(
    r"\([0-9]|[ \t]*x[ \t]*[0-9]"
    r"|[ \t*_$%]*(?:[A-Za-z]+[ \t*_$]*)?"
    r"(?:[+=^\u00d7\u00b7\u00f7]|\\(?:times|cdot|div)\b|[*/\u2212\u2013-][ \t]*\(?[0-9\\])"
)
_LIST_ITEM = re.compile(r"[.)][ \t]+\S")


def _to_fraction(text: str) -> Fraction | None:
    exponent = re.search(r"[eE][+-]?([0-9]+)$", text)
    if exponent and len(exponent.group(1)) > MAX_EXPONENT_DIGITS:
        return None
    return Fraction(text.replace("{,}", "").replace(",", "").replace("\u2212", "-"))


def _unsigned_value(match: re.Match[str]) -> Fraction | None:
    """Return the value of a match, or None if it can't be read (3 1/2, 1/0, far too long)."""
    if match.group("mixed") is not None or len(match.group(0)) > MAX_NUMBER_LENGTH:
        return None
    top = _to_fraction(match.group("latex_top") or match.group("top"))
    bottom_text = match.group("latex_bottom") or match.group("bottom")
    bottom = _to_fraction(bottom_text) if bottom_text else Fraction(1)
    if top is None or not bottom:
        return None
    return top / bottom


def parse_number(text: str) -> Fraction | None:
    """Return the exact value of ``text`` if the whole text is one number, else ``None``.

    Reads ``8.75``, ``-4``, ``35/4``, ``1,250``, ``1,00,000``, ``1.5e3`` and ``\\frac{35}{4}``.
    Returns ``None`` for ``6x+4``, ``50%``, ``3 1/2``, ``1/0`` and numbers longer than
    ``MAX_NUMBER_LENGTH``.
    """
    match = _WHOLE_NUMBER.fullmatch(text.strip())
    if match is None:
        return None
    value = _unsigned_value(match)
    if value is None:
        return None
    return -value if match.group("sign") not in ("", "+") else value


def _sign_start(text: str, start: int) -> int | None:
    """Return where the minus sign of the number at ``start`` is, or None if it has none.

    In ``10-4``, ``x-4`` and ``5\u20139`` the line stands between two things and is not a sign.
    """
    before = start - 1
    if before > 0 and text[before] in _CURRENCY_SIGNS and text[before - 1] in _MINUS_SIGNS:
        before -= 1
    if before >= 0 and text[before] in _MINUS_SIGNS:
        previous = text[before - 1] if before else ""
        joins = re.match(r"[A-Za-z0-9)\]}]", previous)
        return None if joins else before
    # "x = - 4": with a space in between, only straight after "=", ":" or an opening bracket.
    head = text[:start].rstrip(" \t")
    if head and head[-1] in _MINUS_SIGNS:
        previous = head[:-1].rstrip(" \t")[-1:]
        if previous and previous in "=:({":
            return len(head) - 1
    return None


def _last_box(text: str) -> str | None:
    """Return what is inside the last ``\\boxed{...}``, or None without one that is closed."""
    start = None
    for match in _BOX.finditer(text):
        start = match.end()
    if start is None:
        return None
    depth = 1
    for position in range(start, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return text[start:position]
    return None


def _last_match(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    last = None
    for match in pattern.finditer(text):
        last = match
    return last


def _stated_answer(text: str) -> re.Match[str] | None:
    """Return the number that the last "answer is" or "answer:" gives directly, if it does.

    A phrase with no number after it ("I hope this answer is clear") is passed over. When a
    calculation or an explanation follows the phrase instead of a number, there is no result.
    """
    limit = len(text)
    for phrase in reversed(list(_ANSWER_PHRASE.finditer(text))):
        found = _NUMBER_IN_TEXT.search(text, phrase.end(), limit)
        if found is not None:
            lead = _LEAD.match(text, phrase.end(), found.start())
            if lead is None or lead.end() != found.start() or _CALCULATION.match(text, found.end()):
                return None
            numbered = "\n" in lead.group(0) and _LIST_ITEM.match(text, found.end())
            return None if numbered else found
        limit = phrase.start()
    return None


def _final_number(response: str) -> tuple[str, str, re.Match[str] | None]:
    """Return the rule that applied, the text it looked in, and the number it found there."""
    box = _last_box(response)
    if box is not None:
        # The box is the reply's own final answer, so a number elsewhere does not replace it.
        text = "{" + box
        equals = _last_match(_EQUALS, text)
        found = _NUMBER_IN_TEXT.search(text, equals.end()) if equals else None
        return "boxed", text, found or _NUMBER_IN_TEXT.search(text)
    stated = _stated_answer(response)
    if stated is not None:
        return "answer_marker", response, stated
    marker = _last_match(_ANSWER_MARKER, response)
    if marker is not None:
        found = _NUMBER_IN_TEXT.search(response, marker.end())
        if found is not None:
            return "answer_marker", response, found
    found = _last_match(_NUMBER_IN_TEXT, response)
    return ("last_number" if found else "none"), response, found


class NumberMatchMetric(BaseMetric):
    """Checks whether the final number in a response has the value of the expected answer.

    The final number is the first of these that applies; ``details["rule"]`` says which one did:

    - ``"boxed"``: the number in the last ``\\boxed{...}``.
    - ``"answer_marker"``: the number that the last "answer is" or "answer:" gives directly;
      else the first number after the last "answer is", "answer:" or "=".
    - ``"last_number"``: the last number in the response.

    Values are compared as exact fractions. ``tolerance`` is the largest difference that still
    passes, 0 by default. An item whose expected answer is not one number has no result.
    """

    name = "number_match"
    # 0.2.0 reads numbers grouped the Indian way.
    version = "0.2.0"
    score_kind = "binary"
    description = (
        "Checks whether the final number in the response equals the expected number by value "
        "(8.75, 8.750 and 35/4 are equal)."
    )
    limitation_note = (
        "Reads one final number and works nothing out: algebra, units, percent signs, mixed "
        "numbers (3 1/2), decimal commas and numbers in words are not understood. Items whose "
        "expected answer is not a single number are left out."
    )
    allows_missing_item_result = True

    def __init__(self, tolerance: int | float = 0) -> None:
        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
            or (isinstance(tolerance, float) and not math.isfinite(tolerance))
            or tolerance < 0
        ):
            raise MetricError(
                f"number_match: tolerance must be a number of 0 or more, got {tolerance!r}"
            )
        self.tolerance = tolerance
        # repr() keeps 0.1 as one tenth instead of the nearest binary fraction.
        self._tolerance = Fraction(repr(tolerance)) if isinstance(tolerance, float) else Fraction(tolerance)

    def compute_item(self, record: DatasetRecord, response_text: str) -> MetricResult | None:
        """Compare the final number in the response with the expected answer by value."""
        expected = parse_number(record.expected_answer or "")
        if expected is None:
            return None
        targets = [(record.expected_answer, expected)]
        for answer in record.accepted_answers:
            accepted = parse_number(answer)
            if accepted is not None:
                targets.append((answer, accepted))

        rule, text, found = _final_number(response_text)
        number: str | None = None
        value: Fraction | None = None
        if found is not None:
            sign = _sign_start(text, found.start())
            number = text[found.start() if sign is None else sign : found.end()]
            if len(number) > MAX_NUMBER_LENGTH:
                number = number[:40] + "..."
            value = _unsigned_value(found)
            if value is not None and sign is not None:
                value = -value

        matched_answer = None
        if value is not None:
            for answer, target in targets:
                if abs(value - target) <= self._tolerance:
                    matched_answer = answer
                    break
        passed = matched_answer is not None
        return MetricResult(
            metric_name=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            details={
                "rule": rule,
                "response_number": number,
                "response_value": None if value is None else str(value),
                "expected_value": str(expected),
                "matched_answer": matched_answer,
                "tolerance": self.tolerance,
            },
        )

    def config_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "tolerance": self.tolerance,
        }
