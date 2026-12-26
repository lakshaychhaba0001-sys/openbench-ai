"""Field match metric: compares the facts in a response with the expected ones, field by field."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from datetime import date
from fractions import Fraction
from typing import Any

from openbench.dataset import DatasetRecord
from openbench.exceptions import ConfigurationError, MetricError
from openbench.metrics.base import BaseMetric, MetricResult
from openbench.metrics.normalization import NormalizationConfig, normalize_text
from openbench.metrics.number_match import MAX_NUMBER_LENGTH, parse_number

MAX_NAME_LENGTH = 100
MAX_SHOWN_LENGTH = 200
MAX_EXTRA_FIELDS_LISTED = 50
_MAX_SHOWN_DEPTH = 10
#: A reply that opens more broken objects than this is not searched further, to keep it quick.
_MAX_BROKEN_OBJECTS = 1000


class _Number(str):
    """A JSON number as it was written, so that no digit is lost before values are compared."""


class _Fields(tuple[tuple[str, Any], ...]):
    """The name and value pairs of a JSON object or of a list of lines, repeated names included."""


# Numbers stay text: int() refuses more than 4,300 digits, and a float would round.
_DECODER = json.JSONDecoder(
    object_pairs_hook=_Fields, parse_int=_Number, parse_float=_Number, parse_constant=_Number
)
# "{x}" in a formula or in code is not the start of an object.
_OBJECT_START = re.compile(r"\{\s*[\"}]")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# 01234 is a postcode or a reference, not the number 1234.
_LEADING_ZERO = re.compile(r"[+-]?0[0-9]")
_LINE_START = re.compile(r"^\s*(?:(?:[-*+\u2022]|[0-9]{1,3}[.)]|#{1,6}|>)\s+)*")
_WRAPPERS = ("**", "`", '"', "'")

# What units="ignore" may leave out. Fixed lists: with "any short word", "5 k", "5 million" and
# "5 or 6" would count as 5. A unit that isn't here is wrong, as it is without the option.
_CURRENCY_SIGNS = (
    *"$\u20ac\u00a3\u00a5\u20b9\u20a9\u20ba\u20bd\u20b4\u20ab\u20a6\u20b1\u20aa\u0e3f",
    "US$", "CA$", "C$", "AU$", "A$", "NZ$", "HK$", "S$", "R$",
)
_CURRENCY_CODES = (
    "USD EUR GBP INR JPY CNY AUD CAD NZD CHF SEK NOK DKK PLN CZK HUF RON TRY ILS AED SAR ZAR NGN KES "
    "EGP BRL MXN ARS CLP COP SGD HKD TWD KRW THB VND IDR MYR PHP PKR BDT LKR NPR RUB UAH Rs"
).split()
# One letter can mean two things ("5 M", "5 K"), so these count only as written here.
_SHORT_UNITS = frozenset("m g l L s h t W V % \u00b0".split())
_UNITS = frozenset(
    unit.casefold()
    for unit in (
        "mm cm km in inch inches ft foot feet yd yard yards mi mile miles metre metres meter meters "
        "centimetre centimetres centimeter centimeters millimetre millimetres millimeter millimeters "
        "kilometre kilometres kilometer kilometers "
        "m2 m\u00b2 m^2 km2 km\u00b2 km^2 cm2 cm\u00b2 cm^2 ft2 ft\u00b2 ft^2 sqm sqft ha hectare hectares acre acres "
        "m3 m\u00b3 m^3 cm3 cm\u00b3 cm^3 ml cl dl litre litres liter liters gal gallon gallons "
        "\u00b5g mg kg lb lbs oz gram grams kilogram kilograms tonne tonnes ton tons pound pounds ounce ounces "
        "ms sec secs second seconds min mins minute minutes hr hrs hour hours day days week weeks "
        "month months yr yrs year years "
        "km/h kmh kph mph m/s \u00b0C \u00b0F Hz kHz MHz GHz kW MW kWh MWh kJ cal kcal "
        "byte bytes kB MB GB TB KiB MiB GiB TiB px pixel pixels percent "
        "dollar dollars euro euros rupee rupees yen cent cents pence "
        "pc pcs piece pieces item items unit units"
    ).split()
)
_CURRENCY = frozenset(_CURRENCY_SIGNS).union(
    *((code, code.lower()) for code in _CURRENCY_CODES if code != "TRY"),  # "try 5" is no amount
    ("TRY",),
)
_LONGEST_UNIT = max(map(len, _CURRENCY | _UNITS))
_CURRENCY_IN_FRONT = re.compile(
    r"([+\u2212\u2013-]?)\s*(Rs\.|rs\.|" + "|".join(map(re.escape, sorted(_CURRENCY, key=lambda c: (-len(c), c)))) + ")"
)


def _normal_name(name: str) -> str:
    """``Order_Date``, ``order date`` and ``order-date`` are the same field."""
    text = unicodedata.normalize("NFC", name).casefold()
    return re.sub(r"[\s_-]+", " ", text).strip()


def _unwrap(text: str) -> str:
    """Take off the quotes or Markdown marks around a whole value."""
    text = text.strip()
    for mark in _WRAPPERS:
        if len(text) > 2 * len(mark) and text.startswith(mark) and text.endswith(mark):
            text = text[len(mark) : -len(mark)].strip()
    return text


def _line_value(text: str) -> Any:
    text = text.strip()
    if text[:1] in ("[", "{"):
        try:
            return _DECODER.decode(text)
        except (ValueError, RecursionError):
            return text
    text = _unwrap(text)
    return None if text.lower() == "null" else text


def _read_line(line: str) -> tuple[str, Any] | None:
    """Read ``name: value``, also as ``- **Name:** value``. Return None for any other line."""
    before, colon, after = _LINE_START.sub("", line).partition(":")
    if before.startswith("**") and not before.rstrip().endswith("**"):
        before, after = before[2:], after.lstrip().removeprefix("**")
    name = _unwrap(before)
    if (
        not colon
        or before.startswith(('"', "{", "["))  # a piece of broken JSON, which is not repaired
        or len(name) > MAX_NAME_LENGTH
        or after.startswith("//")  # a web address
        or not any(char.isalnum() for char in name)
    ):
        return None
    return name, _line_value(after)


def _read_objects(text: str) -> list[_Fields]:
    """Return every JSON object in the text that isn't inside another one."""
    objects = []
    broken = 0
    match = _OBJECT_START.search(text)
    while match is not None and broken < _MAX_BROKEN_OBJECTS:
        try:
            value, end = _DECODER.raw_decode(text, match.start())
            objects.append(value)
        except json.JSONDecodeError as exc:
            # Go on after the fault, not inside the broken object.
            end = max(exc.pos, match.start() + 1)
            broken += 1
        except RecursionError:
            break
        match = _OBJECT_START.search(text, end)
    return objects


def _by_name(fields: _Fields) -> dict[str, list[tuple[str, Any]]]:
    """Group the pairs by normal name, in the order in which the names first appear."""
    groups: dict[str, list[tuple[str, Any]]] = {}
    for name, value in fields:
        groups.setdefault(_normal_name(name), []).append((name, value))
    return groups


def _read_reply(text: str, expected: _Fields) -> tuple[str, _Fields]:
    """Return how the reply was read (``json``, ``lines`` or ``none``) and the fields in it."""
    lines = _Fields(pair for pair in map(_read_line, text.splitlines()) if pair is not None)
    readings = [("json", fields) for fields in reversed(_read_objects(text))]
    readings.append(("lines", lines))
    names = _by_name(expected).keys()
    for reading in readings:
        if names & _by_name(reading[1]).keys():
            return reading
    return next((reading for reading in readings if reading[1]), ("none", _Fields()))


def _names_differ(fields: _Fields) -> bool:
    return len(_by_name(fields)) == len(fields)


def _expected_from_answer(answer: str) -> _Fields | None:
    """Read the expected fields from ``expected_answer``; None if it isn't a clear set of them."""
    try:
        value = _DECODER.decode(answer.strip())
    except RecursionError:
        return None
    except json.JSONDecodeError:
        pairs = []
        for line in answer.splitlines():
            if not line.strip():
                continue
            pair = _read_line(line)
            # Stricter than for a reply: "at 10:30" must not become a field.
            after = line.partition(":")[2].removeprefix("**")
            if pair is None or (after and not after[0].isspace()):
                return None
            pairs.append(pair)
        value = _Fields(pairs)
    return value if isinstance(value, _Fields) and value and _names_differ(value) else None


def _expected_from_metadata(raw: Any) -> _Fields:
    """Read ``metadata.expected_fields``. Raises ValueError with the reason if it is malformed."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError("must be an object with at least one field")
    try:
        fields: _Fields = _DECODER.decode(json.dumps(raw))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"can't be read as JSON ({exc})") from exc
    if not _names_differ(fields):
        raise ValueError("has two names that count as the same field")
    return fields


def _expected_fields(record: DatasetRecord) -> _Fields | None:
    raw = record.metadata.get("expected_fields")
    return _expected_from_answer(record.expected_answer) if raw is None else _expected_from_metadata(raw)


def _as_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _is_date(text: str) -> bool:
    if not _DATE.fullmatch(text):
        return False
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _kind(expected: Any) -> str:
    """Return how a field is compared. The expected value alone decides it."""
    if _is_blank(expected):
        return "empty"
    if isinstance(expected, _Fields):
        return "object"
    if isinstance(expected, list):
        return "list"
    if isinstance(expected, bool):
        return "true_false"
    text = _as_text(expected)
    if _is_date(text):
        return "date"
    if not _LEADING_ZERO.match(text) and parse_number(text) is not None:
        return "number"
    return "text"


def _plain(value: Any, depth: int = 0) -> Any:
    if isinstance(value, (list, _Fields)):
        if depth >= _MAX_SHOWN_DEPTH:
            return "..."
        if isinstance(value, list):
            return [_plain(item, depth + 1) for item in value]
        return {name: _plain(item, depth + 1) for name, item in value}
    if isinstance(value, _Number) and len(value) <= 15:
        return json.loads(value)
    return value


def _show(value: Any) -> str | bool | None:
    """Return a value for the details: as text, and cut when it is long."""
    if value is None or isinstance(value, bool):
        return value
    nested = isinstance(value, (list, _Fields))
    text = json.dumps(_plain(value), ensure_ascii=False) if nested else str(value)
    return text if len(text) <= MAX_SHOWN_LENGTH else text[:MAX_SHOWN_LENGTH] + "..."


def _number_without_unit(text: str) -> tuple[Fraction, str] | None:
    """Read a number with one currency sign or unit, as in ``$1,250``, ``-$5`` and ``12 kg``.

    Returns the number and the unit, or None if the text is anything else, a number with a unit
    on both sides included. A currency may stand on either side, any other unit only behind.
    """
    text = text.strip()
    if len(text) > MAX_NUMBER_LENGTH + _LONGEST_UNIT + 10:
        return None
    front = _CURRENCY_IN_FRONT.match(text)
    if front is not None:
        value = parse_number(front[1] + text[front.end() :].lstrip())
        return None if value is None else (value, front[2])
    body = text.removesuffix(".")  # "12 kg."
    for length in range(min(_LONGEST_UNIT, len(body) - 1), 0, -1):
        unit = body[-length:]
        if unit in _CURRENCY or unit in _SHORT_UNITS or (length > 1 and unit.casefold() in _UNITS):
            value = parse_number(body[:-length])
            if value is not None:
                return value, unit
    return None


class FieldMatchMetric(BaseMetric):
    """Scores the facts pulled out of a text field by field, without a judge model.

    The response is a JSON object or ``name: value`` lines. The expected fields come from
    ``metadata.expected_fields`` (an object) or, without it, from ``expected_answer`` in either
    form. The score is the share of expected fields that are right, and ``details["fields"]``
    says for each one whether it is ``"right"``, ``"wrong"`` or ``"missing"``. Fields that
    nobody asked for are listed and don't lower the score. An item whose expected answer has no
    fields has no result.

    ``units="ignore"`` also accepts a number with one currency sign or unit, such as ``$1,250`` or
    ``12 kg``, where the expected value is a number without one. It doesn't check that it is the
    right unit.
    """

    name = "field_match"
    # 0.2.0 reads numbers grouped the Indian way, as number_match does.
    version = "0.2.0"
    score_kind = "bounded_continuous"
    description = (
        "Share of the expected fields that the response gets right, read from JSON or from "
        "'name: value' lines."
    )
    limitation_note = (
        "Compares values, not meanings: another wording, a unit, a currency sign or a date that "
        "is not written YYYY-MM-DD is wrong. Extra fields are listed but not penalised. Items "
        "whose expected answer has no fields are left out."
    )
    allows_missing_item_result = True

    def __init__(self, normalization: NormalizationConfig | None = None, units: str = "strict") -> None:
        if units not in ("strict", "ignore"):
            raise MetricError(f"field_match: units must be 'strict' or 'ignore', got {units!r}")
        self.normalization = normalization or NormalizationConfig()
        self.units = units
        if units == "ignore":
            self.limitation_note = (
                "Compares values, not meanings: another wording or a date that is not written "
                "YYYY-MM-DD is wrong. A unit or currency sign beside an expected plain number is left "
                "out without checking that it is the right one, so '5 minutes' counts for an expected "
                "5 that means hours. Extra fields are listed but not penalised. Items whose expected "
                "answer has no fields are left out."
            )

    def has_own_reference(self, record: DatasetRecord) -> bool:
        return record.metadata.get("expected_fields") is not None

    def check_records(self, records: Sequence[DatasetRecord]) -> None:
        """Refuse malformed ``expected_fields``, and a dataset in which no task has any fields."""
        super().check_records(records)
        any_fields = False
        for record in records:
            try:
                any_fields = _expected_fields(record) is not None or any_fields
            except ValueError as exc:
                raise ConfigurationError(f"Task '{record.id}': metadata.expected_fields {exc}") from exc
        if records and not any_fields:
            raise ConfigurationError(
                f"Metric '{self.name}' needs expected fields, but none of the {len(records)} task(s) "
                "has any. Write expected_answer as a JSON object or as 'name: value' lines, or add "
                "metadata.expected_fields."
            )

    def _is_right(self, expected: Any, found: Any, units_left_out: list[str]) -> bool:
        """Compare one value. Adds each unit that was left out to ``units_left_out``."""
        kind = _kind(expected)
        if kind == "empty" or _is_blank(found):
            return kind == "empty" and _is_blank(found)
        if kind == "object":
            if not isinstance(found, _Fields):
                return False
            given = _by_name(found)
            for name, value in expected:
                pairs = given.get(_normal_name(name), [])
                if not pairs or not all(self._is_right(value, item, units_left_out) for _, item in pairs):
                    return False
            return True
        if kind == "list":
            return (
                isinstance(found, list)
                and len(found) == len(expected)
                and all(self._is_right(*pair, units_left_out) for pair in zip(expected, found, strict=True))
            )
        if isinstance(found, (list, _Fields)):
            return False
        text, found_text = _as_text(expected), _as_text(found)
        if kind == "number":
            value = parse_number(found_text)
            if value is None and self.units == "ignore":
                without_unit = _number_without_unit(found_text)
                if without_unit is not None:
                    value, unit = without_unit
                    if unit not in units_left_out:
                        units_left_out.append(unit)
            return value == parse_number(text)
        if kind == "date":
            return found_text == text
        if kind == "true_false":
            return found_text.lower() == text
        wanted = normalize_text(text, self.normalization)
        # With strip_punctuation, "-" and "?" both become nothing.
        return normalize_text(found_text, self.normalization) == wanted if wanted else found_text == text

    def compute_item(self, record: DatasetRecord, response_text: str) -> MetricResult | None:
        """Compare each expected field with the one of the same name in the response."""
        try:
            expected = _expected_fields(record)
        except ValueError as exc:
            raise MetricError(f"Task '{record.id}': metadata.expected_fields {exc}") from exc
        if expected is None:
            return None

        read_as, reply = _read_reply(response_text, expected)
        given_fields = _by_name(reply)
        fields = []
        for name, value in expected:
            given = [item for _, item in given_fields.pop(_normal_name(name), [])]
            # A field given twice is right only if both are, so a reply can't hedge.
            units_left_out: list[str] = []
            wrong = [item for item in given if not self._is_right(value, item, units_left_out)]
            field: dict[str, Any] = {
                "field": name,
                "result": "missing" if not given else "wrong" if wrong else "right",
                "compared_as": _kind(value),
                "expected": _show(value),
                "found": _show((wrong or given)[0]) if given else None,
            }
            if self.units == "ignore":
                field["units_left_out"] = units_left_out
            fields.append(field)

        extra_names = [_show(pairs[0][0]) for pairs in given_fields.values()]
        right = sum(1 for field in fields if field["result"] == "right")
        return MetricResult(
            metric_name=self.name,
            score=right / len(fields),
            passed=right == len(fields),
            details={
                "read_as": read_as,
                "fields_right": right,
                "fields_expected": len(fields),
                "fields": fields,
                "extra_fields": extra_names[:MAX_EXTRA_FIELDS_LISTED],
                "extra_field_count": len(extra_names),
            },
        )

    def config_summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "normalization": self.normalization.to_dict(),
        }
        # Only when it is on, so that a run without it reads as it did before the option existed.
        if self.units == "ignore":
            summary["units"] = self.units
        return summary
