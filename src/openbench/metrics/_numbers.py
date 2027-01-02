"""Numbers inside a text: where one stands on its own, and what an unclear one means (v0.6.1).

``accuracy`` and ``keyword_coverage`` look for an answer in a reply. Both need to know that 12 isn't in
"12.5". ``accuracy`` also reads spellings that depend on the country, such as "12,5" and "12 000":

* If only one meaning makes sense, the number is read that way, and the result says so (``guessed``).
* If two do and they lead to a different score, nothing is read into it. The reply is scored as it is
  written, and the result names the number (``unclear``).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import islice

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


def _stands_alone(expected: str, before: str, after: str, *, in_fractions: bool = False) -> bool:
    """Whether ``expected``, found between these texts, isn't only a piece of another number.

    With ``in_fractions``, the two parts of 1/2 are numbers of their own.
    """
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
    if in_fractions:
        return True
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


def begins_or_ends_with_number(text: str) -> bool:
    return bool(_STARTS_WITH_NUMBER.match(text) or _ENDS_WITH_NUMBER.search(text))


def _same_signs(text: str) -> str:
    """1,234 and 1234 are the same number, and so are -5 with a hyphen and with a minus sign."""
    return _GROUPED.sub(lambda match: match.group().replace(",", ""), text.translate(_MINUS))


def _places(expected: str, response: str, *, whole_words: bool) -> Iterator[re.Match[str]]:
    """Where ``expected`` stands in ``response``, with no number of it being a piece of another one."""
    if whole_words:
        prefix = r"\b" if expected[0].isalnum() else r"(?<!\d)" if expected[0] == "." else ""
        # A sample answer such as "5." ends a sentence, so it isn't in "5.5", but it is in "5.0".
        suffix = (
            r"\b" if expected[-1].isalnum()
            else r"(?!\d*[1-9]|\d+[.,]\d)" if _ENDS_WITH_NUMBER.search(expected) else ""
        )
    else:
        prefix = r"(?<!\d)" if expected[0].isdigit() or expected[0] == "." else ""
        suffix = (
            r"(?!\d)" if expected[-1].isdigit()
            else r"(?!\d*[1-9]|\d+[.,]\d)" if _ENDS_WITH_NUMBER.search(expected) else ""
        )
    for found in re.finditer(f"{prefix}{re.escape(expected)}{suffix}", response):
        if _stands_alone(
            expected,
            response[max(0, found.start() - _AROUND):found.start()],
            response[found.end():found.end() + _AROUND],
            in_fractions=not whole_words,
        ):
            yield found


def contains(expected: str, response: str, *, whole_words: bool) -> bool:
    """Whether ``expected`` is in ``response``. A number at its start or end has to be a whole one.

    With ``whole_words``, a letter at its start or end has to be the start or end of a word too, and the
    parts of a fraction don't count as numbers.
    """
    if not expected or not response:
        return False
    if begins_or_ends_with_number(expected):
        expected, response = _same_signs(expected), _same_signs(response)
    return any(True for _ in _places(expected, response, whole_words=whole_words))


# ---------------------------------------------------------------------------
# What an unclear number means
# ---------------------------------------------------------------------------

#: No-break and narrow spaces, which are set between the groups of one number.
_JOINING_SPACE = re.compile(r"(?<=\d)[\u00a0\u2007\u2009\u202f](?=\d{3}(?!\d))")
_JOINED_NUMBER = re.compile(r"(?<!\d)\d{1,3}(?:[\u00a0\u2007\u2009\u202f]\d{3}(?!\d))+")
#: A unit, a percent sign or a currency right behind a number.
_UNIT = re.compile(
    r"\s?(?:[%\u2030\u00b0$\u20ac\u00a3\u20b9]"
    r"|(?:percent|per cent|prozent|millionen|millions?|mio|eur|euros?|usd|dollars?"
    r"|km/h|mph|km|cm|mm|m|kg|mg|g|ml|cl|dl|l|kwh|kw|mb|gb|tb|ms|min|h)\b)",
    re.IGNORECASE,
)
_CURRENCY_BEFORE = re.compile(r"[$\u20ac\u00a3\u20b9]\s?\Z")
#: 12,5: no thousands, because those have three digits behind the comma.
_COMMA = re.compile(r"(?<![\w.,/:])(?<!\d )(?![1-9]\d{0,2},\d{3}(?!\d))(\d+),(\d+)(?!\d|[.,:/]\d)")
_DECIMAL_POINT = re.compile(r"(?<![\d.,])\d+\.\d+(?![\d.,])")
#: 1.250,5 and 1.250.000, in the German way.
_POINTS_THEN_COMMA = re.compile(r"(?<![\w.,/:])[1-9]\d{0,2}(?:\.\d{3})+,\d+(?!\d|[.,:/]\d)")
_POINT_GROUPS = re.compile(r"(?<![\w.,/:])[1-9]\d{0,2}(?:\.\d{3}){2,}(?!\d|[.,:/]\d)")
#: 12 000 and 1 250 000, in the French way.
_SPACED = re.compile(r"(?<![\w.,/:])(?<!\d )[1-9]\d{0,2}(?: \d{3})+(?!\d| \d|[,:/]\d)")
#: 12,500 and 12.500: thousands in one country, decimals in the other.
_THREE_BEHIND = re.compile(r"(?<![\w.,/:])[1-9]\d{0,2}[.,]\d{3}(?!\d|[.,:/]\d)")
_TIME = re.compile(r"(?<![\w.,/:])\d{1,2}:\d{2}(?![\w:])")
_STEP = re.compile(r"\bstep \d+", re.IGNORECASE)
#: So many unclear numbers of one reply are looked at, so that a long list of them takes no time.
_LOOKED_AT = 20
#: So many are named for one reply.
_NAMED = 3


@dataclass
class Reading:
    """Whether an answer was found, and which numbers of the reply needed a meaning for that."""

    found: bool
    #: How a number is written, and how it was read.
    guessed: dict[str, str] = field(default_factory=dict)
    #: Numbers with two possible meanings, where the other one would change the score.
    unclear: list[str] = field(default_factory=list)


#: Where ``accuracy`` and ``keyword_coverage`` store what they say about numbers, in the details of a result.
NUMBERS_GUESSED, NUMBERS_UNCLEAR, NUMBERS_INSIDE = "numbers_guessed", "numbers_unclear", "numbers_inside_others"


def join_groups(text: str) -> str:
    """Close up the groups of a number that has no-break spaces between them. Only for the text as it came."""
    return _JOINING_SPACE.sub("", text)


def joined_groups(text: str) -> dict[str, str]:
    """The first numbers that :func:`join_groups` closes up, as written with plain spaces, and as read."""
    found = [m.group() for m in islice(_JOINED_NUMBER.finditer(text), _NAMED)]
    return {re.sub(r"\s", " ", number): re.sub(r"\s", "", number) for number in found}


def _in_brackets(text: str, found: re.Match[str]) -> bool:
    """Whether brackets hold this number alone, as in (12,5), which is a point or a pair."""
    return text[found.start() - 1:found.start()] in ("(", "[", "{", "<") and text[found.end():found.end() + 1] in (")", "]", "}", ">")


def _clear(text: str, *, but: str = "") -> dict[tuple[int, int], str]:
    """The spellings that leave one meaning, by their place in the text. Those in ``but`` stay as they are."""
    read: dict[tuple[int, int], str] = {}
    for found in _POINTS_THEN_COMMA.finditer(text):
        read[found.span()] = found.group().replace(".", "").replace(",", ".")
    for found in _POINT_GROUPS.finditer(text):
        read[found.span()] = found.group().replace(".", "")
    for found in _SPACED.finditer(text):
        # Nobody writes a number "000", so this is no list. 12 500 could be 12 pieces of 500.
        if any(group[0] == "0" for group in found.group().split(" ")[1:]):
            read[found.span()] = found.group().replace(" ", "")
    commas = [found for found in _COMMA.finditer(text) if not _in_brackets(text, found)]
    sure = [
        found for found in commas
        if (len(found.group(2)) > 1 and found.group(2)[0] == "0")
        or _UNIT.match(text, found.end()) or _CURRENCY_BEFORE.search(text[max(0, found.start() - 3):found.start()])
    ]
    if (sure or any("," in text[start:end] for start, end in read)) and not _DECIMAL_POINT.search(text):
        sure = commas  # a reply that writes one number with a decimal comma writes them all that way
    for found in sure:
        read[found.span()] = f"{found.group(1)}.{found.group(2)}"
    return {span: new for span, new in read.items() if text[slice(*span)] not in but}


def _put(text: str, changes: dict[tuple[int, int], str]) -> str:
    out, at = [], 0
    for (start, end), new in sorted(changes.items()):
        out += [text[at:start], new]
        at = end
    return "".join(out) + text[at:]


def _other_meanings(text: str) -> Iterator[tuple[re.Match[str], str]]:
    """Each number with two meanings, and what would stand there in the meaning that isn't used."""
    for found in _COMMA.finditer(text):
        yield found, f"{found.group(1)}.{found.group(2)}"
    for found in _THREE_BEHIND.finditer(text):
        whole, mark, rest = re.split(r"([.,])", found.group())
        yield found, f"{whole}.{rest}" if mark == "," else whole + rest
        if mark == "," and rest[0] != "0":
            yield found, f"{whole}, {rest}"
    for found in _SPACED.finditer(text):
        yield found, found.group().replace(" ", "")
    for found in _TIME.finditer(text):
        yield found, "..."
    for found in _STEP.finditer(text):
        yield found, "step"


def read(expected: str, response: str) -> Reading:
    """Look for ``expected`` in ``response``, also where a number in it is written in an unclear way."""
    if not expected or not response:
        return Reading(False)
    plain = contains(expected, response, whole_words=True)
    if not begins_or_ends_with_number(expected):
        return Reading(plain)
    expected, response = expected.translate(_MINUS), response.translate(_MINUS)

    def found(answer: str, reply: str) -> bool:
        return contains(answer, reply, whole_words=True)

    # The sample answer in the same spelling as what the numbers of the reply are read as.
    answer = _put(expected, {m.span(): f"{m.group(1)}.{m.group(2)}" for m in _COMMA.finditer(expected)}
                  | {m.span(): m.group().replace(" ", "") for m in _SPACED.finditer(expected)} | _clear(expected))
    digits = set(re.findall(r"\d+", f"{_same_signs(expected)} {_same_signs(answer)}"))

    def matters(written: str) -> bool:
        parts = re.findall(r"\d+", written)
        return written not in expected and not digits.isdisjoint([*parts, "".join(parts)])

    # 1. Spellings with one meaning.
    clear = _clear(response, but=expected)
    text = _put(response, clear)
    now = found(expected, text) if clear else plain
    if now != plain:
        about = {response[slice(*span)]: new for span, new in clear.items() if matters(response[slice(*span)])}
        return Reading(now, guessed=dict(list(about.items())[:_NAMED]))

    # 2. The same digits as in the sample answer. A list of just those two numbers would be no answer to it.
    if not now:
        swaps = {
            m.span(): new for m, new in _other_meanings(text)
            if m.re in (_COMMA, _SPACED) and new in _same_signs(answer) and not _in_brackets(text, m)
        }
        if (swaps or answer != expected) and found(answer, _put(text, swaps)):
            return Reading(True, guessed={text[slice(*span)]: new for span, new in swaps.items()} or {expected: answer})

    # 3. 12,5 alone is 12.5 and not a list of 12 and 5. Most lists have a space or more than two numbers.
    if now:
        decimals = {
            m.span(): f"{m.group(1)}.{m.group(2)}" for m in _COMMA.finditer(text)
            if len(m.group(2)) < 3 and matters(m.group()) and not _in_brackets(text, m)
        }
        if decimals and not found(expected, _put(text, decimals)):
            about = {text[slice(*span)]: new for span, new in decimals.items()}
            return Reading(False, guessed=dict(list(about.items())[:_NAMED]))

    # 4. Two meanings: named where the other one would change the score. But 1,250 for the sample answer
    # 1250 is how most people write it.
    unclear: list[str] = []
    candidates = ((m, other) for m, other in _other_meanings(text)
                  if matters(m.group()) and not (now and m.re is _THREE_BEHIND and "," in m.group()))
    for m, other in islice(candidates, _LOOKED_AT):
        if m.group() not in unclear and found(expected if now else answer, _put(text, {m.span(): other})) != now:
            unclear.append(m.group())
    return Reading(now, unclear=unclear[:_NAMED])
