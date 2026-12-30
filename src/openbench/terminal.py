"""Text from files, servers and models on a terminal (v0.6.0).

A terminal acts on control characters: they can move the cursor, recolour the text or hide it. Names,
answers and messages that OpenBench shows come from elsewhere, so a terminal never gets such a
character from it. Files and pipes get every text as it is.
"""

from __future__ import annotations

import codecs
import io
import re
import sys
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any, TextIO, cast

#: Characters that change the direction of the text around them.
DIRECTION_MARKS = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
#: Every control character but tab, line feed, and a carriage return in front of a line feed.
_CONTROLS = re.compile(r"\r(?!\n)|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")

#: The same, and everything that starts a new line or jumps on the line.
_NOT_ON_ONE_LINE = re.compile(rf"{_CONTROLS.pattern}|[\r\n\t\u2028\u2029]")

_library = threading.local()


def is_one_line(text: str) -> bool:
    """Whether ``text`` stays on its line wherever it is shown."""
    return _NOT_ON_ONE_LINE.search(text) is None


def on_one_line(text: str) -> str:
    """Write line breaks, tabs and control characters as codes, such as ``\\u000a``."""
    return _NOT_ON_ONE_LINE.sub(_code, text)


def without_controls(text: str) -> str:
    """Put U+FFFD in the place of every control character and direction mark."""
    return _CONTROLS.sub("\ufffd", text)


def _code(found: re.Match[str]) -> str:
    # The form that JSON uses, so that JSON on the screen stays JSON.
    return f"\\u{ord(found.group()):04x}"


def _as_codes(text: str) -> str:
    return _CONTROLS.sub(_code, text)


class _SafeTerminal:
    """A text stream that writes control characters as codes, such as ``\\u001b``.

    Everything else, ``encoding``, ``fileno`` and ``isatty`` included, is that of the stream behind
    it, so ``input`` edits lines as before.
    """

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream

    def write(self, text: str) -> int:
        self._stream.write(text if getattr(_library, "writes", False) else _as_codes(text))
        return len(text)

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _is_terminal(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):  # no stream at all, or a closed one
        return False


@contextmanager
def safe_terminal() -> Iterator[None]:
    """Until the end of the block, keep control characters out of what goes to a terminal."""
    before = sys.stdout, sys.stderr
    if _is_terminal(sys.stdout):
        sys.stdout = cast(TextIO, _SafeTerminal(sys.stdout))
    if _is_terminal(sys.stderr):
        sys.stderr = cast(TextIO, _SafeTerminal(sys.stderr))
    try:
        yield
    finally:
        sys.stdout, sys.stderr = before


@contextmanager
def library_output() -> Iterator[None]:
    """Let a library that this thread calls draw its own progress bars."""
    before = getattr(_library, "writes", False)
    _library.writes = True
    try:
        yield
    finally:
        _library.writes = before


def write_every_character() -> None:
    """Let the program's output hold every character, also where the terminal takes only some (v0.6.1).

    A character that can't be written becomes a code, ``\\u00e8`` for è, and the program goes on. That
    is also how JSON writes it.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and stream.errors == "strict":
            stream.reconfigure(errors=_CODES)


def _encode_as_codes(error: UnicodeError) -> tuple[str, int]:
    if not isinstance(error, UnicodeEncodeError):
        raise error
    units = error.object[error.start:error.end].encode("utf-16-be", "surrogatepass")
    return "".join(f"\\u{units[i]:02x}{units[i + 1]:02x}" for i in range(0, len(units), 2)), error.end


_CODES = "openbench.codes"
codecs.register_error(_CODES, _encode_as_codes)
