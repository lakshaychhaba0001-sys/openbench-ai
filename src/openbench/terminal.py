"""Text from files, servers and models on a terminal (v0.6.0).

A terminal acts on control characters: they can move the cursor, recolour the text or hide it. Names,
answers and messages that OpenBench shows come from elsewhere, so a terminal never gets such a
character from it. Files and pipes get every text as it is.
"""

from __future__ import annotations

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

_library = threading.local()


def has_controls(text: str) -> bool:
    """Whether a terminal would act on something in ``text``."""
    return _CONTROLS.search(text) is not None


def without_controls(text: str) -> str:
    """Put U+FFFD in the place of every control character and direction mark."""
    return _CONTROLS.sub("\ufffd", text)


def _as_codes(text: str) -> str:
    # The form that JSON uses, so that JSON on the screen stays JSON.
    return _CONTROLS.sub(lambda found: f"\\u{ord(found.group()):04x}", text)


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
