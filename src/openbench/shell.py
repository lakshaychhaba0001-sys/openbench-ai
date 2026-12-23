"""Commands that OpenBench prints for people to paste into a terminal (v0.6.0)."""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Sequence


def command_line(words: Sequence[str], *, windows: bool | None = None) -> str:
    """Return ``words`` as one line that can be pasted into a terminal on this computer.

    The Windows command prompt doesn't know single quotes, so there a word is put in double quotes,
    and only when it needs them. A path such as ``C:\\test\\report.json`` stays as it is.
    """
    if os.name == "nt" if windows is None else windows:
        return " ".join(map(_windows_word, words))
    return shlex.join(words)


def _windows_word(word: str) -> str:
    if re.fullmatch(r"[\w.:\\/+@~-]+", word):
        return word
    # Before a double quote, a backslash would escape it, so backslashes there are doubled.
    word = re.sub(r'(\\*)"', r'\1\1\\"', word)
    return '"' + re.sub(r"(\\+)$", r"\1\1", word) + '"'
