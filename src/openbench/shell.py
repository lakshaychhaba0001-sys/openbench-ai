"""Commands that OpenBench prints for people to paste into a terminal (v0.6.0)."""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Sequence

#: What a command shows in the place of a word that can't be written safely.
PUT_IT_HERE = "PUT-THE-NAME-HERE"

#: In double quotes, PowerShell still acts on ``$`` and on a backtick, and takes a curly double quote
#: for a straight one. The command prompt still fills in ``%NAME%``, and a line break ends the command.
_NOT_SAFE_ON_WINDOWS = re.compile("[$`\"\u201c-\u201f\x00-\x1f\x7f-\x9f\u2028\u2029]|%.*%")


def command_line(words: Sequence[str | os.PathLike[str]], *, windows: bool | None = None) -> str:
    """Return ``words`` as one line that can be pasted into a terminal on this computer.

    Give a file or folder as a ``Path``: one that starts with a dash then gets ``./`` in front, so that
    it isn't read as an option.

    The Windows command prompt doesn't know single quotes, so there a word is put in double quotes,
    and only when it needs them. A path such as ``C:\\test\\report.json`` stays as it is. Some signs mean
    something in double quotes too. A word with one of them is left out, and the command says
    ``PUT-THE-NAME-HERE`` in its place.
    """
    texts = [_path(os.fspath(word)) if isinstance(word, os.PathLike) else word for word in words]
    if os.name == "nt" if windows is None else windows:
        return " ".join(map(_windows_word, texts))
    return shlex.join(texts)


def _path(text: str) -> str:
    return f"./{text}" if text.startswith("-") else text


def _windows_word(word: str) -> str:
    # A word that starts with an at sign is a variable to PowerShell.
    if re.fullmatch(r"(?!@)[\w.:\\/+@~-]+", word):
        return word
    if _NOT_SAFE_ON_WINDOWS.search(word):
        return PUT_IT_HERE
    # A backslash at the end would escape the closing quote, so it is doubled.
    return '"' + re.sub(r"(\\+)$", r"\1\1", word) + '"'
