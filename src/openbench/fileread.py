"""One way to read a text file, so that a file in another encoding gives a clear message (v0.6.1)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from openbench.exceptions import OpenBenchError


def read_text(
    path: str | Path, error: Callable[[str], Exception] = OpenBenchError, *, encoding: str = "utf-8"
) -> str:
    """The text of a UTF-8 file, with its line ends as ``\\n``.

    If the file isn't UTF-8, ``error`` is raised with a message that names the file, the line and what
    to do. Other problems, such as a missing file, are raised as they come.
    """
    target = Path(path)
    try:
        return target.read_text(encoding=encoding)
    except UnicodeDecodeError as exc:
        line = target.read_bytes().count(b"\n", 0, exc.start) + 1
        raise error(f"{target.name}, line {line}: not UTF-8 text. Save the file again as UTF-8.") from exc
