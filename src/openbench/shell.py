"""Commands that OpenBench prints for people to paste into a terminal (v0.6.0)."""

from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Sequence


def command_line(words: Sequence[str], *, windows: bool | None = None) -> str:
    """Return ``words`` as one line that can be pasted into a terminal on this computer.

    The Windows command prompt doesn't know single quotes, so there a word is put in double quotes,
    and only when it needs them. A path such as ``C:\\test\\report.json`` stays as it is.
    """
    if os.name == "nt" if windows is None else windows:
        return subprocess.list2cmdline(words)
    return shlex.join(words)
