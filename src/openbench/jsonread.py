"""Reading files that somebody else may have written (v0.6.0).

``json.loads`` has three ways to fail: ``JSONDecodeError`` for a mistake, ``RecursionError`` for
brackets nested thousands deep, and a plain ``ValueError`` for a number with thousands of digits.
:func:`read_json` turns the last two into the first, so that whoever catches it can name the file.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

#: The largest file of tasks, answers or marks that is read at once.
MAX_IMPORT_BYTES = 50 * 1024 * 1024
TOO_LARGE = f"is larger than {MAX_IMPORT_BYTES // (1024 * 1024)} MB"
TOO_DEEP = "nested too deeply"

_STRING_OR_BRACKET = re.compile(r'"(?:[^"\\]|\\.)*"|[\[\]{}]', re.DOTALL)
_DEEP = 500


def read_json(text: str, object_pairs_hook: Callable[[list[tuple[str, Any]]], Any] | None = None) -> Any:
    """``json.loads`` that raises ``JSONDecodeError`` for everything that it can't read."""
    try:
        return json.loads(text, object_pairs_hook=object_pairs_hook)
    except json.JSONDecodeError:
        raise
    except RecursionError:
        raise json.JSONDecodeError(TOO_DEEP, text, _where_deep(text)) from None
    except ValueError:
        limit = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else 0
        number = re.search("[0-9]{" + str(limit + 1) + ",}", text) if limit else None
        if number is None:  # raised by the hook
            raise
        raise json.JSONDecodeError(f"a number with more than {limit} digits", text, number.start()) from None


def _where_deep(text: str) -> int:
    depth = 0
    for found in _STRING_OR_BRACKET.finditer(text):
        mark = found.group()
        depth += (mark in "[{") - (mark in "]}")
        if depth > _DEEP:
            return found.start()
    return 0


def read_limited(path: Path) -> bytes | None:
    """The content of a file, or ``None`` when it is larger than ``MAX_IMPORT_BYTES``."""
    with path.open("rb") as handle:
        data = handle.read(MAX_IMPORT_BYTES + 1)
    return data if len(data) <= MAX_IMPORT_BYTES else None
