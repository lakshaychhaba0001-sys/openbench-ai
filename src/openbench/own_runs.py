"""Whether a stored run was started on this computer (v0.6.1).

``runs resume`` sends tasks to the addresses that a run folder names. In a folder from somebody else,
another person chose them. So each run gets a mark that only this computer can make: a keyed hash of its
``config.json``. The key is a random number in ``~/.openbench/own_runs.key``. It is never sent or stored
with a run, and the mark says nothing about the computer or the person.

A run without a fitting mark may still be one's own: from an older version, from another computer, or
changed by hand. Then the command asks.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

#: Where the mark stands in ``config.json``.
MARK = "started_here"


def _key_file() -> Path | None:
    try:
        home = Path.home()
    except RuntimeError:
        return None
    return home / ".openbench" / "own_runs.key" if home.is_absolute() else None


def _key(*, make: bool) -> bytes | None:
    """The key of this computer. ``None`` if there is none and it can't be made, as on a read-only disk."""
    path = _key_file()
    if path is None:
        return None
    with suppress(OSError):
        if make and not path.exists():
            path.parent.mkdir(mode=0o700, exist_ok=True)
            with suppress(FileExistsError):
                with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="ascii") as file:
                    file.write(secrets.token_hex(32))
        key = path.read_bytes().strip()
        return key if len(key) == 64 else None
    return None


def _sign(key: bytes, stored: Mapping[str, Any]) -> str:
    """The mark for what ``config.json`` holds: change an address in it, and the mark doesn't fit any more."""
    content = json.dumps({k: v for k, v in stored.items() if k != MARK}, sort_keys=True)
    return hmac.new(key, content.encode("utf-8"), hashlib.sha256).hexdigest()


def with_mark(stored: Mapping[str, Any]) -> dict[str, Any]:
    """What ``config.json`` is to hold, with the mark of this computer if it can make one."""
    key = _key(make=True)
    # Read back first, so that it is signed as it will be read.
    return {**stored, MARK: _sign(key, json.loads(json.dumps(stored)))} if key is not None else dict(stored)


def started_here(run_dir: str | Path) -> bool:
    """Whether the run in this folder was stored on this computer and wasn't changed since."""
    key = _key(make=False)
    try:
        stored = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    mark = stored.get(MARK) if isinstance(stored, dict) else None
    return key is not None and isinstance(mark, str) and hmac.compare_digest(mark.encode(), _sign(key, stored).encode())
