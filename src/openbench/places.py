"""How a path is written down in a file that may be passed on (v0.6.0).

A full path can hold the name of the person whose computer it is, or of a client. A relative path is
what the user typed, and stays as it is.

* A report gets the name of the file only (:func:`file_name`, :func:`without_folder`).
* A run has to find its tasks again when it is resumed. :func:`to_stored` writes the path from the
  home folder (``~/tests/refunds.jsonl``) or from the folder with the runs
  (``<experiments>/../refunds.jsonl``), and :func:`from_stored` turns that into the full path. A
  path that shares no folder with either is stored as it was typed.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any

_HOME = "~/"
_EXPERIMENTS = "<experiments>/"
#: Settings of an evaluation that can hold a path.
_SETTINGS_WITH_A_PATH = ("ids_file", "cache_dir")


def file_name(path: Any) -> Any:
    """Return only the last part of a full path. Anything else comes back unchanged."""
    if isinstance(path, PurePath):  # as a dataset made in Python can have it
        path = str(path)
    if not isinstance(path, str):
        return path
    for kind in (PurePosixPath, PureWindowsPath):
        full = kind(path)
        if full.root and full.name:
            return full.name
    return path


def _full(path: str) -> str | None:
    """The full path when ``path`` starts at the top of a drive, else ``None``.

    On Windows ``\\work\\a.jsonl`` starts there without naming the drive. Python doesn't call that
    absolute, but it holds the same folders.
    """
    start = Path(path)
    if not start.root:
        return None
    return path if start.is_absolute() else os.path.abspath(path)


def shown_place(path: str) -> str:
    """Say where a file is, for a list that people read: from the home folder, or its name (and run)."""
    full = _full(path)
    if full is None:
        return path
    path, home = full, _home()
    if home and Path(path).is_relative_to(home):
        return _HOME + Path(path).relative_to(home).as_posix()
    folder = Path(path).parent.name
    return f"{folder}/{Path(path).name}" if folder.startswith("run_") else Path(path).name


def without_folder(value: Any, folder: str | PurePath) -> Any:
    """Cut a full folder path from every text in a JSON value."""
    if not PurePath(folder).root or len(PurePath(folder).parts) < 2:
        return value
    if isinstance(value, dict):
        return {key: without_folder(one, folder) for key, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [without_folder(one, folder) for one in value]
    if isinstance(value, str):
        for prefix in {f"{folder}{os.sep}", f"{PurePath(folder).as_posix()}/"}:
            value = value.replace(prefix, "")
    return value


def to_stored(path: Any, experiments: str | Path) -> Any:
    """Write a full path so that it names no person, if there is a way back to it."""
    full = _full(path) if isinstance(path, str) else None
    if full is None:
        return path
    home = _home()
    places = [(_HOME, home)] if home else []
    for start, place in (*places, (_EXPERIMENTS, os.path.abspath(experiments))):
        try:
            shared = os.path.commonpath([full, place])
        except ValueError:  # another drive on Windows
            continue
        if start == _HOME and shared != place:
            continue
        # Steps up to the root, or to the folder with all homes, would lead down through every name again.
        if len(Path(shared).parts) < 2 or (home and shared != home and Path(home).is_relative_to(shared)):
            continue
        stored = start + os.path.relpath(full, place).replace("\\", "/")
        if from_stored(stored, experiments) == Path(full).as_posix():
            return stored
    return path


def from_stored(path: Any, experiments: str | Path) -> Any:
    """Return the full path that :func:`to_stored` was given. Other paths come back unchanged."""
    if not isinstance(path, str):
        return path
    home = _home()
    if path.startswith(_HOME) and home:
        return Path(os.path.normpath(os.path.join(home, path[len(_HOME) :]))).as_posix()
    if path.startswith(_EXPERIMENTS):
        return Path(os.path.normpath(os.path.join(os.path.abspath(experiments), path[len(_EXPERIMENTS) :]))).as_posix()
    return path


def _home() -> str | None:
    try:
        home = str(Path.home())
    except RuntimeError:
        return None
    return home if os.path.isabs(home) and len(Path(home).parts) > 1 else None


def map_settings(value: Any, change: Callable[[Any], Any]) -> Any:
    """Return the settings of an evaluation or a metric with ``change`` applied to each path in them."""
    if isinstance(value, dict):
        return {k: change(v) if k in _SETTINGS_WITH_A_PATH else map_settings(v, change) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [map_settings(one, change) for one in value]
    return value
