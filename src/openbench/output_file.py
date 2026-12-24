"""Save a command's ``--output`` without destroying someone's file (v0.6.0).

A page that a command made may be replaced by the same command. Any other file stays, unless the
user adds ``--overwrite``. Files that the command reads, such as the test file, the prices or a
task folder, are never written over, whatever the user adds.

Each saved page says which command made it: as the last line of a Markdown or HTML page, where a
comment doesn't show, and as the first field of a JSON file. Text that goes to the terminal
doesn't carry it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path

from openbench.exceptions import ConfigurationError
from openbench.filewrite import write_text
from openbench.security import validate_safe_output_path

#: In a folder of tasks, each file that ends like this can be a task.
_READ_FROM_FOLDERS = {".md", ".txt", ".jsonl"}

OVERWRITE_HELP = (
    "v0.6.0: Replace the --output file even if this command didn't make it. Files that the command reads "
    "are never replaced."
)


def check_output(
    output: str | None, made_by: str, *, overwrite: bool = False, protected: Iterable[str | Path | None] = ()
) -> None:
    """Raise :class:`ConfigurationError` if :func:`write_or_print` couldn't save to ``output``.

    Call it before anything slow or paid. ``made_by`` is the command, such as ``"openbench pick"``.
    ``protected`` lists the files and folders that the command reads; ``None`` is skipped, so
    optional arguments can be passed as they are. A file in a protected folder is replaced only if
    this command made it, and nothing is added there that would be read as a task.
    """
    if not output:
        return
    target = validate_safe_output_path(output)
    if target.is_dir():
        raise ConfigurationError(f"--output {output} is a folder. Give the name of a file.")
    places = [Path(place) for place in protected if place is not None]
    folder = _folder_around(target, places)
    if folder is not None and target.suffix.lower() in _READ_FROM_FOLDERS:
        raise ConfigurationError(
            f"{output} is in {folder}, which this command reads, so it isn't written there. Choose another folder."
        )
    if not target.exists():
        nearest = target.absolute().parent
        while not nearest.exists() and nearest != nearest.parent:
            nearest = nearest.parent
        if not nearest.is_dir():
            raise ConfigurationError(f"--output {output} can't be made, because {nearest.name} is a file, not a folder.")
        if not os.access(nearest, os.W_OK):
            raise ConfigurationError(f"--output {output} can't be written: its folder doesn't allow it.")
        return
    if any(place.is_file() and place.samefile(target) for place in places):
        raise ConfigurationError(f"{output} is a file that this command reads, so it is never replaced. Choose another name.")
    if not _is_made_by(target, made_by):
        if folder is not None:
            raise ConfigurationError(
                f"{output} is in {folder}, which this command reads, so it is never replaced. Choose another name."
            )
        if not overwrite:
            raise ConfigurationError(
                f"{output} is already there, and '{made_by}' didn't make it, so it isn't replaced. "
                "Choose another name, or add --overwrite to replace it."
            )
    if not os.access(target, os.W_OK):
        raise ConfigurationError(f"--output {output} can't be written: the file doesn't allow it.")


def write_or_print(
    text: str,
    output: str | None,
    made_by: str,
    *,
    label: str,
    overwrite: bool = False,
    protected: Iterable[str | Path | None] = (),
) -> None:
    """Save ``text`` to ``output`` under the rules of :func:`check_output`, or print it without one.

    ``text`` is a Markdown or HTML page, or a JSON object. ``label`` names it in the message.
    """
    if not output:
        print(text, end="" if text.endswith("\n") else "\n")
        return
    check_output(output, made_by, overwrite=overwrite, protected=protected)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    head, tail = _marks(made_by)
    marked = head + text[1:] if text.startswith("{") else f"{text.rstrip()}\n{tail}\n"
    write_text(target, marked, newline="\n")
    print(f"{label} written to: {target}")


def _folder_around(target: Path, places: Iterable[Path]) -> Path | None:
    """The protected folder that ``target`` is in or would be in, if any."""
    above = [parent for parent in target.resolve().parents if parent.exists()]
    return next((p for p in places if p.is_dir() and any(parent.samefile(p) for parent in above)), None)


def _marks(made_by: str) -> tuple[str, str]:
    """What a JSON file starts with and what a page ends with, if this command made it."""
    return f'{{\n  "made_by": {json.dumps(made_by)},', f"<!-- Made by {made_by} -->"


def _is_made_by(path: Path, made_by: str) -> bool:
    try:
        content = path.read_bytes().replace(b"\r\n", b"\n")
    except OSError:
        return False
    head, tail = _marks(made_by)
    return content.startswith(head.encode()) or content.rstrip().endswith(tail.encode())
