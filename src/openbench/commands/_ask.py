"""What ``review mark`` and ``preferences mark`` have in common on the command line (v0.6.0)."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any


class UsageError(ValueError):
    """A wrong option. The command exits with code 2."""


def shell(*words: Any) -> str:
    """Write words, such as a path, the way they can be pasted into this computer's terminal."""
    from openbench.shell import command_line

    return command_line([word if isinstance(word, Path) else str(word) for word in words])


def show(text: str) -> None:
    """Print a line, also where the terminal can't show every character of an answer."""
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "ascii"
        print(text.encode(encoding, "replace").decode(encoding))


def whose(given: str | None, names: Sequence[str], *, option: str, files: str, command: Callable[[str], str]) -> str:
    """Return the person's name: the one given, or the only one there is.

    ``names`` are the people who have a file already. Someone new can join, but not by a slip of
    the keyboard: they are asked first.
    """
    if given is None:
        if len(names) == 1:
            return names[0]
        if not names:
            raise UsageError(f"Say who you are with {option} and a short name, for example: {command('me')}")
        raise UsageError(
            f"There are {files} for {' and '.join(names)}. Say who you are, for example: {command(names[0])}"
        )
    # On some systems marks-Ana and marks-ana are one file, so upper and lower case are the same person.
    known = next((name for name in names if name.lower() == given.lower()), None)
    if known or not names:
        return known or given
    show(f"There are {files} for {' and '.join(names)}, but none for {given!r}.")
    try:
        answer = input(f"Start a new one for {given!r}? (y/n): ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        raise UsageError(f"Nothing was changed. Use {option} with one of: {', '.join(names)}.")
    return given


def check_numbers(total: int, **options: Sequence[int] | None) -> None:
    """Refuse a number that is on no answer."""
    for option, numbers in options.items():
        wrong = [number for number in numbers or [] if not 1 <= number <= total]
        if wrong:
            raise UsageError(f"--{option} takes numbers from 1 to {total}, not {', '.join(map(str, wrong))}.")
