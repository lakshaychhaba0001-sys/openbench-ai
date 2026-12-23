"""A file of questions, as people keep it, read as tasks (v0.6.0).

:func:`read_questions` takes a text file or a table with one column of questions. A question can
go over several lines. How the questions are told apart, in this order:

1. lines with only ``---`` between them;
2. numbers, ``1.``, ``2.`` and so on, from the first line on;
3. empty lines, when at least one question has several lines;
4. otherwise every line is a question.

It guesses, so ``openbench init --from`` shows what was read before it writes anything.
"""

from __future__ import annotations

import csv
import io
import json
import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from openbench.exceptions import ConfigurationError, DatasetValidationError
from openbench.jsonread import read_json
from openbench.shell import command_line

SPLITS = ("line", "empty-line")
MAX_FILE_BYTES = 5_000_000
MAX_QUESTIONS = 10_000

_TEXT = (".txt", ".md", ".markdown")
_TABLE = (".csv", ".tsv")
_OTHER = {
    ".docx": "a Word file", ".doc": "a Word file", ".odt": "a word processor file", ".rtf": "a word processor file",
    ".pdf": "a PDF", ".xlsx": "an Excel file", ".xls": "an Excel file", ".ods": "a spreadsheet",
}
_SHEETS = (".xlsx", ".xls", ".ods")
_COLUMN_NAMES = {"question", "questions", "prompt", "prompts", "task", "tasks"}
_DIVIDER = re.compile(r"\s*-{3,}\s*")
_NUMBER = re.compile(r"\s*(?:Q(?:uestion)?\s*)?([0-9]{1,4})\s*[.):]\s*([^\s0-9].*)", re.IGNORECASE)
_BULLET = re.compile(r"\s*([-*\u2022])\s+(\S.*)", re.DOTALL)


@dataclass(frozen=True)
class Questions:
    """The questions of a file, and how they were told apart."""

    texts: tuple[str, ...]
    how: str
    notes: tuple[str, ...] = ()


def explain_text_file(path: Path) -> None:
    """Raise a plain error when a dataset should be loaded from a file that only a person can read.

    A text file that holds JSON records is left to the loader, whatever its name ends in.
    """
    suffix = path.suffix.lower()
    if suffix in _OTHER:
        raise DatasetValidationError(f"{path.name} is {_OTHER[suffix]}. {_save_as(suffix)} {_make_folder(None)}")
    if suffix not in _TEXT + _TABLE:
        return
    try:
        lines = [line for line in path.read_text(encoding="utf-8-sig").split("\n") if line.strip()]
    except UnicodeDecodeError:
        lines = [""]
    if not lines or any(_is_record(line) for line in lines):
        return
    what = "a table" if suffix in _TABLE else "one text file"
    raise DatasetValidationError(
        f"{path.name} is {what}, and a test needs a folder with a file for each task. {_make_folder(path)}"
    )


def _is_record(line: str) -> bool:
    try:
        return isinstance(read_json(line), dict)
    except json.JSONDecodeError:
        return False


def _save_as(suffix: str) -> str:
    return "Save the sheet as CSV UTF-8." if suffix in _SHEETS else "Save the questions as a plain text file (.txt)."


def _make_folder(path: Path | None) -> str:
    if path is None:
        return "Then make a folder of tasks from it with: openbench init --from FILE"
    return f"Make that folder from your questions with: {command_line(['openbench', 'init', '--from', path])}"


def read_questions(path: str | Path, split: str | None = None) -> Questions:
    """Read the questions of a file. ``split`` is ``"line"`` or ``"empty-line"`` instead of a guess."""
    path = Path(path)
    suffix = path.suffix.lower()
    if path.is_dir():
        raise ConfigurationError(f"{path} is a folder. --from takes one file with questions.")
    if not path.exists():
        raise ConfigurationError(f"file not found: {path}")
    if suffix in _OTHER:
        raise ConfigurationError(f"{path.name} is {_OTHER[suffix]}, which can't be read here. {_save_as(suffix)}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ConfigurationError(f"{path.name} is larger than {MAX_FILE_BYTES // 1_000_000} MB, too much for a list of questions")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ConfigurationError(f"{path.name} is not UTF-8 text. Save it again as UTF-8.") from None
    if "\0" in text:
        raise ConfigurationError(f"{path.name} is not a text file")
    if any(_is_record(line) for line in text.split("\n") if line.strip()):
        raise ConfigurationError(
            f"{path.name} already holds JSON records. Use it as it is, for example with: "
            + command_line(["openbench", "validate-dataset", path])
        )
    if suffix in _TABLE:
        if split is not None:
            raise ConfigurationError("--split is for text files. In a table every row is a question.")
        found = _from_table(path.name, text)
    else:
        found = _from_text(text, split)
    if not found.texts:
        raise ConfigurationError(f"{path.name} has no questions in it")
    if len(found.texts) > MAX_QUESTIONS:
        raise ConfigurationError(
            f"{path.name} has {len(found.texts):,} questions, and a test can have {MAX_QUESTIONS:,}. "
            "Every question becomes a file of its own. Keep a part of them."
        )
    twice = len(found.texts) - len(set(found.texts))
    if twice:
        note = f"{twice} question{'s are' if twice > 1 else ' is'} there more than once."
        found = Questions(found.texts, found.how, (*found.notes, note))
    return found


def _from_text(text: str, split: str | None) -> Questions:
    lines = [line.rstrip() for line in text.split("\n")]
    if split is None and any(_DIVIDER.fullmatch(line) for line in lines):
        return Questions(_blocks(lines, _DIVIDER), "told apart by the lines with ---")
    if split is None:
        numbered = _numbered(lines)
        if numbered:
            return Questions(numbered, "told apart by their numbers, which are left out")
    by_empty_line = _blocks(lines, re.compile(r"\s*"))
    several = len(by_empty_line) > 1 and any("\n" in block for block in by_empty_line)
    if split == "empty-line" or (split is None and several):
        note = "Is every line a question of its own? Then add: --split line"
        return Questions(
            _without_bullets(by_empty_line), "told apart by the empty lines between them", () if split else (note,)
        )
    by_line = _without_bullets([line.strip() for line in lines if line.strip()])
    note = "Does a question go over several lines? Then put an empty line, or a line with ---, between the questions."
    return Questions(by_line, "one from each line", () if split or len(by_line) == len(by_empty_line) > 1 else (note,))


def _blocks(lines: Sequence[str], divider: re.Pattern[str]) -> tuple[str, ...]:
    blocks: list[list[str]] = [[]]
    for line in lines:
        if divider.fullmatch(line):
            blocks.append([])
        else:
            blocks[-1].append(line)
    return tuple(text for text in ("\n".join(block).strip("\n") for block in blocks) if text.strip())


def _numbered(lines: Sequence[str]) -> tuple[str, ...]:
    """The questions of a list 1., 2., 3. ... that starts on the first line with text, else nothing.

    A number or two may be missing, as after deleting a question. Other numbers belong to the text.
    """
    found: list[list[str]] = []
    last = 0
    for line in lines:
        number = _NUMBER.fullmatch(line)
        if number and last < int(number.group(1)) <= last + (3 if found else 1):
            last = int(number.group(1))
            found.append([number.group(2)])
        elif found:
            found[-1].append(line)
        elif line.strip():
            return ()
    if len(found) < 2:
        return ()
    # Lines that go on under a number are often indented.
    return tuple("\n".join([first, textwrap.dedent("\n".join(rest))]).strip("\n") for first, *rest in found)


def _without_bullets(blocks: Sequence[str]) -> tuple[str, ...]:
    bullets = [_BULLET.fullmatch(block) for block in blocks]
    if len(blocks) > 1 and all(bullets) and len({b.group(1) for b in bullets if b}) == 1:
        return tuple(b.group(2) for b in bullets if b)
    return tuple(blocks)


def _from_table(name: str, text: str) -> Questions:
    rows: list[list[str]] = []
    try:
        for mark in (",", ";", "\t"):
            rows = [row for row in csv.reader(io.StringIO(text, newline=""), delimiter=mark, strict=True) if any(row)]
            if rows and any(_key(cell) in _COLUMN_NAMES for cell in rows[0]):
                break
        else:
            rows = [row for row in csv.reader(io.StringIO(text, newline=""), strict=True) if any(row)]
    except csv.Error as exc:
        raise ConfigurationError(f"{name} can't be read as a table: {exc}") from None
    if not rows:
        return Questions((), "")
    header = [_key(cell) for cell in rows[0]]
    named = [at for at, cell in enumerate(header) if cell in _COLUMN_NAMES]
    if len(named) > 1:
        raise ConfigurationError(f"{name} has {len(named)} columns that could be the questions. Keep one of them.")
    if not named and len(rows[0]) > 1:
        raise ConfigurationError(
            f"{name} has {len(rows[0])} columns. Give the one with the questions the name 'question' in the first row."
        )
    at = named[0] if named else 0
    body = rows[1:] if named else rows
    for number, row in enumerate(body, start=2 if named else 1):
        if len(row) > len(rows[0]):
            raise ConfigurationError(
                f"{name}, row {number}: more columns than in the first row. Put a question that has a comma in "
                "quotation marks."
            )
    cells = (row[at].replace("\r\n", "\n").strip() for row in body if len(row) > at)
    others = [cell.strip() for i, cell in enumerate(rows[0]) if i != at and cell.strip()]
    notes = (f"Other columns are left out: {', '.join(others)}",) if named and others else ()
    return Questions(tuple(cell for cell in cells if cell), "one from each row", notes)


def _key(cell: str) -> str:
    return cell.strip().lower()
