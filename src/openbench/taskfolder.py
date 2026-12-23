"""Task folders: tasks written as plain text files instead of JSONL (v0.6.0).

::

    my_tasks/
      refund.md               the prompt
      refund.answer.md        optional sample answer
      refund.checklist.md     optional checklist, one point per line

A task needs an answer, a checklist, or both. ``DatasetLoader`` reads such a folder whenever a
directory holds no ``.jsonl`` file, so every command that takes a dataset takes a task folder. The
rules are described in ``docs/task_folders.md``.
"""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from openbench.checklist import MAX_MARKS, ChecklistError, ChecklistPoint, parse_checklist
from openbench.dataset import Dataset, DatasetLoader, DatasetRecord
from openbench.exceptions import DatasetValidationError, EmptyDatasetError
from openbench.security import validate_safe_output_path

TASK_CATEGORY = "tasks"
TASK_SUFFIXES = (".md", ".txt")
MAX_WRITTEN_ID_CHARS = 200

_PROMPT, _ANSWER, _CHECKLIST = "prompt", "answer", "checklist"
_NOT_IN_ID = re.compile(r"[^A-Za-z0-9._:-]+")
_BULLET = re.compile(r"[-*]\s+(.*)")
_BRACKET = re.compile(r"\[([^\[\]]*)\]\s*(.*)")
_MARKS = re.compile(r"[0-9]{1,9}")
_WORDS = ("must", "must not", "not", "overall")
_DEFAULTS = {"must_pass": False, "avoid": False, "quote": True}
# Windows keeps these names for devices, with any extension.
_WINDOWS_DEVICES = {"con", "prn", "aux", "nul"} | {f"{d}{n}" for d in ("com", "lpt") for n in range(1, 10)}


# -- checklist files -------------------------------------------------------------------------


def _parse_bracket(content: str) -> dict[str, Any]:
    """Return the fields that the bracket at the start of a point sets. Raises ``ChecklistError``."""
    parts = [" ".join(part.split()).lower() for part in content.split(",")]
    shown = f"[{', '.join(parts)[:40]}]"
    marks = [part for part in parts if _MARKS.fullmatch(part)]
    for part in parts:
        if part not in _WORDS and part not in marks:
            raise ChecklistError(
                f"'{part[:40]}' in {shown} isn't allowed; a bracket can hold a number of marks, 'must', "
                "'must not', 'not' and 'overall', with commas between them. If the point itself starts "
                "with a bracket, put its marks first, as in '- [1] [...'"
            )
    if len(marks) > 1 or len(set(parts)) < len(parts):
        raise ChecklistError(f"{shown} says the same thing twice")
    must_pass = "must" in parts or "must not" in parts
    if must_pass and ("not" in parts or {"must", "must not"} <= set(parts)):
        raise ChecklistError(f"{shown} isn't clear; write [must] or [must not]")
    if not must_pass and not marks:
        raise ChecklistError(f"{shown} needs the marks too, as in [1, {parts[0]}]")
    if marks and not 1 <= int(marks[0]) <= MAX_MARKS:
        raise ChecklistError(f"marks go from 1 to {MAX_MARKS}, got {shown}")
    return {
        "marks": int(marks[0]) if marks else 0,
        "must_pass": must_pass,
        "avoid": "not" in parts or "must not" in parts,
        "quote": "overall" not in parts,
    }


def _parse_line(line: str, number: int) -> dict[str, Any]:
    """Return one checklist line as a raw point. Raises ``ChecklistError``."""
    bullet = _BULLET.fullmatch(line)
    if bullet is None:
        if line in ("-", "*"):
            raise ChecklistError("the point has no text")
        raise ChecklistError(
            "each point is one line that starts with '- '; a longer point can't go on in the next line"
        )
    text = bullet.group(1)
    point: dict[str, Any] = {"id": f"p{number}", "marks": 1}
    if text.startswith("["):
        bracket = _BRACKET.fullmatch(text)
        if bracket is None:
            raise ChecklistError("the bracket at the start isn't closed")
        point.update(_parse_bracket(bracket.group(1)))
        text = bracket.group(2)
    if not text:
        raise ChecklistError("the point has no text")
    point["text"] = text
    return point


def parse_checklist_text(text: str, file_path: str | Path | None = None) -> tuple[ChecklistPoint, ...]:
    """Read a checklist written as text, one point per line, and return its points.

    IDs are ``p1``, ``p2`` and so on, in line order. Raises ``DatasetValidationError`` with the
    line number, and with ``file_path`` when it is given.
    """
    raw: list[dict[str, Any]] = []
    line_numbers: list[int] = []
    line_number: int | None = None
    try:
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        for line_number, line in enumerate(lines, start=1):  # noqa: B007 (used by the except branch)
            line = line.strip()
            if line and not line.startswith("#"):
                raw.append(_parse_line(line, len(raw) + 1))
                line_numbers.append(line_number)
        line_number = None
        return parse_checklist(raw)
    except ChecklistError as exc:
        if line_number is None and exc.point is not None:
            line_number = line_numbers[int(exc.point.lstrip("p#")) - 1]
        raise DatasetValidationError(
            f"Invalid checklist: {exc.problem}", file_path=file_path, line_number=line_number
        ) from exc


def checklist_to_text(points: Sequence[ChecklistPoint]) -> str:
    """Write points as checklist text that ``parse_checklist_text`` reads back unchanged.

    Raises ``ChecklistError`` for a point that the text format can't hold: an ID other than its
    position (``p1``, ``p2`` ...), or a text with line breaks or with spaces at either end.
    """
    lines = []
    for number, point in enumerate(points, start=1):
        if point.id != f"p{number}":
            raise ChecklistError(f"a checklist file can't keep this ID; the ID here must be 'p{number}'", point.id)
        tag = [str(point.marks)] if point.marks or not point.must_pass else []
        if point.must_pass:
            tag.insert(0, "must not" if point.avoid else "must")
        elif point.avoid:
            tag.append("not")
        if not point.quote:
            tag.append("overall")
        bracket = "" if tag == ["1"] and not point.text.startswith("[") else f"[{', '.join(tag)}] "
        lines.append(f"- {bracket}{point.text}\n")
    text = "".join(lines)
    try:
        read_back = parse_checklist_text(text)
    except DatasetValidationError as exc:
        raise ChecklistError(exc.raw_message.removeprefix("Invalid checklist: ")) from exc
    for before, after in zip(points, read_back, strict=False):
        if before != after:
            raise ChecklistError("'text' has a line break, or spaces at its start or end", before.id)
    return text


# -- reading a folder ------------------------------------------------------------------------


def _classify(name: str) -> tuple[str, str] | None:
    """Return ``(task name, role)`` for a file name, or ``None`` for a file that isn't read."""
    stem, suffix = os.path.splitext(name)
    lowered = stem.lower()
    if (
        name.startswith(".")
        or suffix.lower() not in TASK_SUFFIXES
        or lowered == "readme"
        or lowered.endswith(".checklist.draft")
    ):
        return None
    for role in (_ANSWER, _CHECKLIST):
        if lowered.endswith(f".{role}"):
            return stem[: -len(role) - 1], role
    return stem, _PROMPT


def _record_id(task_name: str) -> str:
    """Return the task's ID. A name that loses a letter gets a hash, so two of them stay apart."""
    record_id = _NOT_IN_ID.sub("-", task_name)
    lost = (char for part in _NOT_IN_ID.findall(task_name) for char in part)
    readable = re.search(r"[A-Za-z0-9]", record_id) is not None
    # Letters, the marks that belong to them (as in Hindi) and digits of other scripts.
    if record_id == task_name or (readable and not any(unicodedata.category(c)[0] in "LMN" for c in lost)):
        return record_id
    digest = hashlib.sha256(task_name.encode("utf-8", "surrogatepass")).hexdigest()[:8]
    return f"{record_id.strip('-') if readable else 'task'}-{digest}"


def _decode(data: bytes) -> str:
    text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    return text.rstrip("\n")


def _read(path: Path) -> str:
    try:
        text = _decode(path.read_bytes())
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            f"{path.name} is not UTF-8 text; save it again as UTF-8", file_path=path
        ) from exc
    if not text.strip():
        raise DatasetValidationError(f"{path.name} is empty", file_path=path)
    return text


def _find_files(folder: Path) -> dict[str, dict[str, Path]]:
    """Return ``{task name: {role: file}}``, or raise when two files claim the same place."""
    tasks: dict[str, dict[str, Path]] = {}
    for name in sorted(os.listdir(folder)):
        # macOS can store an accented letter as two characters; the ID must not depend on that.
        found = _classify(unicodedata.normalize("NFC", name))
        path = folder / name
        if found is None or not path.is_file():
            continue
        task_name, role = found
        roles = tasks.setdefault(task_name, {})
        if role in roles:
            raise DatasetValidationError(
                f"{roles[role].name} and {name} are both the {role} of task '{task_name}'; keep one",
                file_path=path,
            )
        roles[role] = path
    return tasks


def task_folder_files(folder: str | Path) -> list[Path]:
    """Return the files that a task folder is read from, in a fixed order."""
    return sorted(
        (path for roles in _find_files(Path(folder)).values() for path in roles.values()),
        key=lambda path: path.name,
    )


def _load_record(task_name: str, roles: dict[str, Path]) -> DatasetRecord:
    prompt_path = roles[_PROMPT]
    payload: dict[str, Any] = {
        "id": _record_id(task_name),
        "category": TASK_CATEGORY,
        "prompt": _read(prompt_path),
    }
    if _ANSWER in roles:
        payload["expected_answer"] = _read(roles[_ANSWER])
    if _CHECKLIST in roles:
        path = roles[_CHECKLIST]
        # Only what the file says goes into the record, so that a field added to the format later
        # doesn't change the checksum of a folder that doesn't use it.
        payload["metadata"] = {
            "checklist": [
                {
                    name: value
                    for name, value in point.to_dict().items()
                    if name in ("id", "text", "marks") or value != _DEFAULTS[name]
                }
                for point in parse_checklist_text(_read(path), path)
            ]
        }
    if _ANSWER not in roles and _CHECKLIST not in roles:
        raise DatasetValidationError(
            f"{prompt_path.name} has no answer and no checklist; add {task_name}.answer.md or "
            f"{task_name}.checklist.md next to it",
            file_path=prompt_path,
        )
    return DatasetLoader._validate_record(payload, file_path=prompt_path, line_number=1)


def load_task_folder(path: str | Path, dataset_name: str | None = None) -> Dataset:
    """Load the ``.md`` and ``.txt`` files directly inside a folder as tasks, ordered by ID."""
    folder = Path(path)
    if not folder.exists():
        raise FileNotFoundError(f"Task folder does not exist: {folder}")
    if not folder.is_dir():
        raise DatasetValidationError("Expected a task folder, but received a file", file_path=folder)

    records: dict[str, DatasetRecord] = {}
    tasks = _find_files(folder)
    for task_name, roles in tasks.items():
        if _PROMPT not in roles:
            role, orphan = next(iter(roles.items()))
            raise DatasetValidationError(
                f"{orphan.name} is the {role} of a task that isn't there; add {task_name}.md with the prompt",
                file_path=orphan,
            )
        record = _load_record(task_name, roles)
        if record.id in records:
            first = Path(str(records[record.id].source_file)).name
            raise DatasetValidationError(
                f"{first} and {roles[_PROMPT].name} both get the ID '{record.id}'; rename one, using "
                "the letters a to z, digits, '.', '_' or '-'",
                file_path=roles[_PROMPT],
            )
        records[record.id] = record
    if not records:
        raise EmptyDatasetError(
            f"No .jsonl dataset files found in directory: {folder}, and no .md or .txt task files "
            "directly inside it",
            file_path=folder,
        )
    return Dataset(
        name=dataset_name or folder.resolve().name,
        records=[records[record_id] for record_id in sorted(records)],
        source_path=folder.as_posix(),
        version="0.1.0",
    )


# -- writing a task --------------------------------------------------------------------------


def _encode(text: str, role: str, task_id: str) -> bytes:
    """Return the bytes of a file that reads back as ``text``, or raise."""
    if not isinstance(text, str) or not text.strip():
        raise DatasetValidationError(f"The {role} is empty", record_id=task_id)
    try:
        data = f"{text}\n".encode()
    except UnicodeEncodeError as exc:
        raise DatasetValidationError(f"The {role} can't be saved as UTF-8 text", record_id=task_id) from exc
    if _decode(data) != text:
        raise DatasetValidationError(
            f"The {role} can't be kept exactly in a text file: line breaks must be '\\n', with none "
            "at the end, and no byte order mark at the start",
            record_id=task_id,
        )
    return data


def write_task(
    folder: str | Path,
    task_id: str,
    prompt: str,
    *,
    answer: str | None = None,
    checklist: Sequence[ChecklistPoint] | None = None,
) -> list[Path]:
    """Write one new task into a folder and return the files written.

    ``load_task_folder`` reads back the same task. Anything a text file can't keep is refused
    before a file is written, and so is an ID that the folder already has. The folder is created
    when it doesn't exist.
    """
    if (
        _record_id(task_id) != task_id
        or ":" in task_id
        or not 1 <= len(task_id) <= MAX_WRITTEN_ID_CHARS
        or _classify(f"{task_id}.md") != (task_id, _PROMPT)
        or task_id.split(".")[0].lower() in _WINDOWS_DEVICES
    ):
        raise DatasetValidationError(
            f"'{task_id[:60]}' can't be the name of a task file: use up to {MAX_WRITTEN_ID_CHARS} of the "
            "letters a to z, digits, '.', '_' and '-', don't start with a dot, and avoid names that "
            "mean something else, such as 'readme', 'con' or an ending in '.answer'"
        )
    if answer is None and checklist is None:
        raise DatasetValidationError("A task needs an answer, a checklist, or both", record_id=task_id)

    contents = {f"{task_id}.md": _encode(prompt, _PROMPT, task_id)}
    if answer is not None:
        contents[f"{task_id}.answer.md"] = _encode(answer, _ANSWER, task_id)
    if checklist is not None:
        try:
            text = checklist_to_text(checklist)
        except ChecklistError as exc:
            raise DatasetValidationError(f"Invalid checklist: {exc}", record_id=task_id) from exc
        contents[f"{task_id}.checklist.md"] = _encode(text.removesuffix("\n"), _CHECKLIST, task_id)

    target = validate_safe_output_path(folder)
    target.mkdir(parents=True, exist_ok=True)
    if next(target.rglob("*.jsonl"), None) is not None:
        raise DatasetValidationError(
            "This folder has .jsonl files, so text files in it are not read as tasks", file_path=target
        )
    # Windows and macOS don't tell 'Refund.md' from 'refund.md', so neither does this check.
    for task_name, roles in _find_files(target).items():
        if _record_id(task_name).lower() == task_id.lower():
            existing = next(iter(roles.values()))
            raise DatasetValidationError(
                f"Task '{task_id}' already exists in {existing.name}; nothing was written", file_path=existing
            )

    written = []
    for name, data in contents.items():
        path = target / name
        with path.open("xb") as handle:
            handle.write(data)
        written.append(path)
    return written
