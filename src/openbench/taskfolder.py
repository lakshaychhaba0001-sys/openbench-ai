"""Task folders: tasks written as plain text files instead of JSONL (v0.6.0).

::

    my_tasks/
      refund.md               the prompt
      refund.answer.md        optional sample answer
      refund.checklist.md     optional checklist, one point per line
      ALL.checklist.md        optional checklist for every task that has neither of the two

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openbench.checklist import MAX_MARKS, ChecklistError, ChecklistPoint, parse_checklist
from openbench.dataset import Dataset, DatasetLoader, DatasetRecord
from openbench.exceptions import DatasetValidationError, EmptyDatasetError
from openbench.filewrite import is_link
from openbench.jsonread import TOO_LARGE, read_limited
from openbench.security import validate_safe_output_path

TASK_CATEGORY = "tasks"
TASK_SUFFIXES = (".md", ".txt")
MAX_WRITTEN_ID_CHARS = 200
#: ``ALL.checklist.md`` is for every task that has no checklist and no sample answer.
SHARED_NAME = "ALL"

_PROMPT, _ANSWER, _CHECKLIST = "prompt", "answer", "checklist"
_NOT_IN_ID = re.compile(r"[^A-Za-z0-9._:-]+")
_BULLET = re.compile(r"[-*]\s+(.*)")
_BRACKET = re.compile(r"\[([^\[\]]*)\]\s*(.*)")
_MARKS = re.compile(r"[0-9]{1,9}")
_WORDS = ("must", "must not", "not", "overall")
_SAME_WORD = {"must-not": "must not", "mustn't": "must not", "mustn\u2019t": "must not"}
#: What looks like marks at the end of a point, or in round brackets at its start.
_BRACKET_AT_THE_END = re.compile(r".*\S\s*(\[[^\[\]]*\]|\([^()]*\))\.?")
_ROUND_BRACKET = re.compile(r"(\([^()]*\)).*")
_MARKS_IN_WORDS = re.compile(r"[0-9]{1,3}( ?(marks?|points?|pts?))?")
_MOST_PROBLEMS = 20
_MOST_CHECKLISTS = 10
_DEFAULTS = {"must_pass": False, "avoid": False, "quote": True}
# Windows keeps these names for devices, with any extension.
_WINDOWS_DEVICES = {"con", "prn", "aux", "nul"} | {f"{d}{n}" for d in ("com", "lpt") for n in range(1, 10)}


# -- checklist files -------------------------------------------------------------------------


def _bracket_parts(content: str) -> list[str]:
    parts = [" ".join(part.split()).lower() for part in content.split(",")]
    return [_SAME_WORD.get(part, part) for part in parts]


def _misplaced_bracket(text: str) -> str | None:
    """Return a bracket that looks like marks and stands where marks aren't read."""
    for pattern in (_ROUND_BRACKET, _BRACKET_AT_THE_END):
        found = pattern.fullmatch(text)
        if found and all(
            part in _WORDS or _MARKS_IN_WORDS.fullmatch(part) for part in _bracket_parts(found.group(1)[1:-1])
        ):
            return found.group(1)
    return None


def _parse_bracket(content: str) -> dict[str, Any]:
    """Return the fields that the bracket at the start of a point sets. Raises ``ChecklistError``."""
    parts = _bracket_parts(content)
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
    elif misplaced := _misplaced_bracket(text):
        raise ChecklistError(
            f"{misplaced} looks like marks, but marks are read only in square brackets at the start, as in "
            f"'- [3] Gives the price'. If {misplaced} belongs to the text, put the marks first: '- [1] ... {misplaced}'"
        )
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


def _tag(point: ChecklistPoint) -> str:
    """What stands in the bracket in front of a point."""
    tag = [str(point.marks)] if point.marks or not point.must_pass else []
    if point.must_pass:
        tag.insert(0, "must not" if point.avoid else "must")
    elif point.avoid:
        tag.append("not")
    if not point.quote:
        tag.append("overall")
    return ", ".join(tag)


def checklist_to_text(points: Sequence[ChecklistPoint]) -> str:
    """Write points as checklist text that ``parse_checklist_text`` reads back unchanged.

    Raises ``ChecklistError`` for a point that the text format can't hold: an ID other than its
    position (``p1``, ``p2`` ...), or a text with line breaks or with spaces at either end.
    """
    lines = []
    for number, point in enumerate(points, start=1):
        if point.id != f"p{number}":
            raise ChecklistError(f"a checklist file can't keep this ID; the ID here must be 'p{number}'", point.id)
        tag = _tag(point)
        plain = tag == "1" and not point.text.startswith("[") and _misplaced_bracket(point.text) is None
        bracket = "" if plain else f"[{tag}] "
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
        data = read_limited(path)
        if data is None:
            raise DatasetValidationError(f"{path.name} {TOO_LARGE}, too much for one task", file_path=path)
        text = _decode(data)
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            f"{path.name} is not UTF-8 text; save it again as UTF-8", file_path=path
        ) from exc
    if not text.strip():
        raise DatasetValidationError(f"{path.name} is empty", file_path=path)
    return text


@dataclass
class _Folder:
    """The files of a task folder."""

    #: ``{task name: {role: file}}``
    tasks: dict[str, dict[str, Path]] = field(default_factory=dict)
    #: ``ALL.checklist.md``
    shared: Path | None = None
    #: Names of what is there and isn't read, without hidden files and ``README``.
    left_out: list[str] = field(default_factory=list)
    #: Names of links to a place outside the folder. They aren't read either.
    links: list[str] = field(default_factory=list)
    problems: list[DatasetValidationError] = field(default_factory=list)


def _leads_outside(path: Path, folder: Path) -> bool:
    """Whether a file is a link to a place outside the folder. Such a file could be anything private."""
    return is_link(path) and not path.resolve().is_relative_to(folder.resolve())


def _look(folder: Path) -> _Folder:
    found = _Folder()
    outside: list[tuple[str, str, Path]] = []
    for name in sorted(os.listdir(folder)):
        # macOS can store an accented letter as two characters; the ID must not depend on that.
        kind = _classify(unicodedata.normalize("NFC", name))
        path = folder / name
        if kind is None or not path.is_file():
            if not name.startswith(".") and os.path.splitext(name)[0].lower() != "readme":
                found.left_out.append(name + ("/" if path.is_dir() else ""))
            continue
        task_name, role = kind
        if _leads_outside(path, folder):
            found.links.append(name)
            outside.append((task_name, role, path))
            continue
        if role == _CHECKLIST and task_name.lower() == SHARED_NAME.lower():
            if found.shared is not None:
                found.problems.append(DatasetValidationError(
                    f"{found.shared.name} and {name} are both the checklist for all tasks; keep one", file_path=path
                ))
            found.shared = path
            continue
        roles = found.tasks.setdefault(task_name, {})
        if role in roles:
            found.problems.append(DatasetValidationError(
                f"{roles[role].name} and {name} are both the {role} of task '{task_name}'; keep one", file_path=path
            ))
            continue
        roles[role] = path
    for task_name, role, path in outside:
        roles = found.tasks.get(task_name, {})
        if role == _PROMPT and roles and _PROMPT not in roles:
            # The rest of a task whose prompt isn't read.
            found.left_out += [other.name for other in found.tasks.pop(task_name).values()]
        elif role != _PROMPT and (_PROMPT in roles or task_name.lower() == SHARED_NAME.lower()):
            # Without it the task would be scored in another way, and nobody would notice.
            found.problems.append(DatasetValidationError(
                f"{path.name} is a link to a place outside this folder, so it isn't read; put a copy of the file here "
                "instead", file_path=path,
            ))
    if found.shared is not None:
        for task_name, roles in found.tasks.items():
            if task_name.lower() == SHARED_NAME.lower() and _PROMPT in roles:
                found.problems.append(DatasetValidationError(
                    f"{found.shared.name} is the checklist for all tasks, so no task can be called '{task_name}'; "
                    f"rename {roles[_PROMPT].name}", file_path=roles[_PROMPT],
                ))
    return found


def task_folder_files(folder: str | Path) -> list[Path]:
    """Return the files that a task folder is read from, in a fixed order."""
    found = _look(Path(folder))
    files = [path for roles in found.tasks.values() for path in roles.values()]
    return sorted([*files, *([found.shared] if found.shared else [])], key=lambda path: path.name)


def _read_checklist(path: Path) -> list[dict[str, Any]]:
    # Only what the file says goes into the record, so that a field added to the format later
    # doesn't change the checksum of a folder that doesn't use it.
    return [
        {
            name: value
            for name, value in point.to_dict().items()
            if name in ("id", "text", "marks") or value != _DEFAULTS[name]
        }
        for point in parse_checklist_text(_read(path), path)
    ]


def _load_record(task_name: str, roles: dict[str, Path], shared: list[dict[str, Any]] | None) -> DatasetRecord:
    prompt_path = roles[_PROMPT]
    payload: dict[str, Any] = {
        "id": _record_id(task_name),
        "category": TASK_CATEGORY,
        "prompt": _read(prompt_path),
    }
    if _ANSWER in roles:
        payload["expected_answer"] = _read(roles[_ANSWER])
    if _CHECKLIST in roles:
        payload["metadata"] = {"checklist": _read_checklist(roles[_CHECKLIST])}
    elif _ANSWER not in roles and shared is not None:
        # The points stand in the task itself, so a change of the shared file is a change of the task.
        payload["metadata"] = {"checklist": [dict(point) for point in shared]}
    return DatasetLoader._validate_record(payload, file_path=prompt_path, line_number=1)


def _has_neither(roles: dict[str, Path]) -> bool:
    return _PROMPT in roles and _ANSWER not in roles and _CHECKLIST not in roles


def _nothing_to_score(names: list[str], tasks: dict[str, dict[str, Path]]) -> DatasetValidationError:
    """One message for all tasks that have neither an answer nor a checklist."""
    files = [tasks[name][_PROMPT] for name in names]
    if len(names) == 1:
        return DatasetValidationError(
            f"{files[0].name} has no sample answer and no checklist; add {names[0]}.answer.md or {names[0]}.checklist.md "
            f"next to it, or {SHARED_NAME}.checklist.md for all tasks that have neither",
            file_path=files[0],
        )
    return DatasetValidationError(
        f"{len(names)} tasks have no sample answer and no checklist: {_listed([file.name for file in files], 30)}. Add one "
        f"file for all of them, {SHARED_NAME}.checklist.md, that says what a good answer does, or for each task its "
        f"own, such as {names[0]}.checklist.md or {names[0]}.answer.md",
        file_path=files[0].parent,
    )


def _listed(names: Sequence[str], limit: int) -> str:
    shown = ", ".join(names[:limit])
    return shown if len(names) <= limit else f"{shown} and {len(names) - limit} more"


def _together(problems: list[DatasetValidationError], folder: Path) -> DatasetValidationError:
    if len(problems) == 1:
        return problems[0]
    lines = []
    for problem in problems[:_MOST_PROBLEMS]:
        name = Path(problem.file_path).name if problem.file_path else ""
        if problem.line_number is not None:
            lines.append(f"{name}, line {problem.line_number}: {problem.raw_message}")
        else:
            lines.append(problem.raw_message if name in problem.raw_message or name == folder.name
                         else f"{name}: {problem.raw_message}")
    if len(problems) > _MOST_PROBLEMS:
        lines.append(f"and {len(problems) - _MOST_PROBLEMS} more")
    return DatasetValidationError(
        f"The task folder has {len(problems)} problems:\n" + "\n".join(f"  - {line}" for line in lines) + "\n",
        file_path=folder,
    )


def load_task_folder(path: str | Path, dataset_name: str | None = None) -> Dataset:
    """Load the ``.md`` and ``.txt`` files directly inside a folder as tasks, ordered by ID.

    Every file is read before an error is raised, so that one message names all problems.
    """
    folder = Path(path)
    if not folder.exists():
        raise FileNotFoundError(f"Task folder does not exist: {folder}")
    if not folder.is_dir():
        raise DatasetValidationError("Expected a task folder, but received a file", file_path=folder)

    found = _look(folder)
    problems = found.problems
    shared: list[dict[str, Any]] | None = None
    if found.shared is not None:
        try:
            shared = _read_checklist(found.shared)
        except DatasetValidationError as exc:
            problems.append(exc)
    without = [name for name, roles in found.tasks.items() if _has_neither(roles)]
    if without and found.shared is None:
        problems.append(_nothing_to_score(without, found.tasks))

    records: dict[str, DatasetRecord] = {}
    for task_name, roles in found.tasks.items():
        if _PROMPT not in roles:
            role, orphan = next(iter(roles.items()))
            problems.append(DatasetValidationError(
                f"{orphan.name} is the {role} of a task that isn't there; add {task_name}.md with the prompt",
                file_path=orphan,
            ))
            continue
        try:
            if task_name in without and shared is None:
                _read(roles[_PROMPT])  # named above; only an unreadable prompt is news
                continue
            record = _load_record(task_name, roles, shared)
        except DatasetValidationError as exc:
            problems.append(exc)
            continue
        if record.id in records:
            first = Path(str(records[record.id].source_file)).name
            problems.append(DatasetValidationError(
                f"{first} and {roles[_PROMPT].name} both get the ID '{record.id}'; rename one, using "
                "the letters a to z, digits, '.', '_' or '-'",
                file_path=roles[_PROMPT],
            ))
        records[record.id] = record
    if problems:
        raise _together(problems, folder)
    if not records and found.links:
        raise EmptyDatasetError(_not_followed(found.links), file_path=folder)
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


def describe_task_folder(dataset: Dataset) -> list[str]:
    """Say how a task folder was read, for ``validate-dataset``. Empty for any other dataset."""
    folder = Path(dataset.source_path)
    if not folder.is_dir() or next(folder.rglob("*.jsonl"), None) is not None:
        return []
    found = _look(folder)
    shared: list[DatasetRecord] = []
    own: list[DatasetRecord] = []
    only_answer: list[DatasetRecord] = []
    for task_name, roles in found.tasks.items():
        group = own if _CHECKLIST in roles else only_answer if _ANSWER in roles else shared
        group.append(dataset.record_map[_record_id(task_name)])
    lines = []
    if found.shared is not None and shared:
        lines.append(f"{found.shared.name} is the checklist of {_tasks(shared)}: {_listed([r.id for r in shared], 30)}")
        lines += _point_lines(shared[0])
    elif found.shared is not None:
        lines.append(f"{found.shared.name} isn't used: every task has a checklist or a sample answer of its own.")
    for record in own[:_MOST_CHECKLISTS]:
        lines.append(f"Checklist of {record.id}:")
        lines += _point_lines(record)
    if len(own) > _MOST_CHECKLISTS:
        lines.append(f"And {len(own) - _MOST_CHECKLISTS} more tasks with a checklist of their own.")
    if only_answer:
        lines.append(f"Only a sample answer: {_tasks(only_answer)}: {_listed([r.id for r in only_answer], 30)}")
        if shared or own:
            lines.append("Note: a comparison scores all tasks in one way, by checklist or by sample answer, and these "
                         "tasks don't all have the same.")
    if found.left_out:
        lines.append(f"Not read: {_listed(found.left_out, 30)}. Only .md and .txt files directly in the folder are "
                     "tasks, and a checklist draft counts once you rename it.")
    if found.links:
        lines.append(_not_followed(found.links))
    return lines


def _not_followed(links: Sequence[str]) -> str:
    lead = "is a link" if len(links) == 1 else "are links"
    return (f"Not read: {_listed(links, 30)} {lead} to a place outside the folder. To use such a file as a task, put a "
            "copy of it in the folder.")


def _tasks(records: Sequence[DatasetRecord]) -> str:
    return f"{len(records)} task{'' if len(records) == 1 else 's'}"


def _point_lines(record: DatasetRecord) -> list[str]:
    rows = []
    for point in record.checklist:
        marks = f"{point.marks} mark{'' if point.marks == 1 else 's'}"
        what = _tag(point).replace(str(point.marks), marks, 1) if point.marks else _tag(point)
        rows.append((point.id, what, point.text))
    width = max(len(what) for _, what, _ in rows)
    return [f"  {point_id:<3}  {what:<{width}}  {text}" for point_id, what, text in rows]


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
        or task_id.lower() == SHARED_NAME.lower()
    ):
        raise DatasetValidationError(
            f"'{task_id[:60]}' can't be the name of a task file: use up to {MAX_WRITTEN_ID_CHARS} of the "
            "letters a to z, digits, '.', '_' and '-', don't start with a dot, and avoid names that "
            "mean something else, such as 'readme', 'all', 'con' or an ending in '.answer'"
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
    for task_name, roles in _look(target).tasks.items():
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
