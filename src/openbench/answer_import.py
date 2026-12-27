"""Read finished answers that OpenBench didn't make, and store them as runs (v0.6.0).

:func:`read_answers` reads a CSV, a JSONL, a text or a Promptfoo output file and matches its answers to
your tasks. :func:`answer_evaluator` scores them, or leaves them unmarked for people to mark, and
:func:`store_answers` stores one run per model with the origin ``manually_imported``.

The file is untrusted. Its size is limited, it is only ever parsed with ``json`` and ``csv``, no
link or path in it is opened, and problems are reported with the file and the line. Nothing is
guessed: what the file doesn't say about cost or time stays unknown.

The Promptfoo reader follows Promptfoo's own documentation, as described in
``docs/import_answers.md``. Its grades aren't read, only the answers.
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import io
import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.evaluator import (
    EvaluationConfig,
    EvaluationResult,
    Evaluator,
    ModelResponseSet,
    ResponseItem,
)
from openbench.exceptions import ConfigurationError, ResponseValidationError
from openbench.jsonread import TOO_LARGE, read_json, read_limited

if TYPE_CHECKING:
    from openbench.dataset import Dataset
    from openbench.experiments import ExperimentManager, ExperimentRecord
    from openbench.metrics.base import JudgeCallPlan

FORMATS = ("csv", "jsonl", "text", "promptfoo")
#: The version of Promptfoo's JSON output that is read (``results.version`` in the file).
PROMPTFOO_OUTPUT_VERSION = 3

MAX_ANSWER_CHARS = 1_000_000
MAX_MODELS = 50
MAX_MODEL_NAME_CHARS = 200
UNSPECIFIED = "unspecified"

#: Columns that are looked for when none is named. Two of one kind in a file are refused.
ID_FIELDS = ("task_id", "id")
QUESTION_FIELDS = ("question", "prompt")
MODEL_FIELDS = ("model", "model_name")
ANSWER_FIELDS = ("answer", "response", "output")

#: How .xlsx, .numbers and other zip files start, and old .xls files.
_NOT_TEXT = (b"PK\x03\x04", b"\xd0\xcf\x11\xe0")

_MAX_SHOWN = 5
#: Promptfoo's prompt IDs are long hashes. This many characters are shown and enough to name one.
_PROMPT_ID_CHARS = 12
_MAX_PROBLEMS = 10


@dataclass(frozen=True)
class _Row:
    """One answer in the file. ``text`` is ``None`` when the file has no answer there."""

    where: str
    model: str
    text: str | None
    #: The task the row is about, or ``None`` when it belongs to none of the tasks.
    task_id: str | None
    #: What to call the row's task in a message when ``task_id`` is ``None``.
    named: str = ""
    #: The ID that the row gives, also when no task has it.
    raw_id: str = ""
    #: Texts that should hold the task's prompt, if the file has any.
    prompts: tuple[str, ...] = ()
    #: Which of the file's prompts was used, as it can be given to ``--prompt`` (Promptfoo only).
    prompt_name: str | None = None
    #: From a test that Promptfoo ran more than once (``--repeat``).
    repeated: bool = False
    latency_ms: float | None = None
    token_usage: dict[str, int] | None = None
    details: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ImportedAnswers:
    """The answers of one file: one response set per model, in the order of the file."""

    response_sets: list[ModelResponseSet]
    #: How the answers found their tasks, in words, such as "the column 'Question'".
    matched_by: str
    #: What was left out or looks odd, in words.
    notes: list[str] = field(default_factory=list)
    #: For a text: each line that starts an answer, such as "Task 3", and the task that it means.
    task_lines: list[tuple[str, str]] = field(default_factory=list)


def _shown(value: Any, limit: int = 60) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _listed(values: Iterable[str]) -> str:
    unique = list(dict.fromkeys(values))
    more = f" and {len(unique) - _MAX_SHOWN} more" if len(unique) > _MAX_SHOWN else ""
    return ", ".join(unique[:_MAX_SHOWN]) + more


def _squeezed(text: str) -> str:
    return " ".join(text.split())


def _text_key(text: str) -> str:
    """Two texts with the same key are the same question: spaces, line breaks and capitals don't count."""
    return _squeezed(text).casefold()


def _by_prompt(known: dict[str, str]) -> dict[str, str | None]:
    """Each prompt and the task that has it. ``None`` when two tasks do: then it's unclear which."""
    tasks: dict[str, str | None] = {}
    for task_id, prompt in known.items():
        key = _text_key(prompt)
        tasks[key] = None if key in tasks else task_id
    return tasks


class _Problems:
    """Collects the problems of a file, so that several can be fixed at once."""

    def __init__(self, path: Path) -> None:
        self.name = path.name
        self.found: list[str] = []

    def add(self, where: str, problem: str) -> None:
        self.found.append(f"{self.name}, {where}: {problem}")

    def raise_if_any(self) -> None:
        if not self.found:
            return
        lines = self.found[:_MAX_PROBLEMS]
        if len(self.found) > _MAX_PROBLEMS:
            lines.append(f"... and {len(self.found) - _MAX_PROBLEMS} more")
        raise ResponseValidationError("\n".join(lines))


# -- reading the file ----------------------------------------------------------------------


def _read_bytes(path: Path) -> bytes:
    if not path.exists():
        raise FileNotFoundError(f"File does not exist: {path}")
    if not path.is_file():
        raise ResponseValidationError(f"{path} is not a file")
    data = read_limited(path)
    if data is None:
        raise ResponseValidationError(f"{path} {TOO_LARGE}")
    if not data.strip():
        raise ResponseValidationError(f"{path} is empty")
    if data.startswith(_NOT_TEXT):
        raise ResponseValidationError(
            f"{path.name} is an Excel, Numbers or zip file, and OpenBench reads text. Open it in your spreadsheet "
            'program, save it as CSV (in Excel: "CSV UTF-8") and import that file.'
        )
    return data


def _decode(data: bytes, path: Path) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        line = data.count(b"\n", 0, exc.start) + 1
        raise ResponseValidationError(
            f"{path.name}, line {line}: not UTF-8 text. Save the file again as UTF-8 "
            '(in Excel: "CSV UTF-8").'
        ) from exc


def _json_lines(text: str, problems: _Problems) -> Iterator[tuple[str, dict[str, Any]]]:
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        where = f"line {number}"
        try:
            row = read_json(line)
        except ValueError as exc:
            problems.add(where, f"not valid JSON ({getattr(exc, 'msg', exc)})")
            continue
        if not isinstance(row, dict):
            problems.add(where, "must be a JSON object")
            continue
        yield where, row


def _delimiter(text: str, given: Sequence[str]) -> str:
    """The mark between the cells: the one with which the header has the columns that are read."""
    header = io.StringIO(text.lstrip("\r\n"), newline="").readline().rstrip("\r\n")
    split = {mark: next(csv.reader([header], delimiter=mark), []) for mark in ",;\t"}
    for mark, cells in split.items():
        keys = {_field_key(cell) for cell in cells}
        if keys.issuperset(map(_field_key, given)) if given else keys & {*ID_FIELDS, *QUESTION_FIELDS}:
            return mark
    return max(split, key=lambda mark: len(split[mark]))


def _csv_rows(text: str, path: Path, given: Sequence[str]) -> tuple[list[str], list[tuple[str, dict[str, Any]]]]:
    """Return the header and the rows. Commas, semicolons and tabs are told apart by the header."""
    rows: list[tuple[str, dict[str, Any]]] = []
    problems = _Problems(path)
    # The csv module has one limit for the whole program, so it is put back afterwards.
    old_limit = csv.field_size_limit(MAX_ANSWER_CHARS)
    try:
        header: list[str] = []
        start = 1
        try:
            delimiter = _delimiter(text, given)
            reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
            for cells in reader:
                where, start = f"line {start}", reader.line_num + 1
                if not any(cell.strip() for cell in cells):
                    continue
                if not header:
                    header = [cell.strip() for cell in cells]
                elif len(cells) != len(header):
                    problems.add(where, f"has {len(cells)} cells, but the header has {len(header)}")
                else:
                    rows.append((where, dict(zip(header, cells, strict=True))))
        except csv.Error as exc:
            problems.add(f"line {start}", f"can't be read as CSV ({exc})")
    finally:
        csv.field_size_limit(old_limit)
    problems.raise_if_any()
    return header, rows


# -- CSV and JSONL -------------------------------------------------------------------------


def _field_key(name: str) -> str:
    return "_".join(name.lower().replace("-", " ").replace("_", " ").split())


def _pick_field(
    names: Sequence[str], given: str | None, defaults: Sequence[str], option: str, what: str, path: Path
) -> str | None:
    """The column to read, ``None`` if there is none, or an error if it isn't clear which."""
    if given is not None:
        found = [name for name in names if name == given.strip()] or [
            name for name in names if _field_key(name) == _field_key(given)
        ]
        if not found:
            raise ResponseValidationError(
                f"{path.name} has no column {_shown(given)}. It has: {_listed(map(_shown, names))}"
            )
    else:
        found = [name for name in names if _field_key(name) in defaults]
    if len(found) > 1:
        raise ResponseValidationError(
            f"{path.name} has more than one column that could be {what}: {_listed(map(_shown, found))}. "
            + (f"Name the right one with {option}." if given is None else "Rename one of them.")
        )
    return found[0] if found else None


def _as_text(value: Any) -> str:
    """An answer as text. Numbers, true/false, lists and objects are written as JSON."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _text_problem(text: str) -> str | None:
    if len(text) > MAX_ANSWER_CHARS:
        return f"the answer is longer than {MAX_ANSWER_CHARS:,} characters"
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return "the answer has a broken character (half of a surrogate pair)"
    return None


def _model_problem(name: Any) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return "the model has no name"
    if len(name.strip()) > MAX_MODEL_NAME_CHARS or not name.strip().isprintable():
        return f"{_shown(name)} can't be used as the name of a model"
    return None


def _answer_columns(
    path: Path, names: Sequence[str], answer_fields: Sequence[str]
) -> list[str]:
    """The columns with answers. Several are one for each model."""
    if len(answer_fields) > 1:
        columns = [_pick_field(names, given, (), "--answer-field", "the answer", path) or "" for given in answer_fields]
        if len(set(columns)) < len(columns):
            raise ConfigurationError("--answer-field names a column twice")
        return columns
    given = answer_fields[0] if answer_fields else None
    column = _pick_field(names, given, ANSWER_FIELDS, "--answer-field", "the answer", path)
    if column is None:
        # The names go into a command to copy, so one that a shell would act on is left out.
        likely = [
            name for name in names
            if any(word in _field_key(name) for word in (*ANSWER_FIELDS, "reply")) and name.isprintable()
            and not set(name) & set("\"$`\\!%")
        ]
        raise ResponseValidationError(
            f"{path.name} has no column called {' or '.join(ANSWER_FIELDS)}. It has: {_listed(map(_shown, names))}. "
            "Name the column with the answers. If each model has a column of its own, name them all, for example "
            "--answer-field " + " ".join(f'"{name}"' for name in likely[:_MAX_SHOWN] or ["FIRST", "SECOND"])
        )
    return [column]


def _table_rows(
    path: Path,
    text: str,
    fmt: str,
    known: dict[str, str],
    problems: _Problems,
    *,
    id_field: str | None,
    question_field: str | None,
    model_field: str | None,
    answer_fields: Sequence[str],
    model_names: Sequence[str],
) -> tuple[list[_Row], str]:
    """The answers in a CSV or JSONL file, and how they found their tasks."""
    if fmt == "csv":
        given = [name for name in (id_field, question_field, model_field, *answer_fields) if name]
        names, table = _csv_rows(text, path, given)
    else:
        table = list(_json_lines(text, problems))
        problems.raise_if_any()
        names = list(dict.fromkeys(name for _, row in table for name in row))
    if not table:
        raise ResponseValidationError(f"{path.name} has no answers in it")

    id_name = None
    if question_field is None or id_field is not None:
        id_name = _pick_field(names, id_field, ID_FIELDS, "--id-field", "the task's ID", path)
    question_name = None
    if question_field is not None or id_name is None:
        question_name = _pick_field(
            names, question_field, QUESTION_FIELDS, "--question-field", "the task's question", path
        )
        if question_name is None:
            raise ResponseValidationError(
                f"{path.name} has no column with the task's ID ({' or '.join(ID_FIELDS)}) or its question "
                f"({' or '.join(QUESTION_FIELDS)}). It has: {_listed(map(_shown, names))}. Name one with --id-field "
                "or --question-field."
            )
    # Beside an ID, a question only shows whether the ID is the right one, or stands in for it.
    questions = [question_name] if question_name else [name for name in names if _field_key(name) in QUESTION_FIELDS]

    model_column = None
    if not model_names and len(answer_fields) < 2:
        model_column = _pick_field(names, model_field, MODEL_FIELDS, "--model-field", "the model's name", path)
    columns = _answer_columns(path, names, answer_fields)
    if model_column is None and not model_names:
        if not answer_fields:
            raise ResponseValidationError(
                f"{path.name} has no column with the model's name ({' or '.join(MODEL_FIELDS)}). It has: "
                f"{_listed(map(_shown, names))}. Name it with --model-field, or give the name with --model-name."
            )
        model_names = [_squeezed(column) for column in columns]
    for name in model_names:
        problem = _model_problem(name)
        if problem:
            raise ResponseValidationError(f"{path.name}: {problem}. Give the models names with --model-name.")

    by_prompt = _by_prompt(known)
    by_question = 0
    rows = []
    for where, row in table:
        given_id = row.get(id_name) if id_name is not None else None
        raw_id = str(given_id).strip() if isinstance(given_id, (str, int)) and not isinstance(given_id, bool) else ""
        texts = tuple(t for t in (row.get(name) for name in questions) if isinstance(t, str) and t.strip())
        if not raw_id and (id_name is not None or not texts):
            problems.add(where, f"{_shown(id_name or question_name)} is missing or empty")
            continue
        task_id = raw_id if raw_id in known else None
        if task_id is None and id_field is None:
            task_id = next((found for t in texts if (found := by_prompt.get(_text_key(t)))), None)
            by_question += task_id is not None
        for number, column in enumerate(columns):
            model = model_names[number] if model_names else row.get(str(model_column))
            problem = _model_problem(model)
            if problem:
                problems.add(where, problem)
                continue
            value = row.get(column)
            # An empty cell can't tell "the model said nothing" from "there is no answer". JSON can.
            answer = None if value is None or (fmt == "csv" and not value.strip()) else _as_text(value)
            rows.append(
                _Row(
                    where=where,
                    model=str(model).strip(),
                    text=answer,
                    task_id=task_id,
                    raw_id=raw_id,
                    named=_shown(raw_id or _squeezed(texts[0])),
                    prompts=texts,
                    details={"column": column} if len(columns) > 1 else {},
                )
            )
    by_text = f"the text in the column {_shown(questions[0])}" if questions else ""
    if id_name is None or by_question == len(table):
        return rows, by_text
    return rows, f"the column {_shown(id_name)}" + (f", or {by_text}" if by_question else "")


# -- one text with all answers --------------------------------------------------------------


def _text_rows(path: Path, text: str, dataset: Dataset, model: str) -> tuple[list[_Row], str, list[str]]:
    """The answers in a text with a line such as "Task 3" before each, how they found their tasks, and notes."""
    from openbench.answer_text import split_at_tasks, tasks_by_number
    from openbench.paste import in_reading_order

    # The order in which `openbench paste` numbers the tasks.
    records = in_reading_order(dataset.records) if Path(dataset.source_path).is_dir() else dataset.records
    order = [record.id for record in records]
    split = split_at_tasks(text, order)
    unused = ", ".join(f"line {line} ({_shown(words)})" for line, words in split.passed_over)
    if not split.parts:
        raise ResponseValidationError(
            f'{path.name} has no line such as "Task 1" before an answer. Write one before each answer, with the number '
            "or the ID of the task and nothing else in that line."
            + (f" These lines don't count, because there is more in them: {unused}." if unused else "")
        )
    numbers = [part.number for part in split.parts if part.number is not None]
    readings = tasks_by_number(numbers, order)
    if not readings:
        lost = [n for n in numbers if not tasks_by_number([n], order)]
        if not lost:  # each number has a task, but some are IDs and the others can only be places
            raise ResponseValidationError(
                f"{path.name}: some of the numbers after \"Task\" are IDs of your tasks and others aren't, so it isn't clear "
                f"what they count. The tasks are {_listed(map(_shown, order))}. Put the answers in a CSV or JSONL file with "
                "the IDs instead."
            )
        raise ResponseValidationError(
            f"{path.name}: your {len(order)} tasks have no {_listed(f'task {n}' for n in lost)}. The number has to be the "
            f"one in the task's ID, or the task's place in the list. The tasks are {_listed(map(_shown, order))}."
        )
    if len(readings) > 1:
        (first, one), (second, other) = readings
        number = next(n for n in numbers if one[n] != other[n])
        raise ResponseValidationError(
            f'{path.name}: "Task {number}" can mean {_shown(one[number])} ({first}) or {_shown(other[number])} ({second}). '
            f'Write the ID in place of the number in these lines, for example "Task {one[number]}".'
        )
    ((words, by_number),) = readings
    rows = [
        _Row(
            where=f"line {part.line}", model=model, text=part.text or None, raw_id=part.name,
            task_id=part.name if part.number is None else by_number[part.number],
        )
        for part in split.parts
    ]
    notes = []
    if split.before:
        notes.append(f"The text before the first task line was left out: {_shown(_squeezed(split.before))}")
    if split.passed_over:
        notes.append(
            "Read as part of an answer, and not as the start of one: "
            + unused
        )
    if numbers != sorted(numbers):
        notes.append("The numbers of the tasks don't go up from line to line. Check that no answer has such a line of its own.")
    prompts = {record.id: _text_key(record.prompt) for record in records}
    copied = [str(row.task_id) for row in rows
              if row.text and len(prompts[str(row.task_id)]) >= 40 and prompts[str(row.task_id)] in _text_key(row.text)]
    if copied:
        notes.append(f"{len(copied)} answer(s) have the task itself in them: {_listed(map(_shown, copied))}. "
                     "The judge would read it as the model's own words.")
    return rows, f"the line before each answer ({words})" if numbers else "the task's ID in the line before each answer", notes


# -- Promptfoo -----------------------------------------------------------------------------


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _promptfoo_table(path: Path, text: str, problems: _Problems) -> list[tuple[str, dict[str, Any]]]:
    """The result rows of a JSON export (one object) or a JSONL export (one row per line)."""
    try:
        whole = read_json(text)
    except ValueError as exc:
        # A JSONL export fails here on its second line. A broken JSON export fails elsewhere too.
        first = text.lstrip().split("\n", 1)[0]
        try:
            is_jsonl = isinstance(read_json(first), dict)
        except ValueError:
            is_jsonl = False
        if is_jsonl:
            table = list(_json_lines(text, problems))
            problems.raise_if_any()
            return table
        line = f", line {exc.lineno}" if isinstance(exc, json.JSONDecodeError) else ""
        raise ResponseValidationError(
            f"{path.name}{line}: not valid JSON ({getattr(exc, 'msg', exc)}). Write the file with "
            "'promptfoo eval --output results.json' (or .jsonl)."
        ) from exc
    if isinstance(whole, dict) and "results" not in whole and "testIdx" in whole:
        return [("line 1", whole)]  # a JSONL export with one row
    results = _object(_object(whole).get("results"))
    listed = results.get("results")
    if not isinstance(listed, list):
        raise ResponseValidationError(
            f"{path.name} isn't a Promptfoo output file: it has no list of results in 'results.results'"
        )
    if results.get("version") != PROMPTFOO_OUTPUT_VERSION:
        raise ResponseValidationError(
            f"{path.name} has version {_shown(results.get('version'))} of Promptfoo's output. OpenBench reads "
            f"version {PROMPTFOO_OUTPUT_VERSION}. Export it again with a current Promptfoo."
        )
    table = []
    for number, row in enumerate(listed, start=1):
        if isinstance(row, dict):
            table.append((f"result {number}", row))
        else:
            problems.add(f"result {number}", "must be a JSON object")
    problems.raise_if_any()
    return table


def _promptfoo_task(
    row: dict[str, Any], id_field: str | None, known: dict[str, str], by_prompt: dict[str, str | None]
) -> tuple[str | None, str]:
    """The task a row belongs to, and what to call the row when it belongs to none."""
    test = _object(row.get("testCase"))
    places = [_object(row.get("vars")), _object(test.get("vars")), _object(test.get("metadata")),
              _object(row.get("metadata"))]

    def value(name: str) -> str | None:
        for place in places:
            found = place.get(name)
            if isinstance(found, (str, int)) and not isinstance(found, bool) and str(found).strip():
                return str(found).strip()
        return None

    if id_field is not None:
        given = value(id_field)
        return (given if given in known else None), _shown(given)
    for given in (*map(value, ID_FIELDS), test.get("description"), row.get("description")):
        if isinstance(given, str) and given.strip() in known:
            return given.strip(), ""
    # No ID: the prompt as it was sent, or one of its variables, may be the task word for word.
    texts = [_object(row.get("prompt")).get("raw"), *places[0].values(), *places[1].values()]
    matches = {by_prompt[_text_key(text)] for text in texts if isinstance(text, str) and _text_key(text) in by_prompt}
    named = f"test {row['testIdx']}" if _count(row.get("testIdx")) is not None else "a test"
    return (matches.pop() if len(matches) == 1 else None), named


def _prompt_name(row: dict[str, Any]) -> str | None:
    """The label and the start of the ID. A label is often the whole template, with line breaks."""
    label, prompt_id = _object(row.get("prompt")).get("label"), row.get("promptId")
    parts = []
    if isinstance(label, str) and label.strip():
        parts.append(_shown(_squeezed(label)))
    if isinstance(prompt_id, str) and prompt_id.strip():
        parts.append(f"(ID {prompt_id[:_PROMPT_ID_CHARS]})" if parts else _shown(prompt_id))
    return " ".join(parts) or None


def _is_prompt(row: dict[str, Any], wanted: str) -> bool:
    label, prompt_id = _object(row.get("prompt")).get("label"), row.get("promptId")
    if isinstance(label, str) and _squeezed(label) == _squeezed(wanted):
        return True
    return isinstance(prompt_id, str) and (
        prompt_id == wanted or (len(wanted) >= _PROMPT_ID_CHARS and prompt_id.startswith(wanted))
    )


def _promptfoo_rows(
    path: Path,
    text: str,
    known: dict[str, str],
    problems: _Problems,
    *,
    id_field: str | None,
    model_name: str | None,
    prompt_label: str | None,
) -> list[_Row]:
    table = _promptfoo_table(path, text, problems)
    if not table:
        raise ResponseValidationError(f"{path.name} has no results in it")
    by_prompt = _by_prompt(known)

    rows = []
    names: list[str] = []
    for where, row in table:
        prompt = _object(row.get("prompt"))
        prompt_name = _prompt_name(row)
        if prompt_name is not None:
            names.append(prompt_name)
        if prompt_label is not None and not _is_prompt(row, prompt_label):
            continue
        provider = row.get("provider")
        provider_id = provider if isinstance(provider, str) else _object(provider).get("id")
        name = model_name or _object(provider).get("label") or provider_id
        problem = _model_problem(name)
        if problem:
            problems.add(where, problem)
            continue
        response = _object(row.get("response"))
        output = response.get("output")
        if output is not None and response.get("isBase64") is True:
            problems.add(where, "the answer is a picture or a sound, not text")
            continue
        # The row's own "error" can be about the grading, so only the response decides.
        answer = None if output is None or response.get("error") else _as_text(output)
        latency = usage = None
        # What a cached answer took and used isn't in the file: its numbers are those of the cache.
        if response.get("cached") is not True:
            raw_latency = row.get("latencyMs")
            if isinstance(raw_latency, (int, float)) and not isinstance(raw_latency, bool) and 0 < raw_latency < 1e12:
                latency = float(raw_latency)
            tokens = _object(response.get("tokenUsage"))
            sent, written = _count(tokens.get("prompt")), _count(tokens.get("completion"))
            if sent and written is not None:
                usage = {"prompt_tokens": sent, "completion_tokens": written, "total_tokens": sent + written}
        task_id, named = _promptfoo_task(row, id_field, known, by_prompt)
        texts = [prompt.get("raw"), *_object(row.get("vars")).values()]
        rows.append(
            _Row(
                where=where,
                model=str(name).strip(),
                text=answer,
                task_id=task_id,
                named=named,
                prompts=tuple(t for t in texts if isinstance(t, str)) if prompt.get("raw") else (),
                prompt_name=prompt_name,
                repeated=bool(_count(row.get("repeatIndex"))),
                latency_ms=latency,
                token_usage=usage,
                details={"provider_id": provider_id} if isinstance(provider_id, str) else {},
            )
        )
    if prompt_label is not None and not rows:
        problems.raise_if_any()
        raise ResponseValidationError(
            f"{path.name} has no results for the prompt {_shown(prompt_label)}. It has: {_listed(names)}"
        )
    return rows


# -- the answers of each model -------------------------------------------------------------


def read_answers(
    path: str | Path,
    fmt: str,
    dataset: Dataset,
    *,
    id_field: str | None = None,
    question_field: str | None = None,
    model_field: str | None = None,
    answer_fields: Sequence[str] = (),
    model_names: Sequence[str] = (),
    prompt_label: str | None = None,
) -> ImportedAnswers:
    """Read a file of finished answers to the tasks in ``dataset``.

    A row finds its task by its ID, or by the question if that is the task's text. ``id_field``,
    ``question_field``, ``model_field`` and ``answer_fields`` name the columns when they aren't the
    usual ones. A text has a line such as "Task 3" before each answer (:mod:`openbench.answer_text`). Several ``answer_fields`` are one column for each model. ``model_names`` names those
    models in the same order, or the one model that the file has. ``prompt_label`` picks one prompt
    of a Promptfoo file. Raises :class:`ResponseValidationError` with the file and the line, and
    never returns a part of a file that has errors.
    """
    if fmt not in FORMATS:
        raise ConfigurationError(f"Unsupported format {_shown(fmt)}. Use one of: {', '.join(FORMATS)}")
    if fmt == "promptfoo" and (model_field or answer_fields or question_field):
        raise ConfigurationError(
            "A Promptfoo file has fixed fields: --model-field, --answer-field and --question-field don't apply"
        )
    if fmt == "text" and (id_field or question_field or model_field or answer_fields):
        raise ConfigurationError("A text has no columns, so the options that name one don't apply")
    if fmt == "text" and not model_names:
        raise ConfigurationError("A text doesn't say which model wrote it. Give the name with --model-name")
    if fmt != "promptfoo" and prompt_label is not None:
        raise ConfigurationError("--prompt only applies to a Promptfoo file")
    if model_field is not None and (model_names or len(answer_fields) > 1):
        raise ConfigurationError(
            "--model-field is for a file with one answer in each row. Leave it out with --model-name or with several "
            "--answer-field columns"
        )
    if model_names and len(model_names) != max(len(answer_fields), 1):
        raise ConfigurationError(
            f"--model-name gives {len(model_names)} name(s) for {max(len(answer_fields), 1)} column(s) of answers. "
            "Give one for each --answer-field, in the same order"
        )
    for name in model_names:
        problem = _model_problem(name)
        if problem:
            raise ConfigurationError(problem)
    if len({name.strip() for name in model_names}) < len(model_names):
        raise ConfigurationError("--model-name gives the same name twice")

    target = Path(path)
    data = _read_bytes(target)
    text = _decode(data, target)
    known = {record.id: record.prompt for record in dataset.records}
    problems = _Problems(target)
    first_notes: list[str] = []
    if fmt == "text":
        rows, matched_by, first_notes = _text_rows(target, text, dataset, model_names[0].strip())
    elif fmt == "promptfoo":
        rows = _promptfoo_rows(
            target, text, known, problems, id_field=id_field,
            model_name=model_names[0] if model_names else None, prompt_label=prompt_label,
        )
        matched_by = f"the variable {_shown(id_field)}" if id_field else "the task's ID or its text"
    else:
        rows, matched_by = _table_rows(
            target, text, fmt, known, problems,
            id_field=id_field, question_field=question_field, model_field=model_field,
            answer_fields=answer_fields, model_names=model_names,
        )

    models: dict[str, dict[str, _Row]] = {}
    twice: set[str] = set()
    for row in rows:
        problem = _text_problem(row.text) if row.text is not None else None
        if problem:
            problems.add(row.where, problem)
        if row.task_id is None:
            continue
        answers = models.setdefault(row.model, {})
        earlier = answers.setdefault(row.task_id, row)
        # One mistake in a Promptfoo set-up doubles every task, so the first one says it all. In a
        # table with a column for each model, a row is a mistake once and not once for each model.
        if earlier is not row and row.where not in twice and not (fmt == "promptfoo" and problems.found):
            twice.add(row.where)
            problems.add(row.where, _twice(row, earlier, fmt, named=bool(model_names) and len(answer_fields) < 2))
    problems.raise_if_any()

    strangers = [row for row in rows if row.task_id is None]
    if not models:
        raise ResponseValidationError(
            f"None of the {len({row.where for row in rows})} rows in {target.name} belongs to one of your tasks. "
            f"The file has {_strangers(strangers, known)}. The tasks are {_listed(map(_shown, known))}. "
            + ("Put the task's ID in a variable called task_id, or name yours with --id-field." if fmt == "promptfoo"
               else "A row needs the task's ID, or its text word for word.")
        )
    if len(models) > MAX_MODELS:
        raise ResponseValidationError(
            f"{target.name} names {len(models)} different models, and the limit is {MAX_MODELS}. "
            "Is that the right column?"
        )
    if not any(row.text is not None for answers in models.values() for row in answers.values()):
        raise ResponseValidationError(f"{target.name} has no answer to any of your tasks")

    source = {"method": "file", "format": fmt, "file": target.name, "sha256": hashlib.sha256(data).hexdigest()}
    return ImportedAnswers(
        response_sets=[
            ModelResponseSet(
                model_name=model,
                model_version=UNSPECIFIED,
                model_provider=UNSPECIFIED,
                source_path=str(target),
                inference_config={"import": {**source, **next(iter(answers.values())).details}},
                responses=[
                    ResponseItem(task_id, found.text, latency_ms=found.latency_ms, token_usage=found.token_usage)
                    for task_id in known
                    if (found := answers.get(task_id)) is not None and found.text is not None
                ],
            )
            for model, answers in models.items()
            if any(row.text is not None for row in answers.values())
        ],
        matched_by=matched_by,
        notes=[*first_notes, *_notes(rows, models, known, fmt)],
        task_lines=[(f"Task {row.raw_id}", str(row.task_id)) for row in rows] if fmt == "text" else [],
    )


def _twice(row: _Row, earlier: _Row, fmt: str, *, named: bool) -> str:
    message = f"a second answer from {_shown(row.model)} to task {_shown(row.task_id)} (the first is at {earlier.where})"
    if fmt == "text":
        return message + ". If this line is part of an answer, change it in the file"
    if named:
        message += ". Leave out --model-name if the file has the answers of several models"
    if fmt != "promptfoo":
        return message
    if row.prompt_name != earlier.prompt_name:
        return (
            f"{message}, from another prompt. Choose one with --prompt, by its label or its ID: "
            f"{_listed(sorted((str(earlier.prompt_name), str(row.prompt_name))))}"
        )
    if row.repeated or earlier.repeated:
        return f"{message}. The tests were repeated, and that can't be read yet: run Promptfoo without --repeat."
    return f"{message}. Give each provider its own label in Promptfoo."


def _strangers(rows: list[_Row], known: dict[str, str]) -> str:
    """The rows that belong to no task, with a guess at the task that a wrong ID was meant for."""
    by_case = {task_id.casefold(): task_id for task_id in known}
    named: list[str] = []
    for row in {row.where: row for row in rows}.values():
        meant = None
        if row.raw_id and len(named) < _MAX_SHOWN:  # only the first ones are shown
            close = difflib.get_close_matches(row.raw_id, known, n=1, cutoff=0.75)
            meant = by_case.get(row.raw_id.casefold()) or next(iter(close), None)
        named.append(f"{row.named} (did you mean {_shown(meant)}?)" if meant else row.named)
    return _listed(named)


def _notes(rows: list[_Row], models: dict[str, dict[str, _Row]], known: dict[str, str], fmt: str) -> list[str]:
    notes = []
    strangers = [row for row in rows if row.task_id is None]
    if strangers:
        notes.append(
            f"{len({row.where for row in strangers})} row(s) belong to none of your tasks and were left out: "
            f"{_strangers(strangers, known)}"
        )
    for model, answers in models.items():
        empty = [_shown(task_id) for task_id, row in answers.items() if row.text is None]
        if len(empty) == len(answers):
            notes.append(f"{_shown(model)}: the file has no answer from it to any task, so no run is stored")
        elif empty:
            why = (
                'An empty cell counts as "no answer". If the model really replied with nothing, use JSONL and write "".'
                if fmt == "csv"
                else "They count as missing. A verdict leaves such a task out for every model."
            )
            notes.append(f"{_shown(model)}: {len(empty)} task(s) without an answer in the file: {_listed(empty)}. {why}")
    # A judge sees the task's prompt, not the one in the file. Numbered tasks are easily mixed up.
    other = [
        row for answers in models.values() for row in answers.values()
        if row.text is not None and row.prompts and not any(_holds(text, known[str(row.task_id)]) for text in row.prompts)
    ]
    if other:
        notes.append(
            f"{len(other)} answer(s) have another prompt in the file than the task has: "
            f"{_listed(_shown(row.task_id) for row in other)}. Check that the IDs match. "
            "The answers are marked against your task."
        )
    return notes


def _holds(text: str, prompt: str) -> bool:
    # A chat prompt is stored as JSON, where line breaks and quotation marks are escaped.
    wanted = _text_key(prompt)
    escaped = _text_key(text.replace("\\n", " ").replace("\\t", " ").replace('\\"', '"'))
    return wanted in _text_key(text) or wanted in escaped


# -- scoring and storing -------------------------------------------------------------------


def answer_evaluator(dataset: Dataset, config: EvaluationConfig | None) -> Evaluator:
    """An evaluator for imported answers. ``None`` leaves them unmarked, for people to mark.

    Raises ``ConfigurationError`` when a metric can't score these tasks. Calls no judge yet:
    ``evaluate`` or ``evaluate_multiple`` does.
    """
    evaluator = Evaluator(config=config)
    if config is None:
        # An Evaluator wants at least one metric, and no metric can mark a checklist without a judge.
        evaluator.metrics = []
        evaluator.config.metric_names = []
    evaluator.check_dataset(dataset)
    return evaluator


def judge_calls(
    evaluator: Evaluator, dataset: Dataset, response_sets: Iterable[ModelResponseSet]
) -> list[JudgeCallPlan]:
    """The judge calls that scoring these answers takes, one plan per judge, for all models."""
    from openbench.judging import judge_plans
    from openbench.performance import ceiling_tokens

    plans: dict[str, JudgeCallPlan] = {}
    for response_set in response_sets:
        answers = response_set.response_map
        for record in dataset.records:
            answer = answers.get(record.id, "")
            if not answer.strip():
                continue  # an empty answer isn't sent to a judge
            for plan in judge_plans(
                evaluator.metrics, [record], max_response_tokens=ceiling_tokens(answer)
            ):
                known = plans.get(plan.metric)
                plans[plan.metric] = plan if known is None else replace(
                    known,
                    calls=known.calls + plan.calls,
                    prompt_tokens=known.prompt_tokens + plan.prompt_tokens,
                    completion_tokens=known.completion_tokens + plan.completion_tokens,
                )
    return list(plans.values())


def store_answers(
    manager: ExperimentManager, dataset: Dataset, response_set: ModelResponseSet, result: EvaluationResult
) -> ExperimentRecord:
    """Store one model's imported answers as a run with the origin ``manually_imported``."""
    return manager.register_external_evaluation(
        dataset, response_set, result, execution_origin="manually_imported"
    )
