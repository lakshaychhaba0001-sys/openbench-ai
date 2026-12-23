"""Read finished answers that OpenBench didn't make, and store them as runs (v0.6.0).

:func:`read_answers` reads a CSV, a JSONL or a Promptfoo output file and matches its answers to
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
from openbench.preferences import MAX_IMPORT_BYTES

if TYPE_CHECKING:
    from openbench.dataset import Dataset
    from openbench.experiments import ExperimentManager, ExperimentRecord
    from openbench.metrics.base import JudgeCallPlan

FORMATS = ("csv", "jsonl", "promptfoo")
#: The version of Promptfoo's JSON output that is read (``results.version`` in the file).
PROMPTFOO_OUTPUT_VERSION = 3

MAX_ANSWER_CHARS = 1_000_000
MAX_MODELS = 50
MAX_MODEL_NAME_CHARS = 200
UNSPECIFIED = "unspecified"

#: Columns that are looked for when none is named. Two of one kind in a file are refused.
ID_FIELDS = ("task_id", "id")
MODEL_FIELDS = ("model", "model_name")
ANSWER_FIELDS = ("answer", "response", "output")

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
    #: What was left out or looks odd, in words.
    notes: list[str] = field(default_factory=list)


def _shown(value: Any, limit: int = 60) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _listed(values: Iterable[str]) -> str:
    unique = list(dict.fromkeys(values))
    more = f" and {len(unique) - _MAX_SHOWN} more" if len(unique) > _MAX_SHOWN else ""
    return ", ".join(unique[:_MAX_SHOWN]) + more


def _squeezed(text: str) -> str:
    return " ".join(text.split())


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
    with path.open("rb") as handle:
        data = handle.read(MAX_IMPORT_BYTES + 1)
    if len(data) > MAX_IMPORT_BYTES:
        raise ResponseValidationError(f"{path} is larger than {MAX_IMPORT_BYTES // (1024 * 1024)} MB")
    if not data.strip():
        raise ResponseValidationError(f"{path} is empty")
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


def _parse_json(text: str) -> Any:
    """``json.loads`` that turns every way of failing into a ``ValueError``."""
    try:
        return json.loads(text)
    except RecursionError:
        raise ValueError("nested too deeply") from None


def _json_lines(text: str, problems: _Problems) -> Iterator[tuple[str, dict[str, Any]]]:
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        where = f"line {number}"
        try:
            row = _parse_json(line)
        except ValueError as exc:
            problems.add(where, f"not valid JSON ({getattr(exc, 'msg', exc)})")
            continue
        if not isinstance(row, dict):
            problems.add(where, "must be a JSON object")
            continue
        yield where, row


def _delimiter(text: str, id_field: str | None) -> str:
    """The mark between the cells: the one with which the header has the column of task IDs."""
    header = io.StringIO(text.lstrip("\r\n"), newline="").readline().rstrip("\r\n")
    for mark in ",;\t":
        cells = [cell.strip() for cell in next(csv.reader([header], delimiter=mark), [])]
        if id_field in cells if id_field is not None else any(_field_key(cell) in ID_FIELDS for cell in cells):
            return mark
    return ","


def _csv_rows(text: str, path: Path, id_field: str | None) -> tuple[list[str], list[tuple[str, dict[str, Any]]]]:
    """Return the header and the rows. Commas, semicolons and tabs are told apart by the header."""
    rows: list[tuple[str, dict[str, Any]]] = []
    problems = _Problems(path)
    # The csv module has one limit for the whole program, so it is put back afterwards.
    old_limit = csv.field_size_limit(MAX_ANSWER_CHARS)
    try:
        header: list[str] = []
        start = 1
        try:
            delimiter = _delimiter(text, id_field)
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
        found = [name for name in names if name == given]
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


def _table_rows(
    path: Path,
    text: str,
    fmt: str,
    known: dict[str, str],
    problems: _Problems,
    *,
    id_field: str | None,
    model_field: str | None,
    answer_field: str | None,
    model_name: str | None,
) -> list[_Row]:
    if fmt == "csv":
        names, table = _csv_rows(text, path, id_field)
    else:
        table = list(_json_lines(text, problems))
        problems.raise_if_any()
        names = list(dict.fromkeys(name for _, row in table for name in row))
    if not table:
        raise ResponseValidationError(f"{path.name} has no answers in it")

    id_name = _pick_field(names, id_field, ID_FIELDS, "--id-field", "the task's ID", path)
    answer_name = _pick_field(names, answer_field, ANSWER_FIELDS, "--answer-field", "the answer", path)
    model_column = None
    if model_name is None:
        model_column = _pick_field(names, model_field, MODEL_FIELDS, "--model-field", "the model's name", path)
    for found, what, option, defaults in (
        (id_name, "the task's ID", "--id-field", ID_FIELDS),
        (answer_name, "the answer", "--answer-field", ANSWER_FIELDS),
        (model_name or model_column, "the model's name", "--model-field, or give the name with --model-name",
         MODEL_FIELDS),
    ):
        if found is None:
            raise ResponseValidationError(
                f"{path.name} has no column with {what} ({' or '.join(defaults)}). Name it with {option}. "
                f"The file has: {_listed(map(_shown, names))}"
            )

    assert id_name is not None and answer_name is not None
    rows = []
    for where, row in table:
        raw_id = row.get(id_name)
        if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)) or not str(raw_id).strip():
            problems.add(where, f"{_shown(id_name)} is missing or empty")
            continue
        model = model_name if model_name is not None else row.get(str(model_column))
        problem = _model_problem(model)
        if problem:
            problems.add(where, problem)
            continue
        value = row.get(answer_name)
        # An empty cell can't tell "the model said nothing" from "there is no answer". JSON can.
        answer = None if value is None or (fmt == "csv" and not value.strip()) else _as_text(value)
        task_id = str(raw_id).strip()
        prompt = row.get("prompt")
        rows.append(
            _Row(
                where=where,
                model=str(model).strip(),
                text=answer,
                task_id=task_id if task_id in known else None,
                named=_shown(task_id),
                prompts=(prompt,) if isinstance(prompt, str) and prompt.strip() else (),
            )
        )
    return rows


# -- Promptfoo -----------------------------------------------------------------------------


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _promptfoo_table(path: Path, text: str, problems: _Problems) -> list[tuple[str, dict[str, Any]]]:
    """The result rows of a JSON export (one object) or a JSONL export (one row per line)."""
    try:
        whole = _parse_json(text)
    except ValueError as exc:
        # A JSONL export fails here on its second line. A broken JSON export fails elsewhere too.
        first = text.lstrip().split("\n", 1)[0]
        try:
            is_jsonl = isinstance(_parse_json(first), dict)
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
    matches = {by_prompt[_squeezed(text)] for text in texts if isinstance(text, str) and _squeezed(text) in by_prompt}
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
    by_prompt: dict[str, str | None] = {}
    for known_id, known_prompt in known.items():
        key = _squeezed(known_prompt)
        by_prompt[key] = None if key in by_prompt else known_id  # two tasks with one prompt: unclear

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
    model_field: str | None = None,
    answer_field: str | None = None,
    model_name: str | None = None,
    prompt_label: str | None = None,
) -> ImportedAnswers:
    """Read a file of finished answers to the tasks in ``dataset``.

    ``id_field``, ``model_field`` and ``answer_field`` name the columns when they aren't the usual
    ones. ``model_name`` names the model when the file has the answers of one. ``prompt_label``
    picks one prompt of a Promptfoo file. Raises :class:`ResponseValidationError` with the file
    and the line, and never returns a part of a file that has errors.
    """
    if fmt not in FORMATS:
        raise ConfigurationError(f"Unsupported format {_shown(fmt)}. Use one of: {', '.join(FORMATS)}")
    if fmt == "promptfoo" and (model_field or answer_field):
        raise ConfigurationError("A Promptfoo file has fixed fields: --model-field and --answer-field don't apply")
    if fmt != "promptfoo" and prompt_label is not None:
        raise ConfigurationError("--prompt only applies to a Promptfoo file")
    if model_name is not None:
        if model_field is not None:
            raise ConfigurationError("Give --model-field or --model-name, not both")
        problem = _model_problem(model_name)
        if problem:
            raise ConfigurationError(problem)

    target = Path(path)
    data = _read_bytes(target)
    text = _decode(data, target)
    known = {record.id: record.prompt for record in dataset.records}
    problems = _Problems(target)
    if fmt == "promptfoo":
        rows = _promptfoo_rows(
            target, text, known, problems, id_field=id_field, model_name=model_name, prompt_label=prompt_label
        )
    else:
        rows = _table_rows(
            target, text, fmt, known, problems,
            id_field=id_field, model_field=model_field, answer_field=answer_field, model_name=model_name,
        )

    models: dict[str, dict[str, _Row]] = {}
    for row in rows:
        problem = _text_problem(row.text) if row.text is not None else None
        if problem:
            problems.add(row.where, problem)
        if row.task_id is None:
            continue
        answers = models.setdefault(row.model, {})
        earlier = answers.setdefault(row.task_id, row)
        # One mistake in a Promptfoo set-up doubles every task, so the first one says it all.
        if earlier is not row and not (fmt == "promptfoo" and problems.found):
            problems.add(row.where, _twice(row, earlier, fmt, named=model_name is not None))
    problems.raise_if_any()

    strangers = [row for row in rows if row.task_id is None]
    if not models:
        raise ResponseValidationError(
            f"None of the {len(rows)} answers in {target.name} belongs to one of your tasks. "
            f"The file has {_listed(row.named for row in strangers)}. The tasks are {_listed(map(_shown, known))}."
            + (" Put the task's ID in a variable called task_id, or name yours with --id-field."
               if fmt == "promptfoo" else "")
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
        notes=_notes(rows, models, known, fmt),
    )


def _twice(row: _Row, earlier: _Row, fmt: str, *, named: bool) -> str:
    message = f"a second answer from {_shown(row.model)} to task {_shown(row.task_id)} (the first is at {earlier.where})"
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


def _notes(rows: list[_Row], models: dict[str, dict[str, _Row]], known: dict[str, str], fmt: str) -> list[str]:
    notes = []
    strangers = [row for row in rows if row.task_id is None]
    if strangers:
        notes.append(
            f"{len(strangers)} answer(s) belong to none of your tasks and were left out: "
            f"{_listed(row.named for row in strangers)}"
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
    wanted = _squeezed(prompt)
    escaped = _squeezed(text.replace("\\n", " ").replace("\\t", " ").replace('\\"', '"'))
    return wanted in _squeezed(text) or wanted in escaped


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
