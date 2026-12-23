"""Blind marking files: let people mark checklist answers without knowing which model wrote them
(v0.6.0).

1. :func:`build_review` draws tasks at random from stored runs and takes every model's answer to
   each of them. :func:`write_review` writes a folder:

   * ``tasks.jsonl``: the answers in shuffled order, with no model name, run ID, judge result,
     marks or must-pass flag;
   * ``tasks.txt``: the same answers, laid out for reading;
   * ``marks-NAME.jsonl``: a blank sheet for each person, with one line per answer;
   * ``tasks.key.json``: which model wrote which answer, and what the judge said. It stays with
     whoever runs the review.

2. :func:`load_marks` checks filled-in sheets as untrusted input. Every problem names its file
   and line.
3. :func:`build_report` joins marks, key and judge results.

Nothing here uses the network. The format is described in ``docs/checking_the_judge.md``.
"""

from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openbench.checklist import (
    DEFAULT_PASS_MARK,
    ChecklistError,
    ChecklistPoint,
    parse_checklist,
    score_checklist,
)
from openbench.exceptions import ConfigurationError, DatasetValidationError
from openbench.paired import ComparisonArm
from openbench.preferences import (
    ANNOTATOR_ID_RE,
    MAX_IMPORT_BYTES,
    PreferenceSource,
    PreferenceTaskBuilder,
    _parse_timestamp,
    _seed_int,
)
from openbench.security import validate_safe_output_path

SCHEMA_VERSION = "0.6.0"
TASK_KIND = "checklist_review_task"
KEY_KIND = "checklist_review_key"
SAMPLING_METHOD = "simple_random_tasks"
#: The two checklist metrics share one set of judge decisions. The first one present is read.
JUDGE_METRICS = ("checklist_solved", "checklist")
ANSWERS = {"yes": True, "no": False, "unsure": None}
DEFAULT_TASKS = 30
DEFAULT_REVIEWERS = ("reviewer_1", "reviewer_2")
MAX_NOTE_CHARS = 5_000

TASKS_FILE = "tasks.jsonl"
READING_FILE = "tasks.txt"
KEY_FILE = "tasks.key.json"

INSTRUCTIONS = (
    "For each point, say whether the reply does it: yes, no or unsure. Judge only the text shown. "
    "Some points describe something a good reply would not do. Answer them the same way: yes if "
    "the reply does it, no if it doesn't."
)
KEY_WARNING = (
    "This file says which model wrote each answer. Keep it away from anyone who is still marking."
)

_MARK_FIELDS = ("schema_version", "task_id", "reviewer_id", "points", "note", "timestamp")
_CURLY_QUOTES = "\u201c\u201d\u201e\u201f"


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _json_line(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _write(path: Path, text: str) -> None:
    # Bytes, so that Windows keeps "\n" and the stored SHA-256 matches everywhere.
    path.write_bytes(text.encode("utf-8"))


def _read(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")
    if path.stat().st_size > MAX_IMPORT_BYTES:
        raise ConfigurationError(f"{path} is larger than {MAX_IMPORT_BYTES} bytes")
    try:
        return path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ConfigurationError(f"{path} is not UTF-8 text. Save it again as UTF-8.") from exc


def solved_in_most(results: Iterable[bool | None]) -> bool | None:
    """Combine repetitions: solved in more than half of those that have a result.

    Exactly half counts as not solved. With no result at all, there is none.
    """
    known = [result for result in results if result is not None]
    return 2 * sum(known) > len(known) if known else None


# ---------------------------------------------------------------------------
# Create
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Answer:
    """One model's answer to one task in one repetition."""

    record_id: str
    arm_id: str
    run_id: str
    repetition_index: int
    model_name: str
    prompt: str
    text: str
    valid: bool
    #: The judge's decision per point, or None when no judge marked this answer.
    judge_found: dict[str, bool | None] | None
    judge_points: list[dict[str, Any]]


@dataclass
class ReviewSet:
    """The blind tasks and the key that belongs to them."""

    tasks: list[dict[str, Any]]
    key: dict[str, Any]

    def tasks_jsonl(self) -> str:
        return "".join(_json_line(task) for task in self.tasks)

    def reading_text(self) -> str:
        """Return the tasks laid out for reading, in the same order as ``tasks.jsonl``."""
        total = len(self.tasks)
        blocks = [
            "\n".join(
                [
                    f"{total} answers to mark. {INSTRUCTIONS}",
                    f"Answer 1 here is line 1 of your {_marks_name('NAME')} file, and so on.",
                ]
            )
        ]
        for number, task in enumerate(self.tasks, start=1):
            blocks.append(
                "\n".join(
                    [
                        "=" * 78,
                        f"ANSWER {number} of {total}    task_id {task['task_id']}",
                        "",
                        "The prompt:",
                        _quoted(task["prompt"]),
                        "",
                        "The answer:",
                        _quoted(task["answer"]),
                        "",
                        "Does the answer do this? (yes, no or unsure)",
                        *(
                            f"  {point['id']}: {' '.join(_visible(point['text']).split())}"
                            for point in task["points"]
                        ),
                    ]
                )
            )
        return "\n\n".join(blocks) + "\n"

    def blank_sheet(self, reviewer_id: str) -> str:
        """Return a marks file for one person with every mark left empty."""
        return "".join(
            _json_line(
                {
                    "schema_version": SCHEMA_VERSION,
                    "task_id": task["task_id"],
                    "reviewer_id": reviewer_id,
                    "points": {point["id"]: "" for point in task["points"]},
                    "note": "",
                }
            )
            for task in self.tasks
        )


def _visible(text: str) -> str:
    """Replace control characters, so that an answer can't rewrite the screen it is read on."""
    return "".join("\ufffd" if unicodedata.category(c) == "Cc" and c not in "\t\n" else c for c in text)


def _quoted(text: str) -> str:
    # The bar keeps an answer apart from the headings around it, whatever the answer contains.
    return "\n".join(f"  | {_visible(line)}".rstrip() for line in text.splitlines() or [""])


def _marks_name(reviewer_id: str) -> str:
    return f"marks-{reviewer_id}.jsonl"


def _point_view(point: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(point.get(name) for name in ("id", "text", "marks", "must_pass", "avoid"))


def _judge_details(evaluation: Any, record_id: str, metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the stored marks result (format of ``score_checklist``) for one answer, if any."""
    for name in JUDGE_METRICS:
        if name in metrics:
            details = metrics[name].details
        else:
            aggregate = evaluation.aggregate_results.get(name)
            unscored = aggregate.details.get("unscored_results") if aggregate is not None else None
            details = unscored.get(record_id) if isinstance(unscored, dict) else None
        if isinstance(details, dict) and isinstance(details.get("points"), list) and details["points"]:
            return details
    return None


def _judge_name(evaluation: Any) -> str | None:
    for entry in evaluation.metrics_used:
        if isinstance(entry, dict) and entry.get("name") in JUDGE_METRICS:
            judge = entry.get("judge")
            if isinstance(judge, dict) and judge.get("model_name"):
                return f"{judge.get('provider', 'unknown')}/{judge['model_name']}"
    return None


def _arm_answers(arm: ComparisonArm, pass_marks: set[float]) -> dict[str, list[_Answer]]:
    """Return ``{record_id: answers}`` for one arm, one answer per repetition that has one."""
    answers: dict[str, list[_Answer]] = {}
    for position, evaluation in enumerate(arm.evaluations):
        run = arm.run_records[position] if arm.run_records else {}
        run_id = str(run.get("run_id") or arm.arm_id)
        repetition = int((run.get("lineage") or {}).get("repetition_index") or 0) if run else position
        for item in evaluation.individual_results:
            if item.status != "evaluated" or item.model_response is None:
                continue
            details = _judge_details(evaluation, item.id, item.metrics) if item.is_valid_response else None
            points = [point for point in (details or {}).get("points", []) if isinstance(point, dict)]
            if details is not None:
                pass_marks.add(float(details.get("pass_mark", DEFAULT_PASS_MARK)))
            answers.setdefault(item.id, []).append(
                _Answer(
                    record_id=item.id,
                    arm_id=arm.arm_id,
                    run_id=run_id,
                    repetition_index=repetition,
                    model_name=evaluation.model_name,
                    prompt=item.prompt,
                    text=item.model_response,
                    valid=item.is_valid_response,
                    judge_found={p.get("id"): p.get("found") for p in points} if points else None,
                    judge_points=points,
                )
            )
    return answers


class _Checklists:
    """Find the checklist a task had when it was run.

    The dataset comes first, but only while the record still has the content that the run stored.
    Otherwise the checklist comes from the saved metadata, or from the points the judge marked.
    """

    def __init__(self, dataset_path: str | Path | None) -> None:
        self.override = dataset_path
        self.unread: dict[str, str] = {}
        self._loaded: dict[str, dict[str, Any]] = {}

    def _records(self, path: str) -> dict[str, Any]:
        if path not in self._loaded:
            from openbench.dataset import DatasetLoader

            records: dict[str, Any] = {}
            try:
                records = {record.id: record for record in DatasetLoader.load(path).records}
            except (OSError, DatasetValidationError, UnicodeDecodeError) as exc:
                if self.override is not None:
                    raise
                self.unread[path] = str(exc)
            self._loaded[path] = records
        return self._loaded[path]

    def find(self, arm: ComparisonArm, answers: Sequence[_Answer]) -> tuple[ChecklistPoint, ...]:
        from openbench.lineage import canonical_record_sha256

        run = arm.run_records[0] if arm.run_records else {}
        path = self.override or run.get("dataset_path")
        first = answers[0]
        record = self._records(str(path)).get(first.record_id) if path else None
        if record is not None and record.prompt == first.prompt and record.checklist:
            stored = ((run.get("lineage") or {}).get("record_content_sha256") or {}).get(record.id)
            if stored is None or stored == canonical_record_sha256(record.to_dict()):
                return tuple(record.checklist)
        saved = None
        for evaluation in arm.evaluations:
            for item in evaluation.individual_results:
                if item.id == first.record_id and item.metadata.get("checklist"):
                    saved = item.metadata["checklist"]
                    break
        judged = next((answer.judge_points for answer in answers if answer.judge_points), None)
        if saved is None and judged is not None:
            names = ("id", "text", "marks", "must_pass", "avoid")
            saved = [{name: point[name] for name in names if name in point} for point in judged]
        try:
            return parse_checklist(saved) if saved is not None else ()
        except ChecklistError:
            return ()


def _judged_solved(
    points: Sequence[ChecklistPoint], answer: _Answer, pass_mark: float
) -> bool | None:
    if not answer.valid:
        return False
    if answer.judge_found is None:
        return None
    return score_checklist(points, _known(points, answer.judge_found), pass_mark=pass_mark)["solved"]


def _known(points: Sequence[ChecklistPoint], found: Mapping[str, Any]) -> dict[str, bool | None]:
    """Keep the decisions for these points. Anything but true or false counts as no decision."""
    return {p.id: found.get(p.id) if isinstance(found.get(p.id), bool) else None for p in points}


def task_id(seed: int, record_id: str, arm_id: str, repetition_index: int) -> str:
    """Return the ID that stands for one answer in the blind files."""
    text = f"{seed}|{record_id}|{arm_id}|{repetition_index}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build_review(
    arms: Sequence[ComparisonArm],
    *,
    tasks: int = DEFAULT_TASKS,
    seed: int = 0,
    dataset_path: str | Path | None = None,
) -> ReviewSet:
    """Draw ``tasks`` tasks at random and return every model's answers to them, blind and shuffled.

    A task can be drawn when every model answered it with the same prompt and checklist. An empty
    answer isn't shown to people: there is nothing to mark, and it counts as not solved, as it
    does for the judge. The key lists it.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigurationError("The seed must be a whole number")
    if isinstance(tasks, bool) or not isinstance(tasks, int) or tasks < 1:
        raise ConfigurationError("The number of tasks must be a whole number of at least 1")
    if not arms:
        raise ConfigurationError("At least one run is needed")
    arm_ids = [arm.arm_id for arm in arms]
    if len(set(arm_ids)) != len(arm_ids):
        raise ConfigurationError("The same run was given twice")

    pass_marks: set[float] = set()
    by_arm = {arm.arm_id: _arm_answers(arm, pass_marks) for arm in arms}
    if len(pass_marks) > 1:
        shown = ", ".join(f"{mark:g}" for mark in sorted(pass_marks))
        raise ConfigurationError(f"The runs were judged with different pass marks: {shown}")
    pass_mark = pass_marks.pop() if pass_marks else DEFAULT_PASS_MARK

    finder = _Checklists(dataset_path)
    checklists: dict[str, tuple[ChecklistPoint, ...]] = {}
    left_out: Counter[str] = Counter()
    seen_ids = {item.id for arm in arms for ev in arm.evaluations for item in ev.individual_results}
    for record_id in sorted(seen_ids):
        reason, points = _eligible(record_id, arms, by_arm, finder)
        if reason:
            left_out[reason] += 1
        else:
            checklists[record_id] = points
    if not checklists:
        raise ConfigurationError(_nothing_to_mark(left_out, finder))

    available = sorted(checklists)
    picked = random.Random(_seed_int(f"{seed}|review_tasks")).sample(available, min(tasks, len(available)))
    shown: list[_Answer] = []
    not_shown: list[dict[str, Any]] = []
    for record_id in sorted(picked):
        for arm_id in arm_ids:
            for answer in by_arm[arm_id][record_id]:
                if answer.valid:
                    shown.append(answer)
                else:
                    not_shown.append({**_identity(answer), "reason": "empty_or_invalid_answer"})
    if not shown:
        raise ConfigurationError("Every answer to the tasks drawn is empty, so there is nothing to mark")
    # The order must depend on the answers alone, not on the order in which the runs were named.
    shown.sort(key=lambda a: (a.record_id, a.arm_id, a.repetition_index))
    random.Random(_seed_int(f"{seed}|review_order")).shuffle(shown)

    review = ReviewSet([], {})
    key_tasks = []
    for answer in shown:
        points = checklists[answer.record_id]
        tid = task_id(seed, answer.record_id, answer.arm_id, answer.repetition_index)
        review.tasks.append(
            {
                "schema_version": SCHEMA_VERSION,
                "kind": TASK_KIND,
                "task_id": tid,
                "prompt": answer.prompt,
                "answer": answer.text,
                "points": [{"id": point.id, "text": point.text} for point in points],
                "instructions": INSTRUCTIONS,
            }
        )
        found = None if answer.judge_found is None else _known(points, answer.judge_found)
        key_tasks.append(
            {
                "task_id": tid,
                **_identity(answer),
                "model_name": answer.model_name,
                "checklist": [point.to_dict() for point in points],
                "judge_found": found,
            }
        )
    if len({entry["task_id"] for entry in key_tasks}) != len(key_tasks):
        raise ConfigurationError("Two answers got the same task_id. Use another seed.")

    review.key = {
        "schema_version": SCHEMA_VERSION,
        "kind": KEY_KIND,
        "warning": KEY_WARNING,
        "seed": seed,
        "sampling": {
            "method": SAMPLING_METHOD,
            "tasks_available": len(available),
            "tasks_picked": len(picked),
            "record_ids": sorted(picked),
        },
        "tasks_jsonl_sha256": hashlib.sha256(review.tasks_jsonl().encode("utf-8")).hexdigest(),
        "models": [
            {"arm_id": arm.arm_id, **arm.model_identity, "repetitions": arm.repetitions, "is_mock_provider": arm.is_mock}
            for arm in arms
        ],
        "judge": _judge_block(arms, by_arm, checklists, pass_mark),
        "left_out": dict(sorted(left_out.items())),
        "not_shown": not_shown,
        "leak_warnings": _leak_check(review.tasks, arms),
        "tasks": key_tasks,
    }
    return review


def _identity(answer: _Answer) -> dict[str, Any]:
    return {
        "record_id": answer.record_id,
        "arm_id": answer.arm_id,
        "run_id": answer.run_id,
        "repetition_index": answer.repetition_index,
    }


def _eligible(
    record_id: str,
    arms: Sequence[ComparisonArm],
    by_arm: Mapping[str, Mapping[str, list[_Answer]]],
    finder: _Checklists,
) -> tuple[str | None, tuple[ChecklistPoint, ...]]:
    """Return why a task can't be drawn (or None) and its checklist."""
    answers = [by_arm[arm.arm_id].get(record_id, []) for arm in arms]
    if not all(answers):
        return "no_answer_from_every_model", ()
    if len({answer.prompt for group in answers for answer in group}) > 1:
        return "prompt_differs", ()
    found = [finder.find(arm, group) for arm, group in zip(arms, answers, strict=True)]
    if not all(found):
        return "no_checklist", ()
    views = {tuple(_point_view(point.to_dict()) for point in points) for points in found}
    judged = {
        tuple(_point_view(point) for point in answer.judge_points)
        for group in answers
        for answer in group
        if answer.judge_points
    }
    if len(views | judged) > 1:
        return "checklist_differs", ()
    return None, found[0]


def _nothing_to_mark(left_out: Counter[str], finder: _Checklists) -> str:
    reasons = {
        "no_answer_from_every_model": "not answered by every model",
        "prompt_differs": "asked with different prompts",
        "no_checklist": "no checklist found",
        "checklist_differs": "different checklists",
    }
    counts = ", ".join(f"{reasons[name]}: {count}" for name, count in sorted(left_out.items()))
    message = f"No task can be marked ({counts or 'the runs hold no tasks'})."
    if left_out["no_checklist"]:
        message += " The checklists are read from the dataset of the run."
        if finder.unread:
            message += f" It couldn't be read: {'; '.join(finder.unread.values())}."
        message += " If it has moved, name it with --dataset."
    return message


def _judge_block(
    arms: Sequence[ComparisonArm],
    by_arm: Mapping[str, Mapping[str, list[_Answer]]],
    checklists: Mapping[str, tuple[ChecklistPoint, ...]],
    pass_mark: float,
) -> dict[str, Any] | None:
    """Return the judge's result for every task that could have been drawn, not only the drawn ones."""
    judged = any(
        answer.judge_found is not None
        for groups in by_arm.values()
        for record_id, group in groups.items()
        if record_id in checklists
        for answer in group
    )
    if not judged:
        return None
    return {
        "judges": {arm.arm_id: _judge_name(arm.evaluations[0]) for arm in arms},
        "pass_mark": pass_mark,
        "solved": {
            arm.arm_id: {
                record_id: solved_in_most(
                    _judged_solved(points, answer, pass_mark) for answer in by_arm[arm.arm_id][record_id]
                )
                for record_id, points in sorted(checklists.items())
            }
            for arm in arms
        },
    }


def _leak_check(tasks: Sequence[Mapping[str, Any]], arms: Sequence[ComparisonArm]) -> list[dict[str, Any]]:
    """List the answers whose text names a model, a provider or a run. The text isn't changed."""
    sources = []
    for arm in arms:
        ids = {arm.arm_id, *(str(run["run_id"]) for run in arm.run_records if run.get("run_id"))}
        identity = arm.model_identity
        sources += [
            PreferenceSource(
                source_id, identity["model_name"], identity["model_version"], identity["model_provider"], {}
            )
            for source_id in sorted(ids)
        ]
    texts = [
        {
            "task_id": task["task_id"],
            "prompt": task["prompt"],
            "response_1": task["answer"],
            "reference": " ".join(point["text"] for point in task["points"]),
        }
        for task in tasks
    ]
    lines = {task["task_id"]: number for number, task in enumerate(tasks, start=1)}
    hits = {
        warning["string_sha256"]: warning["task_ids"]
        for source in sources
        for warning in PreferenceTaskBuilder()._leakage_audit(texts, source, source)  # noqa: SLF001
    }
    return [
        {
            "code": "possible_identity_leak",
            "message": "A model, provider or run is named in the text of these answers.",
            "string_sha256": digest,
            "lines": sorted(lines[tid] for tid in task_ids),
        }
        for digest, task_ids in sorted(hits.items())
    ]


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------


def check_reviewers(reviewers: Sequence[str]) -> list[str]:
    """Return the reviewer names, or raise when one can't be used in a file name or twice."""
    seen: dict[str, str] = {}
    for name in reviewers:
        problem = _reviewer_problem(name)
        if problem:
            raise ConfigurationError(problem)
        if name.lower() in seen:
            raise ConfigurationError(f"Reviewer '{name}' is given twice (upper and lower case count as the same)")
        seen[name.lower()] = name
    if not seen:
        raise ConfigurationError("At least one reviewer is needed")
    return list(seen.values())


def _reviewer_problem(value: Any) -> str | None:
    if isinstance(value, str) and "@" in value:
        return "reviewer_id must not be an email address. Use a short name such as 'lc'."
    if not isinstance(value, str) or not ANNOTATOR_ID_RE.fullmatch(value):
        return f"reviewer_id must be 1 to 64 letters, digits, dots, hyphens or underscores, got {_shown(value)}"
    return None


def _has_marks(path: Path) -> bool:
    """True when a marks file holds anything a person typed, or can't be read."""
    try:
        for line in _read(path).split("\n"):
            if line.strip():
                row = json.loads(line)
                if any(row["points"].values()) or row.get("note"):
                    return True
    except (ConfigurationError, ValueError, KeyError, TypeError, AttributeError):
        return True
    return False


def write_review(
    review: ReviewSet,
    output_dir: str | Path,
    *,
    reviewers: Sequence[str] = DEFAULT_REVIEWERS,
    key_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write the review folder and return the paths.

    ``overwrite`` replaces the files made here, but never a marks file that has marks in it, nor
    the tasks that such a file belongs to.
    """
    names = check_reviewers(reviewers)
    folder = validate_safe_output_path(output_dir)
    key_file = validate_safe_output_path(key_path) if key_path else folder / KEY_FILE
    sheets = {folder / _marks_name(name): review.blank_sheet(name) for name in names}
    files = {folder / TASKS_FILE: review.tasks_jsonl(), folder / READING_FILE: review.reading_text(), **sheets}
    if key_file.resolve() in {path.resolve() for path in files}:
        raise ConfigurationError(f"The key needs a file of its own, not {key_file}")

    existing = [str(path) for path in (*files, key_file) if path.exists()]
    if existing and not overwrite:
        raise ConfigurationError(f"These files already exist: {', '.join(existing)}. Use --overwrite to replace them.")
    marked = [path for path in find_marks(folder) if _has_marks(path)]
    in_the_way = [str(path) for path in marked if path in sheets]
    if in_the_way:
        raise ConfigurationError(f"Marks are never overwritten. Move these files first: {', '.join(in_the_way)}")
    tasks_file = folder / TASKS_FILE
    if marked and tasks_file.exists() and tasks_file.read_bytes() != files[tasks_file].encode("utf-8"):
        raise ConfigurationError(
            f"{', '.join(str(path) for path in marked)} has marks for the tasks that are in {folder} now. "
            "Use another folder for new tasks."
        )

    folder.mkdir(parents=True, exist_ok=True)
    key_file.parent.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        _write(path, text)
    _write(key_file, json.dumps(review.key, indent=2, ensure_ascii=False) + "\n")
    return {
        "tasks": str(tasks_file),
        "reading": str(folder / READING_FILE),
        "marks": [str(path) for path in sheets],
        "key": str(key_file),
    }


def find_marks(folder: str | Path) -> list[Path]:
    """Return the marks files in a review folder, sorted by name."""
    return sorted(Path(folder).glob(_marks_name("*")), key=lambda path: path.name)


# ---------------------------------------------------------------------------
# Read the tasks and the key
# ---------------------------------------------------------------------------


def load_task_points(path: str | Path) -> dict[str, tuple[str, ...]]:
    """Read ``tasks.jsonl`` and return ``{task_id: point IDs}``, which is all that a check needs.

    A person can check their own marks with it, without the key.
    """
    target = Path(path)
    points: dict[str, tuple[str, ...]] = {}
    for number, line in enumerate(_read(target).split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if row["kind"] != TASK_KIND or row["schema_version"] != SCHEMA_VERSION:
                raise ValueError("not a checklist review task")
            tid, ids = row["task_id"], tuple(point["id"] for point in row["points"])
            if not isinstance(tid, str) or not ids or tid in points:
                raise ValueError("bad or repeated task_id")
        except (ValueError, KeyError, TypeError) as exc:
            raise ConfigurationError(
                f"{target}, line {number}: not a task written by 'openbench review create'. "
                "Marks go in the marks file; this file stays as it is."
            ) from exc
        points[tid] = ids
    if not points:
        raise ConfigurationError(f"{target} holds no tasks")
    return points


def load_key(path: str | Path) -> dict[str, Any]:
    """Read ``tasks.key.json`` and check the parts that a report relies on."""
    target = Path(path)
    try:
        key = json.loads(_read(target))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"{target}, line {exc.lineno}: not valid JSON ({exc.msg})") from exc
    if not isinstance(key, dict) or key.get("kind") != KEY_KIND:
        raise ConfigurationError(f"{target} is not a key written by 'openbench review create'")
    if key.get("schema_version") != SCHEMA_VERSION:
        raise ConfigurationError(f"{target}: schema_version {_shown(key.get('schema_version'))} isn't supported")
    try:
        arms = {model["arm_id"]: model["model_name"] for model in key["models"]}
        if not arms or not isinstance(key["sampling"]["record_ids"], list):
            raise ValueError("no models or tasks")
        seen = set()
        for entry in key["tasks"]:
            parse_checklist(entry["checklist"])
            if entry["arm_id"] not in arms or not isinstance(entry["record_id"], str) or entry["task_id"] in seen:
                raise ValueError(f"task {_shown(entry['task_id'])}")
            seen.add(entry["task_id"])
        judge = key["judge"]
        if judge is not None and set(judge["solved"]) != set(arms):
            raise ValueError("judge results for other models")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ConfigurationError(f"{target} is damaged: {type(exc).__name__}: {exc}") from exc
    return key


def key_points(key: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Return ``{task_id: point IDs}`` from a key."""
    return {entry["task_id"]: tuple(point["id"] for point in entry["checklist"]) for entry in key["tasks"]}


# ---------------------------------------------------------------------------
# Check the marks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReviewMark:
    """One person's marks for one answer. ``unmarked`` lists the points left empty."""

    task_id: str
    reviewer_id: str
    points: dict[str, bool | None]
    unmarked: tuple[str, ...] = ()
    note: str | None = None
    timestamp: str | None = None
    file: str = ""
    line: int = 0


@dataclass
class MarksReport:
    """What :func:`load_marks` found."""

    marks: list[ReviewMark] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    lines_read: int = 0
    answers: int = 0

    @property
    def valid(self) -> bool:
        return not self.errors

    def reviewers(self) -> dict[str, dict[str, int]]:
        """Return how far each person got."""
        out: dict[str, dict[str, int]] = {}
        for mark in self.marks:
            row = out.setdefault(
                mark.reviewer_id, {"answers_marked": 0, "yes": 0, "no": 0, "unsure": 0, "points_left_empty": 0}
            )
            row["answers_marked"] += 1
            row["points_left_empty"] += len(mark.unmarked)
            for value in mark.points.values():
                row["unsure" if value is None else "yes" if value else "no"] += 1
        return dict(sorted(out.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "valid": self.valid,
            "lines_read": self.lines_read,
            "answers_to_mark": self.answers,
            "reviewers": self.reviewers(),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


class _RepeatedName(ValueError):
    """A JSON object that uses one name twice. ``json`` would silently keep the last."""


def _no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    counts = Counter(name for name, _ in pairs)
    repeated = sorted(name for name, count in counts.items() if count > 1)
    if repeated:
        raise _RepeatedName(f"{', '.join(map(_shown, repeated))} is there twice")
    return dict(pairs)


def _json_problem(line: str, exc: json.JSONDecodeError) -> str:
    message = f"not valid JSON at character {exc.colno} ({exc.msg})."
    if any(quote in line for quote in _CURLY_QUOTES):
        return f'{message} The line has curly quotes. Use straight ones, as in "yes".'
    return f'{message} Each mark needs straight quotes and a comma after it, as in "refund": "yes",'


def load_marks(paths: Sequence[str | Path], expected: Mapping[str, Sequence[str]]) -> MarksReport:
    """Read marks files and check them against ``{task_id: point IDs}``.

    A line with every mark empty hasn't been marked yet. It isn't an error, and neither is a
    point left empty on a line that has other marks: both are counted and reported.
    """
    report = MarksReport(answers=len(expected))
    first_line: dict[tuple[str, str], str] = {}
    for path in dict.fromkeys(Path(p) for p in paths):
        rows = _read(path).split("\n")
        not_started: list[int] = []
        names: dict[str, int] = {}
        for number, line in enumerate(rows, start=1):
            if not line.strip():
                continue
            report.lines_read += 1

            def problem(code: str, message: str, *, _line: int = number, _file: str = path.name) -> None:
                report.errors.append({"file": _file, "line": _line, "code": code, "message": message})

            try:
                raw = json.loads(line, object_pairs_hook=_no_repeats)
            except _RepeatedName as exc:
                problem("repeated_name", str(exc))
                continue
            except json.JSONDecodeError as exc:
                problem("invalid_json", _json_problem(line, exc))
                continue
            except RecursionError:
                problem("invalid_json", "nested too deeply")
                continue
            mark = _parse_mark(raw, expected, problem, path.name, number)
            if mark is None:
                continue
            names.setdefault(mark.reviewer_id, number)
            pair = (mark.task_id, mark.reviewer_id)
            here = f"{path.name}, line {number}"
            if pair in first_line:
                problem(
                    "duplicate_marks",
                    f"'{mark.reviewer_id}' already has a line for task_id {mark.task_id} ({first_line[pair]}). "
                    "Keep one of them.",
                )
                continue
            first_line[pair] = here
            if not mark.points:
                not_started.append(number)
                continue
            report.marks.append(mark)
            if mark.unmarked:
                report.warnings.append(
                    {
                        "file": path.name,
                        "line": number,
                        "code": "points_left_empty",
                        "message": f"no mark for {', '.join(mark.unmarked)}",
                    }
                )
        _file_warnings(report, path, names, not_started)

    spelled: dict[str, set[str]] = {}
    for _, reviewer in first_line:
        spelled.setdefault(reviewer.lower(), set()).add(reviewer)
    for variants in spelled.values():
        if len(variants) > 1:
            report.warnings.append(
                {
                    "code": "similar_reviewers",
                    "message": f"{' and '.join(sorted(variants))} count as different people. Is it one person?",
                }
            )
    return report


def _file_warnings(report: MarksReport, path: Path, names: Mapping[str, int], not_started: list[int]) -> None:
    def warn(line: int, code: str, message: str) -> None:
        report.warnings.append({"file": path.name, "line": line, "code": code, "message": message})

    if not_started:
        count = len(not_started)
        warn(not_started[0], "not_marked_yet", f"{count} answer(s) not marked yet, the first on this line")
    if path.name.startswith("marks-") and path.suffix == ".jsonl":
        owner = path.name[len("marks-") : -len(".jsonl")]
        for name, line in names.items():
            if name != owner:
                warn(line, "other_reviewer", f"reviewer_id is '{name}', but the file is named for '{owner}'")


def _parse_mark(
    raw: Any, expected: Mapping[str, Sequence[str]], problem: Callable[[str, str], None], file: str, line: int
) -> ReviewMark | None:
    """Check one line. Every problem is reported, not only the first."""
    if not isinstance(raw, dict):
        problem("not_an_object", "the line must be one JSON object, from { to }")
        return None
    problems = 0

    def bad(code: str, message: str) -> None:
        nonlocal problems
        problems += 1
        problem(code, message)

    unknown = sorted(str(name) for name in raw if name not in _MARK_FIELDS)
    if unknown:
        bad("unknown_fields", f"unknown field(s) {_shown(', '.join(unknown))}; allowed: {', '.join(_MARK_FIELDS)}")
    if raw.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        bad("schema_version", f"schema_version must be '{SCHEMA_VERSION}', got {_shown(raw['schema_version'])}")
    reviewer = raw.get("reviewer_id")
    if reviewer in (None, ""):
        bad("missing_reviewer_id", "reviewer_id is missing")
    elif _reviewer_problem(reviewer):
        bad("invalid_reviewer_id", str(_reviewer_problem(reviewer)))
    tid = raw.get("task_id")
    if not isinstance(tid, str) or tid not in expected:
        bad("unknown_task_id", f"task_id {_shown(tid)} is not one of the tasks. Copy it from {TASKS_FILE}.")
        tid = None
    note = raw.get("note")
    if note is not None and not isinstance(note, str):
        bad("invalid_note", "note must be text")
    elif note is not None and len(note) > MAX_NOTE_CHARS:
        bad("invalid_note", f"note has {len(note)} characters; the limit is {MAX_NOTE_CHARS}")
    timestamp = raw.get("timestamp")
    if timestamp not in (None, ""):
        try:
            _parse_timestamp(timestamp)
        except (ValueError, AttributeError, TypeError):
            bad("invalid_timestamp", "timestamp must look like 2026-12-24T10:00:00Z")

    given = raw.get("points")
    marks: dict[str, bool | None] = {}
    if not isinstance(given, dict):
        bad("invalid_points", 'points must be an object such as {"refund": "yes"}')
        given = {}
    for point_id, value in given.items():
        if tid is not None and point_id not in expected[tid]:
            bad("unknown_point", f"{_shown(point_id)} is not a point of this answer. Its points: {', '.join(expected[tid])}")
            continue
        word = value.strip().lower() if isinstance(value, str) else value
        if word is None or word == "":
            continue
        if not isinstance(word, str) or word not in ANSWERS:
            bad("invalid_mark", f"the mark for '{point_id}' must be \"yes\", \"no\" or \"unsure\", got {_shown(value)}")
            continue
        marks[point_id] = ANSWERS[word]
    if problems or tid is None:
        return None
    return ReviewMark(
        task_id=tid,
        reviewer_id=reviewer,
        points={point_id: marks[point_id] for point_id in expected[tid] if point_id in marks},
        unmarked=tuple(point_id for point_id in expected[tid] if point_id not in marks),
        note=note.strip() or None if note else None,
        timestamp=timestamp or None,
        file=file,
        line=line,
    )
