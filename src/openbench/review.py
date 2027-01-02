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
import re
import secrets
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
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
from openbench.filewrite import is_link, write_bytes
from openbench.jsonread import MAX_IMPORT_BYTES, read_json
from openbench.judge_check import (
    SIMPLE_RANDOM_TASKS,
    PointMark,
    corrected_rates,
    judge_check,
    recommended_marked_tasks,
)
from openbench.paired import ComparisonArm
from openbench.preferences import (
    ANNOTATOR_ID_RE,
    PreferenceSource,
    PreferenceTaskBuilder,
    _seed_int,
)
from openbench.reporting import escape_markdown_cell
from openbench.security import validate_safe_output_path
from openbench.terminal import without_controls as _visible
from openbench.verdict import _never_answered, no_answer_text

SCHEMA_VERSION = "0.6.0"
TASK_KIND = "checklist_review_task"
KEY_KIND = "checklist_review_key"
#: The two checklist metrics share one set of judge decisions. The first one present is read.
JUDGE_METRICS = ("checklist_solved", "checklist")
ANSWERS = {"yes": True, "y": True, "no": False, "n": False, "unsure": None, "u": None}
MAX_NOTE_CHARS = 5_000

TASKS_FILE = "tasks.jsonl"
READING_FILE = "tasks.txt"
KEY_FILE = "tasks.key.json"
REPORT_FILES = ("report.md", "report.json")

INSTRUCTIONS = (
    "For each point, say whether the reply does it: yes, no or unsure. Judge only the text shown. "
    "Some points describe something a good reply would not do. Answer them the same way: yes if "
    "the reply does it, no if it doesn't."
)
KEY_WARNING = (
    "This file says which model wrote each answer. Keep it away from anyone who is still marking."
)

_MARK_FIELDS = ("schema_version", "task_id", "reviewer_id", "points", "note", "timestamp")
_TIMESTAMP = re.compile(r"(\d{4}-\d\d-\d\d(?:[T ]\d\d:\d\d(?::\d\d)?)?)(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?")
_CURLY_QUOTES = "\u201c\u201d\u201e\u201f"


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _json_line(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _write(path: Path, text: str) -> None:
    # Bytes, so that Windows keeps "\n" and the stored SHA-256 matches everywhere.
    write_bytes(path, text.encode("utf-8"))


def _refuse_links(paths: Iterable[Path]) -> None:
    """People send each other review folders, and a link in one can lead anywhere."""
    for path in paths:
        if is_link(path):
            raise ConfigurationError(
                f"{path} is a link to another place, so nothing is written there. Remove the link, or choose another folder."
            )


def _read(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")
    if path.stat().st_size > MAX_IMPORT_BYTES:
        raise ConfigurationError(f"{path} is larger than {MAX_IMPORT_BYTES} bytes")
    try:
        return path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ConfigurationError(f"{path} is not UTF-8 text. Save it again as UTF-8.") from exc


#: What people found of a model's answer to a task that they left open for at least one model.
SOLVED, NOT_SOLVED, OPEN = "solved", "not_solved", "open"


def solved_in_most(results: Iterable[bool | None]) -> bool | None:
    """Combine repetitions: solved in more than half of those that have a result.

    Exactly half counts as not solved. With no result at all, there is none.
    """
    known = [result for result in results if result is not None]
    return 2 * sum(known) > len(known) if known else None


# ---------------------------------------------------------------------------
# Create
# ---------------------------------------------------------------------------


#: Some models answered the task and others have no answer, for example after a failed request.
NO_ANSWER = "no_answer_from_every_model"
#: Why people aren't shown an answer that counts as solved: a refusal where the task says that refusing is right.
RIGHT_REFUSAL = "refusal_is_right"
#: Why a task can't be drawn, in words.
LEFT_OUT_REASONS = {
    NO_ANSWER: "not answered by every model",
    "no_answer_from_any_model": "not answered by any model",
    "not_in_every_run": "not in every run",
    "prompt_differs": "asked with different prompts",
    "no_checklist": "no checklist found",
    "checklist_differs": "different checklists",
}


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
    #: Refused, and the task says that this is right (v0.6.1). Nobody has to mark it.
    right_refusal: bool = False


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
                    "Mark them one at a time with 'openbench review mark', or fill in your file by hand. "
                    f"Answer 1 here is line 1 of {_marks_name('NAME')}, and so on.",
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

    def sheet(self, reviewer_id: str, marks: Mapping[str, Mapping[str, Any]] | None = None) -> str:
        """Return a marks file for one person, blank but for ``{task_id: fields of the row}``."""
        rows = []
        for task in self.tasks:
            row, old = blank_row(task, reviewer_id), (marks or {}).get(task["task_id"], {})
            rows.append({**row, **old, "points": {**row["points"], **old.get("points", {})}})
        return "".join(map(_json_line, rows))


def blank_row(task: Mapping[str, Any], reviewer_id: str) -> dict[str, Any]:
    """Return the line of a marks file for one answer, with every mark left empty."""
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": task["task_id"],
        "reviewer_id": reviewer_id,
        "points": {point["id"]: "" for point in task["points"]},
        "note": "",
    }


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
                    judge_found={str(p.get("id")): p.get("found") for p in points} if points else None,
                    judge_points=points,
                    right_refusal=item.right_refusal,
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
        self.changed: set[str] = set()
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

    def find(
        self, arm: ComparisonArm, record_id: str, prompt: str, answers: Sequence[_Answer]
    ) -> tuple[ChecklistPoint, ...]:
        from openbench.lineage import canonical_record_sha256

        run = arm.run_records[0] if arm.run_records else {}
        path = self.override or run.get("dataset_path")
        record = self._records(str(path)).get(record_id) if path else None
        if record is not None:
            stored = ((run.get("lineage") or {}).get("record_content_sha256") or {}).get(record.id)
            same = stored is None or stored == canonical_record_sha256(record.to_dict())
            if not same or record.prompt != prompt:
                self.changed.add(record.id)
            elif record.checklist:
                return tuple(record.checklist)
        saved = None
        for evaluation in arm.evaluations:
            for item in evaluation.individual_results:
                if item.id == record_id and item.metadata.get("checklist"):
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
    if answer.right_refusal:
        return True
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
    tasks: int | None = None,
    seed: int | None = None,
    dataset_path: str | Path | None = None,
) -> ReviewSet:
    """Draw ``tasks`` tasks at random and return every model's answers to them, blind and shuffled.

    A task can be drawn when every model answered it with the same prompt and checklist. An empty
    answer isn't shown to people: there is nothing to mark, and it counts as not solved, as it
    does for the judge. The key lists it.

    Without ``tasks``, :func:`openbench.judge_check.recommended_marked_tasks` gives the number,
    from how many can be drawn. Without a ``seed`` a secret one is drawn. It is stored in the key only. With it, someone who
    marks could work out which answers stood next to each other before the shuffle.

    A task for which some model has no answer isn't drawn. The key says under ``left_out`` which
    models lack how many answers. If only a part of the tasks is drawn, the same share of these tasks
    goes with it, rounded up, so that a verdict can count the missing answers as open. If no judge marked
    the runs, and two models or more did answer such a task, people get those answers to mark too: a third
    model with failed requests then doesn't stop the comparison of the other two.
    """
    if seed is None:
        seed = secrets.randbits(64)  # too many to try one by one
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigurationError("The seed must be a whole number")
    if tasks is not None and (isinstance(tasks, bool) or not isinstance(tasks, int) or tasks < 1):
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
    prompts = {arm.arm_id: {item.id: item.prompt for ev in arm.evaluations for item in ev.individual_results} for arm in arms}
    never_answered = _never_answered(arms)
    unanswered: dict[str, list[str]] = {}
    partly: dict[str, tuple[ChecklistPoint, ...]] = {}
    for record_id in sorted(set().union(*prompts.values())):
        if record_id in never_answered:
            left_out["no_answer_from_any_model"] += 1
            continue
        reason, points = _eligible(record_id, arms, by_arm, prompts, finder)
        if reason == NO_ANSWER:
            unanswered[record_id] = [arm_id for arm_id in arm_ids if record_id not in by_arm[arm_id]]
            partly[record_id] = points
        if reason:
            left_out[reason] += 1
        else:
            checklists[record_id] = points
    if not checklists:
        message = _nothing_to_mark(left_out, finder)
        if unanswered:
            named = _labels({"models": [{"arm_id": arm.arm_id, **arm.model_identity} for arm in arms]})
            message += f" {no_answer_text(_count_by_model(unanswered, named), sum(left_out.values()))}."
            message += _who_to_leave_out(unanswered, arm_ids, named)
        raise ConfigurationError(message)

    judge = _judge_block(arms, by_arm, checklists, pass_mark)
    available = sorted(checklists)
    if tasks is None:
        tasks = recommended_marked_tasks(len(available))
    picked = random.Random(_seed_int(f"{seed}|review_tasks")).sample(available, min(tasks, len(available)))
    share = -(-len(unanswered) * len(picked) // len(available))
    unanswered_drawn = random.Random(_seed_int(f"{seed}|review_unanswered")).sample(sorted(unanswered), share)
    # Two answers can be compared without the third. If there is a judge, people only check it, on a plain random part.
    also = [r for r in unanswered_drawn if len(arm_ids) - len(unanswered[r]) >= 2] if judge is None else []
    points_of = {**checklists, **{record_id: partly[record_id] for record_id in also}}
    answers: list[_Answer] = []
    not_shown: list[dict[str, Any]] = []
    for record_id in sorted([*picked, *also]):
        for arm_id in arm_ids:
            for answer in by_arm[arm_id].get(record_id, []):
                if answer.right_refusal:
                    not_shown.append({**_identity(answer), "reason": RIGHT_REFUSAL})
                elif answer.valid:
                    answers.append(answer)
                else:
                    not_shown.append({**_identity(answer), "reason": "empty_or_invalid_answer"})
    if not answers:
        raise ConfigurationError("Every answer to the tasks drawn is refused or empty, so there is nothing to mark")
    # The order must depend on the answers alone, not on the order in which the runs were named.
    answers.sort(key=lambda a: (a.record_id, a.arm_id, a.repetition_index))
    # The run IDs go in too. People who mark don't have them, so a seed like 0 gives nothing away.
    random.Random(_seed_int(f"{seed}|review_order|{'|'.join(sorted(arm_ids))}")).shuffle(answers)

    review = ReviewSet([], {})
    key_tasks = []
    for answer in answers:
        points = points_of[answer.record_id]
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
            "method": SIMPLE_RANDOM_TASKS,
            "tasks_available": len(available),
            "tasks_picked": len(picked),
            "record_ids": sorted(picked),
        },
        "tasks_jsonl_sha256": hashlib.sha256(review.tasks_jsonl().encode("utf-8")).hexdigest(),
        "models": [
            {"arm_id": arm.arm_id, **arm.model_identity, "repetitions": arm.repetitions, "is_mock_provider": arm.is_mock}
            for arm in arms
        ],
        "judge": judge,
        "left_out": {
            reason: count if reason != NO_ANSWER else {
                "tasks": count,
                "by_model": _count_by_model(unanswered, {arm_id: arm_id for arm_id in arm_ids}),
                "drawn": [
                    {"record_id": record_id, "no_answer_from": unanswered[record_id]}
                    for record_id in sorted(unanswered_drawn)
                ],
            }
            for reason, count in sorted(left_out.items())
        },
        "not_shown": not_shown,
        "leak_warnings": _leak_check(review.tasks, arms),
        "tasks": key_tasks,
    }
    return review


def _who_to_leave_out(unanswered: Mapping[str, Sequence[str]], arm_ids: Sequence[str], names: Mapping[str, str]) -> str:
    """What helps if every task lacks some model's answer: the other models can still be compared."""
    missing = Counter(arm_id for arms in unanswered.values() for arm_id in arms)
    silent = [arm_id for arm_id in arm_ids if missing[arm_id] == len(unanswered)]
    others = [arm_id for arm_id in arm_ids if arm_id not in silent]
    if not silent or len(others) < 2 or all(set(arms) - set(silent) for arms in unanswered.values()):
        return ""
    listed = " and ".join(filter(None, [", ".join(names[a] for a in silent[:-1]), names[silent[-1]]]))
    return f" To compare the other models, leave out {listed}."


def _count_by_model(unanswered: Mapping[str, Sequence[str]], names: Mapping[str, str]) -> dict[str, int]:
    """How many tasks each model has no answer to, by its name in ``names``. Models with none aren't there."""
    counts = Counter(arm_id for missing in unanswered.values() for arm_id in missing)
    return {names[arm_id]: counts[arm_id] for arm_id in names if counts[arm_id]}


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
    prompts: Mapping[str, Mapping[str, str]],
    finder: _Checklists,
) -> tuple[str | None, tuple[ChecklistPoint, ...]]:
    """Return why a task can't be drawn (or None) and its checklist, if it has one that fits.

    ``NO_ANSWER`` is for a task that could have been marked if every model had answered it.
    """
    if not all(record_id in prompts[arm.arm_id] for arm in arms):
        return "not_in_every_run", ()
    answers = [by_arm[arm.arm_id].get(record_id, []) for arm in arms]
    asked = [group[0].prompt if group else prompts[arm.arm_id][record_id] for arm, group in zip(arms, answers, strict=True)]
    if len({*asked, *(answer.prompt for group in answers for answer in group)}) > 1:
        return "prompt_differs", ()
    found = [finder.find(arm, record_id, asked[0], group) for arm, group in zip(arms, answers, strict=True)]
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
    return None if all(answers) else NO_ANSWER, found[0]


def _nothing_to_mark(left_out: Counter[str], finder: _Checklists) -> str:
    counts = ", ".join(f"{LEFT_OUT_REASONS[name]}: {count}" for name, count in sorted(left_out.items()))
    message = f"No task can be marked ({counts or 'the runs hold no tasks'})."
    if left_out["no_checklist"]:
        message += " The checklists are read from the tasks of the run."
        if finder.unread:
            message += f" They couldn't be read: {'; '.join(finder.unread.values())}."
        if finder.changed:
            message += f" {len(finder.changed)} task(s) have changed there since the run."
        message += " Name the tasks as they were with --dataset."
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
                row = read_json(line)
                if any(row["points"].values()) or row.get("note"):
                    return True
    except (ConfigurationError, ValueError, KeyError, TypeError, AttributeError):
        return True
    return False


def write_review(
    review: ReviewSet,
    output_dir: str | Path,
    *,
    reviewers: Sequence[str],
    key_path: str | Path | None = None,
    overwrite: bool = False,
    marks: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Write the review folder and return the paths.

    ``marks`` holds marks that are known already, as in :class:`openbench.marking.CarriedMarks`.
    ``overwrite`` replaces the files made here, but never a marks file that has marks in it, nor
    the tasks that such a file belongs to.
    """
    names = check_reviewers(reviewers)
    folder = validate_safe_output_path(output_dir)
    key_file = validate_safe_output_path(key_path) if key_path else folder / KEY_FILE
    sheets = {folder / _marks_name(name): review.sheet(name, (marks or {}).get(name)) for name in names}
    files = {folder / TASKS_FILE: review.tasks_jsonl(), folder / READING_FILE: review.reading_text(), **sheets}
    _refuse_links((folder, *files, key_file))
    if key_file.resolve() in {path.resolve() for path in files}:
        raise ConfigurationError(f"The key needs a file of its own, not {key_file}")

    existing = [str(path) for path in (*files, key_file) if path.exists()]
    if existing and not overwrite:
        raise ConfigurationError(f"These files already exist: {', '.join(existing)}. Use --overwrite to replace them.")
    marked = [path for path in find_marks(folder) if _has_marks(path)]
    in_the_way = [str(path) for path in marked if path in sheets]
    if in_the_way:
        raise ConfigurationError(
            f"Marks are never overwritten, and these files have some: {', '.join(in_the_way)}. Use another folder. "
            "--marks-from takes over the marks that still fit."
        )
    tasks_file = folder / TASKS_FILE
    if marked and tasks_file.exists() and tasks_file.read_bytes() != files[tasks_file].encode("utf-8"):
        raise ConfigurationError(
            f"{', '.join(str(path) for path in marked)} has marks for the tasks that are in {folder} now. "
            "Use another folder for new tasks. --marks-from takes over the marks that still fit."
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


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Read ``tasks.jsonl``: the answers as people see them, in their order."""
    target = Path(path)
    tasks: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(_read(target).split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = read_json(line)
            if row["kind"] != TASK_KIND or row["schema_version"] != SCHEMA_VERSION:
                raise ValueError("not a checklist review task")
            tid, ids = row["task_id"], [point["id"] for point in row["points"]]
            texts = [tid, row["prompt"], row["answer"], *ids, *(point["text"] for point in row["points"])]
            if not all(isinstance(text, str) for text in texts) or not ids or len(set(ids)) != len(ids) or tid in tasks:
                raise ValueError("bad or repeated task_id")
        except (ValueError, KeyError, TypeError) as exc:
            raise ConfigurationError(
                f"{target}, line {number}: not a task written by 'openbench review create'. "
                "Marks go in the marks file; this file stays as it is."
            ) from exc
        tasks[tid] = row
    if not tasks:
        raise ConfigurationError(f"{target} holds no tasks")
    return list(tasks.values())


def load_task_points(path: str | Path) -> dict[str, tuple[str, ...]]:
    """Read ``tasks.jsonl`` and return ``{task_id: point IDs}``, which is all that a check needs.

    A person can check their own marks with it, without the key.
    """
    return {task["task_id"]: tuple(point["id"] for point in task["points"]) for task in load_tasks(path)}


def load_key(path: str | Path) -> dict[str, Any]:
    """Read ``tasks.key.json`` and check the parts that a report relies on."""
    target = Path(path)
    try:
        key = read_json(_read(target))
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
        """Return how far each person got. An answer is marked once every point of it has a mark."""
        out: dict[str, dict[str, int]] = {}
        for mark in self.marks:
            row = out.setdefault(
                mark.reviewer_id,
                {"answers_started": 0, "answers_marked": 0, "yes": 0, "no": 0, "unsure": 0, "points_left_empty": 0},
            )
            row["answers_started"] += 1
            row["answers_marked"] += not mark.unmarked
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


class _RepeatedNameError(ValueError):
    """A JSON object that uses one name twice. ``json`` would silently keep the last."""


def _no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    counts = Counter(name for name, _ in pairs)
    repeated = sorted(name for name, count in counts.items() if count > 1)
    if repeated:
        raise _RepeatedNameError(f"{', '.join(map(_shown, repeated))} is there twice")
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
            except _RepeatedNameError as exc:
                problem("repeated_name", str(exc))
                continue
            except json.JSONDecodeError as exc:
                problem("invalid_json", _json_problem(line, exc))
                continue
            except (ValueError, RecursionError):  # a number with thousands of digits, or deep nesting
                problem("invalid_json", "the line can't be read")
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
        # The pattern keeps the answer the same on every Python: 3.11 reads more forms than 3.10.
        found = _TIMESTAMP.fullmatch(timestamp) if isinstance(timestamp, str) else None
        try:
            if found is None:
                raise ValueError("not a timestamp")
            datetime.fromisoformat(found.group(1))
        except ValueError:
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
    if problems or not isinstance(tid, str) or not isinstance(reviewer, str):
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


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

#: How many rows the Markdown report shows. The JSON report has them all.
MAX_ROWS = 10
_TITLES = ("# People and the judge", "# What people marked")


def _labels(key: Mapping[str, Any]) -> dict[str, str]:
    """Return a readable name per arm: the model's name, with the run when two arms share it."""
    names = Counter(model["model_name"] for model in key["models"])
    return {
        model["arm_id"]: model["model_name"]
        if names[model["model_name"]] == 1
        else f"{model['model_name']} ({model['arm_id']})"
        for model in key["models"]
    }


def _named(result: dict[str, Any], labels: Mapping[str, str]) -> dict[str, Any]:
    """Put model names in place of run IDs in the sentences and warnings of a result."""
    ids = "|".join(re.escape(arm_id) for arm_id in sorted(labels, key=len, reverse=True))
    pattern = re.compile(rf"(?<![\w-])(?:{ids})(?![\w-])")

    def name(text: str) -> str:
        return pattern.sub(lambda match: labels[match.group()], text)

    out = {**result, "sentences": [name(text) for text in result["sentences"]]}
    out["warnings"] = [{**warning, "message": name(warning["message"])} for warning in result["warnings"]]
    return out


def partly_answered(key: Mapping[str, Any]) -> dict[str, list[str]]:
    """The tasks to mark that some model has no answer to, each with the models that did answer."""
    found = key["left_out"].get(NO_ANSWER)
    if not isinstance(found, dict):
        return {}
    to_mark = {entry["record_id"] for entry in (*key["tasks"], *key["not_shown"])}
    return {
        row["record_id"]: [m["arm_id"] for m in key["models"] if m["arm_id"] not in row["no_answer_from"]]
        for row in found["drawn"] if row["record_id"] in to_mark
    }


def _people_results(
    key: Mapping[str, Any],
    marks: Mapping[tuple[str, str], ReviewMark],
    reviewers: Sequence[str],
    pass_mark: float,
    *,
    partly: bool = False,
) -> list[dict[str, Any]]:
    """What people found for each drawn task: how many count for it, and how many found it solved.

    A person counts for a task only with a result for every model's answer to it, so that all
    models are marked by the same people. A task that people didn't settle has a ``reason``:

    * ``not_marked``: nobody marked all of its answers, so ``people`` is 0;
    * ``undecided``: somebody did, but left a point that matters open or marked it "unsure";
    * ``split``: exactly half of its people found a model's answer solved.

    ``left_open`` says whose answer kept a task without a result, as ``{arm_id: "solved" | "not_solved"
    | "open"}``. An answer is open if somebody left a point that matters open or "unsure", or if
    nobody marked it although later answers in the file have marks. If all answers have marks, but nobody
    marked them all, an answer that somebody passed over is open too. It is ``None`` for every other
    task. That includes the end of the file that nobody has got to yet: the file is in random order, so
    which tasks are there says nothing about a model.

    ``answers`` are the numbers of the task's answers in the review file. ``failed_points`` are the
    points that made a model fail in the eyes of at least half of these people. ``points`` are all
    points of the first answer, each kept if more than half of the people who marked it say so.

    ``partly`` gives the tasks of :func:`partly_answered` instead. Everything in their rows is about
    the models that did answer.
    """
    everyone = [model["arm_id"] for model in key["models"]]
    asked = partly_answered(key) if partly else {record_id: everyone for record_id in key["sampling"]["record_ids"]}
    shown: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in sorted(key["tasks"], key=lambda entry: entry["repetition_index"]):
        shown.setdefault((entry["record_id"], entry["arm_id"]), []).append(entry)
    empty = Counter((entry["record_id"], entry["arm_id"]) for entry in key["not_shown"] if entry.get("reason") != RIGHT_REFUSAL)
    refused = Counter((entry["record_id"], entry["arm_id"]) for entry in key["not_shown"] if entry.get("reason") == RIGHT_REFUSAL)
    numbers: dict[str, list[int]] = {}
    for number, entry in enumerate(key["tasks"], start=1):
        numbers.setdefault(entry["record_id"], []).append(number)
    scored = {
        (entry["task_id"], reviewer): score_checklist(
            parse_checklist(entry["checklist"]), marks[entry["task_id"], reviewer].points, pass_mark=pass_mark
        )
        for entry in key["tasks"]
        for reviewer in reviewers
        if (entry["task_id"], reviewer) in marks
    }

    def result(reviewer: str, record_id: str, arm_id: str) -> bool | None:
        results: list[bool | None] = [False] * empty[record_id, arm_id] + [True] * refused[record_id, arm_id]
        for entry in shown.get((record_id, arm_id), []):
            one = scored.get((entry["task_id"], reviewer))
            if one is None:
                return None
            results.append(one["solved"])
        return None if None in results else solved_in_most(results)

    def failed_points(people: Sequence[str], record_id: str, arm_id: str) -> list[dict[str, Any]]:
        for entry in shown.get((record_id, arm_id), []):
            by_person = [scored[entry["task_id"], person] for person in people]
            if solved_in_most(one["solved"] for one in by_person):
                continue
            failed = [
                {"id": point["id"], "text": point["text"], "avoid": point["avoid"]}
                for position, point in enumerate(by_person[0]["points"])
                if solved_in_most(one["points"][position]["kept"] for one in by_person) is False
            ]
            if failed:
                return failed
        return []

    def all_points(people: Sequence[str], record_id: str, arm_id: str) -> list[dict[str, Any]]:
        entries = shown.get((record_id, arm_id), [])
        by_person = [scored[entries[0]["task_id"], person] for person in people] if entries else []
        return [
            {
                **{name: point[name] for name in ("id", "text", "marks", "must_pass", "avoid")},
                "kept": solved_in_most(one["points"][position]["kept"] for one in by_person),
            }
            for position, point in enumerate(by_person[0]["points"] if by_person else [])
        ]

    position = {entry["task_id"]: number for number, entry in enumerate(key["tasks"])}
    last_marked = max((position[task_id] for task_id, _ in scored), default=-1)
    span = {
        r: (min(seen), max(seen)) for r in reviewers if (seen := [position[task_id] for task_id, who in scored if who == r])
    }

    def left_open(
        record_id: str, arms: Sequence[str], rows: Mapping[str, Mapping[str, bool | None]]
    ) -> dict[str, str] | None:
        found = {}
        for arm in arms:
            answers = [entry["task_id"] for entry in shown.get((record_id, arm), [])]
            if any(position[answer] > last_marked for answer in answers):
                return None
            marked = [[scored[answer, r] for r in reviewers if (answer, r) in scored] for answer in answers]
            results = [row[arm] for row in rows.values() if row[arm] is not None]
            if any(not by_person or any(one["solved"] is None for one in by_person) for by_person in marked):
                found[arm] = OPEN
            elif 2 * sum(map(bool, results)) == len(results):  # nobody or as many for as against
                found[arm] = ""
            else:
                found[arm] = SOLVED if 2 * sum(map(bool, results)) > len(results) else NOT_SOLVED
        if OPEN not in found.values():
            # Every answer has marks, but from different people. If one of them passed over an answer in
            # the part of the file they worked on, it stays open: another person's marks for that answer
            # alone don't settle the task. If they shared the file, which tasks are left says nothing.
            for arm in arms:
                for answer in (entry["task_id"] for entry in shown.get((record_id, arm), [])):
                    if any(low < position[answer] < high and (answer, r) not in scored for r, (low, high) in span.items()):
                        found[arm] = OPEN
        if OPEN not in found.values():
            return None
        return {arm: state or OPEN for arm, state in found.items()}

    out = []
    for record_id, arms in asked.items():
        rows = {reviewer: {arm: result(reviewer, record_id, arm) for arm in arms} for reviewer in reviewers}
        people = [reviewer for reviewer, row in rows.items() if None not in row.values()]
        solved = {arm: sum(bool(rows[person][arm]) for person in people) for arm in arms}
        answers = [entry["task_id"] for arm in arms for entry in shown.get((record_id, arm), [])]
        all_marked = any(all((answer, reviewer) in scored for answer in answers) for reviewer in reviewers)
        if people:
            reason = "split" if any(2 * count == len(people) for count in solved.values()) else None
        else:
            reason = "undecided" if all_marked else "not_marked"
        out.append({
            "record_id": record_id,
            "answers": numbers.get(record_id, []),
            "people": len(people),
            "reason": reason,
            "solved": solved if people else None,
            "left_open": None if people else left_open(record_id, arms, rows),
            "failed_points": {
                arm: failed_points(people, record_id, arm) for arm in arms if 2 * solved[arm] <= len(people)
            } if people else {},
            "points": {arm: all_points(people, record_id, arm) for arm in arms} if people else {},
        })
    return out


def _people_solved(
    results: Sequence[Mapping[str, Any]], arm_ids: Sequence[str]
) -> dict[str, dict[str, float | None]]:
    """Return ``{arm_id: {record_id: share of people who found it solved}}`` for the drawn tasks."""
    return {
        arm: {row["record_id"]: row["solved"][arm] / row["people"] if row["people"] else None for row in results}
        for arm in arm_ids
    }


def _with_open_answers(
    results: Sequence[Mapping[str, Any]], arm_ids: Sequence[str]
) -> dict[str, dict[str, float | None]]:
    """:func:`_people_solved`, and what is known beside an answer that people left open."""
    known = {SOLVED: 1.0, NOT_SOLVED: 0.0, OPEN: None}
    people = _people_solved(results, arm_ids)
    for row in results:
        for arm, state in (row["left_open"] or {}).items():
            people[arm][row["record_id"]] = known[state]
    return people


def _differences(
    key: Mapping[str, Any], marks: Mapping[tuple[str, str], ReviewMark], reviewers: Sequence[str]
) -> list[dict[str, Any]]:
    """Return the points that were marked differently, those with the most differences first.

    ``differences`` counts the marks that differ from the judge's and the pairs of people who
    differ from each other, over all answers to the task. "Unsure" is no mark.
    """
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in key["tasks"]:
        for point in entry["checklist"]:
            judge = (entry["judge_found"] or {}).get(point["id"])
            people = {
                name: marks[entry["task_id"], name].points[point["id"]]
                for name in reviewers
                if (entry["task_id"], name) in marks and point["id"] in marks[entry["task_id"], name].points
            }
            decided = [value for value in people.values() if value is not None]
            with_judge = sum(value != judge for value in decided) if judge is not None else 0
            with_people = sum(decided) * (len(decided) - sum(decided))
            if not with_judge and not with_people:
                continue
            row = rows.setdefault(
                (entry["record_id"], point["id"]),
                {
                    "record_id": entry["record_id"],
                    "point_id": point["id"],
                    "text": point["text"],
                    "must_pass": point["must_pass"],
                    "differences": 0,
                    "from_the_judge": 0,
                    "between_people": 0,
                    "answers": [],
                },
            )
            row["differences"] += with_judge + with_people
            row["from_the_judge"] += with_judge
            row["between_people"] += with_people
            row["answers"].append(
                {"task_id": entry["task_id"], "arm_id": entry["arm_id"], "judge": judge, "people": people}
            )
    order = {model["arm_id"]: position for position, model in enumerate(key["models"])}
    for row in rows.values():
        row["answers"].sort(key=lambda answer: order[answer["arm_id"]])
    return sorted(rows.values(), key=lambda row: (-row["differences"], row["record_id"], row["point_id"]))


def build_report(
    key: Mapping[str, Any],
    checked: MarksReport,
    *,
    analysis_seed: int = 0,
    confidence_level: float = 0.95,
    resamples: int = 10_000,
    inputs: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Join people's marks with the key and the judge's results.

    ``judge_check`` compares the marks point by point. ``corrected_rates`` is ``None`` when no
    judge marked these answers: the report then compares people with each other only.
    """
    from openbench.provenance import provenance_block

    if checked.errors:
        raise ConfigurationError("The marks have errors. Run 'openbench review validate' to list them.")
    if not checked.marks:
        raise ConfigurationError("Nothing has been marked yet")
    labels = _labels(key)
    marks = {(mark.task_id, mark.reviewer_id): mark for mark in checked.marks}
    reviewers = sorted({mark.reviewer_id for mark in checked.marks})
    settings: dict[str, Any] = {
        "analysis_seed": analysis_seed, "confidence_level": confidence_level, "resamples": resamples,
    }
    rows = [
        PointMark(
            record_id=entry["record_id"],
            answer_id=entry["task_id"],
            arm_id=entry["arm_id"],
            point_id=point["id"],
            judge=(entry["judge_found"] or {}).get(point["id"]),
            people={
                name: marks[entry["task_id"], name].points[point["id"]]
                for name in reviewers
                if (entry["task_id"], name) in marks and point["id"] in marks[entry["task_id"], name].points
            },
            must_pass=point["must_pass"],
        )
        for entry in key["tasks"]
        for point in entry["checklist"]
    ]
    judge = key["judge"]
    pass_mark = judge["pass_mark"] if judge else DEFAULT_PASS_MARK
    people_results = _people_results(key, marks, reviewers, pass_mark)
    arm_ids = [model["arm_id"] for model in key["models"]]
    people = _people_solved(people_results, arm_ids)
    corrected = None
    try:
        agreement = _named(judge_check(rows, **settings), labels)
        if agreement["must_pass"] is not None:
            agreement["must_pass"] = _named(agreement["must_pass"], labels)
        if judge:
            solved = {
                arm: {rid: None if value is None else float(value) for rid, value in by_record.items()}
                for arm, by_record in judge["solved"].items()
            }
            corrected = _named(
                corrected_rates(
                    solved, _with_open_answers(people_results, arm_ids), sampling=key["sampling"]["method"],
                    not_asked={row["record_id"] for row in people_results if not row["people"] and not row["left_open"]},
                    **settings,
                ),
                labels,
            )
    except (ValueError, TypeError) as exc:
        raise ConfigurationError(str(exc)) from exc

    settled = {arm: [value for value in by_record.values() if value is not None] for arm, by_record in people.items()}
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": "checklist_review",
        "models": [{**model, "label": labels[model["arm_id"]]} for model in key["models"]],
        "judges": judge["judges"] if judge else None,
        "pass_mark": pass_mark,
        "sampling": {name: key["sampling"][name] for name in ("method", "tasks_available", "tasks_picked")},
        "answers_to_mark": len(key["tasks"]),
        "empty_answers": sum(entry.get("reason") != RIGHT_REFUSAL for entry in key["not_shown"]),
        "right_refusals": sum(entry.get("reason") == RIGHT_REFUSAL for entry in key["not_shown"]),
        "left_out": key["left_out"],
        "reviewers": checked.reviewers(),
        "people_rates": [
            {"arm_id": arm, "tasks": len(values), "solved_rate": sum(values) / len(values) if values else None}
            for arm, values in settled.items()
        ],
        # A list, because names of tasks as keys could look like secrets and be scrubbed.
        "people_results": people_results,
        "partly_answered": _people_results(key, marks, reviewers, pass_mark, partly=True),
        "judge_check": agreement,
        "corrected_rates": corrected,
        "differences": _differences(key, marks, reviewers),
        "notes": [
            {
                "record_id": entry["record_id"], "arm_id": entry["arm_id"], "task_id": entry["task_id"],
                "reviewer_id": name, "note": marks[entry["task_id"], name].note,
            }
            for entry in key["tasks"]
            for name in reviewers
            if (entry["task_id"], name) in marks and marks[entry["task_id"], name].note
        ],
        "warnings": _report_warnings(key, checked, agreement, corrected),
        "provenance": provenance_block(
            parameters=settings,
            inputs=[dict(item) for item in inputs],
            analysis_seed=analysis_seed,
            extra={"tasks_jsonl_sha256": key["tasks_jsonl_sha256"]},
        ),
    }


def _report_warnings(
    key: Mapping[str, Any],
    checked: MarksReport,
    agreement: Mapping[str, Any],
    corrected: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    unfinished = [
        f"{name} {row['answers_marked']} of {checked.answers}"
        for name, row in checked.reviewers().items()
        if row["answers_marked"] < checked.answers
    ]
    if unfinished:
        out.append({"code": "unfinished_marks", "message": f"Not every answer is marked: {', '.join(unfinished)}."})
    if key["judge"] is not None and len(set(key["judge"]["judges"].values())) > 1:
        out.append(
            {"code": "different_judges", "message": "The models were marked by different judges. See 'judges' in the JSON."}
        )
    if key["leak_warnings"]:
        lines = sorted({line for warning in key["leak_warnings"] for line in warning["lines"]})
        out.append(
            {
                "code": "possible_identity_leak",
                "message": f"{len(lines)} answer(s) name a model, provider or run in their text, so they weren't fully blind.",
            }
        )
    uneven = (key.get("carried_over") or {}).get("uneven_tasks")
    if uneven:
        out.append(
            {
                "code": "uneven_marks_carried_over",
                "message": f"For {uneven} task(s), marks from an earlier review covered only some of the models. Whoever "
                "marked the rest could work out that those answers came from the same model, so they weren't fully blind.",
            }
        )
    if any(model["is_mock_provider"] for model in key["models"]):
        out.append({"code": "mock_provider", "message": "A mock model is included. Its results don't describe a real model."})
    if corrected is None:
        # The warnings about agreement are about how far to trust a judge, and there is none.
        return out
    seen = set()
    for warning in [*agreement["warnings"], *corrected["warnings"]]:
        if warning["message"] not in seen:
            seen.add(warning["message"])
            out.append(warning)
    return out


def main_sentences(report: Mapping[str, Any]) -> list[str]:
    """Return what the report comes to: the corrected rates, or how far people agree without a judge."""
    if report["corrected_rates"]:
        return list(report["corrected_rates"]["sentences"])
    pair = report["judge_check"]["person_with_person"]
    if pair["agreement"] is None:
        return []
    return [f"Two people gave the same mark {100 * pair['agreement']:.1f}% of the time ({pair['points']} checklist points)."]


def _md(value: Any) -> str:
    return escape_markdown_cell(value).replace("<", "&lt;")


def _word(value: bool | None) -> str:
    return "unsure" if value is None else "yes" if value else "no"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Return the report as Markdown. The wording of the results comes from ``judge_check``."""
    labels = {model["arm_id"]: model["label"] for model in report["models"]}
    sampling, agreement, corrected = report["sampling"], report["judge_check"], report["corrected_rates"]
    names = ", ".join(_md(label) for label in labels.values())
    lines = [
        _TITLES[0] if corrected else _TITLES[1],
        "",
        f"{names}. {sampling['tasks_picked']} of {sampling['tasks_available']} tasks were drawn at random, "
        f"with {report['answers_to_mark']} answers to mark. Marked by {', '.join(report['reviewers'])}.",
        "",
        "## Solved rates",
        "",
    ]
    if corrected:
        lines += [*(f"- {_md(text)}" for text in corrected["sentences"]), "", corrected["note"], ""]
    else:
        lines += ["| Model | Tasks with a result from people | Solved |", "| :--- | ---: | ---: |"]
        for row in report["people_rates"]:
            rate = "no result" if row["solved_rate"] is None else f"{100 * row['solved_rate']:.1f}%"
            lines.append(f"| {_md(labels[row['arm_id']])} | {row['tasks']} | {rate} |")
        lines += ["", "These are the marked tasks only, averaged over people.", ""]
        if report["partly_answered"]:
            count = len(report["partly_answered"])
            lines += [
                f"The table leaves out {count} more {'task' if count == 1 else 'tasks'} to mark that not every model answered. "
                "The verdict takes them into account.",
                "",
            ]

    lines += ["## Agreement", ""]
    if corrected:
        lines += [f"- {_md(text)}" for text in agreement["sentences"]]
        if agreement["must_pass"]:
            lines += ["", "On must-pass points alone:", ""]
            lines += [f"- {_md(text)}" for text in agreement["must_pass"]["sentences"]]
        lines += ["", agreement["note"], ""]
    else:
        lines += [
            *(main_sentences(report) or ["Each point was marked by one person, so there is nothing to compare."]),
            "No judge marked these answers.",
            "",
        ]

    differences = report["differences"]
    lines += ["## Points marked differently", ""]
    if differences:
        shown = differences[:MAX_ROWS]
        lines += [
            f"{len(differences)} checklist point(s) got different marks. "
            + (f"The {len(shown)} with the most differences are here; the JSON report has them all. " if len(shown) < len(differences) else "")
            + "A point that people read differently needs clearer wording.",
            "",
            "| Task | Point | Marks |",
            "| :--- | :--- | :--- |",
        ]
        for row in shown:
            marks = "; ".join(
                f"{_md(labels[answer['arm_id']])}: "
                + ", ".join(
                    ([f"judge {_word(answer['judge'])}"] if answer["judge"] is not None else [])
                    + [f"{name} {_word(value)}" for name, value in answer["people"].items()]
                )
                for answer in row["answers"]
            )
            lines.append(f"| {_md(row['record_id'])} | {_md(row['text'])}{' (must-pass)' if row['must_pass'] else ''} | {marks} |")
    else:
        lines.append("None.")

    lines += ["", "## Who marked", "", "| Person | Answers marked | Yes | No | Unsure | Points left empty |", "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for name, row in report["reviewers"].items():
        lines.append(
            f"| {name} | {row['answers_marked']} of {report['answers_to_mark']} | {row['yes']} | {row['no']} "
            f"| {row['unsure']} | {row['points_left_empty']} |"
        )
    if report["empty_answers"]:
        lines += ["", f"{report['empty_answers']} empty or unusable answer(s) weren't shown to people. They count as not solved."]
    if report.get("right_refusals"):
        lines += ["", f"{report['right_refusals']} refused answer(s) weren't shown to people. They count as solved, because the task says that refusing is right."]
    if report["notes"]:
        lines += ["", "## Notes", ""]
        lines += [
            f"- {_md(note['record_id'])}, {_md(labels[note['arm_id']])}, {note['reviewer_id']}: {_md(note['note'])}"
            for note in report["notes"][:MAX_ROWS]
        ]
        if len(report["notes"]) > MAX_ROWS:
            lines.append(f"- {len(report['notes']) - MAX_ROWS} more in the JSON report")
    if report["warnings"]:
        lines += ["", "## Warnings", "", *(f"- {_md(warning['message'])}" for warning in report["warnings"])]
    provenance = report["provenance"]
    lines += [
        "",
        "## How this was made",
        "",
        f"OpenBench {provenance['openbench_version']}, {provenance['generated_at']}. An answer is solved with "
        f"{100 * report['pass_mark']:g}% of the marks and no must-pass point broken. Intervals drawn "
        f"with seed {provenance['analysis_seed']}. This is about these "
        "tasks. Other tasks can come out differently.",
    ]
    return "\n".join(lines) + "\n"


def _is_own_report(path: Path) -> bool:
    try:
        text = _read(path)
        if path.suffix == ".md":
            return text.startswith(tuple(f"{title}\n" for title in _TITLES))
        return read_json(text)["analysis"] == "checklist_review"
    except (ConfigurationError, OSError, ValueError, KeyError, TypeError):
        return False


def write_report(report: Mapping[str, Any], output_dir: str | Path, *, overwrite: bool = False) -> list[str]:
    """Write ``report.md`` and ``report.json`` and return their paths.

    An earlier report of this function is replaced. Any other file needs ``overwrite``.
    """
    folder = validate_safe_output_path(output_dir)
    markdown, data = (folder / name for name in REPORT_FILES)
    _refuse_links((folder, markdown, data))
    foreign = [str(path) for path in (markdown, data) if path.exists() and not _is_own_report(path)]
    if foreign and not overwrite:
        raise ConfigurationError(
            f"'openbench review report' didn't write {' and '.join(foreign)}. Choose another folder with --output, "
            "or use --overwrite to replace what is there."
        )
    folder.mkdir(parents=True, exist_ok=True)
    _write(markdown, render_markdown(report))
    _write(data, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return [str(markdown), str(data)]
