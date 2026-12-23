"""Use people's marks alone as the result of stored runs, for ``openbench verdict --people`` (v0.6.0).

For runs with a checklist that no judge marked. :func:`load_people` reads the ``report.json`` of
``openbench review report``, and :func:`marked_by_people` returns the runs as if a metric had given
those results. The verdict, its tests and its report then work as for any other metric.

Who counts for a task, and how several people are combined, is decided in :mod:`openbench.review`.
A task counts as solved when more than half of the people who count for it found it solved. That is
the rule for repetitions too, and exactly half counts as not solved.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.exceptions import ConfigurationError
from openbench.judge_check import SIMPLE_RANDOM_TASKS
from openbench.metrics.base import AggregateMetricResult, MetricResult

if TYPE_CHECKING:
    from openbench.paired import ComparisonArm

METRIC = "checklist_solved"
_VERSION = "people"
#: Warnings of the review report that matter for a result from people alone.
_WARNINGS = ("tasks_changed", "possible_identity_leak")


def load_people(path: str | Path, arm_ids: Sequence[str]) -> dict[str, Any]:
    """Read what people found from a review report, and check that it is about these runs."""
    target = Path(path)
    raw = target.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise ConfigurationError(f"{target} isn't a JSON file: {exc}") from exc
    if not isinstance(data, dict) or data.get("analysis") != "checklist_review":
        raise ConfigurationError(f"{target} isn't a report.json of 'openbench review report'.")
    if "people_results" not in data:
        raise ConfigurationError(
            f"{target} doesn't say what people found for each task. Make it again with 'openbench review report'."
        )
    try:
        there = {model["arm_id"] for model in data["models"]}
        if there != set(arm_ids):
            raise ConfigurationError(
                f"{target} is about other runs ({', '.join(sorted(there))}). "
                f"Let people mark {', '.join(arm_ids)} together."
            )
        tasks = {}
        for row in data["people_results"]:
            people, solved = row["people"], row["solved"]
            if row["record_id"] in tasks or not _is_count(people):
                raise ValueError(f"task {row['record_id']!r}")
            if people and not all(_is_count(solved[arm]) and solved[arm] <= people for arm in there):
                raise ValueError(f"task {row['record_id']!r}")
            if not people and row["reason"] not in ("not_marked", "undecided"):
                raise ValueError(f"task {row['record_id']!r}")
            for points in row["failed_points"].values():
                [(point["text"], point["avoid"]) for point in points]
            tasks[row["record_id"]] = row
        counted = [row for row in tasks.values() if row["people"]]
        sampling = data["sampling"]
        return {
            "path": str(target),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "people": sum(1 for row in data["reviewers"].values() if row["answers_marked"]),
            "tasks_available": int(sampling["tasks_available"]),
            "tasks_picked": len(tasks),
            "drawn_at_random": sampling["method"] == SIMPLE_RANDOM_TASKS,
            "tasks_counted": len(counted),
            "not_marked": sum(row["reason"] == "not_marked" for row in tasks.values()),
            "could_not_be_marked": {str(reason): int(count) for reason, count in data["left_out"].items()},
            "undecided": sum(row["reason"] == "undecided" for row in tasks.values()),
            "tasks_with_two_people": sum(row["people"] > 1 for row in counted),
            "tasks_disagreed": sum(any(0 < n < row["people"] for n in row["solved"].values()) for row in counted),
            "tasks_split_evenly": sum(any(2 * n == row["people"] for n in row["solved"].values()) for row in counted),
            "pass_mark": float(data["pass_mark"]),
            "warnings": [
                {"code": str(w["code"]), "message": str(w["message"])} for w in data["warnings"] if w["code"] in _WARNINGS
            ],
            "results": list(tasks.values()),
        }
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        if isinstance(exc, ConfigurationError):
            raise
        raise ConfigurationError(f"{target} is a damaged review report ({type(exc).__name__}: {exc}).") from exc


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def marked_by_people(arms: Sequence[ComparisonArm], people: Mapping[str, Any]) -> list[ComparisonArm]:
    """Return copies of the runs that hold the drawn tasks only, with people's results and no others.

    A judge's results are taken out, so that the two can never mix. ``openbench review create``
    already checked that every model got the same prompt and the same checklist for each of these
    tasks. Changes elsewhere in the tasks don't matter here, so the checks for them are left out.
    """
    rows = {row["record_id"]: row for row in people["results"]}
    out = []
    for arm in arms:
        evaluations = []
        for evaluation in arm.evaluations:
            items = [item for item in evaluation.individual_results if item.id in rows]
            if len(items) != len(rows):
                raise ConfigurationError(f"{people['path']} names tasks that {arm.arm_id} doesn't have.")
            items = [replace(item, metrics=_result(rows[item.id], arm.arm_id)) for item in items]
            passed = sum(any(m.passed for m in item.metrics.values()) for item in items)
            scored = sum(bool(item.metrics) for item in items)
            evaluations.append(replace(
                evaluation,
                individual_results=items,
                metrics_used=[{"name": METRIC, "version": _VERSION}],
                aggregate_results={METRIC: AggregateMetricResult(
                    METRIC, _VERSION, passed / scored if scored else 0.0, len(items), scored, passed
                )},
                config={"metric_names": [METRIC]},
                dataset_summary={**evaluation.dataset_summary, "checksum": people["sha256"]},
            ))
        records = [
            {**run, "lineage": {**run["lineage"], "record_content_sha256": None}} if run.get("lineage") else run
            for run in arm.run_records
        ]
        out.append(replace(arm, evaluations=evaluations, run_records=records))
    return out


def _result(row: Mapping[str, Any], arm_id: str) -> dict[str, MetricResult]:
    if not row["people"]:
        return {}
    solved = 2 * row["solved"][arm_id] > row["people"]
    points = [{**point, "kept": False} for point in row["failed_points"].get(arm_id, [])]
    return {METRIC: MetricResult(METRIC, float(solved), solved, {"points": points})}


def people_sentences(people: Mapping[str, Any]) -> list[str]:
    """How the marks came about, in words."""
    counted, picked, available = people["tasks_counted"], people["tasks_picked"], people["tasks_available"]
    who = "1 person" if people["people"] == 1 else f"{people['people']} people"
    out = [f"Marked by {who}, without a judge, from files that don't say which model wrote an answer."]
    if not people["drawn_at_random"]:
        out.append(f"The {picked:,} tasks weren't drawn at random, so this result speaks for these tasks only.")
    elif picked < available:
        out.append(f"The {picked:,} tasks were drawn at random from {available:,}.")
    else:
        out.append("All tasks that every model answered were included.")
    if people["tasks_with_two_people"]:
        out.append(
            f"{people['tasks_with_two_people']:,} of the {counted:,} compared tasks were marked by more than one person. "
            f"On {people['tasks_disagreed']:,} of them, people disagreed about whether a model solved the task. A task "
            "counts as solved when more than half of its people found it solved, so exactly half counts as not solved."
        )
    else:
        out.append(
            "No task was marked by a second person, so this rests on one person's reading of the checklist."
        )
    return out


def people_warnings(people: Mapping[str, Any], *, tied: bool = False) -> list[dict[str, str]]:
    """What was left out and why, and what weakens the result."""
    from openbench.review import LEFT_OUT_REASONS

    out = []
    if people["could_not_be_marked"]:
        reasons = [f"{count:,} {LEFT_OUT_REASONS.get(name, name)}" for name, count in people["could_not_be_marked"].items()]
        out.append({
            "code": "tasks_that_could_not_be_marked",
            "message": f"Some tasks couldn't be given to people at all: {', '.join(reasons)}.",
        })
    left_out = people["not_marked"] + people["undecided"]
    if left_out:
        reasons = [
            text for count, text in (
                (people["not_marked"], f"{people['not_marked']:,} because nobody marked every model's answer"),
                (people["undecided"], f"{people['undecided']:,} because a point that decides was left open or unsure"),
            ) if count
        ]
        out.append({
            "code": "tasks_not_settled_by_people",
            "message": f"Left out: {left_out:,} of the {people['tasks_picked']:,} tasks to mark, "
                       f"{' and '.join(reasons)}. If those are the hard ones, the result speaks for the easier tasks only.",
        })
    if tied:
        out.append({
            "code": "slips_favour_a_tie",
            "message": "Slips in marking make models look more alike than they are, so a tie is only as good as the marking.",
        })
    return [*out, *people["warnings"]]
