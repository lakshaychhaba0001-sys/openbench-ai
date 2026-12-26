"""Why an answer passed or failed: the checklist points stored in an evaluation (v0.6.0).

Reports and ``openbench runs show --item`` read the marks through this module. It only reads what
a checklist metric stored, asks no model and changes no mark. The stored shape is that of
:func:`openbench.checklist.score_checklist`. A result without checklist points gives ``None`` or
an empty list, so reports about it stay as they are.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openbench.evaluator import EvaluationResult

#: The metric that decides whether an answer is solved. Tables use it when it was selected.
PREFERRED_METRIC = "checklist_solved"
MISSED_POINTS_SHOWN = 10

NOT_MARKED = {
    "quote_not_found": "the judge's quote isn't in the answer",
    "quote_too_short": "the judge's quote is too short to prove anything",
    "no_line": "the judge skipped this point",
    "unreadable": "the judge's reply couldn't be read",
    "call_failed": "the request to the judge failed",
}


def _is_marks(details: Any) -> bool:
    if not isinstance(details, dict) or "solved" not in details or "marks_available" not in details:
        return False
    points = details.get("points")
    return isinstance(points, list) and all(isinstance(p, dict) and "text" in p and "kept" in p for p in points)


def marks_by_metric(result: EvaluationResult) -> dict[str, dict[str, dict[str, Any]]]:
    """Return the stored marks by metric and then by task ID, in the order of the tasks.

    Answers with no result are included. Their marks stand in the details of the aggregate.
    """
    found: dict[str, dict[str, dict[str, Any]]] = {}
    for name, aggregate in result.aggregate_results.items():
        unscored = aggregate.details.get("unscored_results")
        unscored = unscored if isinstance(unscored, dict) else {}
        marks: dict[str, dict[str, Any]] = {}
        for item in result.individual_results:
            details = item.metrics[name].details if name in item.metrics else unscored.get(item.id)
            if details is not None and _is_marks(details):
                marks[item.id] = details
        if marks:
            found[name] = marks
    return found


def judge_name(result: EvaluationResult, metric: str) -> str | None:
    """The name of the judge model that marked ``metric``, if it was stored."""
    judge = result.aggregate_results[metric].details.get("judge")
    name = judge.get("model_name") if isinstance(judge, dict) else None
    return str(name) if name else None


def marks_needed(marks: dict[str, Any]) -> int:
    """The fewest marks that reach the pass mark. Marks are whole numbers."""
    return math.ceil(marks["pass_mark"] * marks["marks_available"] - 1e-9)


def evidence(point: dict[str, Any]) -> str | None:
    """The words in the answer that show the point was found, or ``None``.

    A quote that isn't in the answer is stored too, with the reason ``quote_not_found``, and so is one
    that is too short, with ``quote_too_short``. They prove nothing, so they are never returned.
    """
    if point.get("found") is True and point.get("reason") == "ok" and point.get("quote"):
        return str(point["quote"])
    return None


def marks_of_task(
    by_metric: dict[str, dict[str, dict[str, Any]]], task_id: str
) -> list[tuple[list[str], dict[str, Any]]]:
    """The marks of one task from :func:`marks_by_metric`, each with the metrics that read them."""
    shown: list[tuple[list[str], dict[str, Any]]] = []
    for name, by_task in by_metric.items():
        marks = by_task.get(task_id)
        same = next((names for names, known in shown if known == marks), None)
        if marks is not None and same is not None:
            same.append(name)  # both checklist metrics read one set of marks
        elif marks is not None:
            shown.append(([name], marks))
    return shown


def verdict_of(marks: dict[str, Any]) -> str:
    """``not_judged``, ``no_result``, ``solved``, ``broken`` (a must-pass point) or ``too_few`` (marks)."""
    if marks.get("judged") is False:
        return "not_judged"
    if marks["solved"] is None:
        return "no_result"
    if marks["solved"]:
        return "solved"
    return "broken" if marks["must_pass_broken"] else "too_few"


def open_marks(marks: dict[str, Any]) -> int:
    """The marks of the points that couldn't be marked."""
    return sum(point["marks"] for point in marks["points"] if point["kept"] is None)


def point_state(point: dict[str, Any]) -> str:
    """``not marked``, ``kept``, ``broken`` (a must-pass point) or ``missed``."""
    if point["kept"] is None:
        return "not marked"
    if point["kept"]:
        return "kept"
    return "broken" if point.get("must_pass") else "missed"


def point_earned(point: dict[str, Any]) -> str:
    """The marks a point earned, or ``?`` when it couldn't be marked."""
    return "?" if point["kept"] is None else str(point["marks"] if point["kept"] else 0)


def shorten(text: str, limit: int) -> str:
    """The text on one line, cut to ``limit`` characters."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def point_label(point: dict[str, Any], limit: int | None = None) -> str:
    """The point's text on one line, with ``Must``, ``Must not`` or ``Avoid`` in front."""
    text = shorten(str(point["text"]), limit or sys.maxsize)
    if point.get("avoid"):
        return f"{'Must not' if point.get('must_pass') else 'Avoid'}: {text}"
    return f"Must: {text}" if point.get("must_pass") else text


def point_summary(result: EvaluationResult) -> dict[str, Any] | None:
    """Count how often each point was missed, over all answers of one model.

    Points of different tasks are the same point when their texts are the same, because an ID
    such as ``p1`` means something else in every task. ``points`` starts with the point missed
    most often. A point that couldn't be marked is counted under ``not_marked``, never as missed.
    """
    by_metric = marks_by_metric(result)
    if not by_metric:
        return None
    metric = PREFERRED_METRIC if PREFERRED_METRIC in by_metric else next(iter(by_metric))
    answers = by_metric[metric]
    counts: dict[tuple[str, bool], dict[str, Any]] = {}
    for task_id, marks in answers.items():
        for point in marks["points"]:
            text, avoid = " ".join(str(point["text"]).split()), bool(point.get("avoid"))
            row = counts.setdefault(
                (text, avoid),
                {
                    "text": text, "must_pass": False, "avoid": avoid,
                    "marked": 0, "missed": 0, "not_marked": 0, "marks_lost": 0, "missed_in": [],
                },
            )
            row["must_pass"] = row["must_pass"] or bool(point.get("must_pass"))
            if point["kept"] is None:
                row["not_marked"] += 1
                continue
            row["marked"] += 1
            if not point["kept"]:
                row["missed"] += 1
                row["marks_lost"] += point.get("marks", 0)
                if task_id not in row["missed_in"]:
                    row["missed_in"].append(task_id)
    return {
        "metric": metric,
        "judge": judge_name(result, metric),
        "tasks": len(result.individual_results),
        "solved": sum(marks["solved"] is True for marks in answers.values()),
        "not_solved": sum(marks["solved"] is False for marks in answers.values()),
        "no_result": sum(marks["solved"] is None for marks in answers.values()),
        "not_judged": sum(marks.get("judged") is False for marks in answers.values()),
        # sorted() keeps the order of the tasks between points that are equal here.
        "points": sorted(counts.values(), key=lambda row: (-row["missed"], not row["must_pass"], -row["marks_lost"])),
    }


def task_list(task_ids: Sequence[str], limit: int = 3) -> str:
    """Name the first tasks and count the rest."""
    shown = ", ".join(task_ids[:limit])
    return shown if len(task_ids) <= limit else f"{shown} and {len(task_ids) - limit} more"


def compare_missed_points(
    models: Sequence[tuple[str, dict[str, Any] | None]],
) -> tuple[list[str], list[list[str]], str] | None:
    """Build the table of the points missed most often, with one column for each model.

    ``models`` holds each column's name and its :func:`point_summary`. Returns the headers, the
    rows and a note, all unescaped. ``None`` means that no model has marks. Columns with the same
    name are numbered in the order given.
    """
    marked = [summary for _, summary in models if summary]
    if not marked:
        return None
    names = [name for name, _ in models]
    if len(set(names)) < len(names):
        names = [f"{position}. {name}" for position, name in enumerate(names, start=1)]
    by_model = [
        {(row["text"], row["avoid"]): row for row in (summary["points"] if summary else ())} for _, summary in models
    ]
    points: dict[tuple[str, bool], dict[str, Any]] = {}
    for rows in by_model:
        for key, row in rows.items():
            total = points.setdefault(key, {**row, "missed": 0, "marks_lost": 0, "missed_in": []})
            total["must_pass"] = total["must_pass"] or row["must_pass"]
            total["missed"] += row["missed"]
            total["marks_lost"] += row["marks_lost"]
            total["missed_in"] += [task for task in row["missed_in"] if task not in total["missed_in"]]
    missed = sorted(
        (item for item in points.items() if item[1]["missed"]),
        key=lambda item: (-item[1]["missed"], not item[1]["must_pass"], -item[1]["marks_lost"]),
    )
    table = [
        [point_label(point, 90)]
        + [
            f"{rows[key]['missed']} of {rows[key]['marked']}" if key in rows and rows[key]["marked"] else "not marked"
            for rows in by_model
        ]
        + [task_list(point["missed_in"])]
        for key, point in missed[:MISSED_POINTS_SHOWN]
    ]
    notes = ["Each cell says how many of the marked answers missed the point."]
    if not table:
        notes = ["No marked answer missed a point."]
    elif len(missed) > MISSED_POINTS_SHOWN:
        notes.append(f"The first {MISSED_POINTS_SHOWN} of {len(missed)} missed points are shown.")
    judges = sorted({summary["judge"] or "an unnamed judge" for summary in marked})
    if len(judges) > 1:
        notes.append(f"Different judges marked these runs ({', '.join(judges)}), so the counts can differ for that reason alone.")
    return ["Point", *names, "Missed in"], table, " ".join(notes)
