"""``openbench runs show RUN_ID --item TASK_ID``: one answer and its marks (v0.6.0)."""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from typing import TYPE_CHECKING, Any

from openbench.lineage import is_repeat_group_id
from openbench.points import (
    NOT_MARKED,
    evidence,
    judge_name,
    marks_by_metric,
    marks_needed,
    point_label,
)

if TYPE_CHECKING:
    from openbench.evaluator import EvaluationResult, ItemEvaluationResult
    from openbench.experiments import ExperimentManager

#: Characters that change the direction of the text around them.
_DIRECTION_MARKS = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")


def show_item(args: argparse.Namespace, manager: ExperimentManager) -> int:
    """Print one task of a stored run. Return the exit code."""
    try:
        if is_repeat_group_id(args.run_id):
            members = [member.run_id for member in manager.load_group(args.run_id)["members"]]
            print(
                f"Error: --item needs the ID of one run, and '{args.run_id}' is a repeat group. "
                f"Its runs: {', '.join(members) or 'none'}.",
                file=sys.stderr,
            )
            return 2
        manager.load_run_record(args.run_id)
        result = manager.load_evaluation(args.run_id)
    except KeyError as exc:
        print(f"Error: {exc.args[0]}", file=sys.stderr)
        return 1
    item = next((item for item in result.individual_results if item.id == args.item), None)
    if item is None:
        known = [f"'{item.id}'" for item in result.individual_results[:5]]
        more = "" if len(result.individual_results) <= 5 else ", ..."
        print(
            f"Error: run '{args.run_id}' has no task '{args.item}'. "
            f"It has {len(result.individual_results)} task(s): {', '.join(known) or 'none'}{more}",
            file=sys.stderr,
        )
        return 1
    if args.format == "json":
        print(json.dumps(item_payload(args.run_id, result, item), indent=2))
        return 0
    text = item_text(args.run_id, result, item)
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(text.encode(encoding, "replace").decode(encoding))
    return 0


def item_payload(run_id: str, result: EvaluationResult, item: ItemEvaluationResult) -> dict[str, Any]:
    """The stored entry of one task, with the marks of metrics that gave it no result."""
    payload: dict[str, Any] = {
        "run_id": run_id,
        "model_name": result.model_name,
        "model_version": result.model_version,
        "item": item.to_dict(),
    }
    unscored = {
        name: marks[item.id]
        for name, marks in marks_by_metric(result).items()
        if item.id in marks and name not in item.metrics
    }
    if unscored:
        payload["unscored_results"] = unscored
    return payload


def _printable(text: str) -> str:
    """Show control characters as codes, so that a model's answer can't steer the terminal."""
    return "".join(
        f"\\x{ord(char):02x}"
        if char in _DIRECTION_MARKS or (unicodedata.category(char) == "Cc" and char not in "\n\t")
        else char
        for char in text.replace("\r\n", "\n")
    )


def _block(title: str, text: str) -> list[str]:
    return ["", f"{title}:", *(f"  {line}".rstrip() for line in text.split("\n"))]


def item_text(run_id: str, result: EvaluationResult, item: ItemEvaluationResult) -> str:
    """The text that ``runs show --item`` prints."""
    lines = [
        f"Task {item.id} in {run_id}",
        f"  Model         : {result.model_name} (v{result.model_version})",
        f"  Category      : {item.category}",
    ]
    if item.model_response is None:
        lines.append("  Scores        : none, because the run has no answer for this task")
    else:
        for position, name in enumerate(result.aggregate_results):
            score = item.metrics.get(name)
            shown = "no result" if score is None else f"{score.score:.4f} ({'passed' if score.passed else 'not passed'})"
            lines.append(f"  {'Scores        :' if position == 0 else ' ' * 15} {name} {shown}")
    lines += _block("Prompt", item.prompt)
    if item.expected_answer:
        lines += _block("Sample answer", item.expected_answer)
    if item.model_response is not None:
        lines += _block("Answer", item.model_response or "(empty)")

    shown_marks: list[tuple[list[str], dict[str, Any]]] = []
    for name, by_task in marks_by_metric(result).items():
        marks = by_task.get(item.id)
        same = next((names for names, known in shown_marks if known == marks), None)
        if marks is not None and same is not None:
            same.append(name)  # both checklist metrics read one set of marks
        elif marks is not None:
            shown_marks.append(([name], marks))
    for names, marks in shown_marks:
        lines += ["", *_marks_lines(names, judge_name(result, names[0]), marks)]
    return _printable("\n".join(lines))


def _marks_lines(names: list[str], judge: str | None, marks: dict[str, Any]) -> list[str]:
    title = f"Points ({', '.join(names)}" + (f", marked by {judge})" if judge else ")")
    if marks.get("judged") is False:
        return [f"{title}:", "  Not solved: the answer is empty or invalid, so no point was marked."]
    lines = [f"{title}:", f"  {_verdict(marks)}", ""]
    for point in marks["points"]:
        if point["kept"] is None:
            state = "not marked"
        elif point["kept"]:
            state = "kept"
        else:
            state = "broken" if point.get("must_pass") else "missed"
        earned = {None: "?", True: point["marks"], False: 0}[point["kept"]]
        marks_text = f"{earned} of {point['marks']}" if point["marks"] else ""
        lines.append(f"  {state:<10}  {marks_text:<10}  {point_label(point)}")
        quote = evidence(point)
        if quote is not None:
            lines.append(f"{'':<26}In the answer: \"{' '.join(quote.split())}\"")
        elif point["kept"] is None:
            short = f': "{point["quote"]}"' if point.get("reason") == "quote_too_short" else ""
            lines.append(f"{'':<26}Not marked: {NOT_MARKED.get(str(point.get('reason')), 'no decision')}{short}")
    return lines


def _verdict(marks: dict[str, Any]) -> str:
    earned = f"{marks['marks_earned']} of {marks['marks_available']} marks, {marks_needed(marks)} needed"
    open_marks = sum(point["marks"] for point in marks["points"] if point["kept"] is None)
    if open_marks:
        earned += f", {open_marks} not marked"
    broken = len(marks["must_pass_broken"])
    if marks["solved"] is None:
        return f"No result: the points that couldn't be marked would decide it ({earned})."
    if marks["solved"]:
        return f"Solved: {earned}."
    if broken:
        return f"Not solved: {broken} must-pass point{'s' if broken > 1 else ''} broken ({earned})."
    return f"Not solved: too few marks ({earned})."
