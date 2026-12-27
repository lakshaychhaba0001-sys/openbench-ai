"""Use people's marks alone as the result of stored runs, for ``openbench verdict --people`` (v0.6.0).

For runs with a checklist that no judge marked. :func:`load_people` reads the ``report.json`` of
``openbench review report``, and :func:`marked_by_people` returns the runs as if a metric had given
those results. The verdict, its tests and its report then work as for any other metric.

Who counts for a task, and how several people are combined, is decided in :mod:`openbench.review`.
A task counts when, for every model, more than half or less than half of the people who count for it
found it solved. A task on which they are split evenly for any model is left out for all models, unless
people disagreed much more often about one model than about another: then these answers count as open.
Calling it not solved would be unfair to a model whose right answers are harder to recognize: one
slip by either of two people would be enough. For repetitions, exactly half does count as not
solved, because there it says something about the model and here it says something about the people.

A task that people left open or were unsure about is different again. They may leave open the very
answers that one model got wrong. So the verdict treats such an answer as a missing mark: a result is
only said if it holds however the open answers would have come out. Tasks that nobody has got to yet
are left out, because the review file is in random order.

A task that some model has no answer to is a gap for that model. With three models or more, people mark
the answers that the others did give, so that these can still be compared with each other. There, a
split on an answer always counts as open, because leaving out the task would hide the gap beside it.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.exceptions import ConfigurationError
from openbench.jsonread import read_json
from openbench.judge_check import SIMPLE_RANDOM_TASKS
from openbench.metrics.base import AggregateMetricResult, MetricResult
from openbench.review import NO_ANSWER, NOT_SOLVED, OPEN, SOLVED
from openbench.verdict import LEFT_OPEN, NOT_MARKED, SPLIT

if TYPE_CHECKING:
    from openbench.paired import ComparisonArm

METRIC = "checklist_solved"
_VERSION = "people"
#: Warnings of the review report that matter for a result from people alone.
_WARNINGS = ("tasks_changed", "possible_identity_leak", "uneven_marks_carried_over")
#: Rules of thumb for a warning: this share of the tasks is split, or a model has at least this many
#: split answers and at least twice as many as another model.
MANY_SPLIT = 0.2
UNEVEN_SPLITS = 5
#: Below that limit, the split answers of the winner or of a tied model are named from this many times as many on.
MORE_SPLITS = 1.5
#: With three models or more, one often has that many by chance. So splits this uneven must also come by chance in at
#: most this share of tests.
SPLITS_BY_CHANCE = 0.3
#: How many answers for one more person are named one by one.
_NAMED_ANSWERS = 40


def load_people(path: str | Path, arm_ids: Sequence[str]) -> dict[str, Any]:
    """Read what people found from a review report, and check that it is about these runs."""
    target = Path(path)
    raw = target.read_bytes()
    try:
        data = read_json(raw.decode("utf-8"))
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
        if any("left_open" not in row for row in data["people_results"]):
            raise ConfigurationError(
                f"{target} doesn't say whose answers people left open. Make it again with 'openbench review report'."
            )
        tasks = {}
        for row in data["people_results"]:
            if row["record_id"] in tasks or not _is_sound(row, there):
                raise ValueError(f"task {row['record_id']!r}")
            tasks[row["record_id"]] = row
        marked = [row for row in tasks.values() if row["people"]]
        split_tasks = [row for row in marked if row["reason"] == "split"]
        open_tasks = [row for row in tasks.values() if row["left_open"]]
        unanswered = _unanswered(data["left_out"], tasks, there)
        partly = _partly_answered(data.get("partly_answered", []), unanswered, there)
        partly_marked = [row for row in partly if row["people"]]
        partly_open = [row for row in partly if row["left_open"] or row["reason"] == "split"]
        split_answers = {arm: sum(2 * row["solved"][arm] == row["people"] for row in split_tasks) for arm in arm_ids}
        uneven = _uneven(split_answers)
        sampling = data["sampling"]
        if sampling["method"] != SIMPLE_RANDOM_TASKS:
            raise ValueError(f"tasks drawn in an unknown way, {sampling['method']!r}")
        return {
            "path": str(target),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "people": sum(1 for row in data["reviewers"].values() if row.get("answers_started", row["answers_marked"])),
            "answers_marked": sum(row["answers_marked"] for row in data["reviewers"].values()),
            "answers_to_mark": int(data["answers_to_mark"]),
            "tasks_available": int(sampling["tasks_available"]),
            "tasks_picked": len(tasks),
            "tasks_counted": len(marked) - len(split_tasks),
            "not_marked": sum(row["reason"] == "not_marked" for row in tasks.values())
            + sum(row["reason"] == "not_marked" and not row["left_open"] for row in partly),
            "could_not_be_marked": {
                str(reason): int(count) for reason, count in data["left_out"].items() if not isinstance(count, dict)
            },
            "tasks_not_answered": int(data["left_out"][NO_ANSWER]["tasks"]) if unanswered else 0,
            "not_answered": unanswered,
            "undecided": sum(row["reason"] == "undecided" for row in tasks.values()),
            **({"tasks_partly_answered": len(partly)} if partly else {}),
            "tasks_with_a_result": len(marked) + len(partly_marked),
            "tasks_with_two_people": sum(row["people"] > 1 for row in [*marked, *partly_marked]),
            "tasks_disagreed": sum(
                any(0 < n < row["people"] for n in row["solved"].values()) for row in [*marked, *partly_marked]
            ),
            "tasks_split_evenly": len(split_tasks),
            "split_answers": split_answers,
            "split_counts_as_open": uneven,
            "answers_to_settle": sorted(number for row in split_tasks for number in row["answers"]),
            "tasks_left_open": len(open_tasks) + sum(bool(row["left_open"]) for row in partly),
            "open_answers": {
                arm: sum((row["left_open"] or {}).get(arm) == OPEN for row in [*open_tasks, *partly]) for arm in arm_ids
            },
            "open_answers_to_settle": sorted(
                number for row in [*open_tasks, *partly_open, *(split_tasks if uneven else [])] for number in row["answers"]
            ),
            "pass_mark": float(data["pass_mark"]),
            "warnings": [
                {"code": str(w["code"]), "message": str(w["message"])} for w in data["warnings"] if w["code"] in _WARNINGS
            ],
            "results": [*tasks.values(), *partly],
        }
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        if isinstance(exc, ConfigurationError):
            raise
        raise ConfigurationError(f"{target} is a damaged review report ({type(exc).__name__}: {exc}).") from exc


def _is_sound(row: Mapping[str, Any], arm_ids: set[str]) -> bool:
    """Whether a row of the report says in the known form what people found of these models' answers."""
    people, solved = row["people"], row["solved"]
    if not _is_count(people) or not all(_is_count(number) for number in row["answers"]):
        return False
    if people and not all(_is_count(solved[arm]) and solved[arm] <= people for arm in arm_ids):
        return False
    split = bool(people) and any(2 * solved[arm] == people for arm in arm_ids)
    if row["reason"] not in (("split",) if split else (None,) if people else ("not_marked", "undecided")):
        return False
    for points in row["failed_points"].values():
        [(point["text"], point["avoid"]) for point in points]
    if people:
        [(p["id"], p["text"], p["marks"], p["must_pass"], p["avoid"], p["kept"]) for arm in arm_ids for p in row["points"][arm]]
    return _is_left_open(row, arm_ids)


def _uneven(split_answers: Mapping[str, int]) -> bool:
    """Whether people disagreed much more often about one model than about another."""
    most, least = max(split_answers.values()), min(split_answers.values())
    return most >= UNEVEN_SPLITS and most >= 2 * least


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_left_open(row: Mapping[str, Any], arm_ids: set[str]) -> bool:
    """Whether a row says in the known form whose answer was left open, or that nobody's was."""
    found = row["left_open"]
    if found is None:
        return bool(row["reason"] != "undecided")
    return not row["people"] and set(found) == arm_ids and OPEN in found.values() and set(found.values()) <= {
        SOLVED, NOT_SOLVED, OPEN
    }


def _unanswered(left_out: Mapping[str, Any], tasks: Mapping[str, Any], arm_ids: set[str]) -> list[dict[str, Any]]:
    """The tasks of the random part that some model had no answer to. A review of before has only their number."""
    found = left_out.get(NO_ANSWER)
    if not isinstance(found, dict):
        return []
    seen = set(tasks)
    for row in found["drawn"]:
        missing = row["no_answer_from"]
        if row["record_id"] in seen or not missing or not set(missing) <= arm_ids:
            raise ValueError(f"task {row['record_id']!r}")
        seen.add(row["record_id"])
    if not found["drawn"] or not _is_count(found["tasks"]) or found["tasks"] < len(found["drawn"]):
        raise ValueError(f"tasks under {NO_ANSWER!r}")
    return list(found["drawn"])


def _partly_answered(
    rows: Sequence[Mapping[str, Any]], unanswered: Sequence[Mapping[str, Any]], arm_ids: set[str]
) -> list[dict[str, Any]]:
    """What people found of the answers that are there, for tasks that some model had no answer to."""
    missing = {row["record_id"]: set(row["no_answer_from"]) for row in unanswered}
    out = []
    for row in rows:
        lacking = missing.pop(row["record_id"], None)  # a task can't be there twice
        answered = arm_ids - (lacking or set())
        if lacking is None or len(answered) < 2 or not _is_sound(row, answered):
            raise ValueError(f"task {row['record_id']!r}")
        if row["people"] and set(row["solved"]) != answered:
            raise ValueError(f"task {row['record_id']!r}")
        out.append({**row, "no_answer_from": sorted(lacking)})
    return out


def _split_is_open(people: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    """Whether a split on an answer to this task counts as open. Otherwise the task is left out for all models."""
    return row["reason"] == "split" and (people.get("split_counts_as_open", False) or "no_answer_from" in row)


def why_missing(people: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """``{arm_id: {task_id: why people gave no result}}``, for the models that this is about."""
    why: dict[str, dict[str, str]] = {arm: {} for arm in people["open_answers"]}
    for row in people["results"]:
        for arm, state in (row["left_open"] or {}).items():
            if state == OPEN:
                why[arm][row["record_id"]] = LEFT_OPEN
        if _split_is_open(people, row):
            for arm, solved in row["solved"].items():
                if 2 * solved == row["people"]:
                    why[arm][row["record_id"]] = SPLIT
    for row in people["not_answered"]:
        for arm in row["no_answer_from"]:
            why[arm][row["record_id"]] = NOT_MARKED
    return why


def not_asked(people: Mapping[str, Any]) -> set[str]:
    """Tasks without a result that say nothing about a model: people split, or didn't get to them."""
    return {
        row["record_id"] for row in people["results"]
        if row["reason"] and not row["left_open"] and not _split_is_open(people, row)
    }


def marked_by_people(arms: Sequence[ComparisonArm], people: Mapping[str, Any]) -> list[ComparisonArm]:
    """Return copies of the runs that hold the drawn tasks only, with people's results and no others.

    The tasks that a model had no answer to are there too, without a result for this model.

    A judge's results are taken out, so that the two can never mix. ``openbench review create``
    already checked that every model got the same prompt and the same checklist for each of these
    tasks. Changes elsewhere in the tasks don't matter here, so the checks for them are left out.
    """
    rows = {row["record_id"]: row for row in people["results"]}
    names = rows.keys() | {row["record_id"] for row in people["not_answered"]}
    out = []
    for arm in arms:
        evaluations = []
        for evaluation in arm.evaluations:
            items = [item for item in evaluation.individual_results if item.id in names]
            if len(items) != len(names):
                raise ConfigurationError(f"{people['path']} names tasks that {arm.arm_id} doesn't have.")
            items = [
                replace(item, metrics=(
                    _result(rows[item.id], arm.arm_id, split_is_open=_split_is_open(people, rows[item.id]))
                    if item.id in rows else {}
                )) for item in items
            ]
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


def _result(row: Mapping[str, Any], arm_id: str, *, split_is_open: bool = False) -> dict[str, MetricResult]:
    if arm_id in row.get("no_answer_from", ()):
        return {}
    if row["left_open"] and row["left_open"][arm_id] != OPEN:
        # Another model's answer was left open. The task isn't compared, but this result is known.
        solved = row["left_open"][arm_id] == SOLVED
        return {METRIC: MetricResult(METRIC, float(solved), solved, {})}
    if row["reason"] == "split" and split_is_open and 2 * row["solved"][arm_id] != row["people"]:
        solved = 2 * row["solved"][arm_id] > row["people"]  # known too, and the split is on another model
        return {METRIC: MetricResult(METRIC, float(solved), solved, {})}
    if row["reason"]:  # nobody settled it, or people are split evenly on some model's answer
        return {}
    solved = 2 * row["solved"][arm_id] > row["people"]
    points = [{**point, "kept": False} for point in row["failed_points"].get(arm_id, [])]
    details = {"points": points, "all_points": row["points"][arm_id]}
    return {METRIC: MetricResult(METRIC, float(solved), solved, details)}


def _tasks_to_mark(people: Mapping[str, Any]) -> int:
    """The tasks that were drawn, and those that people marked for some of the models only."""
    return int(people["tasks_picked"] + people.get("tasks_partly_answered", 0))


def people_sentences(people: Mapping[str, Any]) -> list[str]:
    """How the marks came about, in words."""
    partly = people.get("tasks_partly_answered", 0)
    counted, picked, available = people["tasks_counted"], people["tasks_picked"], people["tasks_available"]
    who = "1 person" if people["people"] == 1 else f"{people['people']} people"
    out = [f"Marked by {who}, without a judge, from files that don't say which model wrote an answer."]
    if picked < available:
        out.append(f"The {picked:,} tasks were drawn at random from {available:,}.")
        if people["not_answered"] and partly:
            out.append(
                f"{people['tasks_not_answered']:,} more don't have an answer from every model. The same share of those counts "
                f"here: {len(people['not_answered']):,}. People marked the answers that are there"
                + ("" if partly == len(people["not_answered"]) else f" for {partly:,} of them")
                + ", and the missing ones count as open."
            )
        elif people["not_answered"]:
            out.append(
                f"{people['tasks_not_answered']:,} more couldn't be marked, because not every model has an answer. The "
                f"same share of those counts as open here: {len(people['not_answered']):,}."
            )
    else:
        out.append("All tasks that every model answered were included.")
        if partly:
            out.append(
                f"So {'was' if partly == 1 else 'were'} {partly:,} more that not every model answered. People marked the answers "
                "that are there, and the missing ones count as open."
            )
        out.append("If you chose those tasks yourself, the result speaks for them only.")
    if not counted:
        out.append("None of them could be compared.")
    elif counted < _tasks_to_mark(people):
        out.append(
            f"{counted:,} of the {_tasks_to_mark(people):,} could be compared. Chance didn't decide which ones, so the result speaks "
            "for those only."
        )
    if people["tasks_with_two_people"]:
        out.append(
            f"{people['tasks_with_two_people']:,} of the {people['tasks_with_a_result']:,} tasks with a result were "
            f"marked by more than one person. On {people['tasks_disagreed']:,} of them, people disagreed about whether "
            "a model solved the task. A task counts when most of its people agree on every model's answer."
        )
    else:
        out.append(
            "No task was marked by a second person, so this rests on one person's reading of the checklist."
        )
    return out


def unfinished_sentence(people: Mapping[str, Any]) -> str | None:
    """What to say first while some tasks still wait for a person, or ``None``."""
    if not people["not_marked"]:
        return None
    wait = (
        " Finish before you decide. Stopping as soon as a result shows finds a better model by luck too often."
    )
    if people["people"] > 1:
        return (f"Marking isn't finished: on {people['not_marked']:,} of the {_tasks_to_mark(people):,} tasks, nobody "
                f"has marked every model's answer. This result is about the others only.{wait}")
    return (f"Marking isn't finished: {people['answers_marked']:,} of {people['answers_to_mark']:,} answers are "
            f"marked. This result is about {people['tasks_counted']:,} of the {_tasks_to_mark(people):,} tasks.{wait}")


def open_sentence(people: Mapping[str, Any]) -> str | None:
    """Which answers another person should look at, or ``None`` if none counts as open."""
    answers = people["open_answers_to_settle"]
    return settle_sentence(answers, people["people"], listed_in="open_answers_to_settle") if answers else None


def leans_to(people: Mapping[str, Any], candidates: Sequence[str]) -> list[str]:
    """The winner, or the tied models with the most splits, if split tasks were left out and lean that way.

    That is so if clearly more of the splits are about this model than about another one. With three models or
    more, the splits must also be more uneven than chance alone makes them most of the time.
    """
    splits = people["split_answers"]
    most = max(splits[arm] for arm in candidates)
    if len(splits) > 2 and most and _chance_of_uneven(list(splits.values())) > SPLITS_BY_CHANCE:
        return []
    return [
        arm for arm in candidates
        if not people["split_counts_as_open"] and splits[arm] == most
        and most >= max(UNEVEN_SPLITS, MORE_SPLITS * min(count for other, count in splits.items() if other != arm))
    ]


def _chance_of_uneven(counts: Sequence[int]) -> float:
    """How often counts at least this uneven come up if every model is equally likely to be split on.

    The chi-square test for equal counts, as an approximation. The probability has a closed form for
    each whole number of degrees of freedom, so this needs no other library.
    """
    mean, free = sum(counts) / len(counts), len(counts) - 1
    half = sum((count - mean) ** 2 for count in counts) / mean / 2
    odd = free % 2
    tail = math.erfc(math.sqrt(half)) if odd else 0.0
    return tail + math.exp(-half) * math.fsum(half ** (i + odd / 2) / math.gamma(i + odd / 2 + 1) for i in range(free // 2))


def settled_against(
    outcomes: Mapping[str, Mapping[str, float | None]], why: Mapping[str, Mapping[str, str]], arm_id: str
) -> dict[str, dict[str, float | None]]:
    """The outcomes with every split settled against one model: its own as not solved, the others' as solved."""
    return {
        arm: {task: float(arm != arm_id) if why[arm].get(task) == SPLIT else found for task, found in row.items()}
        for arm, row in outcomes.items()
    }


def lean_sentence(people: Mapping[str, Any], names: Mapping[str, str], *, tied: bool = False) -> str:
    """What to say right under a verdict that rests on leaving out the split tasks.

    It compares with the model that has the fewest splits, as the rule does. A third model can have more.
    """
    arm, splits = people["splits_lean_to"], people["split_answers"]
    fewest = min((other for other in splits if other != arm), key=splits.__getitem__)
    return (
        f"This result rests on leaving out {people['tasks_split_evenly']:,} tasks on which people were split, and more of those "
        f"splits are about {names[arm]}{'' if tied else ', which is ahead,'} than about {names[fewest]}. "
        f"If they were settled against {names[arm]}, the result wouldn't hold. "
        f"Let {'a third' if people['people'] == 2 else 'one more'} person settle them before you rely on it."
    )


def settle_sentence(
    answers: Sequence[int], people: int, folder: str | None = None, *, listed_in: str = "answers_to_settle"
) -> str:
    """Which answers one more person should mark. It names no model, so that person may read it.

    With the ``folder`` of the review it ends with the command, which asks for every one of them.
    """
    if folder is not None:
        numbers = " ".join(map(str, answers))
        return (
            f"To settle these tasks, let {'a third' if people == 2 else 'one more'} person mark just the answers to them:\n"
            f"  openbench review mark {folder} --reviewer NAME --only {numbers}"
        )
    which = (
        f"just answer {_listed([str(number) for number in answers])} of the review ('openbench review mark' with --only)"
        if len(answers) <= _NAMED_ANSWERS
        else f"just the {len(answers):,} answers under '{listed_in}' in the JSON of the verdict"
    )
    return (
        f"To settle these tasks, let {'a third' if people == 2 else 'one more'} person mark {which}. "
        "Mark all the answers listed, not only the empty ones."
    )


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
    split = people["tasks_split_evenly"]
    partly = people.get("counted_for_some_pairs", {})  # those count for the other models
    undecided, evenly = people["undecided"] - partly.get("undecided", 0), split - partly.get("split", 0)
    left_out = people["not_marked"] + undecided + evenly
    if left_out:
        reasons = [
            (f"{count:,} " if count < left_out else "") + f"because {text}" for count, text in (
                (people["not_marked"], "nobody marked every model's answer"),
                (undecided, "a point that decides was left open or unsure"),
                (evenly, "people were split evenly on them"),
            ) if count
        ]
        out.append({
            "code": "tasks_not_settled_by_people",
            "message": f"Left out: {left_out:,} of the {_tasks_to_mark(people):,} tasks to mark, "
                       f"{_listed(reasons)}."
                       + (" If those are the hard ones, the result speaks for the easier tasks only."
                          if people["tasks_counted"] else ""),
        })
    if split:
        out.append({"code": "people_split_evenly", "message": _split_message(people)})
    if tied:
        out.append({
            "code": "slips_favour_a_tie",
            "message": "Slips in marking make models look more alike than they are, so a tie is only as good as the marking.",
        })
    return [*out, *people["warnings"]]


def _split_message(people: Mapping[str, Any]) -> str:
    """For which models people were split, and what that can do to the result."""
    split, marked = people["tasks_split_evenly"], people["tasks_with_a_result"]
    by_model = sorted(people["split_answers"].items(), key=lambda pair: -pair[1])
    (first, answers), *others = by_model
    counts = [f"{answers:,} {'answer' if answers == 1 else 'answers'} of {first}", *(f"{n:,} of {arm}" for arm, n in others)]
    text = [f"People were split evenly on {_listed(counts)}."]
    if people["split_counts_as_open"]:
        most, least = by_model[0][0], by_model[-1][0]
        text.append(
            f"People disagreed much more often about {most} than about {least}. That can count against {most} or for it, "
            "so these answers count as open: a result is only given if it holds whichever way they are settled."
        )
    if people["tasks_counted"] and split >= MANY_SPLIT * marked:
        text.append(
            f"With {split:,} of {marked:,} tasks split, the result rests on the tasks that are easier to mark."
        )
    if not people["split_counts_as_open"]:  # otherwise they stand with the open answers, under the verdict
        text.append(settle_sentence(people["answers_to_settle"], people["people"]))
    return " ".join(text)


def _listed(parts: Sequence[str]) -> str:
    return " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)
