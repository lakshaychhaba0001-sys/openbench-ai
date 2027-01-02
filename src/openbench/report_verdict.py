"""The verdict as a report that anyone can read, in Markdown, JSON and HTML (v0.6.0).

:func:`verdict_report` reads stored runs and adds to the verdict of :mod:`openbench.verdict` what
someone needs to act on it: cost and time, the tasks on which the models differed, how the judge
was checked, warnings and provenance. :func:`render_verdict` writes the result.

* The JSON is the source of truth. It has every field of the verdict, plus ``runs``, ``spend``,
  ``differences``, ``task_by_task``, ``judges``, ``review`` and ``provenance``.
* Markdown and HTML are made from one list of blocks, so they always say the same.
* No format holds the folder of a file, because that can show the name of whoever made the report.
* Every sentence about which model did better comes from ``verdict.describe`` or, for corrected
  rates, from the judge check. This module writes none.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from itertools import combinations, product, zip_longest
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.cost_difference import (
    cost_block,
    cost_differences,
    missing_answers,
    missing_sentence,
    money,
)
from openbench.exceptions import ConfigurationError
from openbench.itemscores import INVALID, METRIC_UNAVAILABLE, MISSING, collect_item_scores
from openbench.jsonread import read_json
from openbench.judge_check import FEW_TASKS
from openbench.judging import help_without_judge
from openbench.looks import cut_to_look, decide_looks, look_lines, look_of, stored_test
from openbench.missing_marks import (
    NO_USE_ASKING_AGAIN,
    folder_option,
    judge_may_say_more,
    what_to_fill_in,
)
from openbench.people_verdict import METRIC as PEOPLE
from openbench.people_verdict import (
    lean_sentence,
    leans_to,
    load_people,
    marked_by_people,
    not_asked,
    open_sentence,
    people_sentences,
    people_warnings,
    settled_against,
    unfinished_sentence,
    why_missing,
)
from openbench.points import evidence, shorten
from openbench.provenance import arm_inputs, provenance_block
from openbench.reuse import AnswerDays, answer_days
from openbench.shell import command_line
from openbench.spend import NOT_MEASURED, arm_spend, stored_rates
from openbench.stats import BINARY_EXACT_MAX_N
from openbench.terminal import without_controls
from openbench.verdict import (
    BETTER,
    TIED,
    CostView,
    _loser,
    _names,
    _points,
    compared_tasks,
    decide,
    describe,
    fewest_tasks,
    in_doubt,
    missing_results_help,
    on_same_tasks,
    outcomes_from_arms,
    result_holds,
    use_costs,
)

if TYPE_CHECKING:
    from openbench.experiments import ExperimentManager
    from openbench.paired import ComparisonArm
    from openbench.performance import PricingConfig

FORMATS = ("markdown", "json", "html")
#: How many tasks "Where the models differed" shows.
SHOWN_TASKS = 10
#: How many answers that failed only for a "must not" point are on the page. The JSON report has all.
SHOWN_ANSWERS = 30
#: A quote of the judge is cut to this many characters.
_QUOTE_LENGTH = 160
#: With more models than this, the many pairs of costs stand in the details.
_COSTS_ON_PAGE = 3
JUDGE_NOT_CHECKED = "This judge hasn't been checked against people."

#: A longer question is shown by its start and its end, where the actual question often is.
_PROMPT_LENGTH = 180
_PROMPT_START = 60
_RESULT_WORDS = {"better": "better", "tied": "tied", "not_settled": "not settled"}
_REVIEW_BLOCKS = ("judge_check", "corrected_rates")
#: Warnings of a review report that are about the fine print. All others stand in the judge section.
_FINE_PRINT = {"few_differences", "no_difference_seen", "outside_0_to_1", "few_resamples", "no_judge", "mock_provider"}
#: What to say for an amount that isn't there, by the reason that :func:`arm_spend` gives.
_NO_COST = {"no prices": "no price given", "no run data": NOT_MEASURED, NOT_MEASURED: NOT_MEASURED}
#: How a point of a checklist starts in a table, by whether it is a must and whether it is to be avoided.
_LABELS = {(True, False): "Must: ", (True, True): "Must not: ", (False, True): "Should not: ", (False, False): ""}
#: From this many tasks on, a point that a model failed again and again is named.
_OFTEN = 3


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------


def verdict_report(
    arms: Sequence[ComparisonArm],
    manager: ExperimentManager | None,
    *,
    gap: float,
    metric: str = "checklist_solved",
    alpha: float = 0.05,
    resamples: int = 10_000,
    analysis_seed: int = 0,
    review: str | Path | None = None,
    people: str | Path | None = None,
    prices: Mapping[str, PricingConfig] | None = None,
) -> dict[str, Any]:
    """Return the verdict on stored runs with everything the report shows.

    ``manager`` reads the cost and time of the runs. ``review`` is the JSON report of people's
    marks on these runs. Costs and times cover the compared tasks only, so that every model is
    priced for the same work. A model whose cost is only partly known has no say in which tied
    model costs less.

    ``people`` is the JSON report of people's marks too, but here their marks alone decide, and
    a judge's marks aren't used. It can't be combined with ``review``.

    ``prices``, by arm ID, take the place of the prices stored with the runs. They make runs from
    different days comparable, and they can be added when the runs had none.
    """
    test = stored_test(arms, metric=metric, gap=gap, alpha=alpha)
    if test and (people is not None or review is not None):
        raise ConfigurationError(
            "People's marks can't be combined with a test with planned early looks. The judge's marks decided when it "
            "stopped, and people see only some of the tasks."
        )
    by_hand: dict[str, Any] | None = None
    if people is not None:
        if review is not None:
            raise ConfigurationError(
                "Use either people's marks alone (--people) or the judge's marks, checked by people (--review)."
            )
        if metric != "checklist_solved":
            raise ConfigurationError(f"--people takes the place of a metric, so it can't be combined with '{metric}'.")
        by_hand = load_people(people, [a.arm_id for a in arms])
        by_hand["judges_not_used"] = _judges(arms, metric)
        runs = arms
        arms = marked_by_people(runs, by_hand)
    # What people are split on, or didn't get to, says nothing about a model. It is told in their own words.
    left_out = not_asked(by_hand) if by_hand else ()
    outcomes, details = outcomes_from_arms(
        arms, metric, not_asked=left_out, by_people=why_missing(by_hand) if by_hand else None, with_looks=test is not None
    )
    look = look_of(test, outcomes) if test else None
    if test:
        # The report covers the tasks up to the look that decides, and nothing that came after it.
        arms = cut_to_look(arms, test.test, look.look if look else 0)
        outcomes, details = outcomes_from_arms(arms, metric, with_looks=True)
    arms = sorted(arms, key=lambda a: a.arm_id)
    judges = _judges(arms, metric)
    # Read first: a wrong file is told before the tests, which can take a while.
    checked = _load_review(review, metric, [a.arm_id for a in arms], judges) if review is not None else None
    counted = compared_tasks(outcomes, details)
    tasks = sorted(set().union(*counted.values()))
    prices = prices or {}
    spend = {
        a.arm_id: arm_spend(a, manager, metric=metric, task_ids=set(tasks) or None, pricing=prices.get(a.arm_id))
        for a in arms
    }
    costs: dict[str, CostView] = {
        arm_id: (row["cost_per_task"], row["currency"])
        for arm_id, row in spend.items()
        if row["cost_note"] is None and row["cost_per_task"] is not None and row["currency"]
    }
    payload = decide_looks(test, look, outcomes, details=details, costs=costs) if test else decide(
        outcomes, gap=gap, alpha=alpha, costs=costs, resamples=resamples,
        analysis_seed=analysis_seed, details=details,
    )
    if checked:
        checked.update(_doubt(checked["corrected_rates"], payload))
        payload["review"] = checked  # a result that is in doubt recommends no model
    order = [m["arm_id"] for m in payload["models"]]
    by_id = {a.arm_id: a for a in arms}
    parameters = {
        "metric": metric, "gap": payload["gap"], "alpha": payload["alpha"], "resamples": resamples,
        "review_sha256": checked["sha256"] if checked else None,
        **({"people_sha256": by_hand["sha256"]} if by_hand else {}),
    }
    if by_hand:
        by_hand["splits_lean_to"] = _splits_lean_to(payload, by_hand, runs)
        by_hand["rests_on_splits"] = by_hand["splits_lean_to"] is not None
        by_hand["tasks_counted"] = len(tasks)  # fewer than people settled if some repetitions have no answer
        partly = {t for t in tasks if any(outcomes[a][t] is None for a in outcomes)}
        if partly:  # with three models or more, for the pairs without the open answer
            by_hand["counted_for_some_pairs"] = Counter(
                row["reason"] for row in by_hand["results"] if row["record_id"] in partly and "no_answer_from" not in row
            )
        # Said below in the words that fit people's marks.
        payload["warnings"] = [w for w in payload["warnings"] if w["code"] != "tasks_left_out"] + people_warnings(
            by_hand, tied=payload["outcome"] == "tied"
        )
    if payload["missing"] and not by_hand:
        from openbench.missing_marks import only_out_of_room

        # Marks that are missing although the judge did reply. It would say the same again.
        open_marks = [by_id[a] for a, count in payload["missing"]["by_model"].items() if count.get("no_mark")]
        if open_marks and not any(judge_may_say_more(arm.evaluations) for arm in open_marks):
            payload["missing"]["judge_would_repeat"] = True
        failed = [a for a, count in payload["missing"]["by_model"].items() if count.get("request_failed")]
        if manager is not None and failed and all(only_out_of_room(manager, a) for a in failed):
            payload["missing"]["needs_more_tokens"] = True
    payload["warnings"] += _spend_warnings(payload, spend) + _mismatch(checked, payload, outcomes)
    # Also writes the sentences: a warning can say why no cost decides a tie.
    use_costs(payload, cost_differences(
        # People's marks can be for some of the tasks only. The costs are known for all of them.
        runs if by_hand else arms, manager, combinations([a.arm_id for a in arms], 2), prices=prices,
        resamples=resamples, analysis_seed=analysis_seed,
    ))
    notes = _user_notes(arms)
    commands = _commands_for_gaps(payload, arms, manager) if manager is not None else []
    if by_hand:
        by_hand["path"] = Path(by_hand["path"]).name
    differences_in_cost = payload.pop("cost_differences")  # stands below, with the costs
    payload.pop("review", None)  # the same
    added: dict[str, Any] = {}
    # Answers that someone pasted in or imported have no price and no day.
    asked = [a for a in order if manager is not None and requested_by_openbench(by_id[a])]
    repriced = [a for a in asked if a in prices and _is_new_price(by_id[a], manager, prices[a])]
    if repriced:
        parameters["prices"] = {a: prices[a].to_dict() for a in repriced}
        added["repriced"] = repriced
    days = {a: answer_days(by_id[a].run_records) for a in asked}
    if any(d.undated for d in days.values()) or len({day for d in days.values() for day in d.days}) > 1:
        added["answered_on"] = [{"arm_id": a, "days": list(d.days), "undated": d.undated} for a, d in days.items()]
        payload["warnings"].append(_days_warning(days, _names(payload)))
    report = {
        **payload,
        **({"user_notes": notes} if notes else {}),
        **({"commands_for_gaps": commands} if commands else {}),
        **({"review_command": _review_command(order, manager)} if judges and manager is not None and not by_hand else {}),
        **({"people": by_hand} if by_hand else {}),
        **added,
        "runs": [
            {
                **by_id[a].summary(),
                "tasks_with_result": sum(v is not None for v in outcomes[a].values()),
            }
            for a in order
        ],
        "spend": [spend[a] for a in order],
        "cost_differences": differences_in_cost,
        "differences": _differences([by_id[a] for a in order], outcomes, tasks, metric, by_hand is not None),
        "task_by_task": (
            _task_by_task([by_id[a] for a in order], outcomes, tasks, metric, by_hand is not None)
            if len(tasks) < fewest_tasks(len(arms), payload["alpha"]) else []
        ),
        **({"failed_only_by_must_not": only} if (
            only := [] if by_hand else _only_by_must_not([by_id[a] for a in order], outcomes, tasks, metric)
        ) else {}),
        "judges": judges,
        "review": checked,
        "provenance": provenance_block(parameters=parameters, inputs=_inputs(arms), analysis_seed=analysis_seed),
    }
    return {**report, "notices": [text for _, text in _notices(report)]}


def _review_command(arm_ids: Sequence[str], manager: ExperimentManager) -> str:
    """How to let people mark some of the answers."""
    return command_line(["openbench", "review", "create", "--runs", *arm_ids, "--output", "review", *folder_option(manager)])


def _splits_lean_to(
    payload: Mapping[str, Any], people: Mapping[str, Any], arms: Sequence[ComparisonArm]
) -> str | None:
    """The winner or the tied model that more of the splits are about, if the result rests on leaving them out."""
    if payload["outcome"] not in (BETTER, TIED):
        return None
    leaning = leans_to(people, [m["arm_id"] for m in payload["models"] if m["candidate"]])
    if not leaning:
        return None
    people = {**people, "split_counts_as_open": True}
    why = why_missing(people)
    outcomes, details = outcomes_from_arms(
        marked_by_people(arms, people), PEOPLE, not_asked=not_asked(people), by_people=why
    )
    for arm in leaning:
        # A tie could break either way. Only the way that the sentence names counts, as for a winner.
        settled = outcomes if payload["outcome"] == BETTER else settled_against(outcomes, why, arm)
        if not result_holds(payload, settled, details):
            return arm
    return None


def _inputs(arms: Sequence[ComparisonArm]) -> list[dict[str, Any]]:
    """:func:`arm_inputs` without folders. A dataset can be named after the folder that it is in."""
    out = arm_inputs(list(arms))
    for row in out:
        row["datasets"] = [(name.rsplit("/", 1)[-1], *rest) for name, *rest in row["datasets"]]
    return out


def _warning(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _user_notes(arms: Sequence[ComparisonArm]) -> dict[str, str]:
    """What the user wrote about answers they pasted in, by run or group ID."""
    found = {}
    for arm in arms:
        sources = [ev.inference_config.get("import") for ev in arm.evaluations]
        given = [source.get("note") for source in sources if isinstance(source, dict)]
        texts = [text for text in dict.fromkeys(given) if isinstance(text, str) and text.strip()]
        if texts:
            found[arm.arm_id] = "; ".join(texts)
    return found


def _commands_for_gaps(
    payload: Mapping[str, Any], arms: Sequence[ComparisonArm], manager: ExperimentManager
) -> list[dict[str, str]]:
    """The commands that get the missing results, where these may help."""
    from openbench.missing_marks import only_out_of_room, resume_command

    if not missing_results_help(payload):
        return []
    missing = payload["missing"]
    found = []
    by_judge = help_without_judge(payload.get("metric")) is None
    for gets, count in (("answers", "request_failed"), *([("marks", "no_mark")] if by_judge else [])):
        for arm in arms:
            if missing["by_model"].get(arm.arm_id, {}).get(count):
                if gets == "marks" and not judge_may_say_more(arm.evaluations):
                    continue
                if gets == "answers" and only_out_of_room(manager, arm.arm_id):
                    continue  # it would be paid for again and come back empty again
                command = resume_command(manager, arm.arm_id, marks=gets == "marks")
                if command:
                    found.append({"arm_id": arm.arm_id, "gets": gets, "command": command})
    if by_judge and any(missing["by_model"].get(a.arm_id, {}).get("no_mark") and not judge_may_say_more(a.evaluations) for a in arms):
        # Two judges can be strict in different ways, so the other one marks every run of the report.
        found += [
            {"arm_id": arm.arm_id, "gets": "other_marks", "command": command_line([
                "openbench", "runs", "resume", arm.arm_id, "--judge-model", "PROVIDER=NAME", *folder_option(manager),
            ])} for arm in arms
        ]
    return found


def requested_by_openbench(arm: ComparisonArm) -> bool:
    """Whether OpenBench asked for some of these answers itself, instead of reading them from a file."""
    return any(record.get("execution_origin") == "provider_executed" for record in arm.run_records)


def _is_new_price(arm: ComparisonArm, manager: ExperimentManager | None, pricing: PricingConfig) -> bool:
    """Whether some run of this arm was stored with other prices, or with none."""
    if manager is None:
        return False
    now = stored_rates({"estimated_cost": pricing.to_dict()}, None)
    return any(
        stored_rates(manager.load_performance(str(r["run_id"])), r.get("execution_configuration")) != now
        for r in arm.run_records
    )


def _days_warning(days: Mapping[str, AnswerDays], names: Mapping[str, str]) -> dict[str, str]:
    given = ", ".join(f"{names[a]} on {d}" for a, d in days.items())
    return _warning(
        "answers_from_different_days",
        f"Not all answers are from the same day: {given}. A hosted model can change behind the same name.",
    )


def _spend_warnings(
    payload: Mapping[str, Any], spend: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, str]]:
    """Say why a cost that the table shows wasn't used."""
    names = _names(payload)
    partly = [names[a] for a in names if spend[a]["cost_note"] and spend[a]["cost_per_task"] is not None]
    never = [names[a] for a in names if spend[a]["cost_note"] == NOT_MEASURED]
    uncounted = [names[a] for a in names if spend[a]["cost_note"] == "no token counts"]
    if payload["outcome"] != "tied":
        return []
    out = []
    if partly:
        out.append(_warning(
            "cost_partly_known",
            f"The cost of {', '.join(partly)} is only partly known, because some answers have no price or no "
            "token counts. So it isn't used to say which model costs less.",
        ))
    if uncounted:
        out.append(_warning(
            "cost_not_measured",
            f"The cost of {', '.join(uncounted)} isn't known, because the answers came without token counts. So "
            "cost can't decide between the tied models.",
        ))
    if never:
        out.append(_warning(
            "cost_not_measured",
            f"The cost of {', '.join(never)} wasn't measured, because OpenBench didn't request the answers. So "
            "cost can't decide between the tied models.",
        ))
    return out


def _judges(arms: Sequence[ComparisonArm], metric: str) -> list[str]:
    """Names of the AI judges behind this metric. Empty when the metric uses none."""
    found: set[str] = set()
    for arm in arms:
        for evaluation in arm.evaluations:
            for entry in evaluation.metrics_used:
                judge = entry.get("judge") if isinstance(entry, dict) and entry.get("name") == metric else None
                if isinstance(judge, dict):
                    found.add(f"{judge.get('provider', 'unknown')}/{judge.get('model_name', 'unknown')}")
    return sorted(found)


def _differences(
    arms: Sequence[ComparisonArm],
    outcomes: Mapping[str, Mapping[str, float | None]],
    tasks: Sequence[str],
    metric: str,
    by_hand: bool = False,
) -> dict[str, Any]:
    """Tasks that some models solved and others didn't, a few from each kind of difference."""
    kinds: dict[tuple[int, ...], list[str]] = {}  # for each model 1 (solved), 0 (not solved) or -1 (no result)
    for task in tasks:
        kind = tuple(-1 if (found := outcomes[a.arm_id][task]) is None else int(found) for a in arms)
        if {0, 1} <= set(kind):
            kinds.setdefault(kind, []).append(task)
    # One task from each kind in turn, so that no direction fills the table on its own.
    turns = zip_longest(*(kinds[k] for k in sorted(kinds, reverse=True)))
    shown = sorted([t for turn in turns for t in turn if t is not None][:SHOWN_TASKS])
    prompts = {i.id: " ".join(i.prompt.split()) for i in arms[0].evaluations[0].individual_results}
    shared = os.path.commonprefix(list(prompts.values())) if len(prompts) > 1 else ""
    categories = {i.id: i.category for i in arms[0].evaluations[0].individual_results}
    results = _results(arms, outcomes, shown, metric, by_hand)
    rows = []
    for task in shown:
        for arm in arms:
            solved = results[task][arm.arm_id]["solved"]
            points = _failed_points(arm, task, metric) if not solved else {"missed": [], "did_but_must_not": [], "quotes": []}
            quotes = points.pop("quotes")
            # In the order of "did_but_must_not", with null where the judge gave none.
            results[task][arm.arm_id].update({**points, **({"quotes": quotes} if any(quotes) else {})})
        rows.append({
            "task_id": task, "category": categories.get(task, ""),
            "prompt": _excerpt(prompts.get(task, ""), shared), "results": results[task],
        })
    return {
        "tasks": sum(map(len, kinds.values())),
        "kinds": [
            {
                "solved_by": [a.arm_id for a, found in zip(arms, kind, strict=True) if found == 1], "tasks": len(kinds[kind]),
                **({"no_result": [a.arm_id for a, found in zip(arms, kind, strict=True) if found == -1]} if -1 in kind else {}),
            }
            for kind in sorted(kinds, reverse=True)
        ],
        "often_failed": [row for a in arms if (row := _often_failed(a, outcomes[a.arm_id], tasks, metric))],
        "shown": rows,
    }


def _task_by_task(
    arms: Sequence[ComparisonArm],
    outcomes: Mapping[str, Mapping[str, float | None]],
    tasks: Sequence[str],
    metric: str,
    by_hand: bool = False,
) -> list[dict[str, Any]]:
    """What each model kept and missed on every compared task, for a page about a few tasks.

    ``kept`` counts the answers that kept a point, and ``decided`` those with a mark for it. They
    differ from the number of answers when a reply was unusable or a point has no mark.
    """
    prompts = {i.id: " ".join(i.prompt.split()) for i in arms[0].evaluations[0].individual_results}
    shared = os.path.commonprefix(list(prompts.values())) if len(prompts) > 1 else ""
    results = _results(arms, outcomes, tasks, metric, by_hand)
    rows = []
    for task in tasks:
        points: dict[str, dict[str, Any]] = {}
        for arm in arms:
            marks: set[tuple[Any, Any]] = set()
            for evaluation in arm.evaluations[:1] if by_hand else arm.evaluations:
                for item in evaluation.individual_results:
                    if item.id == task and item.right_refusal:
                        results[task][arm.arm_id]["right_refusal"] = True
                    usable = item.id == task and metric in item.metrics and item.is_valid_response
                    details = item.metrics[metric].details if usable else {}
                    found = details.get("all_points", details.get("points"))
                    if isinstance(found, list):
                        marks.add((details.get("marks_earned"), details.get("marks_available")))
                        for point in found:
                            row = points.setdefault(str(point.get("id", point["text"])), {
                                "text": str(point["text"]), "avoid": bool(point.get("avoid")),
                                "must_pass": bool(point.get("must_pass")),
                                "models": {a.arm_id: {"kept": 0, "decided": 0} for a in arms},
                            })
                            row["models"][arm.arm_id]["kept"] += point.get("kept") is True
                            row["models"][arm.arm_id]["decided"] += point.get("kept") is not None
                            if point.get("avoid") and point.get("kept") is False and (quote := _quote(point)):
                                row["models"][arm.arm_id].setdefault("quote", quote)  # of the first such answer
            # With repetitions, the marks can differ from one answer to the next.
            earned, available = next(iter(marks)) if len(marks) == 1 else (None, None)
            results[task][arm.arm_id].update(marks_earned=earned, marks_available=available)
        rows.append({
            "task_id": task, "prompt": _excerpt(prompts.get(task, ""), shared),
            "results": results[task], "points": list(points.values()),
        })
    return rows


def _results(
    arms: Sequence[ComparisonArm],
    outcomes: Mapping[str, Mapping[str, float | None]],
    tasks: Sequence[str],
    metric: str,
    by_hand: bool = False,
) -> dict[str, dict[str, dict[str, Any]]]:
    """``{task_id: {arm_id: whether and how often the model solved the task}}``."""
    out: dict[str, dict[str, dict[str, Any]]] = {task: {} for task in tasks}
    for arm in arms:
        seen = collect_item_scores(arm.evaluations, metric)
        for task in tasks:
            statuses, values = seen[task].statuses, seen[task].values
            if by_hand:  # people's result is for the task as a whole, not for each repetition
                statuses, values = statuses[:1], values[:1]
            out[task][arm.arm_id] = {
                "solved": bool(outcomes[arm.arm_id][task]),
                **({"no_result": True} if outcomes[arm.arm_id][task] is None else {}),
                "solved_repetitions": sum(v == 1.0 for v in values),
                "repetitions": sum(v is not None or s == INVALID for v, s in zip(values, statuses, strict=True)),
                "repetitions_without_result": sum(s in (MISSING, METRIC_UNAVAILABLE) for s in statuses),
                "unusable_reply": INVALID in statuses,
            }
    return out


def _often_failed(
    arm: ComparisonArm, outcomes: Mapping[str, float | None], tasks: Sequence[str], metric: str
) -> dict[str, Any] | None:
    """The checklist points behind more than half of the tasks that a model didn't solve, if any."""
    unsolved = [task for task in tasks if outcomes[task] == 0.0]
    failed = [_failed_points(arm, task, metric) for task in unsolved]
    missed = Counter(text for points in failed for text in set(points["missed"]))
    did = Counter(text for points in failed for text in set(points["did_but_must_not"]))
    most = max([*missed.values(), *did.values()], default=0)
    if most < _OFTEN or 2 * most <= len(unsolved):
        return None
    return {
        "arm_id": arm.arm_id, "tasks": most, "not_solved": len(unsolved),
        "missed": sorted(text for text, count in missed.items() if count == most),
        "did_but_must_not": sorted(text for text, count in did.items() if count == most),
    }


def _excerpt(prompt: str, shared: str) -> str:
    """A question short enough for a table, without the instructions that every task starts with."""
    if len(prompt) <= _PROMPT_LENGTH:
        return prompt
    skip = shared.rfind(" ") + 1  # whole words only
    rest = prompt[skip:]
    before = "... " if skip else ""
    if len(rest) <= _PROMPT_LENGTH:
        return before + rest
    start = rest[:_PROMPT_START].rsplit(" ", 1)[0]
    end = rest[-(_PROMPT_LENGTH - _PROMPT_START):].split(" ", 1)[-1]
    return f"{before}{start} ... {end}"


def _quote(point: Mapping[str, Any]) -> str | None:
    """What the judge copied from the answer, on one line and fit for a page or a terminal."""
    found = evidence(dict(point))
    return shorten(without_controls(" ".join(found.split())), _QUOTE_LENGTH) if found else None


def _only_by_must_not(
    arms: Sequence[ComparisonArm], outcomes: Mapping[str, Mapping[str, float | None]], tasks: Sequence[str], metric: str
) -> list[dict[str, Any]]:
    """Tasks that a model failed only for the "must not" points that the judge found in its answer.

    One misread sentence is enough to fail such an answer, also when no other model solved the task. With
    repetitions, it is the first of the answers like that.
    """
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for arm in arms:
        for evaluation in arm.evaluations:
            for item in evaluation.individual_results:
                result = item.metrics.get(metric)
                if (item.id, arm.arm_id) in found or result is None or result.score != 0.0:
                    continue
                if outcomes[arm.arm_id].get(item.id) != 0.0:
                    continue
                points = _broken_must_nots(result.details)
                if points:
                    found[item.id, arm.arm_id] = {
                        "task_id": item.id, "arm_id": arm.arm_id,
                        "points": [{"text": str(p.get("text")), "quote": _quote(p)} for p in points],
                    }
    return [found[task, arm.arm_id] for task in tasks for arm in arms if (task, arm.arm_id) in found]


def _broken_must_nots(marks: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The broken "must not" points of an answer that has failed for nothing else, if it is one.

    A point without a mark isn't a reason: without the "must not", such an answer has no result yet.
    """
    points = marks.get("points")
    if not isinstance(points, list) or not isinstance(marks.get("pass_mark"), (int, float)):
        return []
    broken = [p for p in points if p.get("must_pass") and p.get("kept") is False]
    if not all(p.get("avoid") for p in broken):
        return []
    at_best = marks["marks_earned"] + sum(p["marks"] for p in points if p in broken or p.get("kept") is None)
    return broken if at_best >= marks["pass_mark"] * marks["marks_available"] - 1e-9 else []


def _failed_points(arm: ComparisonArm, task: str, metric: str) -> dict[str, list[Any]]:
    """The checklist points behind the first answer that wasn't solved."""
    for evaluation in arm.evaluations:
        for item in evaluation.individual_results:
            result = item.metrics.get(metric) if item.id == task else None
            points = result.details.get("points") if result is not None and result.score == 0.0 else None
            if isinstance(points, list):
                failed = [p for p in points if isinstance(p, dict) and p.get("kept") is False]
                return {
                    "missed": [str(p.get("text")) for p in failed if not p.get("avoid")],
                    "did_but_must_not": [str(p.get("text")) for p in failed if p.get("avoid")],
                    "quotes": [_quote(p) for p in failed if p.get("avoid")],
                }
    return {"missed": [], "did_but_must_not": [], "quotes": []}


def _load_review(
    path: str | Path, metric: str, arm_ids: Sequence[str], judges: Collection[str]
) -> dict[str, Any]:
    """Read people's marks from a review report and check that they belong to these runs."""
    if not judges:
        raise ConfigurationError(
            f"--review shows how people checked an AI judge, but '{metric}' was scored without one."
        )
    target = Path(path)
    raw = target.read_bytes()
    try:
        data = read_json(raw.decode("utf-8"))
    except ValueError as exc:
        raise ConfigurationError(f"{target} isn't a JSON file: {exc}") from exc
    # The two results may stand alone, or side by side in one report.
    places = [data, *data.values()] if isinstance(data, dict) else []
    found = {
        name: next((p for p in places if isinstance(p, dict) and p.get("analysis") == name), None)
        for name in _REVIEW_BLOCKS
    }
    check, corrected = found["judge_check"], found["corrected_rates"]
    if check is None and corrected is None:
        raise ConfigurationError(f"{target} isn't a review report: it holds no check of the judge.")
    here = set(arm_ids)
    try:
        there = {m["arm_id"] for m in corrected["models"]} if corrected else set((check or {})["by_model"])
        if there != here:
            raise ConfigurationError(
                f"{target} is about other runs ({', '.join(sorted(there))}). "
                f"Make a review report for {', '.join(arm_ids)}."
            )
        # ``openbench review report`` lists the warnings of both results and some of its own.
        whole = data if data.get("analysis") == "checklist_review" else None
        warnings = [
            _warning(str(w["code"]), str(w["message"]))
            for block in ([whole] if whole else [check, corrected]) if block for w in block["warnings"]
        ]
        review = {
            "path": target.name, "sha256": hashlib.sha256(raw).hexdigest(),
            "judge_check": check, "corrected_rates": corrected, "warnings": warnings,
        }
        # Everything the report prints is read once here, so that a damaged file fails now.
        names = {arm_id: arm_id for arm_id in arm_ids}
        for doubt in (True, False):
            shown = {"judges": judges, "metric": metric, "review": {**review, "in_doubt": doubt}}
            _judge_blocks(shown, names)
            _judge_details(shown, names)
        if corrected is not None:
            for (a, b), result in product(combinations(sorted(here), 2), (TIED, BETTER)):
                trial = {"gap": 0.1, "pairs": [{"a": a, "b": b, "result": result, "only_a": 1, "only_b": 0}]}
                if _doubt(corrected, trial)["not_confirmed_yet"]:
                    _not_confirmed_sentence(corrected)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ConfigurationError(f"{target} is a damaged review report ({type(exc).__name__}: {exc}).") from exc
    return review


def _doubt(corrected: Mapping[str, Any] | None, payload: Mapping[str, Any]) -> dict[str, bool]:
    """Whether people's marks speak against what the verdict says about some pair, or only can't confirm it.

    They speak against a "better" when they put another model ahead, or when the lead could be chance
    after the correction. Two models that aren't told apart are nearly level, so that any correction can
    swap them. There, people's marks speak against the result only if the corrected range leaves out both
    zero and the judge's own difference, or if a tied pair is as far apart as the gap after the correction.
    With very few marked tasks nobody can say, and the judge section warns about that instead.

    With three models or more, only the pairs that the result rests on count (:func:`_rests_on`).

    Answers that people left open make the correction vague. If a "better" could be chance only for that
    reason, and not on the tasks that people settled, it is ``not_confirmed_yet`` and not ``in_doubt``.
    """
    found = {"in_doubt": False, "not_confirmed_yet": False}
    if not corrected or corrected["tasks_marked"] < FEW_TASKS:
        return found
    after = {(q["a"], q["b"]): q for q in corrected["pairs"]}
    against = {  # what speaks against each pair, taken alone
        (p["a"], p["b"]): _against(after[p["a"], p["b"]], p["result"], payload["gap"])
        for p in payload["pairs"] if not p.get("gaps_decide")  # held back for marks that the correction lacks too
    }
    for pair in payload["pairs"]:
        what = against.get((pair["a"], pair["b"]))
        if what and _rests_on(pair, payload["pairs"], against, after[pair["a"], pair["b"]]):
            found[what] = True
    return {**found, "not_confirmed_yet": found["not_confirmed_yet"] and not found["in_doubt"]}


def _against(row: Mapping[str, Any], result: str, gap: float) -> str | None:
    if result != BETTER:
        return "in_doubt" if _tells_apart(row, gap if result == TIED else None) else None
    if not _takes_lead_away(row):
        return None
    settled = row.get("without_open_tasks")
    vague = settled is not None and not row["order_changed"] and not _takes_lead_away(settled)
    return "not_confirmed_yet" if vague else "in_doubt"


def _rests_on(
    pair: Mapping[str, Any], pairs: Sequence[Mapping[str, Any]],
    against: Mapping[tuple[str, str], str | None], row: Mapping[str, Any],
) -> bool:
    """Whether the result would be another one without what the verdict says about this pair."""
    beaten = [p for p in pairs if p["result"] == BETTER]
    out = {_loser(p) for p in beaten}
    leading = {a for p in pairs for a in (p["a"], p["b"])} - out
    inside = leading & {pair["a"], pair["b"]}
    if pair["result"] == BETTER:
        # A winner has to be better than each of the others. Else one better model is enough to be out.
        return leading == inside or not any(
            _loser(p) == _loser(pair) and not against[p["a"], p["b"]] for p in beaten
        )
    if len(inside) == 1:  # it would matter only if the model that is out were ahead
        return (sum(row["interval"]) > 0) == (pair["b"] in out)
    return bool(inside)


def _takes_lead_away(row: Mapping[str, Any]) -> bool:
    if row["order_changed"]:
        return True
    return row["interval"] is not None and row["interval"][0] <= 0 <= row["interval"][1]


def _tells_apart(row: Mapping[str, Any], gap: float | None) -> bool:
    """Whether the correction shows a difference that the judge's marks hide. ``gap`` is for a tied pair."""
    if row["interval"] is None:
        return False
    low, high = row["interval"]
    if (low > 0 or high < 0) and not low <= row["judge_difference"] <= high:
        return True
    # With open answers, at both ends of what they allow.
    least, most = row.get("corrected_range") or [row["corrected_difference"]] * 2
    return gap is not None and max(least, -most) >= gap - 1e-9


def _not_confirmed_sentence(corrected: Mapping[str, Any]) -> str:
    answers = sum(model["open_answers"] for model in corrected["models"])
    count, those = ("1 answer", "that answer") if answers == 1 else (f"{answers:,} answers", "those answers")
    return f"People left {count} open, so their marks can't confirm this result yet. Mark {those} first."


def _mismatch(
    review: Mapping[str, Any] | None, payload: Mapping[str, Any], outcomes: Mapping[str, Mapping[str, float | None]]
) -> list[dict[str, str]]:
    """Warn when the review started from other judge results than this verdict."""
    corrected = (review or {}).get("corrected_rates")
    if not corrected:
        return []
    names = _names(payload)
    rates = {m["arm_id"]: m["judge_rate"] for m in corrected["models"]}
    # The review counts the tasks that every model has a result for.
    shared = set.intersection(*({t for t, v in row.items() if v is not None} for row in outcomes.values()))
    for model in payload["models"]:
        values = [outcomes[model["arm_id"]][t] or 0.0 for t in shared]
        here, there = sum(values) / len(values) if values else None, rates[model["arm_id"]]
        if here is not None and there is not None and abs(here - there) > 1e-9:
            return [_warning(
                "review_from_other_results",
                f"The review report starts from a solved rate of {_percent(there)} for {names[model['arm_id']]}, "
                f"and this verdict from {_percent(here)}. It may count other tasks or repetitions, so read the "
                "corrected rates with care.",
            )]
    return []


# ---------------------------------------------------------------------------
# The blocks: one list for Markdown and HTML
# ---------------------------------------------------------------------------

#: ("title" | "heading" | "subheading" | "banner" | "text" | "command", text), ("verdict", first sentence, more
#: sentences ...), ("list", items), ("table", headers, rows, indexes of the numeric columns) or
#: ("details", heading, blocks), which a web page shows closed.
Block = tuple[Any, ...]


def _percent(rate: float | None) -> str:
    return "not known" if rate is None else f"{100 * rate:.1f}".removesuffix(".0") + "%"


def _signed_points(value: float) -> str:
    return f"{100 * value:+.1f}".removesuffix(".0") if round(100 * value, 1) else "0"


def _money(amount: float | None, currency: str | None, missing: str | None = None) -> str:
    """An amount, or why there is none."""
    return _NO_COST.get(missing or "", "not known") if amount is None else money(amount, currency)


def _seconds(value: float | None) -> str:
    return "not known" if value is None else f"{value:.2f} s"


def _or_unknown(value: Any) -> Any:
    return "not known" if value is None else value


def _count(number: int, one: str, many: str | None = None) -> str:
    return f"{number:,} {one if number == 1 else many or one + 's'}"


def _shown_names(p: Mapping[str, Any]) -> dict[str, str]:
    mock = {r["arm_id"] for r in p["runs"] if r["is_mock_provider"]}
    return {a: f"{name} (mock)" if a in mock else name for a, name in _names(p).items()}


def _with_names(texts: Sequence[str], names: Mapping[str, str]) -> list[str]:
    """Put a model's name where another module wrote its run ID."""
    ids = re.compile(r"(?<![\w-])(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")(?![\w-])")
    return [ids.sub(lambda match: names[match[1]], text) for text in texts]


def _warning_lines(warnings: Sequence[Mapping[str, str]], names: Mapping[str, str]) -> list[str]:
    """Warnings as text. The notice about mock runs already stands at the top of the page."""
    return _with_names([w["message"] for w in warnings if w["code"] != "mock_provider"], names)


def _blocks(p: Mapping[str, Any]) -> list[Block]:
    names = _shown_names(p)
    out: list[Block] = [("title", "Model verdict")]
    mock = [r["arm_id"] for r in p["runs"] if r["is_mock_provider"]]
    if mock:
        out.append(("banner", f"Test data: {', '.join(names[a] for a in mock)} used the mock provider, which "
                              "is not a real model. This result says nothing about real models."))
    notices = _notices(p)
    out += [("banner", text) for place, text in notices if place == "above"]
    out.append(("verdict", *describe(p)))
    out += [("banner", text) for place, text in notices if place == "below"]
    scored = "marked by people with the checklist" if p.get("people") else f"scored by {p['metric']}"
    out.append(("text", f"{_count(p['tasks_compared'], 'task')} compared, {scored}."
                        + ("" if on_same_tasks(p) else " Not every model has a result for each of them: see the warnings.")
                        + (f" The gap that matters was set to {_points(p['gap'])}." if p["pairs"] else "")))
    if p.get("suite"):  # added by openbench.suite
        when = p["suite"]["started_at"][:16].replace("T", " ")
        out.append(("text", f"Test: {p['suite']['name']}, last run on {when} UTC."))
    out += _gap_blocks(p)
    if p["outcome"] == BETTER and not in_doubt(p):  # a judge that is kind to one model is so the next time too
        out.append(("text", "To be surer, run the models once more on new tasks and see whether the lead holds."))
    if p["task_by_task"]:
        # With so few tasks, what happened on each of them says more than any count.
        out += _task_blocks(p, names) + _model_blocks(p, names) + _more_blocks(p)
    else:
        out += _model_blocks(p, names) + _more_blocks(p) + _difference_blocks(p, names) + _must_not_blocks(p, names)
    out += _judge_blocks(p, names)
    warnings = _warning_lines(p["warnings"], names)
    if warnings:
        out += [("heading", "Warnings"), ("list", warnings)]
    out.append(("details", "Details for checking", [
        *_test_blocks(p, names), *(_cost_blocks(p, names) if len(p["models"]) > _COSTS_ON_PAGE else []),
        *_judge_details(p, names), *_provenance_blocks(p),
    ]))
    return out


def _notices(p: Mapping[str, Any]) -> list[tuple[str, str]]:
    """What people's marks say about how far to trust the result, and whether the page has it above or below the result."""
    names, review, people = _shown_names(p), p["review"], p.get("people")
    out = []
    if in_doubt(p):
        out.append(("above", "People checked the judge, and their marks put this result in doubt. Read "
                             "\"How the judge was checked\" before you rely on it."))
    elif review and review.get("not_confirmed_yet"):
        out.append(("above", _not_confirmed_sentence(review["corrected_rates"])))
    if people and (unfinished := unfinished_sentence(people)):
        out.append(("above", unfinished))
    if people and people["rests_on_splits"]:
        out.append(("below", lean_sentence(people, names, tied=p["outcome"] == TIED)))
    return out


def result_in_short(p: Mapping[str, Any]) -> str:
    """The result for a terminal: first every notice on a line of its own, and then the sentences."""
    return "\n".join([*p["notices"], " ".join(p["sentences"])])


def _gap_blocks(p: Mapping[str, Any]) -> list[Block]:
    """What gets the missing results: commands ready to copy, or the answers that a person should mark."""
    settle = open_sentence(p["people"]) if p.get("people") and missing_results_help(p) else None
    out: list[Block] = [("text", settle)] if settle else []
    commands = p.get("commands_for_gaps", [])
    if not commands:
        return out
    for gets, what in (
        ("answers", "This sends only the failed requests again:"),
        ("marks", "This asks the judge again, only about the answers without a mark:"),
    ):
        chosen = [c["command"] for c in commands if c["gets"] == gets]
        if chosen:
            out += [("text", what), *(("command", command) for command in chosen)]
    others = [c["command"] for c in commands if c["gets"] == "other_marks"]
    if others:
        out += [
            ("text", f"{NO_USE_ASKING_AGAIN} Another judge can mark all answers, for every run in this report:"),
            *(("command", command) for command in others),
        ]
        if p.get("review_command"):
            out += [("text", "Or let people mark them:"), ("command", p["review_command"])]
    fill_in = what_to_fill_in([c["command"] for c in commands])
    after = ["Then make this report again" + (", with the runs that the other judge's marks are stored in." if others else ".")]
    if p.get("people"):
        after = [
            "Then make a new review with 'openbench review create', because people haven't seen those answers. Its "
            "--marks-from keeps the marks you have."
        ]
    if any(c["gets"] == "marks" for c in commands):
        after.append(
            "If marks are still missing then, another judge can mark all answers: use --judge-model PROVIDER=NAME in "
            "place of --missing-marks, for every run in this report."
        )
    return [*out, ("text", " ".join([*fill_in, *after]))]


def _model_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    runs = {r["arm_id"]: r for r in p["runs"]}
    out: list[Block] = [("heading", "The models")]
    if not p["tasks_compared"]:
        out.append(("table", ["Model", "Run", "Tasks with a result"],
                    [[names[a], a, runs[a]["tasks_with_result"]] for a in names], {2}))
        return out + _left_out_blocks(p, names)
    marks = any(m["marks_share"] is not None for m in p["models"])
    one_task = p["tasks_compared"] == 1  # no rates then: "100%" would say too much
    spend = {s["arm_id"]: s for s in p["spend"]}
    gaps = {a: count["tasks_open"] for a, count in (p.get("missing") or {"by_model": {}})["by_model"].items()}
    rows = []
    # 30 of 30 isn't ahead of 55 of 60: a rate over fewer tasks may only cover the easier ones.
    for m in sorted(p["models"], key=lambda m: (m["tasks"] < p["tasks_compared"], not m["tasks"])):
        s = spend[m["arm_id"]]
        per_solved = _money(s["cost_per_solved"], s["currency"], s["cost_note"])
        without = f", {gaps[m['arm_id']]} more without a result" if gaps.get(m["arm_id"]) and m["tasks"] else ""
        if s["cost_per_solved_note"] == "none solved" and s["cost_per_task"] is not None:
            per_solved = "none solved"
        solved = f"{m['solved']} of {m['tasks']} ({_percent(m['solved_rate'])})" if m["tasks"] else "no result"
        rows.append([
            names[m["arm_id"]],
            solved + without if not one_task else "yes" if m["solved"] else "no",
            *([_percent(m["marks_share"])] if marks else []),
            _money(s["cost_per_task"], s["currency"], s["cost_note"]),
            *([] if one_task else [per_solved]),
            _seconds(s["median_seconds"]) if s["cost_note"] != NOT_MEASURED or s["timed_answers"] else NOT_MEASURED,
        ])
    headers = ["Model", "Solved", *(["Marks"] if marks else []), "Cost per task",
               *([] if one_task else ["Cost per solved task"]), "Typical time"]
    out.append(("table", headers, rows, set(range(1, len(headers)))))
    out += _left_out_blocks(p, names) + _spend_notes(p, names)
    return out + (_cost_blocks(p, names) if len(p["models"]) <= _COSTS_ON_PAGE else [])


def _left_out_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    if p.get("people"):
        return []  # a warning says it in words that fit people's marks
    items = []
    for a, c in p["left_out"].items():
        why = [_count(c["no_result"], "task") + " without a result"] if c["no_result"] else []
        if c["request_failed"]:
            why.append(_count(c["request_failed"], "task") + " with a failed request")
        items.append(f"Left out for {names[a]}: {' and '.join(why)}.")
    return [("list", items)] if items else []


def _spend_notes(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    """What someone would get wrong when reading the cost and time columns alone."""
    notes = []
    missing = {row["arm_id"]: row for row in missing_answers(p.get("cost_differences", []))}
    if any(r["repetitions"] > 1 for r in p["runs"]):
        notes.append("Tasks were run more than once. Cost and time count every repetition as one answer.")
    for s in p["spend"]:
        name = names[s["arm_id"]]
        if s["cost_note"] == NOT_MEASURED:
            what = "Cost" if s["timed_answers"] else "Cost and time"
            notes.append(f"{what} of {name}: not measured, because OpenBench didn't request these answers.")
        elif s["cost_note"]:
            notes.append(f"Cost of {name}: {_NO_COST.get(s['cost_note'], s['cost_note'])}.")
        elif "estimated" in s["token_source"]:
            notes.append(f"Cost of {name}: rough, because its token counts were estimated, not reported.")
        if s["cost_per_task"] is not None and s["arm_id"] in missing:
            notes.append(missing_sentence([missing[s["arm_id"]]], names))
        if s["cached_answers"] and not s["timed_answers"]:
            notes.append(f"Time of {name}: not known, because every answer came from the cache.")
        if s["arm_id"] in p.get("user_notes", {}):
            notes.append(f"Note on {name}, written by the person who added its answers and not checked: "
                         f"\"{p['user_notes'][s['arm_id']]}\"")
    marking = [s for s in p["spend"] if s["judge_cost"] is not None]
    judge = [f"{_money(s['judge_cost'], s['judge_currency'])} for all answers of {names[s['arm_id']]}" for s in marking]
    if judge:
        notes.append(f"The judge cost {', '.join(judge)}. That comes on top of the costs above.")
    stored = [s for s in p["spend"] if s.get("judge_calls_cached")]
    if stored:
        kept = [f"{'all' if s['judge_calls_cached'] >= s['judge_calls'] else s['judge_calls_cached']} of the "
                f"{s['judge_calls']} replies for {names[s['arm_id']]}" for s in stored]
        folders = sorted({folder for s in stored for folder in s.get("judge_reply_folders", [])})
        where = f", in the folder{'s' if len(folders) > 1 else ''} {' and '.join(folders)}" if folders else ""
        notes.append(
            f"Not asked or paid again, because these replies of the judge were stored before{where}: {', '.join(kept)}."
        )
    if p.get("repriced"):
        notes.append(
            f"The cost of {', '.join(names[a] for a in p['repriced'])} uses the prices given for this report, not "
            "those stored with the run."
        )
    notes.append("Costs come from the prices you gave, not from an invoice. Typical time is the median per answer.")
    return [("list", notes)]


def _cost_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    """The difference in cost per task. One task has none: its costs already stand side by side."""
    if p["tasks_compared"] < 2:
        return []
    rows = p.get("cost_differences", [])
    lines, table = cost_block(rows, names)
    if not lines:
        return []
    if any(row["tasks"] != p["tasks_compared"] for row in rows if row["difference"] is not None):
        lines.append("This counts every task with a known cost for both models. The table of the models counts the "
                     f"{p['tasks_compared']:,} compared tasks only.")
    out: list[Block] = [("subheading", "Difference in cost per task")]
    return [*out, *([("table", *table, {2, 3, 4})] if table else []), ("list", lines)]


def _more_blocks(p: Mapping[str, Any]) -> list[Block]:
    more = p["more_tasks"]
    # One more task means that the plan is already met; the verdict says so in its own words.
    if not more or more["about"] <= 1:
        return []
    aim, chance = {
        "tie": ("confirming a tie between models that do equally well",
                "Such a test then gives an answer about 4 times out of 5."),
        "difference": ("finding a difference as large as the gap",
                       "If the real difference is that large, such a test then finds it about 4 times out of 5."),
    }[more["for"]]
    limit = ["A tie can only be confirmed with up to "
             f"{BINARY_EXACT_MAX_N} tasks, so with this gap it is out of reach. A wider gap needs fewer tasks."]
    return [
        ("heading", "What more tasks would settle"),
        ("list", [
            f"Tasks so far: {p['tasks_compared']:,}. More tasks needed: roughly {more['about']:,}.",
            f"What needs that many: {aim}, with a gap of {_points(p['gap'])}.",
            f"This assumes that the models keep disagreeing on about {_percent(more['assumes_disagreement'])} of "
            f"tasks. {chance}",
            "Add them in one go. Testing again after every few tasks finds a better model by luck too often.",
            *(limit if any(w["code"] == "tie_out_of_reach" for w in p["warnings"]) else []),
        ]),
    ]


def _difference_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    if not p["pairs"]:
        return []
    d = p["differences"]
    out: list[Block] = [("heading", "Where the models differed")]
    if not d["tasks"]:
        return [*out, ("text", "Nowhere: on every compared task, either all models or none solved it.")]
    out.append(("text", f"The models differed on {_count(d['tasks'], 'task')}."
                        + (f" {len(d['shown'])} of them are shown, taken in turn from each group below."
                           if len(d["shown"]) < d["tasks"] else "")))
    out.append(("list", [
        f"Solved only by {' and '.join(names[a] for a in kind['solved_by'])}: {_count(kind['tasks'], 'task')}"
        + (f", without a result for {' and '.join(names[a] for a in kind['no_result'])}" if kind.get("no_result") else "")
        for kind in d["kinds"]
    ]))
    for row in d["often_failed"]:
        what = [f"{label}: {'; '.join(row[key])}" for key, label in (
            ("missed", "most often missed"), ("did_but_must_not", "most often did what it must not")) if row[key]]
        out.append(("text", f"{names[row['arm_id']]} {'. It '.join(what)} "
                            f"({row['tasks']} of the {_count(row['not_solved'], 'task')} it didn't solve)."))
    ids = [m["arm_id"] for m in p["models"]]
    out.append(("table", ["Task", "Question", *(names[a] for a in ids)],
                [[r["task_id"], r["prompt"], *(_answer(r["results"][a]) for a in ids)] for r in d["shown"]], set()))
    return out


def _must_not_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    """The answers that one "must not" point failed, with the words that the judge saw it in."""
    rows = p.get("failed_only_by_must_not", [])
    if not rows:
        return []
    more = f" The first {SHOWN_ANSWERS} are shown, and the JSON report has all." if len(rows) > SHOWN_ANSWERS else ""
    return [
        ("heading", "Failed only because of a \"must not\""),
        ("text", f"{_count(len(rows), 'answer')} failed for this reason alone. If the judge misread the words below, such an "
                 f"answer hasn't failed.{more}"),
        ("table", ["Task", "Model", "Must not", "The judge's quote from the answer"],
         [[row["task_id"], names[row["arm_id"]], point["text"], point["quote"] or "no quote"]
          for row in rows[:SHOWN_ANSWERS] for point in row["points"]], set()),
    ]


def _task_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    """Every compared task, point by point. Only for a few tasks, where nobody can be found better."""
    ids = [m["arm_id"] for m in p["models"]]
    out: list[Block] = [("heading", "What each model kept and missed")]
    for task in p["task_by_task"]:
        rows = [
            [_LABELS[point["must_pass"], point["avoid"]] + point["text"],
             *(_point_result(point, a, task["results"][a]) for a in ids)]
            for point in task["points"]
        ]
        out += [
            ("subheading", task["task_id"]), ("text", task["prompt"]),
            ("table", ["Point of the checklist" if rows else "", *(names[a] for a in ids)],
             [*rows, ["Task solved", *(_task_result(task, a) for a in ids)]], set()),
        ]
    if any(point["must_pass"] for task in p["task_by_task"] for point in task["points"]):
        out.append(("text", "A task isn't solved if a point with \"Must\" or \"Must not\" is broken, whatever the marks."))
    return out


def _point_result(point: Mapping[str, Any], arm_id: str, result: Mapping[str, Any]) -> str:
    kept, decided = point["models"][arm_id]["kept"], point["models"][arm_id]["decided"]
    if not decided:
        return "no usable reply" if result["unusable_reply"] else "refused, which is right" if result.get("right_refusal") else "not marked"
    quote = point["models"][arm_id].get("quote")
    says = f': "{quote}"' if quote else ""
    if 0 < kept < decided:
        return f"kept {kept} of {decided} times" + (f", and once{says}" if says else "")
    return "kept" if kept else f"did it{says}" if point["avoid"] else "missed"


def _task_result(task: Mapping[str, Any], arm_id: str) -> str:
    result = task["results"][arm_id]
    if result.get("no_result"):
        return "no result"
    text = "yes" if result["solved"] else "no"
    gaps = result["repetitions_without_result"]
    if result["repetitions"] + gaps > 1:
        text += f", {result['solved_repetitions']} of {result['repetitions'] + gaps} times"
        text += f", {gaps} without a result" if gaps else ""
    elif result["marks_available"]:
        text += f", {result['marks_earned']} of {_count(result['marks_available'], 'mark')}"
        mine = [(point["must_pass"], point["models"][arm_id]) for point in task["points"]]
        if any(must and count["kept"] < count["decided"] for must, count in mine):
            text += ", but broke a must"
    return text


def _answer(result: Mapping[str, Any]) -> str:
    if result.get("no_result"):
        return "no result"
    text = "solved" if result["solved"] else "not solved"
    gaps = result["repetitions_without_result"]
    if result["repetitions"] + gaps > 1:
        without = f", {gaps} without a result" if gaps else ""
        text += f" ({result['solved_repetitions']} of {result['repetitions'] + gaps} times{without})"
    if result["solved"]:
        return text
    if result["missed"]:
        text += f". Missed: {'; '.join(result['missed'])}"
    if result["did_but_must_not"]:
        quotes = result.get("quotes") or [None] * len(result["did_but_must_not"])
        text += ". Did what it must not: " + "; ".join(
            point + (f' (in the answer: "{quote}")' if quote else "")
            for point, quote in zip(result["did_but_must_not"], quotes, strict=True)
        )
    if result["unusable_reply"] and not result["missed"] and not result["did_but_must_not"]:
        text += ". The reply was empty or unusable"
    return text


def _judge_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    if p.get("people"):
        text = [*people_sentences(p["people"])]
        unused: list[str] = p["people"]["judges_not_used"]
        if unused:
            text.append(f"The marks of the judge ({', '.join(unused)}) weren't used.")
        return [("heading", "How the answers were marked"), ("text", " ".join(text))]
    out: list[Block] = [("heading", "How the judge was checked")]
    if not p["judges"]:
        return [*out, ("text", f"No AI judge was used. {p['metric']} scores answers with a fixed rule.")]
    judge = f"Judge: {', '.join(p['judges'])}."
    if p["review"] is None:
        if not all(run["run_ids"] for run in p["runs"]):
            return [*out, ("text", f"{judge} {JUDGE_NOT_CHECKED}")]
        command = p.get("review_command") or command_line(
            ["openbench", "review", "create", "--runs", *names, "--output", "review"]
        )
        return [
            *out, ("text", f"{judge} {JUDGE_NOT_CHECKED} To check it, mark some of the answers yourself:"),
            ("command", command), *(("text", hint) for hint in what_to_fill_in([command])),
        ]
    check, corrected = p["review"]["judge_check"], p["review"]["corrected_rates"]
    # How often the judge agreed with a person, then how often two people agreed, if two marked.
    agreement = check["sentences"][: 1 if check["person_with_person"]["agreement"] is None else 2] if check else []
    out.append(("text", " ".join([judge, *_with_names(agreement, names)])))
    if corrected:
        out.append(("text", f"People marked {corrected['tasks_marked']} of {_count(corrected['tasks'], 'task')}. "
                            "Their marks correct the judge's solved rates:"))
        out.append(("table", ["Model", "Solved, by the judge", "Solved, corrected",
                              f"{100 * corrected['confidence_level']:g}% interval"],
                    _corrected_rows(corrected, names), {1, 2, 3}))
        if p["review"]["in_doubt"] or p["review"].get("not_confirmed_yet"):
            # The first sentences repeat the table, one for each model. The others compare the models.
            out.append(("text", " ".join(_with_names(corrected["sentences"][len(corrected["models"]):], names))))
        elif corrected["unavailable_reason"]:
            out.append(("text", " ".join(corrected["sentences"])))
    else:
        out.append(("text", "This review report holds no corrected rates."))
    warnings = _warning_lines([w for w in p["review"]["warnings"] if w["code"] not in _FINE_PRINT], names)
    return [*out, ("list", warnings)] if warnings else out


def _review_lines(block: Mapping[str, Any]) -> list[str]:
    """What a judge check or a correction says, in its own words."""
    return [*map(str, block["sentences"]), str(block["note"])]


def _judge_details(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    """Everything the check says, for someone who wants to follow it."""
    if not p["review"]:
        return []
    blocks = [p["review"][name] for name in _REVIEW_BLOCKS if p["review"][name]]
    lines = [line for block in blocks for line in _review_lines(block)]
    fine_print = [w for w in p["review"]["warnings"] if w["code"] in _FINE_PRINT]
    return [("subheading", "The judge check"),
            ("list", [*_with_names(lines, names), *_warning_lines(fine_print, names)])]


def _corrected_rows(corrected: Mapping[str, Any], names: Mapping[str, str]) -> list[list[str]]:
    rates = {m["arm_id"]: m for m in corrected["models"]}

    def interval(row: Mapping[str, Any]) -> str:
        if row["interval"] is None:
            return "not known"
        text = " to ".join(_percent(v) for v in row["interval"])
        return "too few marked tasks" if corrected["tasks_marked"] < FEW_TASKS else text

    def corrected_rate(row: Mapping[str, Any]) -> str:
        ends = row.get("corrected_range") if row.get("open_answers") else None  # both are new in reports with open answers
        return " to ".join(_percent(v) for v in ends or [row["corrected_rate"]])

    return [
        [names[a], _percent(rates[a]["judge_rate"]), corrected_rate(rates[a]), interval(rates[a])]
        for a in names
    ]


def _test_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    if p.get("looks"):
        headers, rows, notes = look_lines(p)
        return [("subheading", "The planned looks"), *([("table", headers, rows, set(range(1, 6)))] if rows else []),
                *(("text", note) for note in notes)]
    if not p["pairs"]:
        return []

    def p_value(value: float | None) -> str:
        return "not tested" if value is None else "below 0.0001" if value < 1e-4 else f"{value:.3g}"

    even = on_same_tasks(p)
    return [
        ("subheading", "The tests"),
        ("table",
         ["A", "B", *([] if even else ["Tasks with a result for both"]), "Only A solved", "Only B solved",
          "B minus A, in percentage points", "95% interval (approximate, not used for the result)", "p, difference",
          "p, tie", "Result"],
         [[names[q["a"]], names[q["b"]], *([] if even else [q["tasks"]]), q["only_a"], q["only_b"],
           "none" if q["difference"] is None else _signed_points(q["difference"]),
           " to ".join(_signed_points(v) for v in q["interval"]) if q["interval"] else "none",
           p_value(q["p_difference"] if q["interval"] else None), p_value(q["p_tie"]),
           _RESULT_WORDS[q["result"]]] for q in p["pairs"]],
         {2, 3, 4, 5, 6, 7} | (set() if even else {8})),
        ("text", f"Difference: exact paired (McNemar) test. Tie: exact equivalence test with the gap of "
                 f"{_points(p['gap'])}. Both are Holm-adjusted for the number of pairs and count at or below "
                 f"{p['alpha']:g}. The interval is for one pair alone, so it can point another way than the result."),
        *([("text", "Some answers have no result. A pair that they could change reads \"not settled\", "
                    "whatever its p-values, which cover the compared tasks only.")]
          if any(q.get("gaps_decide") for q in p["pairs"]) else []),
    ]


def _provenance_blocks(p: Mapping[str, Any]) -> list[Block]:
    prov = p["provenance"]
    fields = [
        ("OpenBench version", "openbench_version"), ("Python", "python_version"), ("Platform", "platform"),
        ("Generated at", "generated_at"), ("Analysis seed", "analysis_seed"),
        ("Parameters SHA-256", "parameters_sha256"), ("Provider calls", "provider_calls"),
    ]
    files = [[i["arm_id"], f["path"], f["sha256"]] for i in prov["inputs"] for f in i["files"]]
    if p["review"]:
        files.append(["review", p["review"]["path"], p["review"]["sha256"]])
    if p.get("people"):
        files.append(["people's marks", p["people"]["path"], p["people"]["sha256"]])
    return [
        ("subheading", "Where the numbers come from"),
        ("table", ["Field", "Value"], [[label, _or_unknown(prov.get(key))] for label, key in fields], set()),
        ("table", ["Run", "File", "SHA-256"], files, set()),
        ("text", prov["integrity_disclaimer"]),
    ]


# ---------------------------------------------------------------------------
# The writers
# ---------------------------------------------------------------------------

_MD_SPECIAL = re.compile(r"([\\`*\[\]<])")
_MD_LINE_START = re.compile(r"^([#>+=~-])")


def _md_cell(value: Any) -> str:
    """Text from a payload as plain Markdown text: no markup, links or HTML, on one line."""
    return _MD_SPECIAL.sub(r"\\\1", " ".join(str(value).split()))


def _md(value: Any) -> str:
    """The same for the start of a line, where a few more characters are markup."""
    return _MD_LINE_START.sub(r"\\\1", _md_cell(value))


def _markdown_parts(blocks: Sequence[Block]) -> list[str]:
    from openbench.reporting_v040 import _table

    parts = []
    for kind, content, *rest in blocks:
        if kind == "table":
            parts.append("\n".join(_table([_md_cell(h) for h in content], [[_md_cell(c) for c in row] for row in rest[0]])))
        elif kind == "list":
            parts.append("\n".join(f"- {_md(item)}" for item in content))
        elif kind == "details":
            parts += [f"## {_md(content)}", *_markdown_parts(rest[0])]
        elif kind == "command":
            parts.append(f"```bash\n{' '.join(content.replace('`', '').split())}\n```")
        elif kind == "verdict":
            parts.append(" ".join([f"**{_md_cell(content)}**", *map(_md_cell, rest)]))
        else:
            before, after = {
                "title": ("# ", ""), "heading": ("## ", ""), "subheading": ("### ", ""), "banner": ("> **", "**"),
            }.get(kind, ("", ""))
            parts.append(f"{before}{_md(content)}{after}")
    return parts


def _html_parts(blocks: Sequence[Block]) -> list[str]:
    from openbench.html_report import _table, esc

    parts = []
    for kind, content, *rest in blocks:
        if kind == "table":
            parts.append(_table(content, rest[0], numeric=rest[1]))
        elif kind == "list":
            parts.append("<ul>" + "".join(f"<li>{esc(item)}</li>" for item in content) + "</ul>")
        elif kind == "details":
            inside = "".join(_html_parts(rest[0]))
            parts.append(f'<details><summary style="font-size:18px;font-weight:600;margin:32px 0 8px;cursor:pointer">'
                         f"{esc(content)}</summary>{inside}</details>")
        elif kind == "command":
            parts.append(f'<div class="scroll"><pre>{esc(content)}</pre></div>')
        elif kind == "verdict":
            text = " ".join([f"<strong>{esc(content)}</strong>", *map(esc, rest)])
            parts.append(f'<p style="font-size:19px">{text}</p>')
        else:
            before, after = {
                "title": ("<h1>", "</h1>"), "heading": ("<h2>", "</h2>"),
                "subheading": ("<h3>", "</h3>"), "banner": ('<p class="banner">', "</p>"),
            }.get(kind, ("<p>", "</p>"))
            parts.append(f"{before}{esc(content)}{after}")
    return parts


def render_verdict(payload: Mapping[str, Any], fmt_name: str) -> str:
    """Write the result of :func:`verdict_report` as ``markdown``, ``json`` or ``html``.

    Values that look like keys or passwords are removed first, in every format.
    """
    from openbench.html_report import _page
    from openbench.reporting_v040 import REPORT_DOC_MARKDOWN, to_json
    from openbench.security import redact_sensitive_data

    if fmt_name not in FORMATS:
        raise ConfigurationError(f"Unsupported format '{fmt_name}'")
    clean = redact_sensitive_data(dict(payload))
    if fmt_name == "json":
        return to_json(clean)
    blocks = _blocks(clean)
    if fmt_name == "html":
        return _page("Model verdict", "".join(_html_parts(blocks)))
    return "\n\n".join([*_markdown_parts(blocks), REPORT_DOC_MARKDOWN]) + "\n"
