"""One result in words for a model comparison: better, tied, or not settled yet (v0.6.0).

Input: which tasks each model solved. Output: plain data plus a few fixed sentences that say
no more than the numbers support.

For every pair of models, on the tasks that both have a result for, out of those that every model was asked:

* the **difference test** is the exact paired (McNemar) test. It is exact when the models are
  interchangeable on every task they disagree on;
* the **tie test** is the exact unconditional score TOST with the gap the user chose. It is
  exact (conservative) when tasks are independent draws from a larger set of similar tasks;
* each set of p-values is Holm-adjusted for the number of pairs.

A pair is ``tied`` when the tie test passes, even if a real but smaller difference was found;
otherwise ``better`` when the difference test passes; otherwise ``not_settled``. "No difference
found" is never called a tie.

A mark can be missing because a request failed, because a judge gave no clear answer, or because people
left the answer open. Such gaps aren't random: they can be the very answers that a model got wrong. So
every result is worked out again for the worst case, with each gap filled in the way that speaks most
against it. A result that doesn't survive this is ``not_settled``. The number of extra tasks is an approximation and is always
worded as "roughly". It is a plan for one fresh look: adding tasks and testing again and
again finds a "better" model by luck more often than ``alpha``. Nothing here calls a model provider.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from statistics import NormalDist
from typing import Any

from openbench.cost_difference import MIN_TASKS, answers_text, cheaper, missing_answers, money
from openbench.exceptions import ConfigurationError, IncompatibleComparisonError
from openbench.itemscores import (
    ABSENT,
    INVALID,
    METRIC_UNAVAILABLE,
    MISSING,
    VALID,
    ItemObservation,
    collect_item_scores,
    metric_higher_is_better,
    metric_score_kind,
)
from openbench.judging import help_without_judge
from openbench.paired import ComparisonArm, check_compatibility
from openbench.shell import command_line
from openbench.stats import (
    BINARY_EXACT_MAX_N,
    EquivalenceResult,
    adjust_p_values,
    equivalence_family_holm,
    mcnemar_exact,
    paired_bootstrap_ci,
    tost_paired_binary_exact,
)
from openbench.stats.equivalence import ESTABLISHED
from openbench.stats.power import plan_binary

SCHEMA_VERSION = "0.6.0"

BETTER = "better"
TIED = "tied"
NOT_SETTLED = "not_settled"
NO_COMPARISON = "no_comparison"

#: Why a task has no outcome for a model. A task that a run never contained counts as
#: ``no_result`` and is also named in the ``tasks_not_in_every_run`` warning.
NO_RESULT = "no_result"
REQUEST_FAILED = "request_failed"
#: People left the answer open or were unsure about it. Like the other two, this is a gap.
LEFT_OPEN = "left_open"
#: As many people found the answer solved as not, and they disagreed far more often about one model.
SPLIT = "split"
#: The answer came after the review file was made, so people haven't seen it. A gap too.
NOT_MARKED = "not_marked"
#: Nobody was asked for a result, for example because people marked a random part of the tasks. Such
#: a task is left out and says nothing about any model, so it isn't a gap.
NOT_ASKED = "not_asked"

#: Values of ``recommended_because``.
SOLVED_MORE = "solved_more"
COSTS_LESS = "costs_less"

CLOSING_SENTENCE = "This is about these tasks. Other tasks can come out differently."

#: Cost of one task on one model: ``(amount_per_task, currency)``.
CostView = tuple[float, str]

_LOW_TASKS = 30
_ROUGH_TOLERANCE = 1e-3
#: How many of the ways to bring models close together get the exact tie test.
_WAYS_TRIED = 4
_COST_TOLERANCE = 1e-9
_PLAN_MAX_TASKS = 100_000_000


@dataclass(frozen=True)
class OutcomeDetails:
    """What stored runs know beyond solved or not. All of it is optional for :func:`decide`."""

    metric: str | None = None
    #: ``{arm_id: name to show}``; an arm without one is shown by its ID.
    labels: Mapping[str, str] = field(default_factory=dict)
    #: ``{arm_id: {task_id: share of the marks earned, 0 to 1}}``.
    marks_share: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    #: ``{arm_id: {task_id: "no_result" | "request_failed" | "left_open" | "split" | "not_marked" | "not_asked"}}``
    #: for tasks without an outcome.
    reasons: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    #: ``{arm_id: {"answers": ..., "no_mark": ..., "request_failed": ...}}``, where every repetition is
    #: an answer. With people's marks, ``left_open``, ``split`` and ``not_marked`` stand beside them, and
    #: each task is one answer.
    #: Without all this, :func:`decide` counts each task as one answer.
    answers: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    warnings: tuple[Mapping[str, str], ...] = ()


# ---------------------------------------------------------------------------
# From stored runs to outcomes
# ---------------------------------------------------------------------------


def outcomes_from_arms(
    arms: Sequence[ComparisonArm],
    metric: str,
    *,
    not_asked: Collection[str] = (),
    by_people: Mapping[str, Mapping[str, str]] | None = None,
    with_looks: bool = False,
) -> tuple[dict[str, dict[str, float | None]], OutcomeDetails]:
    """Turn stored runs into the input of :func:`decide`.

    * An empty reply, or one whose required structure is broken, counts as not solved.
    * A request that failed, or an answer the metric couldn't mark, has no result (``None``).
    * With repetitions, a task counts as solved when it was solved in more than half of them.
      Exactly half counts as not solved. If some repetitions have no result and could change that,
      the task has none either.
    * ``not_asked`` names tasks that are left out on purpose, such as tasks that weren't given to
      people. They have no result, and that says nothing about a model.
    * ``by_people`` says that the results are people's, so they are for a task as a whole, not for each
      repetition. It holds why a result is missing, as in :attr:`OutcomeDetails.reasons`.
      A model that isn't there for a task isn't named as the cause: people couldn't mark its answer,
      because another model had none.
    * ``with_looks`` accepts runs of a test with planned early looks. Only for a caller that hands the
      outcomes to :mod:`openbench.looks`, because :func:`decide` is for a test that looks once.

    Raises :class:`ConfigurationError` for a metric that isn't solved-or-not, and
    :class:`IncompatibleComparisonError` when the runs can't be compared fairly.
    """
    arms = sorted(arms, key=lambda a: a.arm_id)
    if len(arms) < 2:
        raise ConfigurationError("A verdict needs at least two runs, repeat groups or evaluation files")
    ids = [a.arm_id for a in arms]
    if len(set(ids)) != len(ids):
        raise ConfigurationError(f"Arm IDs must be unique: {ids}")
    _check_metric(arms, metric)

    task_ids = {a.arm_id: {i.id for ev in a.evaluations for i in ev.individual_results} for a in arms}
    warnings: list[dict[str, str]] = []
    problems: list[str] = []
    reports = []
    for a, b in combinations(arms, 2):
        report = check_compatibility(
            a, b, [metric], sorted(task_ids[a.arm_id] & task_ids[b.arm_id]), with_looks=with_looks
        )
        reports.append(report)
        if not report.compatible:
            problems.append(f"{a.arm_id} vs {b.arm_id}:\n{report.describe()}")
        for entry in report.warnings:
            # Different task sets are counted over all models at once in decide().
            if entry["code"] == "record_id_sets_differ":
                continue
            warning = {"code": entry["code"], "message": str(entry["message"])}
            if warning not in warnings:
                warnings.append(warning)
    if problems:
        raise IncompatibleComparisonError(
            "These runs can't be compared fairly:\n" + "\n".join(problems), report=reports
        )

    outcomes: dict[str, dict[str, float | None]] = {}
    reasons: dict[str, dict[str, str]] = {}
    marks: dict[str, dict[str, float]] = {}
    answers: dict[str, dict[str, int]] = {}
    left_alone = set(not_asked) | _never_answered(arms)
    shared = set.intersection(*task_ids.values()) - left_alone
    show_marks = metric == "checklist_solved" and all(
        "checklist" in ev.aggregate_results for a in arms for ev in a.evaluations
    )
    for arm in arms:
        outcomes[arm.arm_id], reasons[arm.arm_id] = {}, {}
        counts = answers[arm.arm_id] = {"answers": 0, "no_mark": 0, REQUEST_FAILED: 0}
        why = None if by_people is None else by_people.get(arm.arm_id, {})
        if why is not None:
            counts.update({LEFT_OPEN: 0, SPLIT: 0, NOT_MARKED: 0})
        for task_id, seen in collect_item_scores(arm.evaluations, metric).items():
            asked = [s for s in seen.statuses if s != ABSENT]
            failed, unmarked = asked.count(MISSING), asked.count(METRIC_UNAVAILABLE)
            solved = None if task_id in left_alone else _solved(seen, metric)
            outcomes[arm.arm_id][task_id] = solved
            reason = (
                NOT_ASKED if task_id in left_alone
                else REQUEST_FAILED if not unmarked
                else NO_RESULT if why is None
                else why.get(task_id, NOT_MARKED)
            )
            if solved is None:
                reasons[arm.arm_id][task_id] = reason
            if task_id not in shared:
                continue
            if why is None:
                counts["answers"] += len(asked)
                counts["no_mark"] += unmarked
                counts[REQUEST_FAILED] += failed
                continue
            counts["answers"] += 1
            if solved is None and (reason == REQUEST_FAILED or task_id in why):
                counts[reason] += 1
        if show_marks:
            marks[arm.arm_id] = {}
            for task_id, seen in collect_item_scores(arm.evaluations, "checklist").items():
                values = _values(seen)
                if values:
                    marks[arm.arm_id][task_id] = math.fsum(values) / len(values)

    repetitions = max(a.repetitions for a in arms)
    if repetitions > 1:
        message = (
            f"Tasks were run up to {repetitions} times. A task counts as solved when more than half "
            "of its repetitions solved it; exactly half counts as not solved."
        )
        if any(a.repetitions % 2 == 0 for a in arms):
            message += " An odd number of repetitions avoids halves."
        warnings.append({"code": "repetitions_by_majority", "message": message})
    return outcomes, OutcomeDetails(
        metric=metric,
        labels={a.arm_id: a.label for a in arms},
        marks_share=marks,
        reasons=reasons,
        answers=answers,
        warnings=tuple(warnings),
    )


def _never_answered(arms: Sequence[ComparisonArm]) -> set[str]:
    """Tasks that no model has an answer for, when the answers were made elsewhere.

    Such answers were pasted, imported or read from a file. A task that they leave out for every
    model was most likely never asked. In a run by OpenBench, a missing answer is a failed request.
    """
    if any(run.get("execution_origin") == "provider_executed" for a in arms for run in a.run_records):
        return set()
    items = [i for a in arms for ev in a.evaluations for i in ev.individual_results]
    return {i.id for i in items} - {i.id for i in items if i.status == "evaluated" and i.model_response is not None}


def _check_metric(arms: Sequence[ComparisonArm], metric: str) -> None:
    unmarked = [a for a in arms if not all(ev.aggregate_results for ev in a.evaluations)]
    if unmarked:
        which = "these answers" if len(unmarked) == len(arms) else f"the answers of {_join([a.label for a in unmarked])}"
        raise ConfigurationError(
            f"Nobody has marked {which} yet. To mark them yourself, without seeing which model wrote which "
            f"answer:\n  {_review_command(arms)}"
        )
    computed = set.intersection(*(set(ev.aggregate_results) for a in arms for ev in a.evaluations))
    usable = sorted(m for m in computed if _is_solved_or_not(m))
    hint = (
        f"Use {' or '.join(usable)}, which these runs have."
        if usable
        else "Run the tasks again with a metric such as exact_match or accuracy."
    )
    if metric == "checklist" and "checklist_solved" in computed:
        hint = "Use checklist_solved."
    if metric not in computed:
        raise ConfigurationError(f"Metric '{metric}' was not computed for every run. {hint}")
    if not _is_solved_or_not(metric):
        raise ConfigurationError(
            f"A verdict needs a metric that says solved or not solved, and '{metric}' doesn't. {hint}"
        )


def _review_command(arms: Sequence[ComparisonArm]) -> str:
    """How to let people mark the answers of these runs."""
    words = ["openbench", "review", "create", "--runs", *(a.arm_id for a in arms), "--output", "review"]
    folders = {Path(path).parent.parent for a in arms for path in a.source_paths}
    if len(folders) == 1 and Path.cwd() / "experiments" not in {folder.absolute() for folder in folders}:
        words += ["--experiments-dir", *map(str, folders)]
    return command_line(words)


def _is_solved_or_not(metric: str) -> bool:
    return metric_score_kind(metric) == "binary" and metric_higher_is_better(metric)


def _values(seen: ItemObservation) -> list[float]:
    """Scores of the repetitions that have a result; an empty or broken reply scores 0."""
    values: list[float] = []
    for value, status in zip(seen.values, seen.statuses, strict=True):
        if status == VALID and value is not None:
            values.append(value)
        elif status == INVALID:
            values.append(0.0)
    return values


def _solved(seen: ItemObservation, metric: str) -> float | None:
    values = _values(seen)
    if any(v not in (0.0, 1.0) for v in values):
        raise ConfigurationError(
            f"Metric '{metric}' is declared as solved or not solved, but gave task '{seen.id}' "
            "a score other than 0 or 1"
        )
    # With every missing repetition counted as not solved, and then as solved.
    asked = sum(s != ABSENT for s in seen.statuses)
    least, most = (2 * (sum(values) + gaps) > asked for gaps in (0, asked - len(values)))
    return float(least) if least == most else None


# ---------------------------------------------------------------------------
# Gaps: tasks without a result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairCounts:
    """How often only one of two models solved a task, over every way to fill the gaps."""

    #: Tasks that both models were asked.
    tasks: int
    #: Of these, tasks where at least one of the two has no result.
    open_tasks: int
    #: Tasks that only ``a`` solved: the fewest and the most.
    only_a: tuple[int, int]
    only_b: tuple[int, int]


def pair_counts(
    a: Mapping[str, float | None], b: Mapping[str, float | None], tasks: Collection[str] | None = None
) -> PairCounts:
    """Count for two models, from ``{task_id: 1.0 | 0.0 | None}``, where ``None`` is a gap.

    The two worst cases are ``(only_a[1], only_b[0])`` for ``b`` and ``(only_a[0], only_b[1])`` for
    ``a``. Both can really happen, each with ``tasks`` tasks. ``tasks`` limits the count to these
    tasks; otherwise every task that both models have, with or without a result, counts.
    """
    shared = sorted((a.keys() & b.keys()) if tasks is None else tasks)
    found = [(a[t], b[t]) for t in shared]

    def possible(mine: float | None, other: float | None) -> bool:
        return mine != 0.0 and other != 1.0

    known_a = sum(x == 1.0 and y == 0.0 for x, y in found)
    known_b = sum(x == 0.0 and y == 1.0 for x, y in found)
    return PairCounts(
        tasks=len(found),
        open_tasks=sum(x is None or y is None for x, y in found),
        only_a=(known_a, sum(possible(x, y) for x, y in found)),
        only_b=(known_b, sum(possible(y, x) for x, y in found)),
    )


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------


def decide(
    outcomes: Mapping[str, Mapping[str, float | None]],
    *,
    gap: float,
    alpha: float = 0.05,
    costs: Mapping[str, CostView] | None = None,
    resamples: int = 10_000,
    analysis_seed: int = 0,
    details: OutcomeDetails | None = None,
) -> dict[str, Any]:
    """Decide between models from ``{arm_id: {task_id: 1.0 | 0.0 | None}}``.

    ``gap`` is the smallest difference in the solved rate that matters to the user (0.1 is 10
    percentage points). It has no default: it has to be chosen before looking at the results.
    ``costs`` are averages, so they can't tell a cheaper model from chance. :func:`use_costs` can.
    ``p_difference`` and ``p_tie`` in the result are Holm-adjusted, so they are the numbers the
    decision used; ``interval`` is an unadjusted 95% percentile bootstrap interval (approximate) and
    decides nothing.

    ``None`` is a gap: the model was asked, and there is no result. The counts and p-values of a pair cover
    the ``tasks`` that both of its models have a result for, so a third model without marks doesn't stop it.
    But a pair is only ``better`` or ``tied`` if it stays so however the gaps are filled, over all tasks that
    every model was asked. A task that is absent for some model, or whose reason is ``not_asked``, is left
    out for all and isn't a gap.
    """
    details = details or OutcomeDetails()
    costs = costs or {}
    _check_number("gap", gap, 1.0)
    _check_number("alpha", alpha, 0.5)
    arm_ids = sorted(outcomes)
    if len(arm_ids) < 2:
        raise ConfigurationError("A verdict needs at least two models")
    _check_outcomes(outcomes)
    _check_costs(costs, arm_ids)

    every_task = set().union(*(outcomes[a] for a in arm_ids))
    asked = _asked(outcomes, details)
    shared = {
        (a, b): [t for t in asked if outcomes[a][t] is not None and outcomes[b][t] is not None]
        for a, b in combinations(arm_ids, 2)
    }
    own = compared_tasks(outcomes, details)
    n = len(set().union(*own.values()))
    solved = {a: {t for t in own[a] if outcomes[a][t]} for a in arm_ids}

    pairs: list[dict[str, Any]] = []
    if any(len(tasks) >= 2 for tasks in shared.values()):
        pairs = _compare_pairs(
            shared, solved, gap=gap, alpha=alpha, resamples=resamples,
            analysis_seed=analysis_seed, metric=details.metric or "",
        )
    seen = _conclude(arm_ids, pairs)
    gaps = any(outcomes[a][t] is None for a in arm_ids for t in asked)
    if pairs and gaps:
        _hold_against_gaps(pairs, outcomes, asked, gap, alpha)
    outcome, candidates, open_pairs = _conclude(arm_ids, pairs)
    recommended: str | None = None
    because: str | None = None  # between tied models, use_costs says
    more_tasks: dict[str, Any] | None = None
    tie_out_of_reach = False
    if outcome == BETTER:
        recommended, because = candidates[0], SOLVED_MORE
    # A result that was said holds however the gaps are filled. Without one, they may bring it.
    could_change = (
        outcome in (NOT_SETTLED, NO_COMPARISON) and gaps and _gaps_can_settle(outcomes, arm_ids, asked, gap, alpha)
    )
    # Results that are missing come before more tasks, which would leave the same gaps.
    if outcome == NOT_SETTLED and seen[0] == NOT_SETTLED and not could_change:
        plan = [p for p in open_pairs if not p["gaps_decide"]]
        if plan and all(p["tasks"] >= 2 for p in plan):
            more_tasks, tie_out_of_reach = _more_tasks(plan, min(p["tasks"] for p in plan), gap, alpha / len(pairs))

    unshared = {t for a in arm_ids for t in own[a] if t not in details.marks_share.get(a, {})}
    marked = {a: sorted(set(own[a]) - unshared) for a in arm_ids}
    models: list[dict[str, Any]] = [
        {
            "arm_id": a,
            "label": " ".join(str(details.labels.get(a, a)).split()) or a,
            "solved": len(solved[a]),
            "tasks": len(own[a]),
            "solved_rate": len(solved[a]) / len(own[a]) if own[a] else None,
            "marks_share": (
                math.fsum(details.marks_share[a][t] for t in marked[a]) / len(marked[a]) if marked[a] else None
            ),
            "candidate": a in candidates,
            "cost_per_task": float(costs[a][0]) if a in costs else None,
            "currency": costs[a][1] if a in costs else None,
        }
        for a in arm_ids
    ]
    models.sort(key=lambda m: (-(m["solved_rate"] or 0.0), m["arm_id"]))
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "analysis": "verdict",
        "outcome": outcome,
        "headline": "",
        "sentences": [],
        "metric": details.metric,
        "gap": float(gap),
        "alpha": float(alpha),
        "tasks_compared": n,
        "left_out": _left_out(outcomes, arm_ids, every_task, details.reasons),
        "models": models,
        "pairs": pairs,
        "recommended": recommended,
        "recommended_because": because,
        "more_tasks": more_tasks,
        "missing": _missing(outcomes, arm_ids, asked, details, seen[0], could_change),
        "warnings": [dict(w) for w in details.warnings]
        + _warnings(outcomes, arm_ids, every_task, n, pairs, tie_out_of_reach, alpha, _fewer(own, n)),
    }
    payload["headline"] = _headline(payload)
    use_costs(payload, [])
    return payload


def use_costs(payload: dict[str, Any], cost_differences: Sequence[Mapping[str, Any]]) -> None:
    """Name the cheaper of tied models in ``payload``, but only if that isn't chance (v0.6.0).

    ``cost_differences`` has a row of :func:`openbench.cost_difference.cost_difference` for each pair.
    A model is named if it is clearly cheaper than every other tied one: its range is wholly on one
    side of zero, or the difference is the same on each of 80 tasks or more, and no answer is
    missing. A model that costs nothing needs no range. Who is better or tied never changes.
    """
    if cost_differences:
        payload["cost_differences"] = list(cost_differences)
    if payload["outcome"] == TIED:
        tied = _candidates(payload)
        costs = {m["arm_id"]: (m["cost_per_task"], m["currency"]) for m in tied if m["cost_per_task"] is not None}
        cheapest = _cheapest([m["arm_id"] for m in tied], costs)
        rows = _rows_of(payload, tied)
        named = {cheaper(row) for row in rows if cheapest in (row["a"], row["b"])}
        free = cheapest is not None and costs[cheapest][0] == 0 and not missing_answers(rows)
        sure = free or (named == {cheapest} and len(rows) == len(tied) * (len(tied) - 1) // 2)
        payload["recommended"] = cheapest if sure else None
        payload["recommended_because"] = COSTS_LESS if payload["recommended"] else None
    if in_doubt(payload):
        payload["recommended"] = payload["recommended_because"] = payload["more_tasks"] = None
    payload["sentences"] = describe(payload)


def in_doubt(payload: Mapping[str, Any]) -> bool:
    """Whether people who checked the judge speak against the result.

    Then no model is recommended, and no number of tasks: the judge would repeat its mistakes on new ones.
    """
    review = payload.get("review")
    return bool(review and review["in_doubt"])


def _rows_of(payload: Mapping[str, Any], tied: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The cost differences between tied models."""
    ids = {m["arm_id"] for m in tied}
    return [row for row in payload.get("cost_differences", []) if {row["a"], row["b"]} <= ids]


def _asked(outcomes: Mapping[str, Mapping[str, float | None]], details: OutcomeDetails) -> list[str]:
    """The tasks that every model was asked, with or without a result."""
    return sorted(
        t for t in set().union(*outcomes.values())
        if all(t in row and details.reasons.get(a, {}).get(t) != NOT_ASKED for a, row in outcomes.items())
    )


def compared_tasks(
    outcomes: Mapping[str, Mapping[str, float | None]], details: OutcomeDetails | None = None
) -> dict[str, list[str]]:
    """The tasks that count for each model: it has a result for them, and so has another model.

    That is one list for all if every model has a result for each of these tasks. If no two models share
    more than one task, there is nothing to test, and only a task that all of them share counts.
    """
    known = {
        a: {t for t in _asked(outcomes, details or OutcomeDetails()) if outcomes[a][t] is not None} for a in outcomes
    }
    if all(len(known[a] & known[b]) < 2 for a, b in combinations(known, 2)):
        everyone = sorted(set.intersection(*known.values()))
        return {a: everyone for a in known}
    return {a: sorted(known[a] & set().union(*(known[b] for b in known if b != a))) for a in known}


def on_same_tasks(payload: Mapping[str, Any]) -> bool:
    """Whether all comparisons rest on the same tasks. With gaps and three models or more, they may not."""
    return all(m["tasks"] == payload["tasks_compared"] for m in payload["models"])


def result_holds(
    payload: Mapping[str, Any], outcomes: Mapping[str, Mapping[str, float | None]], details: OutcomeDetails
) -> bool:
    """Whether a "better" or "tied" of a verdict stays the same with these outcomes, however their gaps are filled.

    For outcomes with more tasks than the verdict compared, or with more gaps, that are the same otherwise.
    """
    pairs = [dict(p) for p in payload["pairs"]]
    _hold_against_gaps(pairs, outcomes, _asked(outcomes, details), payload["gap"], payload["alpha"])
    outcome, candidates, _ = _conclude(sorted(outcomes), pairs)
    return outcome == payload["outcome"] and set(candidates) == {m["arm_id"] for m in payload["models"] if m["candidate"]}


def _conclude(
    arm_ids: Sequence[str], pairs: Sequence[Mapping[str, Any]]
) -> tuple[str, list[str], list[Mapping[str, Any]]]:
    """The outcome, the models still in the running and the pairs that keep it open."""
    if not pairs:
        return NO_COMPARISON, [], []
    out = {_loser(p) for p in pairs if p["result"] == BETTER}
    candidates = [a for a in arm_ids if a not in out]
    open_pairs = [
        p for p in pairs if p["result"] == NOT_SETTLED and p["a"] in candidates and p["b"] in candidates
    ]
    if len(candidates) == 1:
        return BETTER, candidates, []
    return (NOT_SETTLED if open_pairs else TIED), candidates, open_pairs


def _hold_against_gaps(
    pairs: Sequence[dict[str, Any]],
    outcomes: Mapping[str, Mapping[str, float | None]],
    asked: Sequence[str],
    gap: float,
    alpha: float,
) -> None:
    """Take back every result that some way of filling the gaps would change.

    The paired p-value only grows when the leader wins fewer tasks alone or the other one more, and
    each side of the tie test moves the same way. So three cases stand for all of them: all gaps
    against one model, all against the other, and the one that brings the two closest together. Holm's
    method keeps that order, so p-values that are the worst for every pair at once are safe, if a
    little strict.
    """
    n = len(asked)
    models = sorted({p["a"] for p in pairs} | {p["b"] for p in pairs})
    counts = [pair_counts(outcomes[p["a"]], outcomes[p["b"]], asked) for p in pairs]

    def tie(only_a: int, only_b: int) -> float:
        if n > BINARY_EXACT_MAX_N or abs(only_a - only_b) >= gap * n:
            return 1.0  # no tie can be confirmed there
        p_value = _tie_test(only_b, only_a, n, gap, alpha).p_tost
        return 1.0 if p_value is None else p_value

    def closest(c: PairCounts) -> tuple[int, int]:
        level = max(c.only_a[0], c.only_b[0])
        return min(level, c.only_a[1]), min(level, c.only_b[1])

    worst = []
    for p, c in zip(pairs, counts, strict=True):
        ahead, behind = (c.only_a[0], c.only_b[1]) if _loser(p) == p["b"] else (c.only_b[0], c.only_a[1])
        worst.append(_mcnemar_p(ahead, behind) if ahead > behind else 1.0)
    p_difference = adjust_p_values(worst, "holm").adjusted
    p_tie: Sequence[float] = [1.0] * len(pairs)
    if any(p["result"] == TIED for p in pairs):
        p_tie = adjust_p_values(
            [max(tie(c.only_a[0], c.only_b[1]), tie(c.only_a[1], c.only_b[0])) for c in counts], "holm"
        ).adjusted
    could_tie: Sequence[float] = [1.0] * len(pairs)
    if any(p["result"] == BETTER and x <= alpha for p, x in zip(pairs, p_difference, strict=True)):
        could_tie = adjust_p_values([tie(*closest(c)) for c in counts], "holm").adjusted
    for i, (p, c) in enumerate(zip(pairs, counts, strict=True)):
        p["open_tasks"], p["p_difference_worst"] = c.open_tasks, p_difference[i]
        holds = {
            BETTER: p_difference[i] <= alpha and could_tie[i] > alpha, TIED: p_tie[i] <= alpha, NOT_SETTLED: True,
        }[p["result"]]
        if not holds:
            p["result"], p["gaps_decide"] = NOT_SETTLED, True
    # Two tied leaders aren't safe if a model that is out could still beat one of them.
    out = {_loser(p) for p in pairs if p["result"] == BETTER}
    if len(models) - len(out) < 2:
        return
    for p, c in zip(pairs, counts, strict=True):
        if p["result"] != NOT_SETTLED or len(out & {p["a"], p["b"]}) != 1 or not c.open_tasks:
            continue
        wins, losses = (c.only_a[1], c.only_b[0]) if p["a"] in out else (c.only_b[1], c.only_a[0])
        if wins > losses and _mcnemar_p(wins, losses) <= alpha:
            for q in pairs:
                if q["result"] == TIED and {q["a"], q["b"]} & ({p["a"], p["b"]} - out):
                    q["result"], q["gaps_decide"] = NOT_SETTLED, True


def _gaps_can_settle(
    outcomes: Mapping[str, Mapping[str, float | None]], arm_ids: Sequence[str], asked: Sequence[str], gap: float, alpha: float
) -> bool:
    """Whether some way of filling the gaps gives "better" or "tied".

    ``True`` always rests on such a way. The ways tried are the best one for each model and those that
    bring the models closest together. With two models that missed none in tests of every way. With
    three it missed about 2 in 100, so ``False`` says that none was found, not that there is none.
    """
    n = len(asked)
    if n < 2:
        return False
    couples = list(combinations(arm_ids, 2))
    known = {a: {t for t in asked if outcomes[a][t] == 1.0} for a in arm_ids}
    open_ = {a: [t for t in asked if outcomes[a][t] is None] for a in arm_ids}

    def counts(filled: Mapping[str, set[str]]) -> list[tuple[int, int]]:
        return [(len(filled[a] - filled[b]), len(filled[b] - filled[a])) for a, b in couples]

    def settles(filled: Mapping[str, set[str]]) -> bool:
        found = counts(filled)
        differ = adjust_p_values([_mcnemar_p(only_b, only_a) for only_a, only_b in found], "holm").adjusted
        ties = []
        for only_a, only_b in found:
            near = n <= BINARY_EXACT_MAX_N and abs(only_a - only_b) < gap * n
            p_value = _tie_test(only_b, only_a, n, gap, alpha).p_tost if near else 1.0
            ties.append(1.0 if p_value is None else p_value)
        tied = adjust_p_values(ties, "holm").adjusted
        pairs = [
            {
                "a": a, "b": b, "only_a": only_a, "only_b": only_b,
                "result": TIED if tied[i] <= alpha else BETTER if differ[i] <= alpha else NOT_SETTLED,
            }
            for i, ((a, b), (only_a, only_b)) in enumerate(zip(couples, found, strict=True))
        ]
        return _conclude(arm_ids, pairs)[0] != NOT_SETTLED

    for best in arm_ids:
        if settles({a: known[a] | set(open_[a]) if a == best else known[a] for a in arm_ids}):
            return True
    if n > BINARY_EXACT_MAX_N:
        return False

    # Give each gap what the other models have there, then move the totals towards each other.
    others = {t: sum(1 if outcomes[a][t] else -1 for a in arm_ids if outcomes[a][t] is not None) for t in asked}
    ranked = {a: sorted(open_[a], key=lambda t: -others[t]) for a in arm_ids}
    agreeing = {a: sum(others[t] > 0 for t in open_[a]) for a in arm_ids}
    totals = {a: len(known[a]) + agreeing[a] for a in arm_ids}

    def moved(goal: int, steps: int) -> dict[str, set[str]]:
        filled = {}
        for a in arm_ids:
            by = max(-steps, min(steps, goal - totals[a]))
            filled[a] = known[a] | set(ranked[a][:max(0, agreeing[a] + by)])
        return filled

    def closeness(filled: Mapping[str, set[str]]) -> float:
        def of(only_a: int, only_b: int) -> float:
            share = abs(only_a - only_b) / n
            return (gap - share) / math.sqrt(((only_a + only_b) / n - share**2) / n + 1e-9)

        return min(of(*c) for c in counts(filled))

    goals = {min(totals.values()), max(totals.values()), round(sum(totals.values()) / len(totals))}
    apart = max(totals.values()) - min(totals.values())
    ways = [moved(goal, steps) for goal in goals for steps in range(min(apart, max(map(len, open_.values()))) + 1)]
    different = {tuple(counts(way)): way for way in ways}.values()
    return any(map(settles, sorted(different, key=closeness, reverse=True)[:_WAYS_TRIED]))


def _check_number(name: str, value: object, below: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < value < below:
        raise ConfigurationError(f"{name} must be a number above 0 and below {below:g}")


def _check_outcomes(outcomes: Mapping[str, Mapping[str, float | None]]) -> None:
    for arm_id, by_task in outcomes.items():
        for task_id, value in by_task.items():
            if value is not None and value not in (0.0, 1.0):
                raise ConfigurationError(
                    f"Outcome of task '{task_id}' for '{arm_id}' must be 1 (solved), 0 (not solved) or None"
                )


def _check_costs(costs: Mapping[str, CostView], arm_ids: Sequence[str]) -> None:
    unknown = sorted(set(costs) - set(arm_ids))
    if unknown:
        raise ConfigurationError(f"Costs were given for unknown arms: {', '.join(unknown)}")
    for arm_id, (amount, currency) in costs.items():
        if isinstance(amount, bool) or not math.isfinite(amount) or amount < 0 or not currency:
            raise ConfigurationError(f"The cost for '{arm_id}' needs an amount of 0 or more and a currency")


def _compare_pairs(
    shared: Mapping[tuple[str, str], Sequence[str]],
    solved: Mapping[str, set[str]],
    *,
    gap: float,
    alpha: float,
    resamples: int,
    analysis_seed: int,
    metric: str,
) -> list[dict[str, Any]]:
    """Test every pair on its own tasks and Holm-adjust the difference tests and the tie tests separately.

    A pair with fewer than two tasks isn't tested, but it stays in both families: that the marks are missing
    must not make the other pairs easier to settle.
    """
    counts = [
        (len(solved[a].intersection(tasks) - solved[b]), len(solved[b].intersection(tasks) - solved[a]))
        for (a, b), tasks in shared.items()
    ]
    difference = adjust_p_values(
        [_mcnemar_p(only_b, only_a) for only_a, only_b in counts], "holm"
    ).adjusted
    ties = equivalence_family_holm(
        [
            _tie_test(only_b, only_a, max(1, len(tasks)), gap, alpha)  # one task never shows a tie
            for (only_a, only_b), tasks in zip(counts, shared.values(), strict=True)
        ],
        alpha,
        "verdict_ties",
    )
    pairs: list[dict[str, Any]] = []
    for ((a, b), tasks), (only_a, only_b), p_difference, tie in zip(
        shared.items(), counts, difference, ties, strict=True
    ):
        interval = paired_bootstrap_ci(
            [float(t in solved[b]) - float(t in solved[a]) for t in tasks],
            resamples=resamples, analysis_seed=analysis_seed, metric=metric, arm_a=a, arm_b=b,
        ) if len(tasks) >= 2 else None
        if tie.familywise_result == ESTABLISHED:
            result = TIED
        elif p_difference <= alpha:
            result = BETTER
        else:
            result = NOT_SETTLED
        pairs.append(
            {
                "a": a,
                "b": b,
                "tasks": len(tasks),
                "only_a": only_a,
                "only_b": only_b,
                "difference": (only_b - only_a) / len(tasks) if tasks else None,
                "interval": [interval.lower, interval.upper] if interval else None,
                "p_difference": p_difference,
                "p_tie": tie.adjusted_p_tost if len(tasks) >= 2 else None,
                "result": result,
                "open_tasks": 0,
                "p_difference_worst": p_difference,
                "gaps_decide": False,
            }
        )
    return pairs


def fewest_tasks(models: int, alpha: float) -> int:
    """The fewest tasks on which one of ``models`` models can be found better than another at all."""
    tasks, pairs = 1, math.comb(models, 2)
    while pairs * _mcnemar_p(tasks, 0) > alpha:
        tasks += 1
    return tasks


def _mcnemar_p(only_b: int, only_a: int) -> float:
    p_value = mcnemar_exact(only_b, only_a).p_value
    return 1.0 if p_value is None else p_value


def _tie_test(only_b: int, only_a: int, n: int, gap: float, alpha: float) -> EquivalenceResult:
    """The exact tie test, without the last digits of a p-value that is nowhere near ``alpha``.

    Certifying a large p-value to nine digits can take over a minute when one model is clearly
    ahead. A first pass gives an upper bound at most ``_ROUGH_TOLERANCE`` above the exact value.
    If that settles that the pair isn't tied, it is reported; otherwise the test runs again in
    full. The decision is always the one that the full test makes.
    """
    rough = tost_paired_binary_exact(
        only_b, only_a, n, margin=gap, alpha=alpha, compute_interval=False, tolerance=_ROUGH_TOLERANCE
    )
    if rough.p_tost is None or rough.p_tost > alpha + _ROUGH_TOLERANCE:
        return rough
    return tost_paired_binary_exact(only_b, only_a, n, margin=gap, alpha=alpha, compute_interval=False)


def _loser(pair: Mapping[str, Any]) -> str:
    return str(pair["a"] if pair["only_b"] > pair["only_a"] else pair["b"])


def _cheapest(candidates: Sequence[str], costs: Mapping[str, CostView]) -> str | None:
    """The one cheapest candidate, or ``None`` if a cost is missing, or currencies or prices clash."""
    if any(a not in costs for a in candidates) or len({costs[a][1] for a in candidates}) != 1:
        return None
    lowest = min(costs[a][0] for a in candidates)
    cheapest = [a for a in candidates if _as_cheap(costs[a][0], lowest)]
    return cheapest[0] if len(cheapest) == 1 else None


def _as_cheap(amount: float, lowest: float) -> bool:
    return math.isclose(amount, lowest, rel_tol=_COST_TOLERANCE)


def _tasks_needed(psi: float, gap: float, alpha: float) -> dict[str, int]:
    """Tasks for 80% power: to find a difference of ``gap``, and to confirm a tie.

    Difference: exact power of the paired test. Tie between models that do equally well: a
    normal approximation. ``alpha`` is already divided by the number of pairs.
    """
    z = NormalDist().inv_cdf(1.0 - alpha) + NormalDist().inv_cdf(0.9)
    needed = {"tie": math.ceil(z * z * psi / (gap * gap))}
    items = plan_binary(delta=gap, discordance=psi, alpha=alpha, max_n=_PLAN_MAX_TASKS)["items_needed"]
    if items is not None:
        needed["difference"] = items
    return needed


def _more_tasks(
    open_pairs: Sequence[Mapping[str, Any]], n: int, gap: float, alpha: float
) -> tuple[dict[str, Any] | None, bool]:
    """Roughly how many more tasks would settle every open pair, and whether a tie is out of reach.

    It is out of reach when the plan ends above ``BINARY_EXACT_MAX_N`` tasks, where a tie can't be
    confirmed. Then only finding a difference is planned, and there may be nothing to report.
    """
    psi = max(max((p["only_a"] + p["only_b"] + 1) / (p["tasks"] + 2) for p in open_pairs), gap)
    needed = _tasks_needed(psi, gap, alpha)
    purpose = max(needed, key=lambda k: (needed[k], k))
    about = _round_up(max(1, needed[purpose] - n))
    out_of_reach = n > BINARY_EXACT_MAX_N or (needed[purpose] > n and n + about > BINARY_EXACT_MAX_N)
    if out_of_reach:
        purpose = "difference"
        if needed.get(purpose, 0) <= n:
            return None, True
        about = _round_up(needed[purpose] - n)
    return {"about": about, "for": purpose, "assumes_disagreement": psi}, out_of_reach


def _round_up(value: int) -> int:
    """Round a positive integer up to two significant digits."""
    step = 10 ** max(0, len(str(value)) - 2)
    return -(-value // step) * step


def _missing(
    outcomes: Mapping[str, Mapping[str, float | None]],
    arm_ids: Sequence[str],
    asked: Sequence[str],
    details: OutcomeDetails,
    without_them: str,
    could_change: bool,
) -> dict[str, Any] | None:
    """How many answers have no result, and whether that decides. ``None`` when there are none."""
    by_model = {}
    for a in arm_ids:
        gaps = [t for t in asked if outcomes[a][t] is None]
        failed = sum(details.reasons.get(a, {}).get(t) == REQUEST_FAILED for t in gaps)
        count = details.answers.get(
            a, {"answers": len(asked), "no_mark": len(gaps) - failed, REQUEST_FAILED: failed}
        )
        if any(count.get(reason) for reason in ("no_mark", REQUEST_FAILED, LEFT_OPEN, SPLIT, NOT_MARKED)):
            by_model[a] = {**count, "tasks_open": len(gaps)}
    if not by_model:
        return None
    return {
        "by_model": by_model, "tasks_asked": len(asked),
        "could_change_result": could_change, "result_without_them": without_them,
    }


def missing_results_help(payload: Mapping[str, Any]) -> bool:
    """Whether to advise getting the missing results: there is no result, and they may help."""
    missing = payload.get("missing")
    if not missing or payload["outcome"] not in (NOT_SETTLED, NO_COMPARISON):
        return False
    # Above the limit of the tie test, similar models stay open with every result there.
    return missing["could_change_result"] or missing["tasks_asked"] <= BINARY_EXACT_MAX_N


def _left_out(
    outcomes: Mapping[str, Mapping[str, float | None]],
    arm_ids: Sequence[str],
    every_task: set[str],
    reasons: Mapping[str, Mapping[str, str]],
) -> dict[str, dict[str, int]]:
    """Tasks without an outcome, by arm and reason. Arms with none are left out."""
    result: dict[str, dict[str, int]] = {}
    for a in arm_ids:
        counts = {NO_RESULT: 0, REQUEST_FAILED: 0}
        for t in every_task:
            if outcomes[a].get(t) is None:
                failed = reasons.get(a, {}).get(t) == REQUEST_FAILED
                counts[REQUEST_FAILED if failed else NO_RESULT] += 1
        if any(counts.values()):
            result[a] = counts
    return result


def _fewer(own: Mapping[str, Sequence[str]], n: int) -> dict[str, int]:
    """The models that are compared on fewer than all ``n`` tasks that count for some pair, and on how many."""
    return {a: len(tasks) for a, tasks in own.items() if len(tasks) < n}


def _warnings(
    outcomes: Mapping[str, Mapping[str, float | None]],
    arm_ids: Sequence[str],
    every_task: set[str],
    n: int,
    pairs: Sequence[Mapping[str, Any]],
    tie_out_of_reach: bool,
    alpha: float,
    fewer: Mapping[str, int] | None = None,
) -> list[dict[str, str]]:
    found: list[tuple[str, str]] = []
    left_out = len(every_task) - n
    if left_out:
        found.append((
            "tasks_left_out",
            f"{left_out} of {len(every_task)} tasks were left out, because at least one model has no "
            "result for them. The solved rates don't cover them. If those are the harder tasks, the "
            "rates look too good.",
        ))
    absent = {a: sum(1 for t in every_task if t not in outcomes[a]) for a in arm_ids}
    if any(absent.values()):
        listed = ", ".join(f"{a} lacks {count}" for a, count in absent.items() if count)
        found.append(("tasks_not_in_every_run", f"The runs don't cover one shared set of tasks: {listed}."))
    if not pairs:
        return [{"code": code, "message": message} for code, message in found]
    if n < _LOW_TASKS:
        message = f"Only {n} tasks were compared, so only a large gap can show."
        fewest = fewest_tasks(len(arm_ids), alpha)
        if n < fewest:
            message = (
                f"Only {n} tasks were compared. That is too few to find any model better, "
                f"even one that solved every task that another missed. It takes at least {fewest}."
            )
        found.append(("few_tasks", message))
    nothing = [a for a, count in fewer.items() if not count] if fewer else []
    fewer = {a: count for a, count in fewer.items() if count} if fewer else {}
    if nothing:
        found.append((
            "model_without_result",
            f"{_join(nothing)} {'has' if len(nothing) == 1 else 'have'} no result for any task that was compared, so nothing "
            f"is said about {'it' if len(nothing) == 1 else 'them'}.",
        ))
    if fewer:
        listed = _join([f"{count:,} of {n:,} for {a}" for a, count in fewer.items()])
        found.append((
            "pairs_on_different_tasks",
            f"Each two models are compared on the tasks that both have a result for. That is {listed}. "
            + ("Its solved rate covers only those. If they are the easier tasks, it looks too good." if len(fewer) == 1 else
               "Their solved rates cover only those. If they are the easier tasks, these rates look too good."),
        ))
    if any(p["interval"] and p["interval"][0] == p["interval"][1] for p in pairs):
        found.append((
            "interval_without_width",
            "For at least one pair every task came out alike, so its interval has no width. "
            "That doesn't make the result certain for other tasks.",
        ))
    if n > BINARY_EXACT_MAX_N:
        found.append((
            "tie_not_tested",
            f"The exact tie test covers up to {BINARY_EXACT_MAX_N} tasks, so no tie can be confirmed here.",
        ))
    elif any(p["p_tie"] is None and p["tasks"] >= 2 for p in pairs):
        found.append(("tie_not_tested", "The exact tie test gave no answer for at least one pair."))
    elif tie_out_of_reach:
        found.append((
            "tie_out_of_reach",
            f"Confirming a tie would take more than the {BINARY_EXACT_MAX_N} tasks that the exact "
            "tie test covers. A wider gap needs fewer tasks.",
        ))
    return [{"code": code, "message": message} for code, message in found]


# ---------------------------------------------------------------------------
# The words
# ---------------------------------------------------------------------------


def describe(payload: Mapping[str, Any]) -> list[str]:
    """The verdict as fixed sentences. Reports print these and add none about who won."""
    if payload.get("looks"):
        from openbench.looks import describe_looks

        return describe_looks(payload)
    writer = {
        BETTER: _describe_better,
        TIED: _describe_tied,
        NOT_SETTLED: _describe_not_settled,
        NO_COMPARISON: _describe_no_comparison,
    }[payload["outcome"]]
    sentences = writer(payload)
    if payload.get("missing") and payload["outcome"] in (BETTER, TIED):
        sentences.append(f"{_describe_missing(payload)}. That can't change the result.")
    return sentences if payload["outcome"] == NO_COMPARISON else [*sentences, CLOSING_SENTENCE]


def _describe_missing(payload: Mapping[str, Any]) -> str:
    """Which answers have no result, without the full stop."""
    names = _names(payload)
    by_model = payload["missing"]["by_model"]
    left_open = [(names[a], count) for a, count in by_model.items() if count.get(LEFT_OPEN)]
    # "model-a's answer open or unsure on 2 of 60 tasks and model-b's on 20"
    listed = [
        f"{name}'s on {count[LEFT_OPEN]:,}" if position
        else f"{name}'s answer open or unsure on {count[LEFT_OPEN]:,} of {count['answers']:,} tasks"
        for position, (name, count) in enumerate(left_open)
    ]
    parts = [f"People left {_join(listed)}"] if listed else []
    for reason, what in ((SPLIT, "were split evenly on"), (NOT_MARKED, "haven't marked")):
        about = [f"{names[a]}'s answer to {c[reason]:,} of {c['answers']:,} tasks" for a, c in by_model.items() if c.get(reason)]
        if about:
            parts.append(f"{'people' if parts else 'People'} {what} {_join(about)}")
    for a, count in by_model.items():
        if count["no_mark"]:
            verb = "has" if count["no_mark"] == 1 else "have"
            parts.append(f"{count['no_mark']:,} of {names[a]}'s {count['answers']:,} answers {verb} no mark")
        if count[REQUEST_FAILED] and LEFT_OPEN not in count:
            verb = "is" if count[REQUEST_FAILED] == 1 else "are"
            parts.append(f"{count[REQUEST_FAILED]:,} of {names[a]}'s {count['answers']:,} answers {verb} missing")
    unanswered = {names[a]: c[REQUEST_FAILED] for a, c in by_model.items() if c[REQUEST_FAILED] and LEFT_OPEN in c}
    if unanswered:
        parts.append(no_answer_text(
            unanswered, payload["missing"]["tasks_asked"],
            some=any(w["code"] == "repetitions_by_majority" for w in payload["warnings"]),
        ))
    return _join(parts)


def no_answer_text(counts: Mapping[str, int], tasks: int, *, some: bool = False) -> str:
    """Which models have no answer to how many tasks. ``some``: they may have too few repetitions."""
    first, *others = counts.items()
    what = "no answer, or too few," if some else "no answer"
    return _join([
        f"{first[0]} has {what} to {first[1]:,} of {tasks:,} {'task' if tasks == 1 else 'tasks'}",
        *(f"{name} to {count:,}" for name, count in others),
    ])


def _describe_help(payload: Mapping[str, Any]) -> str:
    """How to get the missing results."""
    counts = payload["missing"]["by_model"].values()
    if any(LEFT_OPEN in c for c in counts):
        left_open = any(c[LEFT_OPEN] or c[SPLIT] for c in counts)
        what = "have another person look at " + (
            "the open ones" if any(c[REQUEST_FAILED] or c[NOT_MARKED] for c in counts) else "those answers"
        )
        steps = [what] if left_open else []
        if any(c[REQUEST_FAILED] for c in counts):
            steps.append("get the missing answers, and then let people mark them in a new review")
        elif any(c[NOT_MARKED] for c in counts):
            steps.append("let people mark those answers in a new review")
        return f"What helps: {'. Also, '.join(steps)}."
    marks, answers = any(c["no_mark"] for c in counts), any(c[REQUEST_FAILED] for c in counts)
    by_rule = help_without_judge(payload.get("metric")) if marks else None
    send_again = "for example by sending failed requests again"
    if payload["missing"].get("needs_more_tokens"):
        send_again = "with a higher --max-tokens for all models, because the limit was used up before an answer began"
    if by_rule:
        return f"What helps: {f'get the missing answers, {send_again}. Also, ' if answers else ''}{by_rule}."
    if marks and payload["missing"].get("judge_would_repeat"):
        first = f"get the missing answers, {send_again}, and " if answers else ""
        return (f"What helps: {first}get the missing marks from another judge or from people. The same judge would most "
                "likely say the same again.")
    if marks and answers:
        return f"What helps: get the missing answers, {send_again}, and ask the judge for the missing marks again."
    if answers:
        return f"What helps: get the missing answers, {send_again}."
    return "What helps: ask the judge for the missing marks again, or get them from another judge or from people."


def _headline(payload: Mapping[str, Any]) -> str:
    names = _names(payload)
    if payload["outcome"] == BETTER:
        return f"{names[payload['recommended']]} solved more of these tasks."
    if payload["outcome"] == TIED:
        return f"{_join([names[m['arm_id']] for m in _candidates(payload)])} are tied on these tasks."
    if payload["outcome"] == NOT_SETTLED:
        return "Not settled yet."
    return _describe_no_comparison(payload)[0]


MORE_THAN_LUCK = "That is more than luck would explain."


def _describe_better(payload: Mapping[str, Any]) -> list[str]:
    names = _names(payload)
    best, *others = sorted(payload["models"], key=lambda m: not m["candidate"])
    against = _join([f"{_solved_of(m, best)} for {names[m['arm_id']]}" for m in others])
    sentences = [
        f"{names[best['arm_id']]} solved more of these tasks: {best['solved']} of {best['tasks']}, "
        f"against {against}.",
        MORE_THAN_LUCK,
    ]
    leads = [_lead(pair, best["arm_id"]) for pair in payload["pairs"] if best["arm_id"] in (pair["a"], pair["b"])]
    lead = min(leads) if leads else (best["solved"] - max(m["solved"] for m in others)) / best["tasks"]
    if lead < payload["gap"] - 1e-9:
        sentences.append(f"The lead seen here is smaller than the {_points(payload['gap'])} you chose.")
    return sentences


def _lead(pair: Mapping[str, Any], arm_id: str) -> float:
    """By how much of their shared tasks a model is ahead of the other one of its pair."""
    lead = pair["difference"] or 0.0
    return float(lead if pair["b"] == arm_id else -lead)


def _solved_of(model: Mapping[str, Any], other: Mapping[str, Any]) -> str:
    """How many tasks a model solved, and of how many if that isn't the number just named for the other model."""
    return f"{model['solved']}" + ("" if model["tasks"] == other["tasks"] else f" of {model['tasks']}")


def _describe_tied(payload: Mapping[str, Any]) -> list[str]:
    names = _names(payload)
    tied = _candidates(payload)
    points = _points(payload["gap"])
    two = len(tied) == 2
    sentences = [
        f"{_join([names[m['arm_id']] for m in tied])} are tied on these tasks: the "
        f"{'difference is' if two else 'differences are'} smaller than the {points} you chose."
    ]
    in_tie = {m["arm_id"] for m in tied}
    for pair in payload["pairs"]:
        if {pair["a"], pair["b"]} <= in_tie and pair["p_difference_worst"] <= payload["alpha"]:
            behind = _loser(pair)
            ahead = pair["b"] if behind == pair["a"] else pair["a"]
            sentences.append(
                f"{names[ahead]} is slightly ahead of {names[behind]}: it solved "
                f"{abs(pair['only_b'] - pair['only_a'])} more of {pair['tasks']} tasks, "
                "which is more than luck would explain."
            )
    sentences += _describe_out(payload, names)
    costs = [m["cost_per_task"] for m in tied]
    least = "less" if two else "least"
    if in_doubt(payload):
        sentences.append("People's marks put this in doubt, so cost doesn't decide it.")
    elif payload["recommended"] is not None:
        sentences.append(
            f"{names[payload['recommended']]} costs {least}, so it is the sensible choice."
        )
    elif any(c is None for c in costs) and any(
        w["code"] in ("cost_not_measured", "cost_partly_known") for w in payload["warnings"]
    ):
        sentences.append(f"Not every cost is known, so this can't say which one costs {least}.")
    elif any(c is None for c in costs):
        sentences.append(f"Add prices to see which one costs {least}.")
    elif len({m["currency"] for m in tied}) > 1:
        sentences.append(f"Their prices are in different currencies, so this can't say which one costs {least}.")
    else:
        cheap = [names[m["arm_id"]] for m in tied if _as_cheap(m["cost_per_task"], min(costs))]
        if len(cheap) > 1:
            sentences.append(f"{_join(cheap)} cost as much as each other, so cost doesn't decide it.")
        else:
            sentences += _describe_unsure_costs(payload, tied, names)
    return sentences


def _describe_unsure_costs(
    payload: Mapping[str, Any], tied: Sequence[Mapping[str, Any]], names: Mapping[str, str]
) -> list[str]:
    """What each tied model cost, and why that doesn't say which one is cheaper."""
    each = _join([f"{names[m['arm_id']]} {money(m['cost_per_task'], m['currency'])}" for m in tied])
    rows = _rows_of(payload, tied)
    if missing := missing_answers(rows):
        lacks = _join([answers_text(row, names[row["arm_id"]]) for row in missing])
        why = f"But {lacks}, and these costs leave them out"
    else:
        what = "that difference" if len(tied) == 2 else "which one costs least"
        few = f"with fewer than {MIN_TASKS} tasks, " if any(row["tasks"] < MIN_TASKS for row in rows) else ""
        why = f"{few}{what} could be chance"
        why = why[0].upper() + why[1:]
    return [f"Average cost per task: {each}.", f"{why}, so cost doesn't decide it."]


def _describe_not_settled(payload: Mapping[str, Any]) -> list[str]:
    names = _names(payload)
    models = _candidates(payload)
    n = payload["tasks_compared"]
    listed = _join([names[m["arm_id"]] for m in models])
    counts = [m["solved"] for m in models]
    missing = payload.get("missing")
    gaps = []
    if missing:
        could = ", and that could change the result" if missing["could_change_result"] else ""
        gaps = [f"{_describe_missing(payload)}{could}.", *([_describe_help(payload)] if missing_results_help(payload) else [])]
        if missing["result_without_them"] != NOT_SETTLED:
            if missing["tasks_asked"] > BINARY_EXACT_MAX_N and not could:
                gaps.append(
                    f"Even with them, a tie couldn't be confirmed: these runs have {missing['tasks_asked']} tasks, and "
                    f"the tie test covers up to {BINARY_EXACT_MAX_N}."
                )
            return ["Not settled yet.", *([] if on_same_tasks(payload) else _describe_known(payload, names)), *gaps]
    sentences = ["Not settled yet."]
    if not on_same_tasks(payload):
        sentences += _describe_known(payload, names)
    elif len(set(counts)) == 1:
        sentences.append(f"{listed} each solved {counts[0]} of {n} tasks, which isn't enough to call a tie.")
    elif len(models) == 2:
        sentences.append(
            f"{names[models[0]['arm_id']]} solved {counts[0] - counts[1]} more of {n} tasks, "
            "which could still be luck."
        )
    else:
        sentences.append(
            f"{listed} solved {_join([str(c) for c in counts])} of {n} tasks, which isn't enough to "
            "separate them all or to call a tie."
        )
    sentences += (_describe_out(payload, names) if on_same_tasks(payload) else []) + gaps
    more = payload["more_tasks"]
    points = _points(payload["gap"])
    above = n > BINARY_EXACT_MAX_N
    no_tie = above or any(w["code"] == "tie_out_of_reach" for w in payload["warnings"])
    if no_tie:
        if more is not None:
            sentences.append(
                f"Finding a gap of {points} would take roughly {more['about']:,} more "
                f"{'task' if more['about'] == 1 else 'tasks'}."
            )
        sentences.append(
            f"A tie {'' if above else 'that close '}can't be confirmed, because the tie test covers "
            f"up to {BINARY_EXACT_MAX_N} tasks."
        )
    if in_doubt(payload):
        sentences.append(
            "More tasks with this judge won't settle it, because it would make the same mistakes again. "
            "What helps is people marking more answers, or another judge."
        )
    elif more is not None and not no_tie and more["about"] > 1:
        sentences.append(f"Roughly {more['about']:,} more tasks would be needed to settle a gap of {points}.")
    elif more is not None and not no_tie:
        # The plan is already met: "roughly 1 more" would promise too much.
        sentences.append(
            f"This many tasks usually settles a gap of {points}, so this is a close one. "
            "More tasks may still settle it."
        )
    return sentences


def _describe_known(payload: Mapping[str, Any], names: Mapping[str, str]) -> list[str]:
    """What is known about single pairs when the comparisons rest on different tasks and nothing is settled over all."""
    inside = {m["arm_id"] for m in _candidates(payload)}
    pairs = [p for p in payload["pairs"] if {p["a"], p["b"]} <= inside]
    sentences = [
        f"{names[p['a']]} and {names[p['b']]} are tied on the {p['tasks']} tasks that both have a result for: the difference "
        f"is smaller than the {_points(payload['gap'])} you chose."
        for p in pairs if p["result"] == TIED
    ]
    unclear = [p for p in pairs if p["result"] == NOT_SETTLED and not p["gaps_decide"] and p["tasks"] >= 2]
    if len(unclear) > 1:
        about = [m for m in payload["models"] if any(m["arm_id"] in (p["a"], p["b"]) for p in unclear)]
        counts = [f"{m['solved']} of {m['tasks']}" for m in about]
        sentences.append(
            f"{_join([names[m['arm_id']] for m in about])} solved {_join(counts)} "
            "tasks, which isn't enough to separate them all or to call a tie."
        )
    elif unclear:
        pair = unclear[0]
        behind, more = _loser(pair), abs(pair["only_b"] - pair["only_a"])
        ahead = pair["b"] if behind == pair["a"] else pair["a"]
        sentences.append(
            f"{names[ahead]} solved {more} more than {names[behind]} of the {pair['tasks']} tasks that both have a result "
            "for, which could still be luck." if more else
            f"{names[pair['a']]} and {names[pair['b']]} solved equally many of the {pair['tasks']} tasks that both have a result "
            "for, which isn't enough to call a tie."
        )
    return sentences + _describe_out(payload, names)


def _describe_no_comparison(payload: Mapping[str, Any]) -> list[str]:
    """With no shared task there is nothing to say, but one task has a result worth telling."""
    missing = payload.get("missing")
    gaps = [f"{_describe_missing(payload)}.", _describe_help(payload)] if missing else []
    if not payload["tasks_compared"]:
        return ["These runs can't be compared: there is no task that every model has a result for.", *gaps]
    names = _names(payload)
    solved = [names[m["arm_id"]] for m in payload["models"] if m["solved"]]
    others = [names[m["arm_id"]] for m in payload["models"] if not m["solved"]]
    two = len(names) == 2
    if solved and others:
        result = f"{_join(solved)} solved this task, and {_join(others)} didn't."
    elif solved:
        result = f"{'Both' if two else 'All'} models solved this task."
    else:
        result = f"{'Neither' if two else 'None'} of the models solved this task."
    if gaps:
        return ["Only one task has a result for every model, and one task can't show which model is better.", *gaps]
    return [
        result,
        "One task can't show which model is better.",
        "Add similar ones, such as last week's and next week's version of it: from "
        f"{fewest_tasks(len(names), payload['alpha'])} tasks on, a large difference can show.",
    ]


def _describe_out(payload: Mapping[str, Any], names: Mapping[str, str]) -> list[str]:
    """One sentence for each model that some other model is better than."""
    models = {m["arm_id"]: m for m in payload["models"]}
    sentences = []
    for model in payload["models"]:
        a = model["arm_id"]
        if model["candidate"]:
            continue
        above = [
            p["b"] if p["a"] == a else p["a"]
            for p in payload["pairs"]
            if p["result"] == BETTER and _loser(p) == a
        ]
        best = min(above, key=lambda other: (-models[other]["solved_rate"], other))
        sentences.append(
            f"{names[a]} is out: it solved {model['solved']} of {model['tasks']} tasks, against "
            f"{_solved_of(models[best], model)} for {names[best]}, which is more than luck would explain."
        )
    return sentences


def _candidates(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [m for m in payload["models"] if m["candidate"]]


def _names(payload: Mapping[str, Any]) -> dict[str, str]:
    """Names to show. Two runs of one model are told apart by their arm ID."""
    seen = Counter(m["label"] for m in payload["models"])
    return {
        m["arm_id"]: m["label"] if seen[m["label"]] == 1 else f"{m['label']} ({m['arm_id']})"
        for m in payload["models"]
    }


def _points(gap: float) -> str:
    points = f"{100 * gap:.6g}"
    return f"{points} percentage {'point' if points == '1' else 'points'}"


def _join(parts: Sequence[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
