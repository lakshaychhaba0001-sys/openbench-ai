"""A test of two models that may stop early: its plan, its result and its words (v0.6.0).

``openbench pick --looks N`` asks the tasks in a random order that is drawn and stored before the
first request. After each part, both models have been asked the same tasks, and one look says
whether that settles it (:mod:`openbench.stats.sequential`). This module holds what such a test is and
what its answers mean. :mod:`openbench.pick_looks` runs one.

The plan is stored with every run of the test, so that the result can always be worked out again from
the runs, and always comes out the same. :func:`decide_looks` is the only way to compare these runs. The usual tests
look once, at a number of tasks that no result has influenced, so everything else that would compare
the runs refuses (:func:`not_the_usual_test`).

**Gaps.** An answer can fail or stay without a mark. A look then counts only if it gives the same
result however the gaps are filled, over all looks so far. What the missing results really are is one of these ways, so a
result that is said is also the one that the test would have given without gaps. The error limits
of the plan hold as they are, and gaps may be filled later.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from openbench.exceptions import ConfigurationError
from openbench.stats.sequential import (
    BETTER,
    CONTINUE,
    NOT_SETTLED,
    TIED,
    LookPlan,
    _exact,
    _is_tie,
    _stopping_differences,
    plan_looks,
)

if TYPE_CHECKING:
    from openbench.paired import ComparisonArm
    from openbench.verdict import CostView, OutcomeDetails

SCHEMA_VERSION = "0.6.0"
#: Above this many different ways to fill the gaps, a look isn't settled. That many gaps leave nearly
#: every test open anyway, and holding a result back is always safe.
MAX_WAYS = 20_000

_HOW_TO_COMPARE = "To see the result, use 'openbench verdict', which knows the plan"

_ANOTHER_JUDGE = "The marks of the first judge decided when the test stopped, and it can't go on with those of another."


# ---------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LookTest:
    """What was fixed before the first request. Stored with both models' runs."""

    test_id: str
    plan: LookPlan
    #: The metric that says solved or not solved.
    metric: str
    #: All tasks, in the random order in which they are asked.
    order: tuple[str, ...]
    order_seed: int
    #: Earlier tests with looks in which the same two models were asked some of these tasks.
    earlier_tests: int = 0
    #: Usual comparisons in which they were, before this test was planned (:mod:`openbench.look_history`).
    earlier_comparisons: int = 0
    #: How many tasks of this test that was.
    known_tasks: int = 0

    @classmethod
    def draw(
        cls, test_id: str, plan: LookPlan, metric: str, tasks: Sequence[str], *, seed: int, earlier_tests: int = 0,
        earlier_comparisons: int = 0, known_tasks: int = 0,
    ) -> LookTest:
        """Fix the order of ``tasks``. The same seed gives the same order on every computer."""
        order = sorted(tasks)
        random.Random(seed).shuffle(order)
        return cls(test_id, plan, metric, tuple(order), seed, earlier_tests, earlier_comparisons, known_tasks)

    def tasks_at(self, look: int) -> tuple[str, ...]:
        """The tasks that both models have been asked by this look (1, 2, ...)."""
        return self.order[: self.plan.points[look - 1]] if look else ()

    def to_dict(self, model: int) -> dict[str, Any]:
        """The block for the run of the first (0) or the second model (1)."""
        plan = self.plan
        return {
            "schema_version": SCHEMA_VERSION, "test_id": self.test_id, "model": model,
            "tasks": plan.tasks, "looks": plan.looks, "points": list(plan.points), "gap": plan.gap, "alpha": plan.alpha,
            "metric": self.metric, "order_seed": self.order_seed, "order": list(self.order),
            "earlier_tests": self.earlier_tests, "earlier_comparisons": self.earlier_comparisons,
            "known_tasks": self.known_tasks,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LookTest:
        """Read a stored block. The looks and their levels are worked out again, never read."""
        try:
            plan = plan_looks(data["tasks"], data["looks"], gap=data["gap"], alpha=data["alpha"])
            test = cls(
                str(data["test_id"]), plan, str(data["metric"]), tuple(map(str, data["order"])),
                int(data["order_seed"]), int(data.get("earlier_tests") or 0),
                int(data.get("earlier_comparisons") or 0), int(data.get("known_tasks") or 0),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(f"The plan of a test with early looks can't be read ({exc})") from exc
        if list(plan.points) != data.get("points") or len(set(test.order)) != plan.tasks or data.get("model") not in (0, 1):
            raise ConfigurationError("The plan of a test with early looks was changed after it was stored")
        return test


def stored_block(arm: ComparisonArm) -> Mapping[str, Any] | None:
    """The plan stored with a run, a repeat group or an evaluation file, or ``None``."""
    blocks = [(run.get("lineage") or {}).get("looks") for run in arm.run_records]
    blocks += [(ev.config or {}).get("looks") for ev in arm.evaluations]
    return next((block for block in blocks if isinstance(block, Mapping)), None)


def not_the_usual_test(arm: ComparisonArm) -> str | None:
    """Why the usual statistics don't fit this arm, or ``None``."""
    block = stored_block(arm)
    if block is None:
        return None
    return (
        f"'{arm.arm_id}' is from a test with planned early looks, {asked_text(block, arm_size(arm))}. The usual tests are "
        f"for one look at a number of tasks fixed beforehand, so they would find a winner by luck too often here. "
        f"{_HOW_TO_COMPARE}."
    )


def arm_size(arm: ComparisonArm) -> int:
    return max(len(ev.individual_results) for ev in arm.evaluations)


def asked_text(block: Mapping[str, Any], asked: int) -> str:
    return f"and {asked} of its {block['tasks']} tasks were asked"


def planned_tasks(run: Any) -> int | None:
    """How many tasks the test of this stored run has, or ``None`` if it isn't from a test with looks."""
    block = (getattr(run, "lineage", None) or {}).get("looks")
    return int(block["tasks"]) if isinstance(block, Mapping) and block.get("tasks") else None


def side_by_side_note(names: Sequence[str]) -> str:
    """The warning for a page that puts such runs next to each other without a test."""
    return (
        f"From a test with planned early looks: {', '.join(names)}. Such a test stops when its results say so, so these "
        f"scores don't show by themselves which model is better. {_HOW_TO_COMPARE}."
    )


def run_notes(block: Mapping[str, Any], asked: int) -> list[str]:
    """What to know about one such run, in sentences."""
    sentence = f"This run is one half of a test with {block['looks']} planned looks. All {asked} tasks were asked."
    if asked < block["tasks"]:
        sentence = (
            f"This isn't a full run. It is one half of a test with {block['looks']} planned looks, {asked_text(block, asked)}. "
            "Such a test stops as soon as a look settles it."
        )
    if block.get("other_judge"):
        return [sentence, f"Another judge marked it later. {_ANOTHER_JUDGE} {_HOW_TO_COMPARE}."]
    return [
        sentence,
        f"{_HOW_TO_COMPARE}. If the test isn't finished, the same 'openbench pick' command goes on with it.",
    ]


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LookView:
    """What the looks so far say, with every gap filled in every way."""

    #: ``better``, ``tied``, ``continue`` or ``not_settled`` (after the last look).
    outcome: str
    #: ``"a"`` or ``"b"`` when the outcome is ``better``.
    winner: str | None
    #: The look that settled it, or the last one so far.
    look: int
    #: Whether some way of filling the gaps that was tried would settle an open test.
    gaps_could_settle: bool
    #: One entry for each look: what is known there, and what it takes to stop.
    steps: tuple[dict[str, Any], ...]


@lru_cache(maxsize=65_536)
def _line(disagreements: tuple[int, ...], alpha: float, looks: int) -> int | None:
    """The lead that stops at the last of these looks."""
    return _stopping_differences(disagreements, _exact(alpha), looks)[0][-1]


@lru_cache(maxsize=65_536)
def _tie(b: int, c: int, n: int, gap: float, level: float) -> bool:
    # A difference as large as the gap can't be a tie at any level below one half.
    return abs(b - c) < gap * n and _is_tie(b, c, n, gap, level)


def _one_look(plan: LookPlan, disagreements: tuple[int, ...], b: int) -> tuple[str, str | None] | None:
    """The result at the last of these looks, as in ``check_looks``. ``None``: go on."""
    look = len(disagreements)
    c = disagreements[-1] - b
    if _tie(b, c, plan.points[look - 1], plan.gap, plan.tie_levels[look - 1]):
        return TIED, None
    line = _line(disagreements, plan.alpha, plan.looks)
    if line is not None and abs(b - c) >= line:
        return BETTER, "b" if b > c else "a"
    return None


def _part(a: Sequence[float | None], b: Sequence[float | None]) -> tuple[int, int, set[tuple[int, int]]]:
    """Tasks that only B, and only A, solved in one part, and what filling its gaps can add to each."""
    only_b = only_a = either_b = either_a = either = 0
    for x, y in zip(a, b, strict=True):
        if x is not None and y is not None:
            only_b, only_a = only_b + (y > x), only_a + (x > y)
        elif x is None and y is None:
            either += 1
        elif x == 0.0 or y == 1.0:  # the gap leaves "only B" or nothing
            if x is None or y is None:
                either_b += 1
        else:
            either_a += 1
    return only_b, only_a, {
        (i, k) for i in range(either_b + either + 1) for k in range(either_a + either + 1)
        if max(0, i - either_b) + max(0, k - either_a) <= either
    }


def look_at(plan: LookPlan, a: Sequence[float | None], b: Sequence[float | None]) -> LookView:
    """Apply the plan to the tasks asked so far, in the order of the test.

    ``a`` and ``b`` have one entry for each task: 1.0 solved, 0.0 not solved, ``None`` no result. They
    end at one of the plan's looks. Without gaps this is exactly
    :func:`~openbench.stats.sequential.check_looks`. With gaps, every way to fill them is followed
    through all looks, and the test only stops when all of them have stopped with the same result.
    """
    if len(a) != len(b) or len(a) not in plan.points:
        raise ValueError(f"both models need the tasks up to one of the looks ({', '.join(map(str, plan.points))})")
    looks = plan.points.index(len(a)) + 1
    ends = (0, *plan.points)
    parts = [_part(a[s:e], b[s:e]) for s, e in zip(ends, ends[1 : looks + 1], strict=False)]

    outcome, winner, settled_at = CONTINUE, None, looks
    #: The ways that have not stopped yet: disagreements by each look, and how many of them B won.
    going: set[tuple[tuple[int, ...], int]] = {((), 0)}
    found: set[tuple[str, str | None]] = set()
    # Three ways first. If they don't agree, no other way can make the result certain.
    extremes = _extremes(plan, a, b, looks)
    for look, (only_b, only_a, ways) in enumerate(parts, start=1):
        if len(extremes) > 1 or len(going) * len(ways) > MAX_WAYS:
            break
        still = set()
        for before, wins in going:
            for i, k in ways:
                way = (*before, (before[-1] if before else 0) + only_b + only_a + i + k)
                result = _one_look(plan, way, wins + only_b + i)
                if result is None:
                    still.add((way, wins + only_b + i))
                else:
                    found.add(result)
        going = still
        if len(found) > 1:
            break  # two ways have stopped with different results, and nothing later changes that
        if not going:
            (outcome, winner), = found
            settled_at = look
            break
    if outcome == CONTINUE and looks == plan.looks:
        outcome = NOT_SETTLED
    known: list[int] = []
    b_wins = a_wins = open_tasks = 0
    steps = []
    for look in range(1, settled_at + 1):
        only_b, only_a, _ = parts[look - 1]
        b_wins, a_wins = b_wins + only_b, a_wins + only_a
        start, end = ends[look - 1], ends[look]
        open_tasks += sum(x is None or y is None for x, y in zip(a[start:end], b[start:end], strict=True))
        known.append(b_wins + a_wins)
        steps.append({
            "look": look, "tasks": end, "only_a": a_wins, "only_b": b_wins, "open_tasks": open_tasks,
            "lead_needed": _line(tuple(known), plan.alpha, plan.looks), "tie_level": plan.tie_levels[look - 1],
            "result": outcome if look == settled_at else CONTINUE,
        })
    could = outcome in (CONTINUE, NOT_SETTLED) and bool(found | extremes - {(CONTINUE, None)})
    return LookView(outcome, winner, settled_at, could, tuple(steps))


def _extremes(plan: LookPlan, a: Sequence[float | None], b: Sequence[float | None], looks: int) -> set[tuple[str, str | None]]:
    """The results with the gaps filled in the best way for A, the best for B, and the one closest to a tie."""
    found: set[tuple[str, str | None]] = set()
    for for_a, for_b in ((1.0, 0.0), (0.0, 1.0), (None, None)):
        filled_a = [x if x is not None else for_a if for_a is not None else (y or 0.0) for x, y in zip(a, b, strict=True)]
        filled_b = [y if y is not None else for_b if for_b is not None else (x or 0.0) for x, y in zip(a, b, strict=True)]
        way: tuple[int, ...] = ()
        result = None
        for look in range(1, looks + 1):
            pairs = list(zip(filled_a, filled_b, strict=True))[: plan.points[look - 1]]
            wins, losses = sum(y > x for x, y in pairs), sum(x > y for x, y in pairs)
            way = (*way, wins + losses)
            result = _one_look(plan, way, wins)
            if result is not None:
                break
        found.add(result or (CONTINUE, None))
    return found


# ---------------------------------------------------------------------------
# From stored runs to a verdict
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StoredTest:
    """The two runs of a test, checked, with how far it got."""

    test: LookTest
    #: The arm IDs of the first and the second model.
    arms: tuple[str, str]
    #: Looks that can be taken: both models were asked everything up to there. 0 before the first.
    looks_reached: int
    #: Whether another judge than the one that decided when to stop has marked these runs.
    other_judge: bool = False


def stored_test(
    arms: Sequence[ComparisonArm], *, metric: str, gap: float, alpha: float
) -> StoredTest | None:
    """The test that these arms belong to, or ``None`` if they are usual runs.

    Raises :class:`ConfigurationError` when they can't be compared at all: with another run, a third
    model, or a gap, metric or error level that isn't the planned one.
    """
    blocks = {arm.arm_id: stored_block(arm) for arm in arms}
    with_plan = {arm_id: block for arm_id, block in blocks.items() if block is not None}
    if not with_plan:
        return None
    first = next(iter(with_plan))
    if len(arms) != 2 or len(with_plan) != 2 or len({b["test_id"] for b in with_plan.values()}) != 1 or (
        {b.get("model") for b in with_plan.values()} != {0, 1}
    ):
        raise ConfigurationError(
            f"'{first}' is from a test with planned early looks. When such a test stops depends on its results, so "
            "its answers can only be compared with those of the one other model in the same test. To compare "
            "others, start a new test of them."
        )
    test = LookTest.from_dict(with_plan[first])
    if any(LookTest.from_dict(block) != test for block in with_plan.values()):
        raise ConfigurationError("The two runs of this test with early looks don't have the same plan")
    for name, option, asked, planned in (
        ("metric", "--metric", metric, test.metric), ("gap", "--gap", gap, test.plan.gap),
        ("error rate", "--alpha", alpha, test.plan.alpha),
    ):
        if asked != planned:
            shown = planned if isinstance(planned, str) else f"{planned:g}"
            raise ConfigurationError(
                f"This test with early looks was planned with the {name} {shown}. That can't be changed once "
                f"answers are there. Use {option} {shown}, or start a new test."
            )
    a, b = sorted(with_plan, key=lambda arm_id: with_plan[arm_id]["model"])
    reached = min(_looks_reached(arm, test) for arm in arms)
    return StoredTest(test, (a, b), reached, any(block.get("other_judge") for block in with_plan.values()))


def _looks_reached(arm: ComparisonArm, test: LookTest) -> int:
    """How many looks this model has been asked for, in every repetition."""
    planned = 1
    reached = []
    for i, evaluation in enumerate(arm.evaluations):
        ids = {item.id for item in evaluation.individual_results}
        record = arm.run_records[i] if i < len(arm.run_records) else {}
        planned = max(planned, int((record.get("lineage") or {}).get("repetition_count") or 1))
        looks = next((j for j in range(test.plan.looks, 0, -1) if ids >= set(test.tasks_at(j))), 0)
        # A run that was stopped in the middle of a part holds tasks that were never sent.
        cut = bool((record.get("failure_info") or {}).get("not_sent"))
        reached.append(max(0, looks - cut))
    return min(reached) if len(reached) >= planned else 0


def look_of(found: StoredTest, outcomes: Mapping[str, Mapping[str, float | None]]) -> LookView | None:
    """What the looks that this test has reached say. ``None`` before the first one."""
    if not found.looks_reached:
        return None
    a, b = (outcomes[arm_id] for arm_id in found.arms)
    tasks = found.test.tasks_at(found.looks_reached)
    return look_at(found.test.plan, [a.get(t) for t in tasks], [b.get(t) for t in tasks])


def cut_to_look(arms: Sequence[ComparisonArm], test: LookTest, look: int) -> list[ComparisonArm]:
    """The arms with only the tasks up to this look, so that a report counts nothing else."""
    tasks = set(test.tasks_at(look))
    return [
        replace(arm, evaluations=[
            replace(ev, individual_results=[item for item in ev.individual_results if item.id in tasks])
            for ev in arm.evaluations
        ])
        for arm in arms
    ]


def decide_looks(
    found: StoredTest,
    view: LookView | None,
    outcomes: Mapping[str, Mapping[str, float | None]],
    *,
    details: OutcomeDetails,
    costs: Mapping[str, CostView] | None = None,
) -> dict[str, Any]:
    """The verdict of a test with looks, in the shape of :func:`openbench.verdict.decide`.

    ``view`` comes from :func:`look_of`, and ``outcomes`` and ``details`` from the arms cut to its last
    look (:func:`cut_to_look`). ``looks`` in the result holds the plan and every look. There are no p-values
    and no interval: the usual ones are for a test that looks once, and would say too much here.
    """
    from openbench.verdict import (
        COSTS_LESS,
        SOLVED_MORE,
        _cheapest,
        _left_out,
        _missing,
        _warnings,
        describe,
    )

    test, plan, costs = found.test, found.test.plan, costs or {}
    a, b = found.arms
    counted = test.tasks_at(view.look) if view else ()
    rows = {arm_id: {t: outcomes[arm_id].get(t) for t in counted} for arm_id in found.arms}
    tasks = [t for t in counted if all(row[t] is not None for row in rows.values())]
    n = len(tasks)
    solved = {arm_id: sum(row[t] == 1.0 for t in tasks) for arm_id, row in rows.items()}
    settled = view is not None and view.outcome in (BETTER, TIED)
    outcome = view.outcome if view is not None and settled else NOT_SETTLED
    recommended = because = None
    if view is not None and view.winner:
        recommended, because = {"a": a, "b": b}[view.winner], SOLVED_MORE
    elif outcome == TIED:
        recommended = _cheapest(sorted(found.arms), costs)
        because = COSTS_LESS if recommended else None
    marked = [t for t in tasks if all(t in details.marks_share.get(arm_id, {}) for arm_id in found.arms)]
    models: list[dict[str, Any]] = [
        {
            "arm_id": arm_id,
            "label": " ".join(str(details.labels.get(arm_id, arm_id)).split()) or arm_id,
            "solved": solved[arm_id],
            "tasks": n,
            "solved_rate": solved[arm_id] / n if n else None,
            "marks_share": sum(details.marks_share[arm_id][t] for t in marked) / len(marked) if marked else None,
            "candidate": outcome != BETTER or arm_id == recommended,
            "cost_per_task": float(costs[arm_id][0]) if arm_id in costs else None,
            "currency": costs[arm_id][1] if arm_id in costs else None,
        }
        for arm_id in found.arms
    ]
    models.sort(key=lambda m: (-m["solved"], m["arm_id"]))
    only_a, only_b = (sum(rows[x][t] > rows[y][t] for t in tasks) for x, y in ((a, b), (b, a)))  # type: ignore[operator]
    asked = plan.points[found.looks_reached - 1] if found.looks_reached else 0
    finished = view is not None and view.outcome != CONTINUE
    could = view.gaps_could_settle if view else False
    warnings = [dict(w) for w in details.warnings] + _warnings(rows, found.arms, set(counted), n, [], False, plan.alpha)
    if test.earlier_tests or test.earlier_comparisons:
        warnings.append({"code": "tested_before", "message": tested_before(
            plan.tasks, test.known_tasks, test.earlier_tests, test.earlier_comparisons,
        )})
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "analysis": "verdict",
        "outcome": outcome,
        "headline": "",
        "sentences": [],
        "metric": details.metric,
        "gap": plan.gap,
        "alpha": plan.alpha,
        "tasks_compared": n,
        "left_out": _left_out(rows, found.arms, set(counted), details.reasons),
        "models": models,
        "pairs": [{
            "a": a, "b": b, "tasks": n, "only_a": only_a, "only_b": only_b, "difference": (only_b - only_a) / n,
            "interval": None, "p_difference": None, "p_tie": None, "result": outcome,
            "open_tasks": len(counted) - n, "p_difference_worst": None, "gaps_decide": could,
        }] if n else [],
        "recommended": recommended,
        "recommended_because": because,
        "more_tasks": None,
        "missing": _missing(rows, found.arms, counted, details, NOT_SETTLED, could),
        "warnings": warnings,
        "looks": {
            "test_id": test.test_id,
            "planned_tasks": plan.tasks,
            "planned_looks": plan.looks,
            "points": list(plan.points),
            "looks_taken": view.look if view else 0,
            "tasks_asked": asked,
            "tasks_not_asked": plan.tasks - asked,
            "finished": finished,
            "stopped_early": finished and asked < plan.tasks,
            "next_look_after": None if finished else plan.points[found.looks_reached],
            "earlier_tests": test.earlier_tests,
            "earlier_comparisons": test.earlier_comparisons,
            "known_tasks": test.known_tasks,
            "other_judge": found.other_judge,
            "steps": [dict(step) for step in view.steps] if view else [],
        },
    }
    payload["sentences"] = describe(payload)
    payload["headline"] = payload["sentences"][0]
    return payload


# ---------------------------------------------------------------------------
# The words
# ---------------------------------------------------------------------------


def tested_before(planned: int, known: int, tests: int, comparisons: int) -> str:
    """What the two models had answered before, and what that means for the result. ``known`` counts tasks."""
    where = " and ".join([
        *([f"{_count(tests, 'test')} with early looks"] if tests else []),
        *([_count(comparisons, "usual comparison")] if comparisons else []),
    ])
    amount = "all" if known == planned else known or "some"
    return (
        f"These two models were already asked {amount} of these {planned} tasks in {where}. If you chose the models or "
        "the tasks by those answers, or test again to get another result, this result says less than that of a first test."
        + ("" if known == planned else " A task that is shared by accident does no harm.")
    )


def _count(number: int, one: str) -> str:
    return f"{number:,} {one if number == 1 else one + 's'}"


def describe_looks(payload: Mapping[str, Any]) -> list[str]:
    """The verdict of a test with looks as sentences. It never reads like that of a full test."""
    from openbench.verdict import (
        CLOSING_SENTENCE,
        MORE_THAN_LUCK,
        _describe_better,
        _describe_help,
        _describe_missing,
        _describe_tied,
        _names,
        missing_results_help,
    )

    looks, names = payload["looks"], _names(payload)
    planned, taken = looks["planned_tasks"], looks["looks_taken"]
    missing = payload.get("missing")
    if payload["outcome"] in (BETTER, TIED):
        # "Slightly ahead" rests on the usual p-value, which isn't valid here.
        plain = {**payload, "pairs": []}
        sentences = _describe_better(plain) if payload["outcome"] == BETTER else _describe_tied(plain)
        if looks["earlier_tests"] or looks.get("earlier_comparisons"):
            # The error rate is that of one test, so nothing is said to be beyond luck here.
            sentences = [text for text in sentences if text != MORE_THAN_LUCK]
            if payload["outcome"] == BETTER:
                sentences.insert(1, "In a first test, that would be more than luck would explain.")
            sentences.append(tested_before(
                looks["planned_tasks"], looks.get("known_tasks") or 0, looks["earlier_tests"], looks.get("earlier_comparisons") or 0,
            ))
        if looks["stopped_early"]:
            left = looks["tasks_not_asked"]
            sentences.append(
                f"The test stopped early, as planned: look {taken} of {looks['planned_looks']} settled it, and "
                f"{left:,} of its {planned:,} tasks {'was' if left == 1 else 'were'} never asked."
            )
            if payload["outcome"] == BETTER:
                sentences.append("A test that stops early tends to show the lead larger than it is.")
        else:
            sentences.append(
                f"The test had {looks['planned_looks']} planned looks. "
                + (f"Look {taken} settled it." if taken < looks["planned_looks"] else "The last one settled it.")
            )
        if missing:
            sentences.append(f"{_describe_missing(payload)}. That can't change the result.")
        return [*sentences, CLOSING_SENTENCE]
    gaps = []
    if missing:
        could = ", and that could change the result" if missing["could_change_result"] else ""
        gaps = [f"{_describe_missing(payload)}{could}."]
        if missing_results_help(payload):
            gaps.append(_describe_help(payload))
    if looks["finished"]:
        first, second = payload["models"]
        ahead = first["solved"] - second["solved"]
        score = (
            f"Both models solved {first['solved']} of {first['tasks']} tasks" if not ahead else
            f"{names[first['arm_id']]} solved {ahead} more of {first['tasks']} tasks"
        )
        return [
            "Not settled yet.",
            f"{score}, and none of the {looks['planned_looks']} planned looks settled it. All {planned:,} tasks were asked.",
            *gaps,
            *([] if gaps else [
                "Don't add tasks to this test, because each further look gives luck another chance. "
                "A new test with more tasks can settle it."
            ]),
            CLOSING_SENTENCE,
        ]
    so_far = (
        f"{_count(looks['tasks_asked'], 'task')} of {planned:,} were asked of both models, and "
        f"{'the look' if taken == 1 else 'the looks'} so far didn't settle it." if taken else
        f"The first of its {looks['planned_looks']} planned looks hasn't come yet."
    )
    if looks["other_judge"]:
        return ["Not settled with the marks of this judge.", so_far, *gaps, _ANOTHER_JUDGE, CLOSING_SENTENCE]
    return [
        "This test isn't finished yet.",
        so_far,
        *gaps,
        f"The next look comes when both models have been asked {looks['next_look_after']:,} tasks. Until then, the "
        "numbers so far don't show which model is better.",
    ]


def look_lines(payload: Mapping[str, Any]) -> tuple[list[str], list[list[Any]], list[str]]:
    """The looks as a table (headers and rows) and what it means, for a report."""
    looks, names = payload["looks"], _names_of(payload)
    a, b = (names[payload["pairs"][0][side]] for side in ("a", "b")) if payload["pairs"] else ("A", "B")
    words = {CONTINUE: "went on", BETTER: "better", TIED: "tied", NOT_SETTLED: "not settled"}
    rows = [
        [
            f"{step['look']} of {looks['planned_looks']}", step["tasks"], step["only_a"], step["only_b"], step["open_tasks"],
            "none is enough" if step["lead_needed"] is None else step["lead_needed"], words[step["result"]],
        ]
        for step in looks["steps"]
    ]
    known = looks["earlier_tests"] or looks.get("earlier_comparisons")
    together = "In a first test, all looks" if known else "All looks"
    headers = ["Look", "Tasks so far", f"Only {a} solved", f"Only {b} solved", "Without a result", "Lead needed", "Result"]
    return headers, rows, [
        f"Planned before the first request: {looks['planned_looks']} looks, after {_listed(looks['points'])} tasks, in a random "
        f"order. The gap was set to {100 * payload['gap']:g} percentage points.",
        f"{together} together share one error rate of {payload['alpha']:g}, for a wrong \"better\" and for a wrong \"tied\" "
        "each. So a look asks for a larger lead than a test that looks only once. The lead is the difference between the "
        "two \"only\" columns. There are no p-values here, because the usual ones are for a single look.",
        *(["A result has to hold however the tasks without a result come out."] if any(s["open_tasks"] for s in looks["steps"]) else []),
    ]


def _names_of(payload: Mapping[str, Any]) -> dict[str, str]:
    from openbench.verdict import _names

    return _names(payload)


def _listed(points: Sequence[int]) -> str:
    return f"{', '.join(map(str, points[:-1]))} and {points[-1]}"
