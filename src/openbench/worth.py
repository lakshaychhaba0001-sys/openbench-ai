"""Is model B worth what it costs over A, at a fixed value for one more solved task?"""

from __future__ import annotations

import math
import sys
from collections.abc import Collection, Mapping
from itertools import product
from typing import Any

from openbench import cost_difference as cost
from openbench.spend import TaskCost
from openbench.stats._validation import require_int

NOT_SETTLED = "not_settled"
_MAX_GAPS = 4  # at most 16 ranges
_LEVEL = 0.95


def _amount(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= sys.float_info.max:
        raise ValueError(f"{name} must be a finite, nonnegative amount")
    return float(value)


def _money(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Net benefit is too large to express in these units")
    return cost._rounded(value)


def _gains(
    task: str, a: float | None, b: float | None, extra_cost: float, value: float,
) -> tuple[float, ...]:
    """All possible gains on one task, from the worst case for B to the best."""
    if a not in (0, 1, None) or b not in (0, 1, None):
        raise ValueError(f"Task '{task}' needs 0, 1 or None for each outcome")
    if not value:
        return (-extra_cost,)
    if a is not None and b is not None:
        return (value * (b - a) - extra_cost,)
    # One missing mark gives two possibilities. With both missing, B can lose, tie or win.
    first = int(b or 0) - (1 if a is None else int(a))
    last = (1 if b is None else int(b)) - int(a or 0)
    return tuple(value * d - extra_cost for d in range(first, last + 1))


def net_benefit(
    a: Mapping[str, float | None],
    b: Mapping[str, float | None],
    *,
    costs_a: Mapping[str, TaskCost],
    costs_b: Mapping[str, TaskCost],
    arm_a: str,
    arm_b: str,
    task_ids: Collection[str],
    value_per_solved: float,
    resamples: int = 10_000,
    analysis_seed: int = 0,
) -> dict[str, Any]:
    """Net monetary benefit of B over A on a fixed set of tasks.

    Pass per-task outcomes from ``verdict.outcomes_from_arms`` (1, 0 or None) and answer costs
    from ``spend.task_costs``. Choose ``value_per_solved`` in their currency before looking at
    the results. Each task counts once. The approximate range is for this pair and value alone.

    ``nmb`` is the mean per task. Where missing marks could change that mean, ``nmb_bounds``
    gives its two extremes. For complete costs and an identified mean, the extra mean cost
    that would erase B's observed gain is max(0, nmb), in currency units per task.
    The decision stays ``not_settled``: a sample can miss rare costs for either model.
    """
    value_per_solved = _amount("value_per_solved", value_per_solved)
    require_int("resamples", resamples, minimum=1)
    require_int("analysis_seed", analysis_seed)
    if not arm_a.strip() or not arm_b.strip() or arm_a == arm_b:
        raise ValueError("The two arm IDs must be distinct and nonempty")
    known, counts = cost._paired_costs(costs_a, costs_b, arm_a, arm_b, task_ids)
    row: dict[str, Any] = {
        "a": arm_a, "b": arm_b, "value_per_solved": value_per_solved, **counts,
        "decision": NOT_SETTLED, "nmb": None, "interval": None, "currency": None,
        "method": None, "resamples": None, "confidence_level": _LEVEL, "analysis_seed": analysis_seed,
        "unavailable_reason": None, "nmb_bounds": None, "extra_cost_per_task_to_erase_gain": None,
        "missing_outcomes": {
            arm: sum(scores.get(t) is None for t, _, _ in known) for arm, scores in ((arm_a, a), (arm_b, b))
        },
    }
    if not known or any(not x.currencies or not y.currencies for _, x, y in known):
        return {**row, "unavailable_reason": cost.UNKNOWN}
    currencies = {name for _, x, y in known for name in x.currencies | y.currencies}
    if any(not name.strip() for name in currencies):
        return {**row, "unavailable_reason": cost.UNKNOWN}
    if len(currencies) != 1:
        return {**row, "unavailable_reason": cost.CURRENCIES}
    row["currency"] = currencies.pop()
    choices = []
    largest = 0.0
    for task, x, y in known:
        assert x.amount is not None and y.amount is not None
        ca, cb = _amount(task, x.amount), _amount(task, y.amount)
        choices.append(_gains(task, a.get(task), b.get(task), cb - ca, value_per_solved))
        largest = max(largest, ca, cb)

    # The bootstrap sums squared deviations. Change units if even finite inputs could overflow.
    peak = max(max(abs(c[0]), abs(c[-1])) for c in choices)
    scale = 1.0
    if peak > math.sqrt(sys.float_info.max / (4 * len(known))):
        if not math.isfinite(peak):
            raise ValueError("Net benefit is too large to express in these units")
        scale = peak
        choices = [tuple(g / scale for g in c) for c in choices]
        largest /= scale
    gaps = sum(row["missing_outcomes"].values()) if value_per_solved else 0
    worst = _money(math.fsum(c[0] for c in choices) / len(known) * scale)
    if gaps:
        row["nmb_bounds"] = [worst, _money(math.fsum(c[-1] for c in choices) / len(known) * scale)]
    else:
        row["nmb"] = worst
    if counts["answers_missing"] or counts["tasks_left_out"]:
        return {**row, "unavailable_reason": cost.MISSING}
    if not gaps:
        row["extra_cost_per_task_to_erase_gain"] = max(0.0, worst)
    if len(known) < cost.MIN_TASKS:
        return {**row, "unavailable_reason": cost.FEW_TASKS}
    if gaps > _MAX_GAPS:
        return {**row, "unavailable_reason": "too_many_missing_outcomes"}

    # The mean is monotone in the missing marks. The bootstrap endpoints need not be.
    count = cost._resample_count(resamples, len(known))
    key = (min(arm_a, arm_b), max(arm_a, arm_b), analysis_seed)
    ranges = []
    for gains in product(*choices):
        if max(gains) - min(gains) <= 1e-9 * largest:
            return {**row, "unavailable_reason": cost.SAME_ON_EVERY_TASK}
        mean = math.fsum(gains) / len(gains)
        ends = cost._range(mean, [d - mean for d in gains], key, _LEVEL, count)
        if ends is None:
            return {**row, "unavailable_reason": "too_few_differ"}
        ranges.append(ends)
    row.update(method=cost.METHOD, resamples=count)
    low = _money(min(left for left, _ in ranges) * scale)
    high = _money(max(right for _, right in ranges) * scale)
    row["interval"] = [low, high]
    return row
