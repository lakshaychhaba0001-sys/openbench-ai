"""The cost limit of ``evaluate`` and ``judge``, which ask nobody but a judge (v0.6.1).

Both have a usual limit, so that a mistake can't cost much. It holds while the judge is asked
(:mod:`openbench.spend_guard`), and the marks that are there by then are kept. A limit that somebody
gave with ``--max-cost`` also stops the command before its first request, if that can cost more.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from openbench.exceptions import ConfigurationError
from openbench.judging import judge_cost
from openbench.metrics.base import JudgeCallPlan, added
from openbench.performance import format_cost_amount
from openbench.spend_guard import SpendGuard

if TYPE_CHECKING:
    from openbench.dataset import Dataset
    from openbench.evaluator import Evaluator, ModelResponseSet

#: What a judge may cost in one command, if nothing else is said.
USUAL_LIMIT = 5.0
#: Where that is a sensible amount. In yen or rupees, it would stop almost everything.
_CURRENCIES = ("USD", "EUR", "GBP")

MAX_COST_HELP = (
    "v0.6.1: the most that the judge may cost, in the currency of its prices (default: 5, for prices in USD, EUR or "
    "GBP). It is not asked any further when the limit is reached, and the marks so far are kept. It needs the judge's prices."
)


class JudgeLimitError(ConfigurationError):
    """The judge can cost more than ``--max-cost``, or nobody can say what it costs."""


def check_max_cost(max_cost: float | None) -> None:
    if max_cost is not None and not (math.isfinite(max_cost) and max_cost >= 0):
        raise JudgeLimitError("--max-cost must be a finite number of 0 or more.")


def plans_for(evaluator: Evaluator, dataset: Dataset, response_sets: Iterable[ModelResponseSet]) -> list[JudgeCallPlan]:
    """The judge calls that marking these answers still takes. What is in the judge's cache isn't counted."""
    tasks = evaluator._apply_configured_filters(dataset)
    plans: dict[str, JudgeCallPlan] = {}
    for response_set in response_sets:
        answers = response_set.response_map
        given = [(task, answers[task.id]) for task in tasks.records if task.id in answers]
        given = [(task, answer) for task, answer in given if evaluator._check_response(task, answer)[0]]
        for plan in [metric.plan_answers(given) for metric in evaluator.metrics]:
            both = added(plans.get(plan.metric), plan) if plan is not None else None
            if both is not None:
                plans[both.metric] = both
    return [plan for plan in plans.values() if plan.calls]


def most_of(plans: Sequence[JudgeCallPlan]) -> dict[str, float]:
    """The most these calls can cost, by currency. Those without a price aren't in it."""
    most: dict[str, float] = {}
    for plan in plans:
        if plan.pricing is not None:
            most[plan.pricing.currency] = most.get(plan.pricing.currency, 0.0) + judge_cost(plan)
    return most


def guard_for(most: dict[str, float], max_cost: float | None, *, without_price: Sequence[str] = ()) -> SpendGuard | None:
    """What counts the money of a command, and stops its judge at the limit. ``None`` when nothing has a price.

    Raises :class:`JudgeLimitError` when ``max_cost`` was given and the calls can cost more, or an unknown amount.
    """
    if max_cost is not None:
        if without_price or len(most) > 1:
            raise JudgeLimitError(
                "--max-cost needs the prices of the judge, in one currency. Give them with --pricing-file, as 0 if it "
                "costs nothing. Nothing was sent."
            )
        for currency, amount in most.items():
            if amount > max_cost + 1e-6:
                raise JudgeLimitError(
                    f"the judge can cost up to {format_cost_amount(amount)} {currency}, which is more than --max-cost "
                    f"{format_cost_amount(max_cost)}. Nothing was sent. This counts every reply at its longest, and "
                    "--judge-max-tokens (in openbench judge: --max-tokens) makes that shorter."
                )
    if len(most) != 1:
        return None
    (currency,) = most
    usual = USUAL_LIMIT if currency.strip().upper() in _CURRENCIES else None
    return SpendGuard(usual if max_cost is None else max_cost, currency)


def said_before(
    guard: SpendGuard | None, most: dict[str, float], *, given: bool, without_price: Sequence[str] = ()
) -> str | None:
    """One line about the limit, for before the first request. ``None`` when there is no price to say anything about."""
    if not most:
        return None
    if guard is None or guard.limit is None:
        return f"There is no cost limit, because the usual one is for prices in {', '.join(_CURRENCIES)}. --max-cost sets one."
    limit = f"{format_cost_amount(guard.limit)} {guard.currency}"
    line = f"Cost limit: {limit}{'' if given else ', the usual one. --max-cost sets another'}."
    if sum(most.values()) > guard.limit + 1e-6:
        line += " If the judge gets there, it isn't asked any further, and the marks so far are kept."
    if without_price:
        line += f" It doesn't count {' and '.join(without_price)}, because there is no price for it."
    return line


def said_after(guard: SpendGuard | None, *, stored: bool = True) -> list[str]:
    """What it cost and, if the limit stopped it, how to go on. ``stored`` says whether the marks are in the cache."""
    if guard is None:
        return []
    if not guard.stopped:
        return [guard.cost_line()]
    higher = "a higher --max-cost"
    if not stored:
        how = f"use {higher}. With --no-cache, every mark is asked for again."
    elif guard.spent:
        how = f"use the same command again, or {higher}. The marks that are there come from the cache and cost nothing."
    else:
        how = f"use {higher}."
    return [guard.message(), f"To go on: {how}"]
