"""Cost and time of one model, per task and per solved task (v0.6.0).

:func:`arm_spend` and :func:`task_costs` read stored runs only. They never call a provider, and every
amount is an estimate from the user's own prices, not a provider invoice.

Assumptions:

* A cached answer keeps the tokens it was generated with, so it costs the same as a fresh one.
  It has no real response time and is left out of the times.
* A failed request has no answer and no token counts. It is counted, but adds no cost and isn't
  part of any average.
* An unknown amount stays unknown (``None``). It is never counted as zero.
* An answer without a mark costs money too, but nobody knows whether it solved its task. So it is in
  the cost per task and not in the cost per solved task.
* An imported answer has a cost only if token counts came with it. Prices alone can't give it one.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.performance import compute_percentile, stored_price_source

if TYPE_CHECKING:
    from openbench.evaluator import EvaluationResult
    from openbench.experiments import ExperimentManager
    from openbench.paired import ComparisonArm
    from openbench.performance import PricingConfig

#: ``cost_note`` of answers that were pasted or imported without any token counts.
NOT_MEASURED = "not measured"

#: Metrics that can share one judge. The same calls must not be counted twice.
_SHARED_JUDGE_METRICS = ("checklist_solved", "checklist")

_JUDGE_KEYS = (
    "judge",
    "judge_calls",
    "cached_judge_calls",
    "judge_failed_items",
    "judge_prompt_tokens",
    "judge_completion_tokens",
    "judge_estimated_cost",
)

# Money is rounded only to hide floating-point noise, so a very cheap model never shows as free.
_MONEY_DECIMALS = 12


def _amount(value: Any) -> float | None:
    """Return a finite number >= 0 as a float, else ``None``."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number) and number >= 0:
            return number
    return None


def _rates(cost: Any) -> tuple[float, float, str] | None:
    """Prompt rate, completion rate and currency of a stored cost block, if it has them."""
    if not isinstance(cost, dict):
        return None
    prompt = _amount(cost.get("prompt_cost_per_1k_tokens"))
    completion = _amount(cost.get("completion_cost_per_1k_tokens"))
    if prompt is None or completion is None:
        return None
    return prompt, completion, str(cost.get("currency") or "").strip()


def _money(rates: tuple[float, float, str], tokens_in: float, tokens_out: float) -> float:
    return tokens_in / 1000.0 * rates[0] + tokens_out / 1000.0 * rates[1]


def stored_rates(performance: dict[str, Any], config: Any) -> tuple[float, float, str] | None:
    """The prices stored with a run, or ``None``."""
    return _rates(performance.get("estimated_cost")) or _rates(
        config.get("pricing") if isinstance(config, dict) else None
    )


def _stored_answers(
    arm: ComparisonArm, manager: ExperimentManager | None, pricing: PricingConfig | None
) -> Iterator[tuple[EvaluationResult, dict[str, Any], list[dict[str, Any]], tuple[float, float, str] | None]]:
    """``(evaluation, performance, one row per request, prices)`` of every repetition of an arm."""
    given = _rates(pricing.to_dict() if pricing is not None else None)
    for index, evaluation in enumerate(arm.evaluations):
        performance: dict[str, Any] = {}
        config: Any = None
        if manager is not None and index < len(arm.run_records):
            record = arm.run_records[index]
            performance = manager.load_performance(str(record["run_id"]))
            config = record.get("execution_configuration")
        rows = performance.get("per_request_telemetry")
        rows = [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
        # Runs and cached answers from before v0.6.0 can hold a 0 that the server sent without counting.
        said = {item.id for item in evaluation.individual_results if item.is_valid_response and item.has_answer}
        rows = [
            {**row, "completion_tokens": None} if row.get("completion_tokens") == 0 and row.get("record_id") in said else row
            for row in rows
        ]
        # A run without any token counts stores no cost block, so its prices are read from its
        # configuration. That keeps "no prices" and "no token counts" apart.
        yield evaluation, performance, rows, given or stored_rates(performance, config)


@dataclass(frozen=True)
class TaskCost:
    """What one task cost with one model: the average over its answers, if there are several."""

    #: ``None`` when there is no answer, or when some answer has no price or no token counts.
    amount: float | None
    currencies: frozenset[str]
    #: Whether the token counts of some answer were estimated, not reported by the provider.
    estimated: bool
    #: Answers that never came, because their request failed. They are in no cost.
    failed: int = 0
    #: Answers without a price or token counts.
    unpriced: int = 0


def task_costs(
    arm: ComparisonArm, manager: ExperimentManager | None, *, pricing: PricingConfig | None = None
) -> dict[str, TaskCost]:
    """Return the cost of each task that this arm was asked, by task ID.

    ``pricing`` is as for :func:`arm_spend`. A failed request has no answer and no cost, so a task
    has the average of its other repetitions. It is counted, because long answers fail more often
    than short ones, and then what is left looks too cheap. Only the answers are in a cost, never a
    judge's calls.
    """
    failed: Counter[str] = Counter()
    amounts: dict[str, list[float | None]] = {}
    currencies: dict[str, set[str]] = {}
    estimated: set[str] = set()
    for evaluation, _, rows, rates in _stored_answers(arm, manager, pricing):
        asked = {item.id: item.status for item in evaluation.individual_results}
        for task in asked:
            amounts.setdefault(task, [])
        told = set()
        for row in rows:
            task = str(row.get("record_id"))
            if task not in asked:
                continue
            told.add(task)
            found = amounts[task]
            if row.get("status") not in {"completed", "cached"}:
                failed[task] += 1
                continue
            row_in, row_out = _amount(row.get("prompt_tokens")), _amount(row.get("completion_tokens"))
            if rates is None or row_in is None or row_out is None:
                found.append(None)
                continue
            found.append(_money(rates, row_in, row_out))
            currencies.setdefault(task, set()).add(rates[2])
            if row.get("token_source") == "locally_estimated":
                estimated.add(task)
        for task in asked.keys() - told:  # imported answers, or a stored run without this file
            if asked[task] == "evaluated":
                amounts[task].append(None)
            else:
                failed[task] += 1
    out = {}
    for task, found in amounts.items():
        known = [amount for amount in found if amount is not None]
        out[task] = TaskCost(
            math.fsum(known) / len(known) if known and len(known) == len(found) else None,
            frozenset(currencies.get(task, ())),
            task in estimated,
            failed[task],
            len(found) - len(known),
        )
    return out


def _count_solved(
    evaluation: EvaluationResult, metric: str, task_ids: Collection[str] | None
) -> tuple[int, set[str]]:
    """Solved answers of one repetition, and the tasks with a score. Solved is the metric's own ``passed``."""
    solved, scored = 0, set()
    for item in evaluation.individual_results:
        if task_ids is not None and item.id not in task_ids:
            continue
        result = item.metrics.get(metric)
        if item.status != "evaluated" or item.model_response is None or result is None:
            continue
        scored.add(item.id)
        if item.is_valid_response and result.passed:
            solved += 1
    return solved, scored


def _judge_blocks(evaluation: EvaluationResult) -> list[dict[str, Any]]:
    """Judge details per metric, with calls shared by the two checklist metrics listed once."""
    blocks = {
        name: {key: aggregate.details.get(key) for key in _JUDGE_KEYS}
        for name, aggregate in evaluation.aggregate_results.items()
        if _amount(aggregate.details.get("judge_calls"))
    }
    first, second = _SHARED_JUDGE_METRICS
    if first in blocks and blocks[first] == blocks.get(second):
        del blocks[second]
    return list(blocks.values())


def _judge_folders(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """Names of the folders with the judge's stored replies. Not the whole path: it can hold a user's name."""
    from openbench.evaluator import EvaluationConfig
    from openbench.judging import judge_metrics, judge_options
    from openbench.metrics.llm_judge import JUDGE_CACHE_DIR

    found = set()
    for record in records:
        stored = record.get("metric_configuration") or {}
        config = EvaluationConfig(
            metric_names=list(stored.get("metric_names") or []), metric_options=stored.get("metric_options") or {}
        )
        for name in judge_metrics(config.metric_names):
            found.add(Path(str(judge_options(config, name).get("cache_dir") or JUDGE_CACHE_DIR)).name)
    return sorted(found)


def _judge_spend(evaluations: list[EvaluationResult], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    calls = cached = 0
    amounts: list[float] = []
    currencies: set[str] = set()
    complete = True
    for evaluation in evaluations:
        for block in _judge_blocks(evaluation):
            calls += int(block["judge_calls"])
            cached += int(_amount(block["cached_judge_calls"]) or 0)
            rates = _rates(block["judge_estimated_cost"])
            tokens_in = _amount(block["judge_prompt_tokens"])
            tokens_out = _amount(block["judge_completion_tokens"])
            if rates is None or not tokens_in or tokens_out is None:
                complete = False
                continue
            amounts.append(_money(rates, tokens_in, tokens_out))
            currencies.add(rates[2])
    known = complete and len(currencies) == 1
    return {
        "judge_calls": calls,
        "judge_cost": round(math.fsum(amounts), _MONEY_DECIMALS) if known else None,
        "judge_currency": currencies.pop() if known else None,
        **({"judge_calls_cached": cached, "judge_reply_folders": _judge_folders(records)} if cached else {}),
    }


def arm_spend(
    arm: ComparisonArm,
    manager: ExperimentManager | None,
    *,
    metric: str = "checklist_solved",
    task_ids: Collection[str] | None = None,
    pricing: PricingConfig | None = None,
) -> dict[str, Any]:
    """Return the cost and time of one arm (a stored run, or a repeat group as a whole).

    ``task_ids`` limits everything but the judge's part to these tasks. Pass the tasks that
    several models share, so that their costs and times are about the same work. The judge's
    calls and cost are stored for a run as a whole, so they always cover all of its tasks.

    ``pricing`` takes the place of the prices stored with the runs, for the model's own cost. Give
    it to price runs from different days alike. The judge's part always has the stored prices.

    ``metric`` decides which answers are solved: those that passed it. In a repeat group every
    repetition of a task is one answer, for the costs and for the solved count, so repeating a
    test changes neither ``cost_per_task`` nor ``cost_per_solved`` by itself.

    ``cost_per_task`` is the average over answers with a price and token counts. ``cost_total``
    and ``cost_per_solved`` need all of them, and are ``None`` when part of the money is unknown;
    ``cost_note`` then says why. ``cost_per_solved`` leaves out answers without a score, and what
    they cost: they say nothing about how often the model solves a task. ``cost_per_solved_note`` is ``"none solved"`` when no answer was
    solved. An evaluation file has no run behind it, so its cost and time are ``None``.
    """
    answers = cached = failed = solved = scored = 0
    tokens_in: list[float] = []
    tokens_out: list[float] = []
    sources: set[str] = set()
    seconds: list[float] = []
    amounts: list[float] = []
    scored_amounts: list[float] = []
    currencies: set[str] = set()
    price_sources: set[tuple[str | None, str | None]] = set()
    has_rows = False
    unpriced_run = False

    for evaluation, performance, rows, rates in _stored_answers(arm, manager, pricing):
        run_solved, run_scored = _count_solved(evaluation, metric, task_ids)
        solved += run_solved
        scored += len(run_scored)

        if not rows:
            answers += sum(
                item.status == "evaluated" and (task_ids is None or item.id in task_ids)
                for item in evaluation.individual_results
            )
            continue
        has_rows = True
        unpriced_run = unpriced_run or rates is None

        for row in rows:
            if task_ids is not None and row.get("record_id") not in task_ids:
                continue
            if row.get("status") not in {"completed", "cached"}:
                failed += 1
                continue
            answers += 1
            is_cached = row.get("cache_hit") is True
            cached += is_cached
            # A resumed run keeps the 0 ms of an answer that came from the cache earlier.
            latency = _amount(row.get("latency_ms"))
            if latency and not is_cached:
                seconds.append(latency / 1000.0)
            row_in = _amount(row.get("prompt_tokens"))
            row_out = _amount(row.get("completion_tokens"))
            if row_in is None or row_out is None:
                continue
            tokens_in.append(row_in)
            tokens_out.append(row_out)
            sources.add(str(row.get("token_source")))
            if rates is not None:
                amounts.append(_money(rates, row_in, row_out))
                if row.get("record_id") in run_scored:
                    scored_amounts.append(amounts[-1])
                currencies.add(rates[2])
                price_sources.add(stored_price_source(performance.get("estimated_cost")))

    cost_note: str | None = None
    if not has_rows:
        cost_note = "no run data"
    elif len(currencies) > 1:
        cost_note = "different currencies"
    elif not amounts:
        cost_note = "no prices" if tokens_in or unpriced_run else "no token counts"
        # OpenBench didn't request these answers, so asking for prices would lead nowhere.
        if not tokens_in and arm.run_records and all(
            record.get("execution_origin") == "manually_imported" for record in arm.run_records
        ):
            cost_note = NOT_MEASURED
    elif len(amounts) < answers:
        cost_note = "some answers have no price or no token counts"

    comparable = len(currencies) == 1
    spent = math.fsum(amounts)
    whole = cost_note is None

    cost_per_solved_note = cost_note
    if scored == 0:
        cost_per_solved_note = "not scored"
    elif solved == 0:
        cost_per_solved_note = "none solved"

    if not sources:
        token_source = "unavailable"
    elif len(sources) == 1:
        token_source = next(iter(sources))
    else:
        token_source = "mixed_provider_and_estimated"

    price_source, price_source_file = None, None
    if len(price_sources) == 1:
        price_source, price_source_file = next(iter(price_sources))
    elif price_sources:
        price_source = "mixed"

    seconds.sort()
    return {
        "arm_id": arm.arm_id,
        "metric": metric,
        "answers": answers,
        "cached_answers": cached,
        "failed_requests": failed,
        "solved_answers": solved if scored else None,
        "cost_per_task": round(spent / len(amounts), _MONEY_DECIMALS) if comparable else None,
        "cost_per_solved": (
            round(math.fsum(scored_amounts) / solved, _MONEY_DECIMALS) if cost_per_solved_note is None else None
        ),
        "cost_per_solved_note": cost_per_solved_note,
        "cost_total": round(spent, _MONEY_DECIMALS) if whole else None,
        "cost_note": cost_note,
        "currency": next(iter(currencies)) if comparable else None,
        "price_source": price_source,
        **({"price_source_file": price_source_file} if price_source_file else {}),
        "tokens_in_per_task": math.fsum(tokens_in) / len(tokens_in) if tokens_in else None,
        "tokens_out_per_task": math.fsum(tokens_out) / len(tokens_out) if tokens_out else None,
        "token_source": token_source,
        "timed_answers": len(seconds),
        "median_seconds": round(compute_percentile(seconds, 50.0), 6) if seconds else None,
        "p95_seconds": round(compute_percentile(seconds, 95.0), 6) if seconds else None,
        **_judge_spend(arm.evaluations, arm.run_records),
    }
