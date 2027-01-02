"""The difference in cost per task between two models, with a range (v0.6.0).

:func:`cost_difference` pairs two models by task and says how much more one of them costs per task.
The range comes from drawing the same tasks again and again, with replacement. It tells how much
the difference could move with other tasks of the same kind.

* **Only the answers are in it.** A judge's calls are stored for a run as a whole, not for a task.
* A task counts only if its cost is known for both models. The others are counted, never priced at 0.
* While an answer of either model is missing, there is no range. Long answers fail more often, so
  the model that lost them looks too cheap, and more tasks only make the range narrower around that.
* With repetitions, a task has the average cost of its answers, and tasks are drawn, not answers.
* It says nothing about quality, and nothing here decides which model did better.

How the range is made, and how often it is right, is in ``docs/statistical_methodology.md``.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from openbench.performance import compute_percentile, format_cost_amount
from openbench.spend import TaskCost, task_costs
from openbench.stats.rng import derive_stream

if TYPE_CHECKING:
    from openbench.experiments import ExperimentManager
    from openbench.paired import ComparisonArm
    from openbench.performance import PricingConfig

#: Below this many tasks there is no range. With skewed costs it would hold the true difference
#: clearly less often than it says, because the test may hold none of the few very long answers.
MIN_TASKS = 80
METHOD = "paired_bootstrap_t_wider_of_two_sided_and_symmetric"

FEW_TASKS = "few_tasks"
SAME_ON_EVERY_TASK = "same_on_every_task"
TOO_FEW_DIFFER = "costs_differ_on_too_few_tasks"
MISSING = "answers_missing"
EXPLORATORY = "exploratory_report"
GROUPED = "tasks_in_groups"
UNKNOWN = "cost_unknown"
CURRENCIES = "different_currencies"

#: What the costs are made of, said once wherever differences are shown.
COVERS = "This is the cost of the answers alone, without any judge."

#: Said once wherever answers are missing.
FAILED = "A failed request isn't in any cost here, though a provider may charge for it."

#: With very many tasks, fewer draws are needed and each takes longer.
_MOST_DRAWS = 10_000_000
_FEWEST_RESAMPLES = 1_000
_DECIMALS = 12


def cost_differences(
    arms: Sequence[ComparisonArm],
    manager: ExperimentManager | None,
    pairs: Iterable[tuple[str, str]],
    *,
    selected: Collection[str] | None = None,
    prices: Mapping[str, PricingConfig] | None = None,
    **options: Any,
) -> list[dict[str, Any]]:
    """:func:`cost_difference` for ``pairs`` of arm IDs, on every task that both models were asked.

    That includes tasks without a mark, because their answers have a cost too. ``selected`` limits
    the tasks. ``prices``, by arm ID, take the place of the stored ones.
    """
    costs = {arm.arm_id: task_costs(arm, manager, pricing=(prices or {}).get(arm.arm_id)) for arm in arms}
    out = []
    for a, b in pairs:
        tasks = costs[a].keys() & costs[b].keys()
        if selected is not None:
            tasks &= set(selected)
        out.append(cost_difference(costs[a], costs[b], arm_a=a, arm_b=b, task_ids=tasks, **options))
    return out


def _paired_costs(
    a: Mapping[str, TaskCost], b: Mapping[str, TaskCost], arm_a: str, arm_b: str, task_ids: Collection[str],
) -> tuple[list[tuple[str, TaskCost, TaskCost]], dict[str, Any]]:
    """Pair priced tasks and account for every requested task, also for net benefit."""
    none = TaskCost(None, frozenset(), False, failed=1)
    pairs = [(task, a.get(task, none), b.get(task, none)) for task in sorted(set(task_ids))]
    known = [(task, x, y) for task, x, y in pairs if x.amount is not None and y.amount is not None]
    return known, {
        "covers": "answers", "tasks": len(known), "tasks_left_out": len(pairs) - len(known),
        "answers_missing": [
            {"arm_id": arm, "failed": sum(c.failed for c in costs), "cost_unknown": sum(c.unpriced for c in costs)}
            for arm, costs in ((arm_a, [x for _, x, _ in pairs]), (arm_b, [y for _, _, y in pairs]))
            if any(c.failed or c.unpriced for c in costs)
        ],
        "estimated_tokens_for": [
            arm for arm, costs in ((arm_a, [x for _, x, _ in known]), (arm_b, [y for _, _, y in known]))
            if any(c.estimated for c in costs)
        ],
    }


def cost_difference(
    a: Mapping[str, TaskCost],
    b: Mapping[str, TaskCost],
    *,
    arm_a: str,
    arm_b: str,
    task_ids: Collection[str],
    confidence_level: float = 0.95,
    resamples: int = 10_000,
    analysis_seed: int = 0,
    no_range_because: str | None = None,
) -> dict[str, Any]:
    """Return how much more ``b`` costs per task than ``a``, on the given tasks.

    ``a`` and ``b`` come from :func:`openbench.spend.task_costs`. ``no_range_because`` leaves the
    range out for a reason that the caller knows, such as :data:`GROUPED`.

    ``unavailable_reason`` says why ``difference`` or ``interval`` is ``None``. Swapping the two
    models gives the same numbers with the opposite sign.
    """
    known, counts = _paired_costs(a, b, arm_a, arm_b, task_ids)
    currencies = sorted({name for _, x, y in known for name in x.currencies | y.currencies})
    row: dict[str, Any] = {
        "a": arm_a, "b": arm_b, "difference": None, "interval": None, "confidence_level": confidence_level,
        "unavailable_reason": None, "currency": None, "cost_a": None, "cost_b": None,
        **counts,
        "most_spread_from": None, "method": None, "resamples": None, "analysis_seed": analysis_seed,
    }
    if not known:
        return {**row, "unavailable_reason": UNKNOWN}
    if len(currencies) > 1:
        return {**row, "unavailable_reason": CURRENCIES}

    costs_a = [float(x.amount or 0.0) for _, x, _ in known]
    costs_b = [float(y.amount or 0.0) for _, _, y in known]
    differences = [y - x for x, y in zip(costs_a, costs_b, strict=True)]
    mean = math.fsum(differences) / len(differences)
    row.update(
        difference=_rounded(mean), currency=currencies[0],
        cost_a=_rounded(math.fsum(costs_a) / len(known)), cost_b=_rounded(math.fsum(costs_b) / len(known)),
    )
    if row["answers_missing"]:
        return {**row, "unavailable_reason": MISSING}
    largest = max(*costs_a, *costs_b)
    if len(known) > 1 and max(differences) - min(differences) <= 1e-9 * largest:
        return {**row, "unavailable_reason": SAME_ON_EVERY_TASK}
    if no_range_because or len(known) < MIN_TASKS:
        return {**row, "unavailable_reason": no_range_because or FEW_TASKS}

    spread = [value - mean for value in differences]
    count = _resample_count(resamples, len(known))
    # Both directions use the same draws, so that the order of the models changes only the sign.
    ends = _range(mean, spread, (min(arm_a, arm_b), max(arm_a, arm_b), analysis_seed), confidence_level, count)
    row.update(method=METHOD, resamples=count)
    if ends is None:
        return {**row, "unavailable_reason": TOO_FEW_DIFFER}
    row["interval"] = [_rounded(value) for value in ends]
    squares = [value * value for value in spread]
    if 2 * max(squares) > math.fsum(squares):
        row["most_spread_from"] = known[squares.index(max(squares))][0]
    return row


def cheaper(row: Mapping[str, Any]) -> str | None:
    """The model that costs less, if that isn't chance and no answer is missing.

    The same difference on a few tasks doesn't show that the next task has it too.
    """
    low, high = row["interval"] or [row["difference"]] * 2
    if row["interval"] is None and (row["unavailable_reason"] != SAME_ON_EVERY_TASK or row["tasks"] < MIN_TASKS):
        return None
    return str(row["a"]) if low > 0 else str(row["b"]) if high < 0 else None


def _rounded(value: float) -> float:
    return round(value, _DECIMALS) + 0.0  # never -0.0


def _resample_count(requested: int, tasks: int) -> int:
    return min(requested, max(_FEWEST_RESAMPLES, _MOST_DRAWS // tasks))


def _range(
    mean: float, spread: Sequence[float], key: tuple[str, str, int], confidence_level: float, resamples: int
) -> tuple[float, float] | None:
    """Bootstrap-t: the wider end of the two-sided and the symmetric range. ``None`` if it has no end.

    ``spread`` holds the differences minus their mean. Each draw of tasks is measured in its own
    standard errors, because a draw that happens to miss the dear answers also looks too sure.
    """
    n = len(spread)

    def error(values: Sequence[float], middle: float) -> float:
        squares = math.fsum(v * v for v in values)
        variance = (squares - n * middle * middle) / (n - 1)
        return math.sqrt(variance / n) if variance > 1e-12 * squares / n else 0.0

    rng = derive_stream(key[2], "bootstrap", "cost_per_task", key[0], key[1])
    ratios = []
    for _ in range(resamples):
        sample = rng.choices(spread, k=n)
        middle = math.fsum(sample) / n
        by = error(sample, middle)
        ratios.append(middle / by if by else math.copysign(math.inf, middle) if middle else 0.0)
    ratios.sort()
    tail = 50.0 * (1.0 - confidence_level)
    low, high = compute_percentile(ratios, tail), compute_percentile(ratios, 100.0 - tail)
    both = compute_percentile(sorted(map(abs, ratios)), 100.0 * confidence_level)
    if not all(map(math.isfinite, (low, high, both))):
        return None
    unit = error(spread, 0.0)
    return mean - max(high, both) * unit, mean + max(-low, both) * unit


# -- words -------------------------------------------------------------------------------------

_NO_RANGE = {
    MISSING: ("", "none: answers missing"),
    FEW_TASKS: (f"below {MIN_TASKS} tasks, because a few long answers more or fewer could change it a lot",
                f"none below {MIN_TASKS} tasks"),
    TOO_FEW_DIFFER: ("because nearly all of the difference comes from very few tasks", "none: rests on very few tasks"),
    EXPLORATORY: ("because this report is exploratory", "none: exploratory report"),
    GROUPED: ("because the tasks come in groups, and it would look surer than it is", "none: tasks come in groups"),
}


def money(amount: float, currency: str | None) -> str:
    """An amount with three significant digits, or two decimals from 1 upwards."""
    text = f"{amount:.2f}" if amount >= 1 or amount == 0 else format_cost_amount(float(f"{amount:.3g}"))
    if amount and float(text) == 0:
        text = f"{amount:.12f}".rstrip("0")
    return f"{text} {currency}".strip() if currency else text


def _more_or_less(amount: float, currency: str | None) -> str:
    return f"{money(abs(amount), currency)} {'less' if amount < 0 else 'more'}"


def _span(low: float, high: float, currency: str | None) -> str:
    if low >= 0 or high <= 0:
        low, high = sorted((abs(low), abs(high)))
        return f"{money(low, None)} to {money(high, currency)}"
    return f"{_more_or_less(low, currency)} to {_more_or_less(high, currency)}"


def answers_text(row: Mapping[str, Any], name: str) -> str:
    """``10 answers of model-a are missing``, or why their cost isn't known."""
    parts: list[str] = []
    for key, what in (("failed", "missing"), ("cost_unknown", "without a known cost")):
        if number := row[key]:
            whose = f"answer{'' if number == 1 else 's'} of {name} " if not parts else ""
            parts.append(f"{number:,} {whose}{'is' if number == 1 else 'are'} {what}")
    return " and ".join(parts)


def missing_sentence(rows: Sequence[Mapping[str, Any]], names: Mapping[str, str]) -> str:
    """Whose answers are missing, and what that does to the cost. ``rows`` are of ``answers_missing``."""
    if len(rows) == 1:
        few = rows[0]["failed"] + rows[0]["cost_unknown"] == 1
        then = f"{names[rows[0]['arm_id']]} costs more than this shows"
    else:
        few, then = False, "these models cost more than this shows"
    said = ", and ".join(answers_text(row, names[row["arm_id"]]) for row in rows)
    return f"{said}. If {'that was a long one' if few else 'those were long ones'}, {then}."


def cost_sentences(row: Mapping[str, Any], names: Mapping[str, str]) -> list[str]:
    """Say one difference in words, with what someone needs to read it right. Empty if it isn't known."""
    a, b, reason = names[row["a"]], names[row["b"]], row["unavailable_reason"]
    if reason == UNKNOWN:
        return []
    if reason == CURRENCIES:
        return [f"The costs of {a} and {b} are in different currencies, so they can't be compared."]
    asked = row["tasks"] + row["tasks_left_out"]
    tasks = "this task" if asked == 1 else f"these {row['tasks']:,} tasks"
    if row["tasks_left_out"]:
        tasks = f"{row['tasks']:,} of {asked:,} tasks"
    dearer, other, sign = (b, a, 1) if row["difference"] >= 0 else (a, b, -1)
    more = f"{dearer} costs {money(abs(row['difference']), row['currency'])} more per task than {other}"
    if not row["difference"]:
        more = f"{b} costs as much per task as {a}"

    if row["interval"] is not None:
        low, high = sorted(sign * end for end in row["interval"])
        level = f"{100 * row['confidence_level']:g}% range"
        if low > 0:
            out = [f"{more}. The {level} is {_span(low, high, row['currency'])} more."]
        else:
            out = [
                f"{more} on {tasks}, but the {level} goes from {money(abs(low), row['currency'])} less to "
                f"{money(high, row['currency'])} more. On other tasks like these, either could cost less."
            ]
        if row["most_spread_from"] is not None:
            out.append(f"More than half of the spread comes from one task: {row['most_spread_from']}.")
        out.append(_unseen(f"these {row['tasks']:,} tasks", row["confidence_level"]))
    elif reason == MISSING:
        out = [f"{more} on {tasks}. No range is given, because {missing_sentence(row['answers_missing'], names)}"]
        if any(arm["failed"] for arm in row["answers_missing"]):
            out.append(FAILED)
    elif reason == SAME_ON_EVERY_TASK:
        out = [f"{more}, on every task."]
    else:
        out = [f"{more} on {tasks}. No range is given {_NO_RANGE[reason][0]}."]
    return out


def _unseen(tasks: str, confidence_level: float) -> str:
    return (
        f"The range can't know about very long answers that didn't come up in {tasks}. If there are such "
        f"answers, it is right less often than {100 * confidence_level:g}% of the time."
    )


def cost_block(
    rows: Sequence[Mapping[str, Any]], names: Mapping[str, str]
) -> tuple[list[str], tuple[list[str], list[list[str]]] | None]:
    """What a report shows: lines for one pair, or a table (headers, rows) with its notes for several.

    Nothing if no cost is known for both models of any pair.
    """
    if all(row["unavailable_reason"] == UNKNOWN for row in rows):
        return [], None
    if len(rows) == 1:
        lines, table = cost_sentences(rows[0], names), None
    else:
        table = (
            ["Model", "Compared with", "Cost per task", f"{100 * rows[0]['confidence_level']:g}% range", "Tasks"],
            [[names[row["b"]], names[row["a"]], *_cells(row)] for row in rows],
        )
        lines = []
        if any(row["interval"] for row in rows):
            lines.append("Each range is for its pair alone. With many pairs, one of them can miss by chance.")
            lines.append(_unseen("these tasks", rows[0]["confidence_level"]))
        lines += [
            f"{names[row['b']]} and {names[row['a']]}: more than half of the spread comes from one task: "
            f"{row['most_spread_from']}." for row in rows if row["most_spread_from"] is not None
        ]
        missing = missing_answers([row for row in rows if row["unavailable_reason"] == MISSING])
        lines += [f"{missing_sentence([row], names)} So its pairs have no range." for row in missing]
        if any(row["failed"] for row in missing):
            lines.append(FAILED)
        if any(row["tasks_left_out"] for row in rows):
            lines.append("A task is left out of a pair if its cost isn't known for both models.")
    rough = [names[arm] for arm in dict.fromkeys(arm for row in rows for arm in row["estimated_tokens_for"])]
    if rough:
        lines.append(
            f"The token counts of {', '.join(rough)} were estimated, not reported. The real difference can be "
            "another one, and a range doesn't cover that."
        )
    return [*lines, COVERS], table


def missing_answers(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``answers_missing`` for each model once. Pairs can share more or fewer tasks: the most count."""
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        for arm in row["answers_missing"]:
            old = out.get(arm["arm_id"], arm)
            out[arm["arm_id"]] = {**arm, **{key: max(arm[key], old[key]) for key in ("failed", "cost_unknown")}}
    return list(out.values())


def _cells(row: Mapping[str, Any]) -> list[str]:
    reason, currency = row["unavailable_reason"], row["currency"]
    tasks = f"{row['tasks']:,}" + (f" of {row['tasks'] + row['tasks_left_out']:,}" if row["tasks_left_out"] else "")
    if reason in (UNKNOWN, CURRENCIES):
        return ["not known" if reason == UNKNOWN else "different currencies", "none", tasks]
    if row["interval"] is not None:
        low, high = row["interval"]
        span = _span(low, high, currency)
        span += "" if low < 0 < high else " more" if low >= 0 else " less"
    else:
        span = "same on every task" if reason == SAME_ON_EVERY_TASK else _NO_RANGE[reason][1]
    return [_more_or_less(row["difference"], currency) if row["difference"] else "the same", span, tasks]
