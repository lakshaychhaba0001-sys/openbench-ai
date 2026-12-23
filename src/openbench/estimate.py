"""Estimate a whole job from a few tested parts (experiment, not a finished feature).

A big job is split into parts, for example the sections of a report. A few parts are tested,
and :func:`predict_whole` works out what the whole job would cost, how long it would take and
what marks it would get. Nobody knows yet how well this works on real answers. The test that
decides is written down in ``docs/estimating_a_big_task.md``.

**The estimate.** For each kind of part, the amount measured per unit of size is applied to the
parts of that kind that weren't tested. The tested parts count as they were measured, so testing
every part gives the measured total.

**The range.** It comes only from finished jobs: jobs where an estimate was made from some parts
and the true total is known. The method is split conformal prediction. How far off an estimate
was is ``abs(log(actual / predicted))`` for cost and time, and the difference in marks for marks,
where 0 is a normal result and has no logarithm. With ``m`` finished jobs, the range uses the
``ceil(0.8 * (m + 1))``-th smallest of these errors. It never starts below what the tested parts
already used or earned, and marks never go above what can still be earned.

*Assumption:* the new job and the finished jobs are exchangeable, that is, of the same kind of
work, with the same model, and with parts chosen in the same way. Then the true total is inside
the range at least 80% of the time, averaged over many jobs. This is exact for any distribution
of errors, but it is an average: it isn't a promise about one job.

With fewer than :data:`MIN_FINISHED_JOBS` finished jobs there is no range, only the lowest and
highest rate seen among the tested parts.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any

from openbench.performance import PricingConfig

TYPICAL = "typical"
HARD = "hard"
KINDS = (TYPICAL, HARD)

#: Fewer finished jobs than this give no range.
MIN_FINISHED_JOBS = 10
#: The share of jobs whose true total should be inside the range, as a fraction (4/5 = 80%).
_LEVEL_NUMERATOR, _LEVEL_DENOMINATOR = 4, 5
RANGE_LEVEL = _LEVEL_NUMERATOR / _LEVEL_DENOMINATOR

NOT_A_TESTED_RANGE = "not a tested range"
JOINING_NOT_MEASURED = (
    "Joining the parts into one finished job isn't measured, so its cost, its time and its "
    "effect on the marks are not in these numbers."
)

_QUANTITIES = ("input_tokens", "output_tokens", "cost", "seconds", "marks_share")
#: The quantities that get a range, with the name used in sentences.
_WITH_RANGE = {"cost": "cost", "seconds": "time", "marks_share": "marks"}


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    return number


def _amount(value: Any, what: str, *, highest: float | None = None) -> None:
    """Check an optional amount: ``None`` (not known) or a finite number from 0 up."""
    if value is None:
        return
    number = _number(value, what)
    if number < 0 or (highest is not None and number > highest):
        limit = "0 or more" if highest is None else f"from 0 to {highest:g}"
        raise ValueError(f"{what} must be {limit}, got {value!r}")


def _identifier(value: Any, what: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a text that isn't blank, got {value!r}")


@dataclass(frozen=True)
class Part:
    """One part of a big job.

    ``size`` is in words, pages or any other unit, as long as every part uses the same one.
    ``kind`` is ``"typical"`` or ``"hard"``.
    """

    id: str
    size: float
    kind: str = TYPICAL

    def __post_init__(self) -> None:
        _identifier(self.id, "Part id")
        if _number(self.size, f"Size of part {self.id!r}") <= 0:
            raise ValueError(f"Size of part {self.id!r} must be above 0, got {self.size!r}")
        if self.kind not in KINDS:
            raise ValueError(f"Kind of part {self.id!r} must be one of {KINDS}, got {self.kind!r}")


@dataclass(frozen=True)
class ChosenParts:
    """The parts to test, in the order of the job, and the share of its size that they make up."""

    parts: tuple[Part, ...]
    share: float


@dataclass(frozen=True)
class Measured:
    """What one tested part used and how good it was.

    ``None`` means that the number isn't known, and is never counted as 0. ``marks_share`` is
    the share of the marks that the part got, from 0 to 1.
    """

    part_id: str
    input_tokens: float | None
    output_tokens: float | None
    seconds: float | None
    marks_share: float | None

    def __post_init__(self) -> None:
        _identifier(self.part_id, "Part id")
        for name in ("input_tokens", "output_tokens", "seconds"):
            _amount(getattr(self, name), f"{name} of part {self.part_id!r}")
        _amount(self.marks_share, f"marks_share of part {self.part_id!r}", highest=1.0)


@dataclass(frozen=True)
class FinishedJob:
    """The estimate for an earlier job and what it really came to.

    ``predicted_cost`` and ``actual_cost`` must use the same prices. A pair with a ``None`` is
    left out for that quantity. :func:`replay_finished_job` makes one of these from a job in
    which every part was measured.
    """

    job_id: str
    predicted_cost: float | None = None
    actual_cost: float | None = None
    predicted_seconds: float | None = None
    actual_seconds: float | None = None
    predicted_marks_share: float | None = None
    actual_marks_share: float | None = None
    share_tested: float | None = None

    def __post_init__(self) -> None:
        _identifier(self.job_id, "Job id")
        for name in ("predicted_cost", "actual_cost", "predicted_seconds", "actual_seconds"):
            _amount(getattr(self, name), f"{name} of job {self.job_id!r}")
        for name in ("predicted_marks_share", "actual_marks_share", "share_tested"):
            _amount(getattr(self, name), f"{name} of job {self.job_id!r}", highest=1.0)


@dataclass(frozen=True)
class _Total:
    """The whole job's amount of one quantity; ``None`` when no tested part has it."""

    amount: float | None
    #: Kinds without a result of their own, which use the other kind's rate.
    borrowed: tuple[str, ...] = ()
    #: True when every part of the job has a result, so nothing was estimated.
    complete: bool = False
    #: Lowest and highest rate per unit of size (for marks: the share itself).
    lowest_rate: float | None = None
    highest_rate: float | None = None
    #: What the tested parts settle: the whole can't come to less, and marks can't come to more.
    at_least: float = 0.0
    at_most: float = math.inf


def _check_parts(parts: Sequence[Part]) -> dict[str, Part]:
    if not parts:
        raise ValueError("A job needs at least one part")
    by_id = {part.id: part for part in parts}
    if len(by_id) != len(parts):
        raise ValueError("Two parts of a job have the same id")
    return by_id


def choose_parts(parts: Sequence[Part], share: float) -> ChosenParts:
    """Choose which parts to test.

    One part of each kind that exists always comes first: the one nearest the middle size of its
    kind. Then come the parts nearest the middle size (median) of the whole job, until ``share``
    of the total size is reached. Equal distances are settled by part id, so the order in which
    the parts are given makes no difference. ``ChosenParts.share`` is the share really reached,
    which can be above the one asked for.
    """
    by_id = _check_parts(parts)
    if not 0 < _number(share, "share") <= 1:
        raise ValueError(f"share must be above 0 and at most 1, got {share!r}")

    def nearest_first(candidates: Sequence[Part]) -> list[Part]:
        middle = median(part.size for part in candidates)
        return sorted(candidates, key=lambda part: (abs(part.size - middle), part.id))

    chosen: list[str] = []
    for kind in KINDS:
        of_kind = [part for part in parts if part.kind == kind]
        if of_kind:
            chosen.append(nearest_first(of_kind)[0].id)

    total = math.fsum(part.size for part in parts)

    def reached() -> float:
        return math.fsum(by_id[part_id].size for part_id in chosen) / total

    for part in nearest_first(parts):
        if reached() >= share - 1e-12:  # 1e-12 only absorbs rounding, as in 0.7 + 0.7 + 0.7
            break
        if part.id not in chosen:
            chosen.append(part.id)
    return ChosenParts(tuple(part for part in parts if part.id in chosen), reached())


def _amounts(measured: Measured, pricing: PricingConfig | None) -> dict[str, float | None]:
    cost: float | None = None
    if pricing and measured.input_tokens is not None and measured.output_tokens is not None:
        # Not PricingConfig.estimate_cost: it rounds to six decimals, which adds up over parts.
        cost = _number(
            measured.input_tokens / 1000.0 * pricing.prompt_cost_per_1k_tokens
            + measured.output_tokens / 1000.0 * pricing.completion_cost_per_1k_tokens,
            f"Cost of part {measured.part_id!r}",
        )
    return {
        "input_tokens": measured.input_tokens,
        "output_tokens": measured.output_tokens,
        "cost": cost,
        "seconds": measured.seconds,
        "marks_share": measured.marks_share,
    }


def _whole(parts: Sequence[Part], known: Mapping[str, float], *, averaged: bool) -> _Total:
    """Work out one quantity for the whole job from the parts in ``known``.

    With ``averaged`` (marks), the values are shares: they are averaged by size, not added up.
    """
    if not known:
        return _Total(None)
    rates: dict[str, float] = {}
    for kind in KINDS:
        tested = [part for part in parts if part.kind == kind and part.id in known]
        if tested:
            rates[kind] = math.fsum(
                known[part.id] * part.size if averaged else known[part.id] for part in tested
            ) / math.fsum(part.size for part in tested)
    terms = [
        known[part.id] * (part.size if averaged else 1.0) for part in parts if part.id in known
    ]
    borrowed = []
    untested = [part for part in parts if part.id not in known]
    for kind in KINDS:
        of_kind = [part.size for part in untested if part.kind == kind]
        if not of_kind:
            continue
        if kind not in rates:
            borrowed.append(kind)
        rate = rates.get(kind, next(iter(rates.values())))
        terms.append(rate * math.fsum(of_kind))
    amount = math.fsum(terms)
    at_least, at_most = math.fsum(terms[: len(known)]), math.inf
    if averaged:
        size = math.fsum(part.size for part in parts)
        still_open = math.fsum(part.size for part in untested)
        amount = min(1.0, amount / size)
        at_most = min(1.0, (at_least + still_open) / size)
        at_least = at_least / size
    seen = [known[p.id] if averaged else known[p.id] / p.size for p in parts if p.id in known]
    return _Total(
        amount, tuple(borrowed), not untested, min(seen), max(seen), at_least, at_most
    )


def _totals(
    parts: Sequence[Part], measured: Sequence[Measured], pricing: PricingConfig | None
) -> dict[str, _Total]:
    rows = {item.part_id: _amounts(item, pricing) for item in measured}
    return {
        name: _whole(
            parts,
            {pid: value for pid, row in rows.items() if (value := row[name]) is not None},
            averaged=name == "marks_share",
        )
        for name in _QUANTITIES
    }


def _check_measured(parts: Sequence[Part], measured: Sequence[Measured]) -> dict[str, Part]:
    by_id = _check_parts(parts)
    if not measured:
        raise ValueError("At least one part must be measured")
    seen: set[str] = set()
    for item in measured:
        if item.part_id not in by_id:
            raise ValueError(f"Measured part {item.part_id!r} isn't a part of this job")
        if item.part_id in seen:
            raise ValueError(f"Part {item.part_id!r} was measured twice")
        seen.add(item.part_id)
    return by_id


def _share_tested(by_id: Mapping[str, Part], measured: Sequence[Measured]) -> float:
    tested = math.fsum(by_id[item.part_id].size for item in measured)
    return tested / math.fsum(part.size for part in by_id.values())


def replay_finished_job(
    job_id: str,
    parts: Sequence[Part],
    measured: Sequence[Measured],
    tested_ids: Collection[str],
    pricing: PricingConfig | None,
) -> FinishedJob:
    """Estimate a job from ``tested_ids`` as if its other parts were unknown, and keep the truth.

    ``measured`` must cover every part. A quantity that is missing for any part has no known
    true total, so both of its numbers are ``None``.
    """
    by_id = _check_measured(parts, measured)
    if len(measured) != len(by_id):
        raise ValueError(f"Job {job_id!r} isn't finished: some of its parts were not measured")
    unknown = sorted(set(tested_ids) - set(by_id))
    if unknown:
        raise ValueError(f"Tested part {unknown[0]!r} isn't a part of job {job_id!r}")
    tested = [item for item in measured if item.part_id in tested_ids]
    if not tested:
        raise ValueError("At least one part must be tested")
    truth = _totals(parts, measured, pricing)
    guess = _totals(parts, tested, pricing)

    def pair(name: str) -> tuple[float | None, float | None]:
        if not truth[name].complete:
            return None, None
        return guess[name].amount, truth[name].amount

    cost, seconds, marks = pair("cost"), pair("seconds"), pair("marks_share")
    return FinishedJob(job_id, *cost, *seconds, *marks, _share_tested(by_id, tested))


def conformal_rank(finished_jobs: int) -> int:
    """Return which of the sorted errors of the finished jobs sets the 80% range (1 = smallest)."""
    return -(-_LEVEL_NUMERATOR * (finished_jobs + 1) // _LEVEL_DENOMINATOR)


def _errors(finished: Sequence[FinishedJob], name: str) -> list[float]:
    """Return the size of each earlier error.

    For cost and time this is ``max(actual / predicted, predicted / actual)``, which sorts
    exactly like ``abs(log(actual / predicted))`` and needs no logarithm, so every computer gets
    the same digits. For marks it is the difference between the two shares.
    """
    errors = []
    for job in finished:
        predicted = getattr(job, f"predicted_{name}")
        actual = getattr(job, f"actual_{name}")
        if predicted is None or actual is None:
            continue
        if name == "marks_share":
            errors.append(abs(actual - predicted))
        elif predicted == actual:
            errors.append(1.0)
        elif predicted == 0 or actual == 0:
            errors.append(math.inf)
        else:
            errors.append(max(actual / predicted, predicted / actual))
    return sorted(errors)


def _range(total: _Total, errors: Sequence[float], name: str) -> dict[str, Any] | None:
    amount = total.amount
    if amount is None or len(errors) < MIN_FINISHED_JOBS:
        return None
    error = errors[conformal_rank(len(errors)) - 1]
    if name == "marks_share":
        low, high = amount - error, amount + error
    else:
        low, high = amount / error, amount * error
        if not math.isfinite(high):  # estimates of 0 that weren't 0, or the other way round
            return None
    # The true total can't be outside these limits, so cutting the range there loses nothing.
    return {
        "low": max(low, total.at_least),
        "high": min(high, total.at_most),
        "level": RANGE_LEVEL,
        "method": "split_conformal",
        "finished_jobs": len(errors),
    }


def _plain(value: float) -> str:
    """Return about three significant digits, never in exponent form."""
    if value == 0:
        return "0"
    decimals = min(12, max(0, 2 - math.floor(math.log10(abs(value)))))
    text = f"{value:,.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _show(name: str, value: float, currency: str) -> str:
    if name == "cost":
        return f"{_plain(value)} {currency}"
    if name == "seconds":
        return f"{_plain(value)} seconds"
    return f"{100 * value:.0f}%"


def _sentence(name: str, entry: Mapping[str, Any], enough_jobs: bool, currency: str) -> str:
    label = _WITH_RANGE[name].capitalize()
    if entry["basis"] == "unknown":
        why = "no prices were given" if name == "cost" and not currency else "no tested part has it"
        return f"{label}: not known, because {why}."
    amount = _show(name, entry["amount"], currency) + (" of them" if name == "marks_share" else "")
    if entry["basis"] == "measured":
        return f"{label}: {amount}, measured on every part."
    text = f"{label}: about {amount} for the whole job."
    if entry["range"]:
        low = _show(name, entry["range"]["low"], currency)
        high = _show(name, entry["range"]["high"], currency)
        verb = "are" if name == "marks_share" else "is"
        return (
            f"{text} In about 8 of 10 jobs like the finished ones, the true {_WITH_RANGE[name]} "
            f"{verb} between {low} and {high}."
        )
    seen = entry["rates_seen"]
    per = "" if name == "marks_share" else " per unit of size"
    why = (
        "the finished jobs were too far off"
        if enough_jobs
        else f"that takes {MIN_FINISHED_JOBS} finished jobs, and there are {entry['finished_jobs']}"
    )
    return (
        f"{text} There is no tested range: {why}. The tested parts went from "
        f"{_show(name, seen['lowest'], currency)} to {_show(name, seen['highest'], currency)}{per} "
        f"({NOT_A_TESTED_RANGE})."
    )


def predict_whole(
    parts: Sequence[Part],
    measured: Sequence[Measured],
    pricing: PricingConfig | None = None,
    finished: Sequence[FinishedJob] = (),
) -> dict[str, Any]:
    """Estimate the cost, time and marks of a whole job from its tested parts.

    ``finished`` holds earlier jobs of the same kind of work, done with the same model. They only
    set the ranges and never move the estimate. For ``cost``, ``seconds`` and ``marks_share`` the
    result has the ``amount``, its ``basis`` (``"estimated"``, ``"measured"`` when every part was
    tested, or ``"unknown"``), a ``range`` or ``None``, and ``rates_seen``: the lowest and highest
    rate among the tested parts, which is not a tested range. Time is the sum over the parts, as
    if they were done one after another.
    """
    by_id = _check_measured(parts, measured)
    if len({job.job_id for job in finished}) != len(finished):
        raise ValueError("Two finished jobs have the same id")
    totals = _totals(parts, measured, pricing)
    share = _share_tested(by_id, measured)
    currency = pricing.currency if pricing else ""
    warnings: list[dict[str, str]] = []

    def warn(code: str, message: str) -> None:
        warnings.append({"code": code, "message": message})

    result: dict[str, Any] = {
        "schema_version": "0.6.0",
        "analysis": "big_task_estimate",
        "experimental": True,
        "parts": len(parts),
        "parts_tested": len(measured),
        "share_tested": share,
        "currency": currency or None,
        "input_tokens": totals["input_tokens"].amount,
        "output_tokens": totals["output_tokens"].amount,
    }
    sentences = [
        "This is an experiment: nobody has shown yet that it works on real answers.",
        f"{len(measured)} of {len(parts)} parts were tested, {100 * share:.0f}% of the job by size.",
    ]
    for name, label in _WITH_RANGE.items():
        total = totals[name]
        errors = _errors(finished, name)
        entry: dict[str, Any] = {
            "amount": total.amount,
            "basis": "unknown",
            "range": None,
            "rates_seen": None,
            "finished_jobs": len(errors),
        }
        if total.amount is not None:
            entry["basis"] = "measured" if total.complete else "estimated"
            entry["rates_seen"] = {
                "lowest": total.lowest_rate,
                "highest": total.highest_rate,
                "label": NOT_A_TESTED_RANGE,
            }
            if not total.complete:
                entry["range"] = _range(total, errors, name)
        result[name] = entry
        sentences.append(_sentence(name, entry, len(errors) >= MIN_FINISHED_JOBS, currency))
        missing = len(measured) - sum(
            _amounts(item, pricing)[name] is not None for item in measured
        )
        if missing and not (name == "cost" and pricing is None):
            warn("no_result", f"{missing} of {len(measured)} tested parts have no {label} result.")
    for kind, other in ((TYPICAL, HARD), (HARD, TYPICAL)):
        labels = [label for name, label in _WITH_RANGE.items() if kind in totals[name].borrowed]
        if labels:
            warn(
                "kind_not_tested",
                f"No {kind} part has a result for {', '.join(labels)}, so the {other} parts' rate "
                "is used. The estimate can be far off if the two kinds differ.",
            )
    shares = [job.share_tested for job in finished if job.share_tested is not None]
    if shares and share < min(shares) and any(result[name]["range"] for name in _WITH_RANGE):
        warn(
            "less_tested_than_finished_jobs",
            "A smaller share of this job was tested than of any finished job, so the ranges may "
            "be too narrow.",
        )
    result["sentences"] = [*sentences, JOINING_NOT_MEASURED]
    result["warnings"] = warnings
    return result
