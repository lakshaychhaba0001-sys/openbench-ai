"""Check an AI judge against people, point by point, and correct its solved rates (v0.6.0).

Pure functions. They take plain rows, read no files and call no model.

* :func:`judge_check` compares the judge with single people on the points of a checklist, and
  people with each other on the same points. Comparing with the majority of people would make the
  judge look better than any one person can, so the majority is never used.
* :func:`corrected_rates` takes the judge's result for every task and people's results for a
  random part of them, and corrects each model's solved rate::

      corrected = mean(judge on all tasks) + mean(people - judge on the marked tasks)

  This is the difference estimator behind prediction-powered inference (Angelopoulos, Bates,
  Fannjiang, Jordan and Zrnic 2023, Science 382:669-674). It is right on average however wrong
  the judge is, but only if the marked tasks were drawn at random.
* :func:`recommended_marked_tasks` says how many tasks people should mark.

Tasks are treated as a random sample of similar tasks. All intervals are **approximate**
percentile bootstrap intervals that resample whole tasks. People's marks are the yardstick here,
not proof of what is correct. See ``docs/checking_the_judge.md`` and section 21 of
``docs/statistical_methodology.md``.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from statistics import NormalDist
from typing import Any, TypeVar

from openbench.performance import compute_percentile
from openbench.preferences import cohens_kappa
from openbench.stats._validation import require_int
from openbench.stats.bootstrap import MIN_RECOMMENDED_RESAMPLES, bootstrap_mean_ci
from openbench.stats.rng import derive_stream

SCHEMA_VERSION = "0.6.0"
#: The only way of choosing the marked tasks for which the correction is valid.
SIMPLE_RANDOM_TASKS = "simple_random_tasks"
#: Below this many tasks, intervals are far too narrow, so no text says how sure a direction is.
FEW_TASKS = 20
#: (tasks in all, tasks to mark), from the simulation in the docs. Larger tests use the last number.
_MARKED_TASKS_BY_SIZE = ((200, 50), (500, 100), (1_000, 150))
_MARKED_TASKS_LARGE = 300
#: Below this many tasks where people and the judge differ, a model's interval may be too narrow.
FEW_DISAGREEMENTS = 5
#: Below this many solved (or unsolved) marked tasks, a model's own interval can be too narrow.
FEW_OF_ONE_KIND = 5
#: Above this share of identical marks, agreement is high by chance alone.
ONE_SIDED_SHARE = 0.9
#: Differences at or below this are rounding, not a lead.
_TOLERANCE = 1e-9

_TOO_FEW = "Too few marked tasks to say how sure that is."
_CHECK_NOTE = (
    "The judge is compared with single people, never with their majority. 'Yes' means that the reply "
    "does what the point says. Agreement shows how closely the judge follows these people on these "
    "tasks; it doesn't show who is right."
)
_CORRECTION_NOTE = (
    "Corrected rate = the judge's rate on all tasks, plus the average of people minus judge on the "
    "marked tasks. Intervals are approximate, resample whole tasks and hold for one rate or one "
    "difference at a time (not adjusted for the number of pairs)."
)


def recommended_marked_tasks(total: int) -> int:
    """How many of ``total`` tasks people should mark for the 95% intervals of ``corrected_rates``.

    50 for up to 200 tasks, 100 for up to 500, 150 for up to 1,000 and 300 above that, but never
    more than there are. Each size gets the number that held up for the largest test of its group.
    In simulations from 100 to 10,000 tasks, the intervals then held the truth in about 93% to 97%
    of tries. Below 100 tasks, no number helps a model that solves nearly everything or nearly
    nothing: its own interval can be too narrow even when every task is marked.
    """
    require_int("total", total, minimum=0)
    for size, marked in _MARKED_TASKS_BY_SIZE:
        if total <= size:
            return min(total, marked)
    return _MARKED_TASKS_LARGE


@dataclass(frozen=True)
class PointMark:
    """One checklist point of one answer: the judge's mark and each person's mark.

    ``True`` is yes, ``False`` is no and ``None`` is no usable mark (the judge gave none, or the
    person was unsure). ``answer_id`` names one answer: one model, one task, one repetition.
    """

    record_id: str
    answer_id: str
    arm_id: str
    point_id: str
    judge: bool | None
    people: Mapping[str, bool | None]
    must_pass: bool = False


def _warning(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _mean(values: Sequence[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def _check_settings(analysis_seed: int, confidence_level: float, resamples: int) -> None:
    require_int("analysis_seed", analysis_seed)
    require_int("resamples", resamples, minimum=1)
    if isinstance(confidence_level, bool) or not 0.5 <= confidence_level <= 0.999:
        raise ValueError("confidence_level must be within [0.5, 0.999]")


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _points(value: float) -> str:
    return f"{100 * abs(value):.1f} percentage points"


def _signed(value: float) -> str:
    """Signed percentage points, with rounding to zero shown as plain ``0.0``."""
    rounded = round(100 * value, 1)
    return f"{rounded:+.1f}" if rounded else "0.0"


def _interval_text(interval: Sequence[float], level: float) -> str:
    return f"{100 * level:g}% interval {_signed(interval[0])} to {_signed(interval[1])}"


# ---------------------------------------------------------------------------
# Agreement, point by point
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Point:
    """A validated point with only its usable people's marks, in reviewer order."""

    record_id: str
    arm_id: str
    judge: bool | None
    people: tuple[tuple[str, bool], ...]


def _validated(marks: Sequence[PointMark]) -> list[PointMark]:
    seen: set[tuple[str, str]] = set()
    answers: dict[str, tuple[str, str]] = {}
    for mark in marks:
        where = f"answer {mark.answer_id!r}, point {mark.point_id!r}"
        for name in ("record_id", "answer_id", "arm_id", "point_id"):
            value = getattr(mark, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string ({where})")
        for who, value in (("the judge", mark.judge), *mark.people.items()):
            if not isinstance(who, str) or not who.strip():
                raise ValueError(f"reviewer IDs must be non-empty strings ({where})")
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"the mark by {who} must be True, False or None ({where})")
        if not isinstance(mark.must_pass, bool):
            raise ValueError(f"must_pass must be True or False ({where})")
        if (mark.answer_id, mark.point_id) in seen:
            raise ValueError(f"the same point is marked in two rows ({where})")
        seen.add((mark.answer_id, mark.point_id))
        owner = answers.setdefault(mark.answer_id, (mark.record_id, mark.arm_id))
        if owner != (mark.record_id, mark.arm_id):
            raise ValueError(f"one answer ID belongs to two tasks or models ({where})")
    # Sorted, so that neither the numbers nor the random draws depend on the order of the rows.
    return sorted(marks, key=lambda m: (m.record_id, m.arm_id, m.answer_id, m.point_id))


def _task_interval(
    values: Sequence[float], tasks: Sequence[str], label: str, *,
    analysis_seed: int, confidence_level: float, resamples: int,
) -> list[float] | None:
    """Percentile interval for the mean of per-point values, drawing whole tasks."""
    ci = bootstrap_mean_ci(
        values, clusters=tasks, confidence_level=confidence_level, resamples=resamples,
        analysis_seed=analysis_seed, metric=label,
    )
    if ci.lower is None or ci.upper is None:
        return None
    return [ci.lower, ci.upper]


def _pairwise(pairs: Mapping[Any, list[tuple[bool, bool]]], name: str) -> tuple[list[dict[str, Any]], float | None]:
    """Agreement and kappa per rater pair, and the average kappa weighted by shared points."""
    rows: list[dict[str, Any]] = []
    for who in sorted(pairs):
        labels = pairs[who]
        first = ["yes" if a else "no" for a, _ in labels]
        second = ["yes" if b else "no" for _, b in labels]
        rows.append({
            name: list(who) if isinstance(who, tuple) else who,
            "points": len(labels),
            "agreement": sum(a == b for a, b in labels) / len(labels),
            "kappa": cohens_kappa(first, second),
        })
    known = [(row["kappa"], row["points"]) for row in rows if row["kappa"] is not None]
    weight = sum(points for _, points in known)
    kappa = math.fsum(k * points for k, points in known) / weight if weight else None
    return rows, kappa


def _judge_agreement(point: _Point) -> float:
    """Share of this point's people whose mark is the judge's."""
    return sum(value == point.judge for _, value in point.people) / len(point.people)


def _people_agreement(point: _Point) -> float:
    """Share of this point's pairs of people who gave the same mark."""
    pairs = list(combinations([value for _, value in point.people], 2))
    return sum(a == b for a, b in pairs) / len(pairs)


def _agreement_block(marks: Sequence[PointMark], label: str, settings: Mapping[str, Any]) -> dict[str, Any]:
    points: list[_Point] = []
    left_out = {"no_judge_mark": 0, "unsure_marks": 0, "no_person_mark": 0, "one_person_only": 0}
    for mark in marks:
        people = tuple((who, value) for who, value in sorted(mark.people.items()) if value is not None)
        left_out["unsure_marks"] += len(mark.people) - len(people)
        left_out["no_judge_mark"] += mark.judge is None
        left_out["no_person_mark"] += not people
        left_out["one_person_only"] += len(people) == 1
        points.append(_Point(mark.record_id, mark.arm_id, mark.judge, people))

    marked = [p for p in points if p.people]
    with_judge = [p for p in marked if p.judge is not None]
    with_two = [p for p in marked if len(p.people) >= 2]
    shared = [p for p in with_two if p.judge is not None]

    judge_pairs: dict[str, list[tuple[bool, bool]]] = {}
    for p in with_judge:
        assert p.judge is not None
        for who, value in p.people:
            judge_pairs.setdefault(who, []).append((p.judge, value))
    people_pairs: dict[tuple[str, str], list[tuple[bool, bool]]] = {}
    for p in with_two:
        for (who_1, value_1), (who_2, value_2) in combinations(p.people, 2):
            people_pairs.setdefault((who_1, who_2), []).append((value_1, value_2))
    by_person, judge_kappa = _pairwise(judge_pairs, "reviewer_id")
    by_pair, people_kappa = _pairwise(people_pairs, "reviewer_ids")

    def interval(values: Sequence[float], rows: Sequence[_Point], name: str) -> list[float] | None:
        return _task_interval(values, [p.record_id for p in rows], f"judge_check|{label}|{name}", **settings)

    judge_values = [_judge_agreement(p) for p in with_judge]
    people_values = [_people_agreement(p) for p in with_two]
    gaps = [_judge_agreement(p) - _people_agreement(p) for p in shared]

    def tasks(rows: Sequence[_Point]) -> int:
        return len({p.record_id for p in rows})

    by_model: dict[str, Any] = {}
    for arm in sorted({p.arm_id for p in points}):
        rows = [p for p in with_judge if p.arm_id == arm]
        judge_yes = [1.0 if p.judge else 0.0 for p in rows]
        people_yes = [sum(value for _, value in p.people) / len(p.people) for p in rows]
        extra = [j - h for j, h in zip(judge_yes, people_yes, strict=True)]
        by_model[arm] = {
            "points": len(rows),
            "tasks": tasks(rows),
            "judge_yes_share": _mean(judge_yes),
            "people_yes_share": _mean(people_yes),
            "judge_minus_people": _mean(extra),
            "interval": interval(extra, rows, f"yes|{arm}"),
        }

    yes_share = _mean([sum(value for _, value in p.people) / len(p.people) for p in marked])
    return {
        "tasks": tasks(marked),
        "points": len(points),
        "people_yes_share": yes_share,
        "judge_with_person": {
            "agreement": _mean(judge_values), "interval": interval(judge_values, with_judge, "judge"),
            "kappa": judge_kappa, "points": len(with_judge), "by_person": by_person,
        },
        "person_with_person": {
            "agreement": _mean(people_values), "interval": interval(people_values, with_two, "people"),
            "kappa": people_kappa, "points": len(with_two), "by_pair": by_pair,
        },
        # Both sides on the same points: those with the judge's mark and two people's.
        "difference": {
            "judge_with_person": _mean([_judge_agreement(p) for p in shared]),
            "person_with_person": _mean([_people_agreement(p) for p in shared]),
            "estimate": _mean(gaps), "interval": interval(gaps, shared, "difference"), "points": len(shared),
            "tasks": tasks(shared),
        },
        "by_model": by_model,
        "left_out": left_out,
    }


def _block_warnings(block: Mapping[str, Any]) -> list[dict[str, str]]:
    warnings = []
    if block["tasks"] < FEW_TASKS:
        warnings.append(_warning(
            "few_tasks", f"People marked only {block['tasks']} task(s). With fewer than {FEW_TASKS}, the "
            "intervals are far too narrow and can't show how sure a direction is."))
    if not block["person_with_person"]["points"]:
        warnings.append(_warning(
            "no_shared_points", "No point was marked by two people, so there is nothing to compare the judge's "
            "agreement with. Ask a second person to mark the same answers."))
    share = block["people_yes_share"]
    if share is not None and max(share, 1 - share) > ONE_SIDED_SHARE:
        warnings.append(_warning(
            "one_sided_marks", f"People gave the same mark ('{'yes' if share > 0.5 else 'no'}') to "
            f"{_percent(max(share, 1 - share))} of the points, so agreement is high by chance alone. "
            "Look at kappa as well."))
    return warnings


def _check_sentences(block: Mapping[str, Any], level: float) -> list[str]:
    """Direction and how sure it is. Never a verdict on whether the judge will do."""
    judge, people, gap = block["judge_with_person"], block["person_with_person"], block["difference"]
    if judge["agreement"] is None:
        return ["No point has both the judge's mark and a person's, so the judge can't be compared with people."]
    out = [f"The judge gave the same mark as a person {_percent(judge['agreement'])} of the time "
           f"({judge['points']} checklist points)."]
    if people["agreement"] is not None:
        out.append(f"Two people gave the same mark {_percent(people['agreement'])} of the time "
                   f"({people['points']} checklist points).")
    if gap["estimate"] is not None:
        estimate, interval = gap["estimate"], gap["interval"]
        if abs(estimate) <= _TOLERANCE:
            text = "On the points that two or more people marked, the judge agreed with people as often as people agreed with each other"
        else:
            text = (f"On the points that two or more people marked, the judge agreed with people {_points(estimate)} "
                    f"{'more' if estimate > 0 else 'less'} often than people agreed with each other")
        out.append(text + _sureness(interval, level, gap["tasks"]))
    for arm, row in block["by_model"].items():
        extra = row["judge_minus_people"]
        if extra is None:
            continue
        if abs(extra) <= _TOLERANCE:
            text = f"For {arm}, the judge said yes as often as people did"
        else:
            text = f"For {arm}, the judge said yes {_points(extra)} {'more' if extra > 0 else 'less'} often than people did"
        out.append(text + _sureness(row["interval"], level, row["tasks"]))
    return out


def _sureness(interval: Sequence[float] | None, level: float, tasks: int) -> str:
    """How sure a direction is. With few tasks the interval is far too narrow to say anything."""
    if interval is None or tasks < FEW_TASKS:
        return f". {_TOO_FEW}"
    if interval[0] == interval[1]:
        return ". Every task gave the same result, so there is no useful interval."
    text = f" ({_interval_text(interval, level)}). "
    if interval[0] > 0 or interval[1] < 0:
        return text + "That is more than chance would easily explain."
    return text + "The direction isn't settled: it could be chance."


def judge_check(
    marks: Sequence[PointMark],
    *,
    analysis_seed: int = 0,
    confidence_level: float = 0.95,
    resamples: int = 10_000,
) -> dict[str, Any]:
    """Compare the judge with single people, and people with each other, point by point.

    Each point counts once: its judge value is the share of its people who gave the judge's mark,
    and its people value is the share of its pairs of people who gave the same mark. A judge that
    marks like one more person therefore has an expected ``difference`` of zero. ``difference``
    uses only points that have the judge's mark and at least two people's. Intervals resample
    whole tasks (approximate). Kappa is Cohen's kappa for each pair of raters, averaged with the
    number of shared points as weight; pairs without a defined kappa are left out.

    ``must_pass`` repeats everything for the must-pass points alone, or is ``None`` without any.
    """
    _check_settings(analysis_seed, confidence_level, resamples)
    rows = _validated(marks)
    settings = {"analysis_seed": analysis_seed, "confidence_level": confidence_level, "resamples": resamples}
    everything = _agreement_block(rows, "all", settings)
    critical = [row for row in rows if row.must_pass]
    must_pass = _agreement_block(critical, "must_pass", settings) if critical else None
    if must_pass is not None:
        must_pass["warnings"] = _block_warnings(must_pass)
        must_pass["sentences"] = _check_sentences(must_pass, confidence_level)
    warnings = _block_warnings(everything)
    if resamples < MIN_RECOMMENDED_RESAMPLES:
        warnings.append(_few_resamples(resamples))
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": "judge_check",
        **everything,
        "must_pass": must_pass,
        "confidence_level": confidence_level,
        "interval_method": "percentile_bootstrap_over_tasks",
        "interval_validity": "approximate",
        "resamples": resamples,
        "analysis_seed": analysis_seed,
        "sentences": _check_sentences(everything, confidence_level),
        "warnings": warnings,
        "note": _CHECK_NOTE,
    }


def _few_resamples(resamples: int) -> dict[str, str]:
    return _warning("few_resamples", f"Only {resamples} bootstrap resamples; at least "
                    f"{MIN_RECOMMENDED_RESAMPLES} are recommended.")


# ---------------------------------------------------------------------------
# Correcting the solved rate
# ---------------------------------------------------------------------------


def _results(name: str, by_arm: Mapping[str, Mapping[str, float | None]]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for arm in sorted(by_arm):
        row: dict[str, float | None] = {}
        for task, value in by_arm[arm].items():
            if value is not None:
                value = float(value)
                if not 0.0 <= value <= 1.0:  # also refuses NaN
                    raise ValueError(f"{name}: the result of {arm!r} on task {task!r} must be from 0 to 1, or None")
            row[task] = value
        out[arm] = row
    return out


def _leader(arm_a: str, arm_b: str, difference: float) -> str | None:
    if abs(difference) <= _TOLERANCE:
        return None
    return arm_b if difference > 0 else arm_a


_Column = TypeVar("_Column", bound=Hashable)


def _resampled_rates(
    judge: Mapping[_Column, Sequence[float]], judge_marked: Mapping[_Column, Sequence[float]],
    gaps: Mapping[_Column, Sequence[float]], *, analysis_seed: int, resamples: int,
) -> dict[_Column, list[float]]:
    """Corrected rate of every arm, or of both its ends, in every resample. All share the drawn tasks.

    ``judge`` holds the unmarked tasks only. Marked and unmarked tasks are drawn separately, each
    group keeping its size, so a marked task brings its judge result and its correction together.
    """
    arms = list(gaps)
    marked, unmarked = len(gaps[arms[0]]), len(judge[arms[0]])
    total = marked + unmarked
    draw_marked = derive_stream(analysis_seed, "stratum:marked", "corrected_rates").random
    draw_unmarked = derive_stream(analysis_seed, "stratum:unmarked", "corrected_rates").random
    fsum = math.fsum
    out: dict[_Column, list[float]] = {arm: [] for arm in arms}
    columns = [
        (judge[arm].__getitem__, judge_marked[arm].__getitem__, gaps[arm].__getitem__, out[arm].append)
        for arm in arms
    ]
    for _ in range(resamples):
        rest = [int(draw_unmarked() * unmarked) for _ in range(unmarked)]
        picked = [int(draw_marked() * marked) for _ in range(marked)]
        for rest_value, marked_value, gap_value, keep in columns:
            judge_sum = fsum(map(rest_value, rest)) + fsum(map(marked_value, picked))
            keep(judge_sum / total + fsum(map(gap_value, picked)) / marked)
    return out


def _percentile_interval(draws: Sequence[float], confidence_level: float) -> list[float]:
    ordered = sorted(draws)
    tail = 100.0 * (1.0 - confidence_level) / 2.0
    return [compute_percentile(ordered, tail), compute_percentile(ordered, 100.0 - tail)]


def _spread(values: Sequence[float]) -> float:
    """The standard deviation of the resampled values, which is the standard error of the estimate."""
    middle = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((value - middle) ** 2 for value in values) / len(values))


def _tail_beyond_range(width: float, error: float, level: float) -> float:
    """What share of the resamples to cut off beyond each end of a range, to hold the true value at ``level``.

    The interval of Imbens and Manski (2004) for a value that is only known to lie in a range. The truth
    can't be at both ends at once. So with a wide range, 5% may be cut off at each end for a level of 95%, and
    with a range of no width 2.5%, as always. In between, ``c`` solves
    ``F(c + width / error) - F(-c) = level``, where F is the normal distribution and ``error`` the larger
    standard error of the two ends.
    """
    normal = NormalDist()
    if error <= 0:
        return 1.0 - level
    low, high = normal.inv_cdf(level), normal.inv_cdf((1.0 + level) / 2)
    for _ in range(60):
        c = (low + high) / 2
        if normal.cdf(c + width / error) - normal.cdf(-c) < level:
            low = c
        else:
            high = c
    return normal.cdf(-high)


def corrected_rates(
    judge_solved: Mapping[str, Mapping[str, float | None]],
    people_solved: Mapping[str, Mapping[str, float | None]],
    *,
    sampling: str,
    not_asked: Collection[str] = (),
    analysis_seed: int = 0,
    confidence_level: float = 0.95,
    resamples: int = 10_000,
) -> dict[str, Any]:
    """Correct each model's solved rate with people's marks on a random part of the tasks.

    ``judge_solved`` is ``{arm_id: {record_id: 0.0 | 1.0 | None}}`` for every task.
    ``people_solved`` has the same shape for the drawn tasks only, averaged over people. Put a
    drawn task in it even when people couldn't settle a model's answer to it, as ``None``: that answer
    is open. ``not_asked`` names the drawn tasks that say nothing about a model, because nobody got to
    them. They count as unmarked.
    ``sampling`` says how the tasks were drawn: anything but ``"simple_random_tasks"`` is refused,
    and so is a drawn task for which one model's answer is absent.

    Only tasks with a judge result for every model are used, so that all rates are about the same
    tasks. Values are never clipped, so a corrected rate can fall slightly below 0 or above 1.
    ``pairs`` gives B minus A, with arms in ID order.

    People may leave open the very answers that one model got wrong. So with open answers, every rate
    is worked out twice, with all of them solved and with none, and every difference with those of
    one model solved and those of the other not. ``corrected_range`` holds the two ends, and ``corrected_rate`` or
    ``corrected_difference`` is the middle of the range. ``interval`` goes beyond both ends, by as much as
    it takes to hold the true value at ``confidence_level`` (see :func:`_tail_beyond_range`). If the two ends put different models ahead,
    ``ahead_corrected`` and ``order_changed`` are ``None`` and ``open_answers_decide`` is true.
    ``without_open_tasks`` says what comes out when the tasks with open answers are left out.
    """
    _check_settings(analysis_seed, confidence_level, resamples)
    if sampling != SIMPLE_RANDOM_TASKS:
        raise ValueError(
            f"The correction is only valid when the marked tasks were drawn at random "
            f"(sampling={SIMPLE_RANDOM_TASKS!r}), not {sampling!r}. Tasks picked by hand, or because they "
            "looked wrong, would give a corrected rate that is wrong in a way nobody can see."
        )
    judge, people = _results("judge_solved", judge_solved), _results("people_solved", people_solved)
    if not judge:
        raise ValueError("judge_solved is empty")
    if set(judge) != set(people):
        raise ValueError(f"judge_solved and people_solved must have the same models; got {sorted(judge)} and "
                         f"{sorted(people)}. Every model's answer to a drawn task has to be marked.")
    arms = list(judge)
    drawn = sorted(set().union(*(people[arm] for arm in arms)))
    known = set().union(*(judge[arm] for arm in arms))
    for task in drawn:
        absent = [arm for arm in arms if task not in people[arm]]
        if absent:
            raise ValueError(f"Task {task!r} was marked for some models but not for {absent[0]!r}. Every model's "
                             "answer to a drawn task has to be marked (use None where people couldn't settle it).")
        if task not in known:
            raise ValueError(f"Marked task {task!r} isn't among the judge's tasks")

    judged = [t for t in sorted(known) if all(judge[arm].get(t) is not None for arm in arms)]
    usable = set(judged)
    marked = [t for t in drawn if t in usable and all(people[arm][t] is not None for arm in arms)]
    left_open = [t for t in drawn if t in usable and t not in not_asked and any(people[arm][t] is None for arm in arms)]
    corrects = {*marked, *left_open}
    unmarked = [t for t in judged if t not in corrects]

    def column(source: Mapping[str, Mapping[str, float | None]], arm: str, tasks: Sequence[str]) -> list[float]:
        row = source[arm]
        return [value for t in tasks if (value := row[t]) is not None]

    judge_rest = {arm: column(judge, arm, unmarked) for arm in arms}
    judge_marked = {arm: column(judge, arm, marked) for arm in arms}
    people_marked = {arm: column(people, arm, marked) for arm in arms}
    gaps = {arm: [h - j for h, j in zip(people_marked[arm], judge_marked[arm], strict=True)] for arm in arms}
    judge_open = {arm: column(judge, arm, left_open) for arm in arms}
    # The two ends for each model: every open answer not solved, and every one solved.
    ends = {
        (arm, end): gaps[arm] + [
            (float(end) if (h := people[arm][t]) is None else h) - j for t, j in zip(left_open, judge_open[arm], strict=True)
        ]
        for arm in arms for end in ((0, 1) if left_open else (0,))
    }
    top = 1 if left_open else 0

    plain = {arm: _mean(judge_rest[arm] + judge_marked[arm] + judge_open[arm]) for arm in arms}
    reason = "fewer_than_two_marked_tasks" if len(marked) < 2 else None
    corrected: dict[tuple[str, int], float] = {}
    draws: dict[tuple[str, int], list[float]] = {}
    if reason is None:
        for (arm, end), added in ends.items():
            whole = math.fsum(judge_rest[arm] + judge_marked[arm] + judge_open[arm])
            corrected[arm, end] = whole / len(judged) + math.fsum(added) / len(added)
        draws = _resampled_rates(
            {(arm, end): judge_rest[arm] for arm, end in ends},
            {(arm, end): judge_marked[arm] + judge_open[arm] for arm, end in ends},
            ends, analysis_seed=analysis_seed, resamples=resamples,
        )

    def interval(low: Sequence[float], high: Sequence[float], width: float) -> list[float]:
        if width <= _TOLERANCE:  # no open answer counts here, so the two ends are one
            return _percentile_interval(low, confidence_level)
        level = 1.0 - 2.0 * _tail_beyond_range(width, max(_spread(low), _spread(high)), confidence_level)
        return [_percentile_interval(low, level)[0], _percentile_interval(high, level)[1]]

    models = [{
        "arm_id": arm,
        "judge_rate": plain[arm],
        "judge_rate_marked": _mean(judge_marked[arm]),
        "people_rate_marked": _mean(people_marked[arm]),
        "correction": _mean(gaps[arm]) if reason is None else None,
        "corrected_rate": None if reason else (corrected[arm, 0] + corrected[arm, top]) / 2 if left_open else corrected[arm, 0],
        "corrected_range": [corrected[arm, 0], corrected[arm, top]] if left_open and not reason else None,
        "interval": None if reason else interval(
            draws[arm, 0], draws[arm, top], corrected[arm, top] - corrected[arm, 0]
        ),
        "open_answers": sum(people[arm][t] is None for t in left_open),
        "tasks_with_a_difference": sum(abs(gap) > _TOLERANCE for gap in gaps[arm]),
    } for arm in arms]

    pairs: list[dict[str, Any]] = []
    for a, b in combinations(arms, 2):
        judge_a, judge_b = plain[a], plain[b]
        plain_difference = judge_b - judge_a if judge_a is not None and judge_b is not None else None
        row: dict[str, Any] = {
            "a": a, "b": b, "judge_difference": plain_difference, "corrected_difference": None, "interval": None,
            "ahead_by_judge": None if plain_difference is None else _leader(a, b, plain_difference),
            "corrected_range": None, "ahead_corrected": None, "order_changed": None, "open_answers_decide": False,
            "without_open_tasks": None,
        }
        if reason is None:
            # The least that b can be ahead: its open answers not solved, and those of a solved.
            least, most = corrected[b, 0] - corrected[a, top], corrected[b, top] - corrected[a, 0]
            row["corrected_difference"] = (least + most) / 2 if left_open else least
            row["corrected_range"] = [least, most] if left_open else None
            row["interval"] = interval(
                [y - x for x, y in zip(draws[a, top], draws[b, 0], strict=True)],
                [y - x for x, y in zip(draws[a, 0], draws[b, top], strict=True)],
                most - least,
            )
            leaders = {_leader(a, b, least), _leader(a, b, most)}
            if len(leaders) == 1:
                row["ahead_corrected"] = leaders.pop()
                row["order_changed"] = row["ahead_corrected"] != row["ahead_by_judge"]
            else:
                row["open_answers_decide"] = True
        pairs.append(row)

    if left_open and reason is None:
        # What the settled tasks say on their own: whether people's marks speak against a result, or only can't confirm it.
        settled = corrected_rates(
            judge_solved, people_solved, sampling=sampling, not_asked={*not_asked, *left_open},
            analysis_seed=analysis_seed, confidence_level=confidence_level, resamples=resamples,
        )
        for row, alone in zip(pairs, settled["pairs"], strict=True):
            row["without_open_tasks"] = {name: alone[name] for name in ("corrected_difference", "interval", "order_changed")}

    left_out = {
        "tasks_without_a_judge_result": len(known) - len(judged),
        "no_judge_result": {arm: sum(judge[arm].get(t) is None for t in known) for arm in arms},
        "tasks_with_open_answers": len(left_open),
        "drawn_tasks_not_used": len(drawn) - len(corrects),
        "no_people_result": {arm: sum(people[arm][t] is None for t in drawn) for arm in arms},
    }
    warnings = _correction_warnings(models, left_out, total=len(judged), marked=len(marked), reason=reason)
    if resamples < MIN_RECOMMENDED_RESAMPLES:
        warnings.append(_few_resamples(resamples))
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": "corrected_rates",
        "sampling": sampling,
        "tasks": len(judged),
        "tasks_drawn": len(drawn),
        "tasks_marked": len(marked),
        "models": models,
        "pairs": pairs,
        "order_changed": any(row["order_changed"] for row in pairs) if reason is None else None,
        "unavailable_reason": reason,
        "left_out": left_out,
        "confidence_level": confidence_level,
        "interval_method": "percentile_bootstrap_over_tasks_marked_and_unmarked_apart",
        "interval_validity": "approximate",
        "resamples": resamples,
        "analysis_seed": analysis_seed,
        "sentences": _correction_sentences(models, pairs, confidence_level, reason, len(marked)),
        "warnings": warnings,
        "note": _CORRECTION_NOTE,
    }


def _correction_warnings(
    models: Sequence[Mapping[str, Any]], left_out: Mapping[str, Any], *, total: int, marked: int, reason: str | None,
) -> list[dict[str, str]]:
    warnings = []
    advised = recommended_marked_tasks(total)
    if marked < FEW_TASKS:
        warnings.append(_warning(
            "few_marked_tasks", f"Only {marked} task(s) with people's results. With fewer than {FEW_TASKS}, the intervals are "
            "far too narrow and can't show how sure a lead is."
            + (f" For {total} tasks, mark {advised}." if advised > marked else "")))
    elif marked < advised:
        warnings.append(_warning(
            "few_marked_tasks", f"{marked} tasks with people's results. For {total} tasks, {advised} are advised. With fewer, "
            "the intervals can be too narrow. Trust the difference between models more than each model's own rate, and "
            "read both as rough."))
    if left_out["tasks_without_a_judge_result"]:
        warnings.append(_warning(
            "tasks_without_a_judge_result", f"{left_out['tasks_without_a_judge_result']} task(s) have no judge result for "
            "at least one model and are left out. If those were harder or easier than the rest, every rate is off."))
    if left_out["drawn_tasks_not_used"]:
        warnings.append(_warning(
            "drawn_tasks_not_used", f"{left_out['drawn_tasks_not_used']} drawn task(s) aren't used for the correction, because "
            "nobody got to them or the judge has no result. If those are the hard ones, the correction is off."))
    if left_out["tasks_with_open_answers"]:
        counts = sorted(((m["open_answers"], m["arm_id"]) for m in models if m["open_answers"]), key=lambda row: -row[0])
        (most, first), *others = counts
        listed = [f"{most:,} {'answer' if most == 1 else 'answers'} of {first} open", *(f"{n:,} of {arm}" for n, arm in others)]
        text = " and ".join([", ".join(listed[:-1]), listed[-1]] if len(listed) > 1 else listed)
        warnings.append(_warning(
            "answers_left_open", f"People left {text}."
            + (" So the corrected rates are given as a range: with all of these answers solved, and with none."
               if reason is None else "")))
    if reason is not None:
        return warnings
    for model in models:
        arm, differing = model["arm_id"], model["tasks_with_a_difference"]
        if differing == 0:
            limit = 1 - 0.05 ** (1 / marked)
            warnings.append(_warning(
                "no_difference_seen", f"People and the judge gave {arm} the same result on every marked task. The interval "
                f"can't show the judge's mistakes then: it could still be wrong on up to about {_percent(limit)} of tasks."))
        elif differing < FEW_DISAGREEMENTS:
            warnings.append(_warning(
                "few_differences", f"People and the judge differ on only {differing} marked task(s) for {arm}, so its "
                "interval may be too narrow."))
        solved = model["people_rate_marked"] * marked
        # Below FEW_TASKS, the warning about too few marked tasks already says more than this one.
        if marked >= FEW_TASKS and min(solved, marked - solved) < FEW_OF_ONE_KIND - _TOLERANCE:
            kind = "solved" if solved < marked - solved else "not solved"
            warnings.append(_warning(
                "nearly_all_alike", f"By people's marks, fewer than {FEW_OF_ONE_KIND} marked tasks were {kind} for {arm}. "
                "The interval for its own rate can be too narrow. The difference between two models holds up better."))
        if not 0 <= model["corrected_rate"] <= 1 or model["interval"][0] < 0 or model["interval"][1] > 1:
            warnings.append(_warning(
                "outside_0_to_1", f"The corrected rate or interval of {arm} goes below 0% or above 100%. It is shown as it "
                "came out. Read it as 'close to that end'."))
    return warnings


def _corrected_text(model: Mapping[str, Any]) -> str:
    """A model's corrected rate, or both ends where answers were left open."""
    ends = model["corrected_range"]
    return " to ".join(map(_percent, ends)) if ends and model["open_answers"] else _percent(model["corrected_rate"])


def _correction_sentences(
    models: Sequence[Mapping[str, Any]], pairs: Sequence[Mapping[str, Any]], level: float, reason: str | None,
    marked: int,
) -> list[str]:
    if reason is not None:
        return ["The rates can't be corrected: fewer than two drawn tasks have results from both people and the judge."]
    out = []
    few = marked < FEW_TASKS
    for model in models:
        low, high = model["interval"]
        sure = f". {_TOO_FEW}" if few else f" ({100 * level:g}% interval {_percent(low)} to {_percent(high)})."
        out.append(f"{model['arm_id']}: {_percent(model['judge_rate'])} solved by the judge's marks, "
                   f"{_corrected_text(model)} after the correction{sure}")
    for pair in pairs:
        ahead, was = pair["ahead_corrected"], pair["ahead_by_judge"]
        ends = pair["corrected_range"]
        if pair["open_answers_decide"]:
            least, most = map(_signed, ends)
            sure = f". {_TOO_FEW}" if few else f" ({_interval_text(pair['interval'], level)})."
            out.append(f"After the correction, the answers that people left open decide whether {pair['a']} or {pair['b']} "
                       f"is ahead. {pair['b']} minus {pair['a']} is between {least} and {most} percentage points{sure}")
            continue
        if ahead is None:
            text = f"After the correction, neither {pair['a']} nor {pair['b']} is ahead"
        else:
            other = pair["a"] if ahead == pair["b"] else pair["b"]
            lead = _points(pair["corrected_difference"])
            if ends and ends[0] != ends[1]:
                lead = f"{100 * min(map(abs, ends)):.1f} to {_points(max(ends, key=abs))}"
            text = f"After the correction, {ahead} is {lead} ahead of {other}"
        # The sentence speaks about the model that is ahead, so its interval does too.
        interval = pair["interval"] if ahead != pair["a"] else [-pair["interval"][1], -pair["interval"][0]]
        out.append(text + _sureness(interval, level, marked))
        if pair["order_changed"]:
            before = f"{was} was ahead" if was is not None else "neither was ahead"
            if few:
                out.append(f"By the judge's marks alone, {before}. With so few marked tasks, that change could be chance.")
            else:
                out.append(f"The correction changes who is ahead: by the judge's marks alone, {before}.")
    return out
