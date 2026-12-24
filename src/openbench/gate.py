"""Is a candidate worse than the baseline? One answer for each candidate (v0.6.0).

``openbench suite check`` uses this to stop a build when a model got worse. It asks a narrower
question than :mod:`openbench.verdict`: not which model is best, only whether a candidate lost
against the one model that is in use now. Each candidate gets two one-sided tests:

* **Worse?** The exact paired (McNemar) test, one-sided: among the tasks that exactly one of the two
  solved, did the baseline win more than luck explains? It is exact when the two models are
  interchangeable on every task they disagree on.
* **No worse by the gap or more?** One side of the exact tie test of the verdict: can a loss as large
  as the gap be ruled out? It is exact (conservative) when tasks are independent draws from a larger set of similar tasks and the
  gap was chosen beforehand. It covers up to 500 tasks. Above that, only a candidate that is better
  than the baseline, by the paired test the other way round, can pass.

Each question has its own family of p-values, Holm-adjusted over all candidates. A candidate that
isn't worse by the gap or more passes (``no_worse``), even if a real loss smaller than the gap was
found. Otherwise it is worse if the first test says so, and otherwise the result isn't settled. "No
loss found" alone never passes.

These are one-sided questions, so they settle more often than the verdict, which asks both ways and
about every pair of models. :func:`ask_both_ways` says where the verdict of the same run isn't as sure,
and the text then says it too.

A task without a result can't change the answer. "Better" and "no worse" are tested as if every such
task had gone against the candidate, as far as the marks that are there allow it, and "worse" as if
every one had gone for it (:func:`openbench.verdict.pair_counts`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import NormalDist
from typing import Any

from openbench.exceptions import ConfigurationError
from openbench.stats import BINARY_EXACT_MAX_N, adjust_p_values, binary_exact_p_lower
from openbench.stats.equivalence import NonMonotoneRejectionRegionError
from openbench.stats.tests import _binary_sign_probabilities
from openbench.verdict import (
    _ROUGH_TOLERANCE,
    TIED,
    _check_number,
    _loser,
    _points,
    _round_up,
    pair_counts,
)
from openbench.verdict import BETTER as _VERDICT_BETTER

SCHEMA_VERSION = "0.6.0"

BETTER = "better"
NO_WORSE = "no_worse"
WORSE = "worse"
NOT_SETTLED = "not_settled"
#: Results that let a candidate through.
PASSING = (BETTER, NO_WORSE)


def compare_with_baseline(
    outcomes: Mapping[str, Mapping[str, float | None]], *, baseline: str, gap: float, alpha: float = 0.05
) -> list[dict[str, Any]]:
    """Compare every model with ``baseline``, from ``{model: {task_id: 1.0 | 0.0 | None}}``.

    ``None`` is a task without a result. ``gap`` is the smallest loss in the solved rate that matters
    (0.1 is 10 percentage points), chosen before looking at results. A model with no task at all may be passed
    as ``{}``: it is never settled, and still counts as one of the candidates in the adjustment.

    Returns one row for each candidate, in the given order. ``p_worse`` and ``p_no_worse`` are
    Holm-adjusted, so they can be compared with ``alpha``. ``p_no_worse`` is ``None`` when the test
    can't be run. It can be up to 0.001 too high before the adjustment, but only where that doesn't
    change the result.
    """
    _check_number("gap", gap, 1.0)
    _check_number("alpha", alpha, 0.5)
    if baseline not in outcomes:
        raise ConfigurationError(f"The baseline '{baseline}' has no results")
    candidates = [model for model in outcomes if model != baseline]
    if not candidates:
        raise ConfigurationError("There is no candidate to compare with the baseline")
    tasks = sorted(set().union(*(outcomes[model] for model in outcomes)))
    if any(value not in (None, 0.0, 1.0) for row in outcomes.values() for value in row.values()):
        raise ConfigurationError("An outcome must be 1 (solved), 0 (not solved) or None (no result)")

    rows: list[dict[str, Any]] = []
    for model in candidates:
        pairs = [(outcomes[baseline].get(t), outcomes[model].get(t)) for t in tasks]
        marked = [(b, c) for b, c in pairs if b is not None and c is not None]
        counts = pair_counts(
            {t: b for t, (b, _) in zip(tasks, pairs, strict=True)},
            {t: c for t, (_, c) in zip(tasks, pairs, strict=True)},
        )
        rows.append({
            "model": model,
            "tasks": len(marked),
            "solved": sum(c == 1.0 for _, c in marked),
            "baseline_solved": sum(b == 1.0 for b, _ in marked),
            "only_baseline": counts.only_a[0],
            "only_candidate": counts.only_b[0],
            "without_result": counts.open_tasks,
            # If every open task went against the candidate, or against the baseline.
            "only_baseline_most": counts.only_a[1],
            "only_candidate_most": counts.only_b[1],
        })
    # "Better" and "no worse" have to hold in the worst case for the candidate, "worse" in the best one.
    p_better = _holm([_binary_sign_probabilities(r["only_candidate"], r["only_baseline_most"])[1] for r in rows])
    p_worse = _holm([_binary_sign_probabilities(r["only_candidate_most"], r["only_baseline"])[2] for r in rows])
    p_no_worse = [_p_no_worse(r["only_baseline_most"], r["only_candidate"], _asked(r), gap, alpha, len(rows)) for r in rows]
    adjusted = _holm([1.0 if p is None else p for p in p_no_worse])
    could_pass = [False] * len(rows)
    if any(r["without_result"] for r in rows) and any(p <= alpha for p in p_worse):
        # A small loss that is real passes when a loss of the gap is ruled out. If the open tasks could
        # still do that, it isn't called worse.
        best = [_p_no_worse(r["only_baseline"], r["only_candidate_most"], _asked(r), gap, alpha, len(rows)) for r in rows]
        could_pass = [p <= alpha for p in _holm([1.0 if p is None else p for p in best])]
    for row, better, worse, raw, no_worse, open_to_pass in zip(
        rows, p_better, p_worse, p_no_worse, adjusted, could_pass, strict=True
    ):
        row["p_worse"], row["p_no_worse"] = worse, None if raw is None else no_worse
        if not row["tasks"]:
            row["result"] = NOT_SETTLED  # nothing was seen side by side, so nothing is said
        elif better <= alpha:
            row["result"] = BETTER
        elif raw is not None and no_worse <= alpha:
            row["result"] = NO_WORSE
        elif worse <= alpha and not open_to_pass:
            row["result"] = WORSE
        else:
            row["result"] = NOT_SETTLED
        row["more_tasks"] = _more_tasks(row, len(rows), gap, alpha) if row["result"] == NOT_SETTLED else None
    return rows


def speaks_of_luck(row: Mapping[str, Any], alpha: float) -> bool:
    """Whether the text about this row says that a difference is more than luck would explain."""
    return row["result"] in (BETTER, WORSE) or (row["result"] == NO_WORSE and row["p_worse"] <= alpha)


def ask_both_ways(
    rows: Sequence[dict[str, Any]], pairs: Sequence[Mapping[str, Any]], *, baseline: str, alpha: float
) -> None:
    """Note on each row of :func:`compare_with_baseline` what the verdict of the same results says about it.

    ``pairs`` are those of :func:`openbench.verdict.decide`, with the models' names as in ``rows``.
    ``verdict_result`` is its result for the two. ``holds_both_ways`` says whether the verdict finds the
    same difference to be more than luck. It is ``None`` where the check speaks of no such difference.
    """
    found = {frozenset((p["a"], p["b"])): p for p in pairs}
    for row in rows:
        pair = found.get(frozenset((baseline, row["model"])))
        row["verdict_result"] = pair["result"] if pair else None
        row["holds_both_ways"] = None
        if speaks_of_luck(row, alpha):
            behind = baseline if row["result"] == BETTER else row["model"]
            row["holds_both_ways"] = (
                pair is not None and _loser(pair) == behind and pair["p_difference_worst"] <= alpha
                and pair["result"] in (_VERDICT_BETTER, TIED)
            )


def _holm(p_values: list[float]) -> tuple[float, ...]:
    return adjust_p_values(p_values, "holm").adjusted


def _asked(row: Mapping[str, Any]) -> int:
    return int(row["tasks"] + row["without_result"])


def _p_no_worse(lost: int, won: int, n: int, gap: float, alpha: float, candidates: int = 1) -> float | None:
    """The p-value for a loss of ``gap`` or more, or ``None`` when the test can't be run.

    ``lost`` and ``won`` are the tasks that only the baseline and only the candidate solved, of ``n``.

    Digits that can't change the decision aren't worked out, because that can take long. Holm's method
    only asks how many p-values are at or below ``alpha / 1``, ``alpha / 2`` and so on. The first pass
    gives an upper bound at most ``_ROUGH_TOLERANCE`` above the exact value, so it is enough unless one
    of those levels lies in between.
    """
    if not 1 <= n <= BINARY_EXACT_MAX_N:
        return None
    try:
        rough = binary_exact_p_lower(won, lost, n, -gap, tolerance=_ROUGH_TOLERANCE).p_value
        if any(rough - _ROUGH_TOLERANCE <= alpha / k < rough for k in range(1, candidates + 1)):
            return binary_exact_p_lower(won, lost, n, -gap).p_value
        return rough
    except NonMonotoneRejectionRegionError:
        return None


def _more_tasks(row: Mapping[str, Any], candidates: int, gap: float, alpha: float) -> int | None:
    """Roughly how many more tasks would let a model pass that does as well as the baseline.

    A normal approximation for 80% power. ``None`` when that takes more tasks than the test covers,
    or when there should be enough already.
    """
    n = row["tasks"]
    share = max((row["only_baseline"] + row["only_candidate"] + 1) / (n + 2), gap)
    z = NormalDist().inv_cdf(1.0 - alpha / candidates) + NormalDist().inv_cdf(0.8)
    needed = math.ceil(z * z * share / (gap * gap))
    if needed <= n:
        return None
    about = _round_up(needed - n)
    return about if n + about <= BINARY_EXACT_MAX_N else None


# ---------------------------------------------------------------------------
# The words
# ---------------------------------------------------------------------------


def _luck(row: Mapping[str, Any], question: str) -> str:
    """How sure a difference is: on its own, or only as the answer to this one question."""
    if row.get("holds_both_ways"):
        return "That is more than luck would explain."
    says = "tied" if row.get("verdict_result") == TIED else "not settled yet"
    return (
        f"On this one question, whether {question}, that is more than luck would explain. The full report asks which "
        f"of the two is better, which takes more, so it can still say '{says}'."
    )


def describe_row(row: Mapping[str, Any], *, name: str, baseline: str, gap: float, alpha: float) -> str:
    """One paragraph about one candidate. Says no more than its two tests support."""
    counts = (
        f"It solved {row['solved']} of {row['tasks']} tasks and {baseline} {row['baseline_solved']}. "
        f"{baseline} alone solved {row['only_baseline']}, {name} alone {row['only_candidate']}."
    )
    points = _points(gap)
    if row["result"] == BETTER:
        text = f"{name} is better than {baseline}. {counts} {_luck(row, f'{name} is better')}"
    elif row["result"] == NO_WORSE:
        text = f"{name} isn't worse than {baseline} by {points} or more. {counts} A loss that large can be ruled out."
        if speaks_of_luck(row, alpha):
            text += f" It is behind by a smaller amount. {_luck(row, f'{name} is worse')}"
    elif row["result"] == WORSE:
        text = f"{name} is worse than {baseline}. {counts} {_luck(row, f'{name} is worse')}"
        if (row["only_baseline"] - row["only_candidate"]) / row["tasks"] < gap - 1e-9:
            text += f" The loss seen here is smaller than {points}, but a loss that large can't be ruled out."
    elif not row["tasks"]:
        text = f"{name} can't be compared with {baseline}: no task has a result for both."
    else:
        text = (
            f"{name} isn't settled. {counts} That isn't enough to call it worse, or to rule out a loss of {points}."
        )
        if row["more_tasks"] and not row["without_result"]:
            text += f" Roughly {row['more_tasks']:,} more tasks would probably settle it for a model that does equally well."
        elif row["tasks"] > BINARY_EXACT_MAX_N:
            text += f" With more than {BINARY_EXACT_MAX_N} tasks, that can't be ruled out here."
    if row["without_result"]:
        number = row["without_result"]
        text += (
            f" {number} {'task has' if number == 1 else 'tasks have'} no result for one of the two. "
            f"{'It is' if number == 1 else 'They are'} left out of these counts and can't help {name} to pass."
        )
    return text


def what_it_rests_on(rows: list[dict[str, Any]], *, gap: float, alpha: float) -> list[str]:
    """What the two answers mean here, for people who have to trust the result."""
    several = f" The tests are adjusted for {len(rows)} candidates (Holm)." if len(rows) > 1 else ""
    points, share = _points(gap), f"{100 * alpha:g}%"
    return [
        "\"Worse\" means: on the tasks that only one of the two solved, the baseline won more often than luck "
        "explains (one-sided exact paired test). \"Better\" is the same question the other way round. A model that "
        f"does equally well is called worse at most {share} of the time, and better at most {share} of the time.",
        f"\"Isn't worse by {points} or more\" means: a loss that large can be ruled out (one-sided exact test). A "
        f"model that is worse by {points} passes at most {share} of the time. A smaller loss can pass, and finding "
        f"no loss isn't enough.{several}",
        "This is about these tasks and how they were marked. Other tasks can come out differently.",
    ]
