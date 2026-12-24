"""Ranking several models with uncertainty (v0.5.0, issue #33).

Input: an ``n x k`` table of per-item scores (items aligned across all ``k`` models, complete
cases only). Output, per model:

* the mean score with a percentile bootstrap CI;
* a **rank interval** built from all ``k (k - 1) / 2`` pairwise paired tests with Holm
  correction: the best possible rank is ``1 + #models significantly better`` and the worst is
  ``k - #models significantly worse``. Because Holm controls the familywise error rate, all rank
  intervals hold together with probability of roughly ``1 - alpha`` (see the methodology note on
  directional errors);
* whether the model **can't be told apart from the top model** (not significantly different
  from the best observed model after Holm);
* a descriptive bootstrap share of resamples in which the model ranks first (``p_best``). This is
  not a probability that the model is truly best.

With ``baseline=...`` the result also carries a second, separate family: every other model is
compared with the baseline, and the ``k - 1`` p-values are Holm-corrected together. Each
comparison reports the signed challenger-minus-baseline difference, an unadjusted bootstrap CI
and a direction-aware verdict. The all-pairs rank intervals above are unchanged.

Ties in observed means share the average rank. Higher scores are better.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from openbench.stats.bootstrap import bootstrap_mean_ci, paired_bootstrap_ci
from openbench.stats.effects import binary_paired_counts
from openbench.stats.rng import derive_stream
from openbench.stats.tests import (
    adjust_p_values,
    mcnemar_exact,
    select_difference_test,
    sign_flip_test,
)

RANK_METHOD = "holm_pairwise_rank_intervals"
BASELINE_METHOD = "holm_baseline_comparisons"


def _average_ranks(values: Sequence[float], tol: float = 1e-12) -> list[float]:
    """Rank 1 = highest value; tied values (within ``tol``) share their average rank."""
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(values[order[j + 1]] - values[order[i]]) <= tol:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = avg
        i = j + 1
    return ranks


@dataclass(frozen=True)
class RankingResult:
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return self.payload


def pair_p_value(
    a: Sequence[float],
    b: Sequence[float],
    *,
    score_kind: str,
    repetitions: tuple[int, int],
    permutations: int,
    analysis_seed: int,
    metric: str,
    names: tuple[str, str],
) -> float | None:
    """The p-value that :func:`rank_models` gives two models with these scores (v0.6.0)."""
    kind = score_kind if score_kind in ("binary", "bounded_continuous") else "bounded_continuous"
    if select_difference_test(kind, *repetitions) == "mcnemar_exact":
        counts = binary_paired_counts(a, b)
        return mcnemar_exact(counts.b, counts.c).p_value
    return sign_flip_test(
        [y - x for x, y in zip(a, b, strict=True)], permutations=permutations, analysis_seed=analysis_seed,
        metric=metric, arm_a=names[0], arm_b=names[1],
    ).p_value


def rank_models(
    labels: Sequence[str],
    table: Sequence[Sequence[float]],
    *,
    score_kind: str = "bounded_continuous",
    repetitions: Sequence[int] | None = None,
    alpha: float = 0.05,
    confidence_level: float = 0.95,
    resamples: int = 10_000,
    permutations: int = 9_999,
    analysis_seed: int = 0,
    metric: str = "",
    baseline: str | None = None,
    higher_is_better: bool = True,
) -> RankingResult:
    """Rank ``k`` models from an ``n x k`` table of aligned per-item scores (rows = items)."""
    k = len(labels)
    if k < 2:
        raise ValueError("ranking needs at least two models")
    if len(set(labels)) != k:
        raise ValueError("model labels must be unique")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    rows = [list(map(float, r)) for r in table]
    if any(len(r) != k for r in rows):
        raise ValueError("every table row must have one score per model")
    if any(not math.isfinite(v) for r in rows for v in r):
        raise ValueError("scores must be finite")
    n = len(rows)
    reps = list(repetitions) if repetitions is not None else [1] * k
    if len(reps) != k:
        raise ValueError("repetitions must have one entry per model")
    if baseline is not None and baseline not in labels:
        raise ValueError(f"unknown baseline model: {baseline}")

    columns = [[r[j] for r in rows] for j in range(k)]
    means = [math.fsum(c) / n if n else float("nan") for c in columns]
    observed_ranks = _average_ranks(means) if n else [float("nan")] * k
    test_kind = score_kind if score_kind in ("binary", "bounded_continuous") else "bounded_continuous"

    # Pairwise tests (i < j by label order), Holm across the whole family.
    pair_index: list[tuple[int, int]] = [(i, j) for i in range(k) for j in range(i + 1, k)]
    tests: list[dict[str, Any]] = []
    raw_p: list[float] = []
    for i, j in pair_index:
        diffs = [r[j] - r[i] for r in rows]
        test_name = select_difference_test(test_kind, reps[i], reps[j])
        if test_name == "mcnemar_exact":
            counts = binary_paired_counts(columns[i], columns[j])
            result = mcnemar_exact(counts.b, counts.c)
        else:
            result = sign_flip_test(
                diffs, permutations=permutations, analysis_seed=analysis_seed, metric=f"rank|{metric}",
                arm_a=labels[i], arm_b=labels[j],
            )
        p = result.p_value if result.p_value is not None else 1.0
        raw_p.append(p)
        tests.append(
            {
                "model_a": labels[i],
                "model_b": labels[j],
                "mean_difference_b_minus_a": (math.fsum(diffs) / n) if n else None,
                "test": result.test,
                "p_value": result.p_value,
                "unavailable_reason": result.unavailable_reason,
            }
        )
    adjusted = adjust_p_values(raw_p, "holm") if raw_p else None
    better = [[False] * k for _ in range(k)]  # better[a][b]: a significantly better than b
    for idx, (i, j) in enumerate(pair_index):
        p_adj = adjusted.adjusted[idx] if adjusted else 1.0
        tests[idx]["adjusted_p_value"] = p_adj
        diff = tests[idx]["mean_difference_b_minus_a"] or 0.0
        significant = p_adj <= alpha and diff != 0.0  # same rule as `openbench analyze`
        tests[idx]["significant"] = significant
        if significant:
            if diff > 0:
                better[j][i] = True
            else:
                better[i][j] = True

    top = min(range(k), key=lambda t: (observed_ranks[t], t)) if n else 0

    # Descriptive bootstrap: share of item resamples in which each model ranks first.
    rng = derive_stream(analysis_seed, "rank", metric)
    first_counts = [0.0] * k
    boot = min(resamples, 2_000) if n else 0
    if boot:
        getrandbits = rng.getrandbits
        bit_len = n.bit_length()
        fsum = math.fsum
        for _ in range(boot):
            draw: list[int] = []
            append = draw.append
            for _ in range(n):
                r = getrandbits(bit_len)
                while r >= n:
                    r = getrandbits(bit_len)
                append(r)
            bmeans = [fsum([col[t] for t in draw]) / n for col in columns]
            best = max(bmeans)
            winners = [j for j in range(k) if abs(bmeans[j] - best) <= 1e-12]
            share = 1.0 / len(winners)
            for w in winners:
                first_counts[w] += share

    models: list[dict[str, Any]] = []
    for j in range(k):
        ci = bootstrap_mean_ci(columns[j], confidence_level=confidence_level, resamples=resamples,
                               analysis_seed=analysis_seed, metric=f"rank_mean|{metric}", arm_a=labels[j])
        n_better = sum(1 for t in range(k) if better[t][j])
        n_worse = sum(1 for t in range(k) if better[j][t])
        tied_with_top = j == top or not (better[top][j] or better[j][top])
        models.append(
            {
                "model": labels[j],
                "repetitions": reps[j],
                "mean": means[j] if n else None,
                "mean_confidence_interval": ci.to_dict(),
                "observed_rank": observed_ranks[j] if n else None,
                "rank_interval": [1 + n_better, k - n_worse],
                "significantly_better_than": sorted(labels[t] for t in range(k) if better[j][t]),
                "significantly_worse_than": sorted(labels[t] for t in range(k) if better[t][j]),
                "tied_with_top": tied_with_top,
                "p_best_bootstrap": (first_counts[j] / boot) if boot else None,
                "p_best_resamples": boot,
            }
        )
    models.sort(key=lambda m: (m["observed_rank"] if m["observed_rank"] is not None else math.inf, m["model"]))

    baseline_block: dict[str, Any] = {}
    if baseline is not None:
        base = labels.index(baseline)
        challengers = [j for j in range(k) if j != base]
        comparisons: list[dict[str, Any]] = []
        raw_baseline_p: list[float] = []
        for j in challengers:
            diffs = [r[j] - r[base] for r in rows]
            test_name = select_difference_test(test_kind, reps[base], reps[j])
            if test_name == "mcnemar_exact":
                counts = binary_paired_counts(columns[base], columns[j])
                result = mcnemar_exact(counts.b, counts.c)
            else:
                result = sign_flip_test(
                    diffs,
                    permutations=permutations,
                    analysis_seed=analysis_seed,
                    metric=f"rank_baseline|{metric}",
                    arm_a=labels[base],
                    arm_b=labels[j],
                )
            raw_baseline_p.append(result.p_value if result.p_value is not None else 1.0)
            ci = paired_bootstrap_ci(
                diffs,
                confidence_level=confidence_level,
                resamples=resamples,
                analysis_seed=analysis_seed,
                metric=f"rank_baseline|{metric}",
                arm_a=labels[base],
                arm_b=labels[j],
            )
            comparisons.append(
                {
                    "baseline": labels[base],
                    "challenger": labels[j],
                    "mean_difference_challenger_minus_baseline": (math.fsum(diffs) / n) if n else None,
                    "difference_confidence_interval": ci.to_dict(),
                    "difference_confidence_interval_adjusted_for_multiplicity": False,
                    "difference_confidence_interval_note": (
                        "Unadjusted (per comparison); the interval does not cover the "
                        f"{len(challengers)} comparisons jointly."
                    ),
                    "test": result.test,
                    "p_value": result.p_value,
                    "unavailable_reason": result.unavailable_reason,
                }
            )
        adjusted_baseline = adjust_p_values(raw_baseline_p, "holm")
        for idx, entry in enumerate(comparisons):
            p_adj = adjusted_baseline.adjusted[idx]
            diff = entry["mean_difference_challenger_minus_baseline"] or 0.0
            significant = p_adj <= alpha and diff != 0.0
            entry["adjusted_p_value"] = p_adj
            entry["significant"] = significant
            if not significant:
                entry["verdict"] = "not distinguishable"
            elif (diff > 0.0) == higher_is_better:
                entry["verdict"] = "better"
            else:
                entry["verdict"] = "worse"
        family = len(challengers)
        direction = "higher" if higher_is_better else "lower"
        baseline_block = {
            "baseline": labels[base],
            "baseline_comparisons": comparisons,
            "baseline_method": BASELINE_METHOD,
            "baseline_correction": "holm",
            "baseline_family_size": family,
            "metric_direction": f"{direction}_is_better",
            "baseline_interpretation": (
                "Differences are challenger minus baseline. Confidence intervals are unadjusted "
                f"(per comparison); verdicts use the Holm-adjusted p-value across the {family} "
                f"baseline comparison{'s' if family != 1 else ''} and the metric direction "
                f"({direction} is better)."
                + (
                    " With one challenger the Holm adjustment leaves the p-value unchanged."
                    if family == 1
                    else ""
                )
            ),
        }

    warnings: list[dict[str, str]] = []
    if n < 30:
        warnings.append({"code": "low_power_wide_intervals", "message": f"Only {n} aligned items; rank intervals will be wide."})
    others = [m["model"] for m in models if m["tied_with_top"] and m["model"] != labels[top]]
    if others:
        count = "1 model" if len(others) == 1 else f"{len(others)} models"
        warnings.append({"code": "no_clear_winner", "message": (
            f"{count} can't be told apart from the top model, {labels[top]}: {', '.join(others)}. "
            "That doesn't show that they are equally good."
        )})

    return RankingResult(
        {
            "method": RANK_METHOD,
            "metric": metric,
            "score_kind": score_kind,
            "items": n,
            "models_ranked": k,
            "alpha": alpha,
            "confidence_level": confidence_level,
            "resamples": resamples,
            "permutations": permutations,
            "analysis_seed": analysis_seed,
            "top_model": labels[top] if n else None,
            "models": models,
            "pairwise_tests": tests,
            "correction": "holm",
            **baseline_block,
            "warnings": warnings,
            "interpretation": (
                "Rank intervals come from all pairwise paired tests with Holm correction: best rank = 1 + number of "
                "models significantly better, worst rank = number of models minus the number significantly worse. "
                "'Not told apart from the top' means not significantly different from the best observed model, which "
                "doesn't show that the two are equally good. p_best_bootstrap "
                "is the share of item resamples in which the model scored highest; it describes stability, not the "
                "probability that the model is truly best."
            ),
        }
    )
