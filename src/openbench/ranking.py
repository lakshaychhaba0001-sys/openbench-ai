"""Rank stored runs, repeat groups or evaluation files (v0.5.0, issue #33).

Uses the same arms, item alignment and compatibility checks as ``openbench analyze``, then
hands an aligned ``items x models`` table to :func:`openbench.stats.ranking.rank_models`.
Never calls a model provider.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from openbench.exceptions import (
    BaselineSelectionError,
    ConfigurationError,
    IncompatibleComparisonError,
)
from openbench.gaps import names_with_ids, pair_gaps, warning, worst_p
from openbench.itemscores import (
    collect_item_scores,
    metric_higher_is_better,
    metric_score_kind,
    unsolved_score_of,
)
from openbench.paired import (
    ComparisonArm,
    check_compatibility,
    settings_differences,
    unusable_answers,
)
from openbench.provenance import provenance_block
from openbench.stats import adjust_p_values
from openbench.stats.ranking import pair_p_value, rank_models


def rank_arms(
    arms: Sequence[ComparisonArm],
    metric: str,
    *,
    alpha: float = 0.05,
    confidence_level: float = 0.95,
    resamples: int = 10_000,
    permutations: int = 9_999,
    analysis_seed: int = 0,
    selected_ids: Sequence[str] | None = None,
    allow_incompatible: bool = False,
    baseline: str | None = None,
) -> dict[str, Any]:
    arms = list(arms)
    if len(arms) < 2:
        raise ConfigurationError("Ranking needs at least two runs, repeat groups or evaluation files")
    ids = [a.arm_id for a in arms]
    if len(set(ids)) != len(ids):
        raise ConfigurationError(f"Arm IDs must be unique: {ids}")
    for arm in arms:
        if metric not in arm.evaluations[0].aggregate_results:
            raise ConfigurationError(f"Metric '{metric}' was not computed for '{arm.arm_id}'")

    baseline_arm: ComparisonArm | None = None
    if baseline is not None:
        matches = [a for a in arms if a.arm_id == baseline]
        if not matches:
            matches = [a for a in arms if a.label == baseline]
        if len(matches) != 1:
            available = ", ".join(ids)
            if len(matches) > 1:
                raise BaselineSelectionError(
                    f"Baseline '{baseline}' matches more than one arm "
                    f"({', '.join(a.arm_id for a in matches)}); use an arm ID. "
                    f"Available arms: {available}."
                )
            raise BaselineSelectionError(f"Unknown baseline '{baseline}'. Available arms: {available}.")
        baseline_arm = matches[0]

    observations = {a.arm_id: collect_item_scores(a.evaluations, metric) for a in arms}
    shared = set.intersection(*(set(o) for o in observations.values()))
    if selected_ids is not None:
        shared &= set(selected_ids)
    universe = sorted(shared)

    compat: list[dict[str, Any]] = []
    hard = []
    base = baseline_arm if baseline_arm is not None else arms[0]
    for other in arms:
        if other is base:
            continue
        report = check_compatibility(base, other, [metric], universe)
        compat.append({"baseline": base.arm_id, "challenger": other.arm_id, **report.to_dict()})
        if not report.compatible:
            hard.append(f"{base.arm_id} vs {other.arm_id}:\n{report.describe()}")
    if hard and not allow_incompatible:
        raise IncompatibleComparisonError("Inputs are incompatible for ranking:\n" + "\n".join(hard), report=None)

    unsolved = unsolved_score_of(metric)
    table: list[list[float]] = []
    left_out: list[str] = []
    for rid in universe:
        row = []
        for arm in arms:
            obs = observations[arm.arm_id].get(rid)
            row.append(obs.score(unsolved) if obs is not None else None)
        if any(v is None for v in row):
            left_out.append(rid)
            continue
        table.append([float(v) for v in row])

    kind = metric_score_kind(metric)
    higher_is_better = metric_higher_is_better(metric) if baseline_arm is not None else True
    result = rank_models(
        ids,
        table,
        score_kind=kind,
        repetitions=[a.repetitions for a in arms],
        alpha=alpha,
        confidence_level=confidence_level,
        resamples=resamples,
        permutations=permutations,
        analysis_seed=analysis_seed,
        metric=metric,
        baseline=baseline_arm.arm_id if baseline_arm is not None else None,
        higher_is_better=higher_is_better,
    ).to_dict()
    for entry in result["models"]:
        arm = next(a for a in arms if a.arm_id == entry["model"])
        entry["model_identity"] = arm.model_identity
        entry["source"] = arm.source
        entry["is_mock_provider"] = arm.is_mock
    result["warnings"] += _gap_warnings(
        result, arms, observations, universe, left_out, kind=kind, permutations=permutations, analysis_seed=analysis_seed
    )
    result["warnings"] += [
        {"code": code, "message": f"{arm.arm_id}: {text}", "model": arm.arm_id}
        for arm in arms for code, text in unusable_answers(arm, counts=unsolved is not None)
    ]
    # What the scores themselves rest on. The report in words shows nothing of the compatibility (v0.6.1).
    shown = {
        (w["code"], w["message"]): w["details"].get("arm") for pair in compat for w in pair["warnings"]
        if w["code"] in ("numbers_easy_to_misread", "refusals_stored_as_missing", "empty_answers_asked_again", "halves_stored_as_answers")
    }
    result["warnings"] += [{"code": code, "message": message, "model": arm_id} for (code, message), arm_id in shown.items()]
    refused_answers = "left_out" if unsolved is None else "not_solved"
    parameters = {
        "metric": metric, "alpha": alpha, "confidence_level": confidence_level, "resamples": resamples,
        "permutations": permutations, "missing_policy": "complete_case",
        "refused_answers": refused_answers,
    }
    if baseline_arm is not None:
        parameters["baseline"] = baseline_arm.arm_id
    settings = settings_differences(arms)
    return {
        "schema_version": "0.5.0",
        "analysis": "model_ranking",
        "analysis_mode": "exploratory" if hard else "inferential",
        "banner": ("EXPLORATORY: some inputs failed hard compatibility checks; treat this ranking as descriptive." if hard else None),
        "arms": [a.summary() for a in arms],
        **({"settings_differences": settings} if settings else {}),
        "items_shared": len(universe),
        "items_excluded_incomplete": len(left_out),
        "refused_answers": refused_answers,  # v0.6.1: reports without it left them out
        "compatibility": compat,
        **result,
        "provenance": provenance_block(
            parameters=parameters,
            inputs=[{"arm": a.arm_id, "input_sha256": list(a.input_sha256)} for a in arms],
            analysis_seed=analysis_seed,
        ),
    }


def _gap_warnings(
    result: dict[str, Any],
    arms: Sequence[ComparisonArm],
    observations: dict[str, Any],
    universe: Sequence[str],
    left_out: Sequence[str],
    *,
    kind: str,
    permutations: int,
    analysis_seed: int,
) -> list[dict[str, Any]]:
    """One warning for each pair whose difference may not hold with the results that are missing."""
    from openbench.verdict import _never_answered

    metric, alpha = result["metric"], result["alpha"]
    higher = metric_higher_is_better(metric)
    never_answered = _never_answered(arms)
    by_id = {a.arm_id: a for a in arms}
    warned: dict[tuple[str, ...], dict[str, Any]] = {}
    families = [
        (result["pairwise_tests"], ("model_a", "model_b"), "mean_difference_b_minus_a", "rank"),
        (result.get("baseline_comparisons") or [], ("baseline", "challenger"),
         "mean_difference_challenger_minus_baseline", "rank_baseline"),
    ]
    for tests, sides, difference, seed in families:
        if not any(t["significant"] for t in tests):
            continue
        worst, turned = [], []
        gaps = [
            pair_gaps(
                t[sides[0]], t[sides[1]], observations, universe, score_kind=kind, higher_is_better=higher,
                never_answered=never_answered, left_out=set(left_out),
            )
            for t in tests
        ]
        winners = [t[sides[1]] if (t[difference] or 0.0) > 0 else t[sides[0]] for t in tests]
        if not any(t["significant"] and g.any for t, g in zip(tests, gaps, strict=True)):
            continue
        for t, g, winner in zip(tests, gaps, winners, strict=True):
            p = t["p_value"] if t["p_value"] is not None else 1.0
            turns = False
            if g.any:
                def again(of_a: list[float], of_b: list[float], _: tuple[str, ...], g: Any = g, seed: str = seed) -> float | None:
                    return pair_p_value(
                        of_a, of_b, score_kind=kind, repetitions=(by_id[g.a].repetitions, by_id[g.b].repetitions),
                        permutations=permutations, analysis_seed=analysis_seed, metric=f"{seed}|{metric}", names=(g.a, g.b),
                    )

                filled, turns = worst_p(g, winner, again)
                p = max(p, filled)
            worst.append(p)
            turned.append(turns)
        for t, g, winner, turns, p in zip(tests, gaps, winners, turned, adjust_p_values(worst, "holm").adjusted, strict=True):
            pair = tuple(sorted((g.a, g.b)))
            if t["significant"] and g.any and p > alpha and pair not in warned:
                warned[pair] = warning(
                    g, winner=winner, turns=turns, names=names_with_ids(arms), score_kind=kind, higher_is_better=higher,
                    verdict_can=kind == "binary" and higher and all(a.run_records for a in arms), name_pair=True,
                )
    return list(warned.values())
