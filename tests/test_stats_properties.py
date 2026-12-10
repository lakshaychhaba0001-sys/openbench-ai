"""Property-based tests for ``openbench.stats`` invariants (#74)."""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openbench import __version__
from openbench.evaluator import EvaluationResult, ItemEvaluationResult
from openbench.metrics.base import AggregateMetricResult, MetricResult
from openbench.paired import ComparisonArm, ComparisonPolicy, PairedComparisonEngine
from openbench.stats import (
    adjust_p_values,
    bootstrap_mean_ci,
    mcnemar_exact,
    paired_bootstrap_ci,
    paired_effects,
    sign_flip_test,
)
from openbench.stats.bernstein import tost_empirical_bernstein
from openbench.stats.power import mcnemar_power
from openbench.stats.ranking import rank_models

settings.register_profile(
    "openbench_ci",
    max_examples=50,
    derandomize=True,
    deadline=None,
    database=None,
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "openbench_ci"))

BOUNDED_FLOAT = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False)
UNIT_FLOAT = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
FINITE_FLOAT = st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False)


def _evaluation_result(model_name: str, scores: list[tuple[str, float]]) -> EvaluationResult:
    now = datetime.now(timezone.utc).isoformat()
    items = [
        ItemEvaluationResult(
            id=rid,
            category="reasoning",
            difficulty="medium",
            prompt=f"Q {rid}",
            expected_answer="1",
            model_response="1",
            status="evaluated",
            metrics={
                "keyword_coverage": MetricResult(
                    metric_name="keyword_coverage",
                    score=score,
                    passed=score >= 0.5,
                )
            },
        )
        for rid, score in scores
    ]
    mean_score = sum(s for _, s in scores) / len(scores)
    passed = sum(1 for _, s in scores if s >= 0.5)
    return EvaluationResult(
        project_version=__version__,
        evaluation_timestamp=now,
        dataset_summary={
            "name": "prop_ds",
            "source_path": "memory://prop_ds",
            "total_records": len(items),
            "checksum": "prop_checksum_v1",
        },
        model_name=model_name,
        model_version="1.0",
        model_provider="mock",
        config={"metrics": ["keyword_coverage"]},
        metrics_used=[{"name": "keyword_coverage", "version": "1.0"}],
        aggregate_results={
            "keyword_coverage": AggregateMetricResult(
                metric_name="keyword_coverage",
                metric_version="1.0",
                score=mean_score,
                total_items=len(items),
                evaluated_items=len(items),
                passed_items=passed,
            )
        },
        individual_results=items,
        missing_response_ids=[],
        unknown_response_ids=[],
        warnings=[],
        limitations=[],
        evaluation_id=f"eval_{model_name}",
    )


@given(
    values=st.lists(FINITE_FLOAT, min_size=2, max_size=25),
    c_low=st.floats(min_value=0.5, max_value=0.85, allow_nan=False, allow_infinity=False),
    c_high=st.floats(min_value=0.86, max_value=0.999, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bootstrap_ci_determinism_and_nesting(
    values: list[float], c_low: float, c_high: float, seed: int
) -> None:
    ci_a = bootstrap_mean_ci(values, confidence_level=c_low, resamples=120, analysis_seed=seed)
    ci_b = bootstrap_mean_ci(values, confidence_level=c_low, resamples=120, analysis_seed=seed)
    assert ci_a == ci_b
    assert paired_bootstrap_ci(values, confidence_level=c_low, resamples=120, analysis_seed=seed) == ci_a

    ci_wide = bootstrap_mean_ci(values, confidence_level=c_high, resamples=120, analysis_seed=seed)
    assert ci_a.lower is not None and ci_a.upper is not None
    assert ci_wide.lower is not None and ci_wide.upper is not None
    assert ci_a.standard_error is not None and ci_a.standard_error >= 0.0
    assert min(values) - 1e-12 <= ci_a.lower <= ci_a.upper <= max(values) + 1e-12
    assert ci_wide.lower <= ci_a.lower + 1e-12
    assert ci_a.upper <= ci_wide.upper + 1e-12


@given(
    data_and_perm=st.lists(BOUNDED_FLOAT, min_size=2, max_size=10).flatmap(
        lambda xs: st.tuples(st.just(xs), st.permutations(xs))
    ),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_exact_sign_flip_order_invariant_and_arm_swap_symmetric(
    data_and_perm: tuple[list[float], list[float]], seed: int
) -> None:
    diffs, shuffled = data_and_perm
    res = sign_flip_test(diffs, exact_max=12, permutations=99, analysis_seed=seed)
    res_same = sign_flip_test(diffs, exact_max=12, permutations=99, analysis_seed=seed)
    assert res == res_same

    res_perm = sign_flip_test(shuffled, exact_max=12, permutations=99, analysis_seed=seed)
    assert res_perm.p_value == res.p_value
    assert res_perm.details["p_greater"] == res.details["p_greater"]
    assert res_perm.details["p_less"] == res.details["p_less"]

    negated = [-d for d in diffs]
    res_neg = sign_flip_test(negated, exact_max=12, permutations=99, analysis_seed=seed)
    assert res_neg.p_value == res.p_value
    assert res_neg.details["p_greater"] == res.details["p_less"]
    assert res_neg.details["p_less"] == res.details["p_greater"]
    if res.statistic is not None and res_neg.statistic is not None:
        if abs(res.statistic) == float("inf"):
            assert res_neg.statistic == -res.statistic
        else:
            assert res_neg.statistic == pytest.approx(-res.statistic, rel=1e-12, abs=1e-12)


@given(
    diffs=st.lists(BOUNDED_FLOAT, min_size=16, max_size=50),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_monte_carlo_sign_flip_seed_deterministic_and_bounded(
    diffs: list[float], seed: int
) -> None:
    r1 = sign_flip_test(diffs, exact_max=10, permutations=199, analysis_seed=seed, metric="m", arm_a="a", arm_b="b")
    r2 = sign_flip_test(diffs, exact_max=10, permutations=199, analysis_seed=seed, metric="m", arm_a="a", arm_b="b")
    assert r1 == r2
    assert r1.p_value is not None
    assert 0.0 < r1.p_value <= 1.0
    assert 0.0 < float(r1.details["p_greater"]) <= 1.0  # type: ignore[arg-type]
    assert 0.0 < float(r1.details["p_less"]) <= 1.0  # type: ignore[arg-type]


@given(
    b=st.integers(min_value=0, max_value=200),
    c=st.integers(min_value=0, max_value=200),
)
def test_mcnemar_exact_symmetric_under_arm_swap(b: int, c: int) -> None:
    r1 = mcnemar_exact(b, c)
    r2 = mcnemar_exact(c, b)
    assert r1.p_value == r2.p_value
    assert r1.p_value is not None and 0.0 <= r1.p_value <= 1.0
    assert r1.statistic == -(r2.statistic or 0.0)
    if b == c:
        assert r1.p_value == 1.0


@given(
    items_and_perm=st.lists(
        st.tuples(UNIT_FLOAT, UNIT_FLOAT), min_size=2, max_size=10
    ).flatmap(
        lambda pairs: st.tuples(
            st.just(pairs),
            st.permutations(list(range(len(pairs)))),
        )
    ),
)
def test_paired_engine_order_invariant_and_arm_swap_symmetric(
    items_and_perm: tuple[list[tuple[float, float]], list[int]],
) -> None:
    pairs, order = items_and_perm
    scores_a = [(f"item_{i:02d}", a) for i, (a, _) in enumerate(pairs)]
    scores_b = [(f"item_{i:02d}", b) for i, (_, b) in enumerate(pairs)]
    shuf_a = [scores_a[i] for i in order]
    shuf_b = [scores_b[i] for i in reversed(order)]

    policy = ComparisonPolicy(
        resamples=100,
        permutations=99,
        exact_permutation_max=12,
        analysis_seed=7,
    )
    engine = PairedComparisonEngine()
    res_orig = engine.compare(
        [
            ComparisonArm("a", "a", [_evaluation_result("m_a", scores_a)]),
            ComparisonArm("b", "b", [_evaluation_result("m_b", scores_b)]),
        ],
        metrics=["keyword_coverage"],
        policy=policy,
    ).to_dict()
    res_shuf = engine.compare(
        [
            ComparisonArm("a", "a", [_evaluation_result("m_a", shuf_a)]),
            ComparisonArm("b", "b", [_evaluation_result("m_b", shuf_b)]),
        ],
        metrics=["keyword_coverage"],
        policy=policy,
    ).to_dict()

    c_orig = res_orig["comparisons"][0]
    c_shuf = res_shuf["comparisons"][0]
    assert c_shuf["point_estimate"] == pytest.approx(c_orig["point_estimate"], abs=1e-12)
    assert c_shuf["p_value"] == c_orig["p_value"]
    assert c_shuf["confidence_interval"] == c_orig["confidence_interval"]
    assert c_shuf["wins_losses_ties"] == c_orig["wins_losses_ties"]

    policy_swap = ComparisonPolicy(
        resamples=100,
        permutations=99,
        exact_permutation_max=12,
        analysis_seed=7,
        baseline="b",
    )
    res_swap = engine.compare(
        [
            ComparisonArm("b", "b", [_evaluation_result("m_b", scores_b)]),
            ComparisonArm("a", "a", [_evaluation_result("m_a", scores_a)]),
        ],
        metrics=["keyword_coverage"],
        policy=policy_swap,
    ).to_dict()
    c_swap = res_swap["comparisons"][0]
    assert c_swap["point_estimate"] == pytest.approx(-c_orig["point_estimate"], abs=1e-12)
    assert c_swap["p_value"] == c_orig["p_value"]
    assert c_swap["wins_losses_ties"]["challenger_better"] == c_orig["wins_losses_ties"]["baseline_better"]
    assert c_swap["wins_losses_ties"]["baseline_better"] == c_orig["wins_losses_ties"]["challenger_better"]
    assert c_swap["wins_losses_ties"]["ties"] == c_orig["wins_losses_ties"]["ties"]


@given(
    k_models=st.integers(min_value=2, max_value=5),
    data=st.data(),
    binary=st.booleans(),
    seed=st.integers(min_value=0, max_value=1_000),
)
def test_rank_models_intervals_contain_observed_rank_and_match_pairwise(
    k_models: int, data: st.DataObject, binary: bool, seed: int
) -> None:
    cell = st.sampled_from([0.0, 1.0]) if binary else UNIT_FLOAT
    rows = data.draw(
        st.lists(
            st.lists(cell, min_size=k_models, max_size=k_models),
            min_size=2,
            max_size=12,
        )
    )
    labels = [f"m{i}" for i in range(k_models)]
    out = rank_models(
        labels,
        rows,
        score_kind="binary" if binary else "bounded_continuous",
        resamples=100,
        permutations=99,
        analysis_seed=seed,
    ).to_dict()

    models = out["models"]
    by_name = {m["model"]: m for m in models}
    top_model = out["top_model"]

    assert sum(m["p_best_bootstrap"] for m in models) == pytest.approx(1.0, abs=1e-9)

    for m in models:
        lo, hi = m["rank_interval"]
        obs = m["observed_rank"]
        assert 1 <= lo <= obs <= hi <= k_models
        assert lo == 1 + len(m["significantly_worse_than"])
        assert hi == k_models - len(m["significantly_better_than"])
        for other in m["significantly_better_than"]:
            assert m["model"] in by_name[other]["significantly_worse_than"]
        for other in m["significantly_worse_than"]:
            assert m["model"] in by_name[other]["significantly_better_than"]
        expected_tied = (
            m["model"] == top_model
            or (
                top_model not in m["significantly_worse_than"]
                and top_model not in m["significantly_better_than"]
            )
        )
        assert m["tied_with_top"] is expected_tied

    for t in out["pairwise_tests"]:
        a, b = t["model_a"], t["model_b"]
        if t["significant"]:
            diff = t["mean_difference_b_minus_a"]
            if diff > 0:
                assert a in by_name[b]["significantly_better_than"]
                assert b in by_name[a]["significantly_worse_than"]
            else:
                assert b in by_name[a]["significantly_better_than"]
                assert a in by_name[b]["significantly_worse_than"]
        else:
            assert a not in by_name[b]["significantly_better_than"]
            assert b not in by_name[a]["significantly_better_than"]


@given(
    diffs=st.lists(BOUNDED_FLOAT, min_size=2, max_size=60),
    margin=st.floats(min_value=1e-3, max_value=1.0, allow_nan=False, allow_infinity=False),
    alpha=st.floats(min_value=0.005, max_value=0.49, allow_nan=False, allow_infinity=False),
)
def test_tost_empirical_bernstein_never_established_outside_margin(
    diffs: list[float], margin: float, alpha: float
) -> None:
    res = tost_empirical_bernstein(diffs, margin, alpha=alpha)
    assert res.estimate is not None
    assert res.p_lower is not None and res.p_upper is not None and res.p_tost is not None
    assert 0.0 <= res.p_lower <= 1.0
    assert 0.0 <= res.p_upper <= 1.0
    assert res.p_tost == max(res.p_lower, res.p_upper)
    assert res.interval is not None
    assert res.interval.lower <= res.estimate + 1e-12
    assert res.estimate <= res.interval.upper + 1e-12

    if abs(res.estimate) >= margin:
        assert res.result_unadjusted == "not_established"

    neg = tost_empirical_bernstein([-d for d in diffs], margin, alpha=alpha)
    assert neg.p_lower == pytest.approx(res.p_upper, abs=1e-12)
    assert neg.p_upper == pytest.approx(res.p_lower, abs=1e-12)
    assert neg.p_tost == pytest.approx(res.p_tost, abs=1e-12)
    assert neg.result_unadjusted == res.result_unadjusted


@given(
    n=st.one_of(st.integers(min_value=1, max_value=300), st.integers(min_value=3001, max_value=5000)),
    psi=st.floats(min_value=0.02, max_value=0.98, allow_nan=False, allow_infinity=False),
    frac_lo=st.floats(min_value=0.0, max_value=0.45, allow_nan=False, allow_infinity=False),
    frac_hi=st.floats(min_value=0.55, max_value=1.0, allow_nan=False, allow_infinity=False),
    alpha=st.floats(min_value=0.005, max_value=0.25, allow_nan=False, allow_infinity=False),
)
def test_mcnemar_power_bounds_and_monotone_in_difference(
    n: int, psi: float, frac_lo: float, frac_hi: float, alpha: float
) -> None:
    d_lo = psi * frac_lo
    d_hi = psi * frac_hi
    p01_lo, p10_lo = (psi + d_lo) / 2.0, (psi - d_lo) / 2.0
    p01_hi, p10_hi = (psi + d_hi) / 2.0, (psi - d_hi) / 2.0

    pwr_lo = mcnemar_power(n, p01_lo, p10_lo, alpha=alpha)
    pwr_hi = mcnemar_power(n, p01_hi, p10_hi, alpha=alpha)
    pwr_sym = mcnemar_power(n, p10_hi, p01_hi, alpha=alpha)

    assert 0.0 <= pwr_lo <= 1.0
    assert 0.0 <= pwr_hi <= 1.0
    assert pwr_lo <= pwr_hi + 1e-12
    assert pwr_sym == pytest.approx(pwr_hi, abs=1e-12)


@given(pvals=st.lists(UNIT_FLOAT, min_size=1, max_size=25))
def test_adjust_p_values_bounds_monotonicity_and_bh_le_holm(pvals: list[float]) -> None:
    holm = adjust_p_values(pvals, "holm")
    bh = adjust_p_values(pvals, "bh")
    none = adjust_p_values(pvals, "none")

    assert list(none.adjusted) == [float(p) for p in pvals]
    for raw, h, b in zip(pvals, holm.adjusted, bh.adjusted, strict=True):
        assert raw - 1e-12 <= h <= 1.0
        assert raw - 1e-12 <= b <= 1.0
        assert b <= h + 1e-12

    for i in range(len(pvals)):
        for j in range(len(pvals)):
            if pvals[i] <= pvals[j]:
                assert holm.adjusted[i] <= holm.adjusted[j] + 1e-12
                assert bh.adjusted[i] <= bh.adjusted[j] + 1e-12


@given(
    diffs_and_perm=st.lists(BOUNDED_FLOAT, min_size=1, max_size=20).flatmap(
        lambda xs: st.tuples(st.just(xs), st.permutations(xs))
    )
)
def test_paired_effects_order_invariant_and_negation_symmetry(
    diffs_and_perm: tuple[list[float], list[float]],
) -> None:
    diffs, shuffled = diffs_and_perm
    e1 = paired_effects(diffs)
    e2 = paired_effects(shuffled)
    assert e2.wins == e1.wins and e2.losses == e1.losses and e2.ties == e1.ties
    assert e2.mean_difference == pytest.approx(e1.mean_difference, abs=1e-12)
    assert e2.probability_of_superiority == pytest.approx(e1.probability_of_superiority, abs=1e-12)

    en = paired_effects([-d for d in diffs])
    assert en.wins == e1.losses and en.losses == e1.wins and en.ties == e1.ties
    assert en.mean_difference == pytest.approx(-(e1.mean_difference or 0.0), abs=1e-12)


@given(
    diffs_clusters=st.lists(
        st.tuples(BOUNDED_FLOAT, st.integers(min_value=0, max_value=4)),
        min_size=2,
        max_size=12,
    ).flatmap(
        lambda pairs: st.tuples(
            st.just(pairs),
            st.permutations(list(range(len(pairs)))),
        )
    ),
    seed=st.integers(min_value=0, max_value=1_000),
)
def test_clustered_sign_flip_order_invariant_and_singleton_compatible(
    diffs_clusters: tuple[list[tuple[float, int]], list[int]],
    seed: int,
) -> None:
    pairs, order = diffs_clusters
    diffs = [d for d, _ in pairs]
    clusters = [c for _, c in pairs]

    # Unique cluster IDs must preserve the exact item-level p-values and CI bounds.
    unique = list(range(len(diffs)))
    c_sf = sign_flip_test(diffs, clusters=unique, exact_max=12, permutations=99, analysis_seed=seed)
    i_sf = sign_flip_test(diffs, exact_max=12, permutations=99, analysis_seed=seed)
    assert c_sf.p_value == i_sf.p_value
    assert c_sf.details.get("p_greater") == i_sf.details.get("p_greater")
    assert c_sf.details.get("p_less") == i_sf.details.get("p_less")
    assert c_sf.statistic == pytest.approx(sum(diffs) / len(diffs), abs=1e-12)

    c_ci = bootstrap_mean_ci(diffs, clusters=unique, resamples=80, analysis_seed=seed)
    i_ci = bootstrap_mean_ci(diffs, resamples=80, analysis_seed=seed)
    assert (c_ci.estimate, c_ci.lower, c_ci.upper, c_ci.standard_error) == (
        i_ci.estimate, i_ci.lower, i_ci.upper, i_ci.standard_error
    )

    shuf_diffs = [diffs[i] for i in order]
    shuf_clusters = [clusters[i] for i in order]
    r1 = sign_flip_test(diffs, clusters=clusters, exact_max=12, permutations=99, analysis_seed=seed)
    r2 = sign_flip_test(shuf_diffs, clusters=shuf_clusters, exact_max=12, permutations=99, analysis_seed=seed)
    assert r2.p_value == r1.p_value
    assert r2.details.get("p_greater") == r1.details.get("p_greater")
    assert r2.details.get("p_less") == r1.details.get("p_less")
