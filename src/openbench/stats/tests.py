"""Difference tests and multiplicity corrections (plan sections 1.4, 1.6, 1.7, 1.11).

* Exact McNemar test for binary metrics with one repetition per arm.
* Paired sign-flip permutation test for bounded-continuous metrics and per-item means.
* Holm, Benjamini-Hochberg and no correction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from openbench.stats._validation import finite_floats, require_int
from openbench.stats.bootstrap import _cluster_totals, cluster_warnings
from openbench.stats.results import AdjustedPValues, StatWarning, TestResult
from openbench.stats.rng import derive_stream

#: Provisional limit (U4) on the number of non-zero differences for exact enumeration.
DEFAULT_EXACT_PERMUTATION_MAX = 20
#: Default number of Monte Carlo sign vectors; alpha * (P + 1) is an integer for
#: alpha in {0.01, 0.05, 0.10}.
DEFAULT_PERMUTATIONS = 9_999

SIGN_FLIP_VALIDITY = {
    "sharp_exchangeability_null": "exact",
    "mean_difference_null": "approximate",
}
SIGN_FLIP_DESCRIPTION = (
    "Sign-flip permutation test (exact under the hypothesis that the two models are "
    "interchangeable on every item; approximate as a test of zero mean difference)."
)
MCNEMAR_DESCRIPTION = (
    "Exact McNemar test (exact binomial test on the discordant pairs; two-sided p-value "
    "by doubling the smaller tail)."
)
SCORE_KINDS = ("binary", "bounded_continuous", "unknown")


def select_difference_test(
    score_kind: str,
    repetitions_a: int = 1,
    repetitions_b: int = 1,
) -> str | None:
    """Return the difference test for a metric kind: ``"mcnemar_exact"``,
    ``"sign_flip"`` or ``None`` (unsupported; CI only)."""
    if score_kind not in SCORE_KINDS:
        raise ValueError(f"score_kind must be one of {SCORE_KINDS}")
    require_int("repetitions_a", repetitions_a, minimum=1)
    require_int("repetitions_b", repetitions_b, minimum=1)
    if score_kind == "binary":
        if repetitions_a == 1 and repetitions_b == 1:
            return "mcnemar_exact"
        return "sign_flip"
    if score_kind == "bounded_continuous":
        return "sign_flip"
    return None


def _sample_size_warnings(n: int) -> list[StatWarning]:
    warnings: list[StatWarning] = []
    if n < 10:
        warnings.append(StatWarning("very_small_sample", f"Only {n} items were analysed."))
    elif n < 30:
        warnings.append(
            StatWarning(
                "low_power_wide_intervals",
                f"Only {n} items were analysed; power is low and intervals are wide.",
            )
        )
    return warnings


def _binary_sign_probabilities(wins: int, losses: int) -> tuple[float, float, float]:
    """Two-sided, greater and less tails for independent fair signs on unit differences."""
    n = wins + losses
    patterns = 1 << n
    # Count sign patterns in the smaller inclusive Binomial(n, 1/2) tail.
    ways = small_tail = 1
    for i in range(1, min(wins, losses) + 1):
        ways = ways * (n - i + 1) // i
        small_tail += ways
    # Both inclusive tails count the patterns at the observed statistic.
    large_tail = patterns - small_tail + ways
    greater, less = (small_tail, large_tail) if wins >= losses else (large_tail, small_tail)
    return min(patterns, 2 * small_tail) / patterns, greater / patterns, less / patterns


def mcnemar_exact(b: int, c: int) -> TestResult:
    """Exact McNemar test.

    ``b`` = #(A wrong, B right) and ``c`` = #(A right, B wrong). Two-sided
    p = min(1, 2 * P(X <= min(b, c))) with X ~ Binomial(b + c, 1/2), computed in exact
    rational arithmetic.
    """
    require_int("b", b, minimum=0)
    require_int("c", c, minimum=0)
    m = b + c
    warnings: list[StatWarning] = []
    details = {"b": b, "c": c, "discordant_pairs": m}
    if m == 0:
        warnings.append(
            StatWarning("no_discordant_pairs", "No discordant pairs; p-value set to 1.0.")
        )
        return TestResult(
            test="mcnemar_exact",
            p_value=1.0,
            sample_count=m,
            statistic=0.0,
            statistic_name="b - c",
            details=details,
            description=MCNEMAR_DESCRIPTION,
            warnings=tuple(warnings),
        )
    if m < 10:
        warnings.append(
            StatWarning("few_discordant_pairs", f"Only {m} discordant pairs (b + c < 10).")
        )
    p, _, _ = _binary_sign_probabilities(b, c)
    return TestResult(
        test="mcnemar_exact",
        p_value=p,
        sample_count=m,
        statistic=float(b - c),
        statistic_name="b - c",
        details=details,
        description=MCNEMAR_DESCRIPTION,
        warnings=tuple(warnings),
    )


def studentized_mean(differences: Sequence[float]) -> float | None:
    """t = mean / (sd / sqrt(n)); ``None`` when n < 2, +/-inf when the SD is zero.

    Non-finite inputs raise ``ValueError``.
    """
    differences = finite_floats("differences", differences)
    n = len(differences)
    if n < 2:
        return None
    mean = math.fsum(differences) / n
    var = math.fsum((d - mean) ** 2 for d in differences) / (n - 1)
    if var <= 0.0:
        if mean == 0.0:
            return 0.0
        return math.copysign(math.inf, mean)
    return mean / math.sqrt(var / n)


def _build_chunk_tables(ints: Sequence[int], width: int) -> list[tuple[int, ...]]:
    """Precompute signed-sum lookup tables for ``width``-bit chunks of ``ints``."""
    tables: list[tuple[int, ...]] = []
    for start in range(0, len(ints), width):
        chunk = ints[start : start + width]
        tbl = [sum(chunk)]
        for value in chunk:
            double = 2 * value
            tbl.extend([entry - double for entry in tbl])
        tables.append(tuple(tbl))
    return tables


def _monte_carlo_sign_flip(
    ints: Sequence[int],
    permutations: int,
    getrandbits: Any,
    abs_obs: int,
    ge_thresh: int,
    le_thresh: int,
) -> tuple[int, int, int]:
    """Count sign-flip tail exceedances using bit-chunk lookup tables.

    Produces the exact same counts as iterating item-by-item over ``getrandbits(len(ints))``.
    """
    k = len(ints)
    count_two = count_ge = count_le = 0
    if k >= 40 and permutations >= 500:
        width = 10
    elif k >= 16 and permutations >= 64:
        width = 8
    else:
        indexed = list(enumerate(ints))
        for _ in range(permutations):
            bits = getrandbits(k)
            total_s = 0
            for j, value in indexed:
                total_s += -value if (bits >> j) & 1 else value
            if abs(total_s) >= abs_obs:
                count_two += 1
            if total_s >= ge_thresh:
                count_ge += 1
            if total_s <= le_thresh:
                count_le += 1
        return count_two, count_ge, count_le

    tables = _build_chunk_tables(ints, width)
    mask = (1 << width) - 1
    for _ in range(permutations):
        bits = getrandbits(k)
        total_s = 0
        for tbl in tables:
            total_s += tbl[bits & mask]
            bits >>= width
        if abs(total_s) >= abs_obs:
            count_two += 1
        if total_s >= ge_thresh:
            count_ge += 1
        if total_s <= le_thresh:
            count_le += 1
    return count_two, count_ge, count_le


def sign_flip_test(
    differences: Sequence[float],
    *,
    clusters: Sequence[str | int] | None = None,
    exact_singleton_binary: bool = False,
    exact_max: int = DEFAULT_EXACT_PERMUTATION_MAX,
    permutations: int = DEFAULT_PERMUTATIONS,
    analysis_seed: int = 0,
    metric: str = "",
    arm_a: str = "",
    arm_b: str = "",
) -> TestResult:
    """Two-sided paired sign-flip permutation test of no difference.

    ``differences`` must already be aligned and sorted by item ID. Sign vectors are
    compared through the sum of signed differences, which orders them exactly as the
    studentized t statistic does (sum of squares is invariant under sign flips), so the
    p-value is identical for both statistics. ``details`` also carries the one-sided
    p-values (``p_greater``, ``p_less``). With ``clusters``, every item in a cluster
    shares one sign. All sign patterns have the same item count, so ranking signed
    cluster sums tests the item-weighted mean even when cluster sizes differ. For binary
    pairs in singleton clusters, ``exact_singleton_binary`` counts sign patterns from
    their binomial distribution when enumeration would exceed ``exact_max``.
    """
    data = finite_floats("differences", differences)
    require_int("exact_max", exact_max, minimum=0)
    require_int("permutations", permutations, minimum=1)
    require_int("analysis_seed", analysis_seed)
    item_count = len(data)
    details: dict[str, object] = {}
    base = {
        "test": "sign_flip",
        "sample_count": item_count,
        "statistic_name": "studentized_mean_difference",
        "validity": dict(SIGN_FLIP_VALIDITY),
        "description": SIGN_FLIP_DESCRIPTION,
    }
    if clusters is None:
        warnings = _sample_size_warnings(item_count) if item_count >= 2 else []
        unit = "paired differences"
    else:
        blocks = _cluster_totals(data, clusters)
        item_mean = math.fsum(data) / item_count if item_count else None
        if len(blocks) < item_count:
            data = [total for total, _ in blocks]
        warnings = cluster_warnings(len(blocks))
        unit = "cluster sums"
        details.update(cluster_count=len(blocks), mean_difference=item_mean)
        base.update(test="cluster_sign_flip", statistic_name="item_weighted_mean_difference",
                    description="Paired sign-flip test of the item-weighted mean difference. "
                    "Exact when the two models are exchangeable for each whole cluster independently; "
                    "approximate as a test of zero mean difference.")
    n = len(data)
    if n < 2:
        return TestResult(
            p_value=None,
            unavailable_reason="insufficient_items" if clusters is None else "insufficient_clusters",
            details=details,
            warnings=tuple(warnings),
            **base,
        )
    scale = max(1.0, max(abs(d) for d in data))
    tau = 1e-12 * scale
    nonzero = [d for d in data if abs(d) > tau]
    k = len(nonzero)
    if 0 < k < 10:
        # Power depends on the k non-zero differences, not on n (audit finding F-004).
        warnings.append(
            StatWarning(
                "few_nonzero_differences",
                f"Only {k} of {n} {unit} are non-zero; the smallest attainable "
                f"two-sided p-value is {2 / 2**k:.6g}.",
            )
        )
    if clusters is None:
        statistic = studentized_mean(data)
        details.update(mean_difference=math.fsum(data) / n, nonzero_differences=k)
        if statistic is not None and not math.isfinite(statistic):
            details["statistic_note"] = "zero variance; studentized statistic is infinite"
    else:
        statistic = item_mean
        details["nonzero_clusters"] = k
    details["zero_tolerance"] = tau
    if (exact_singleton_binary and clusters is not None and n == item_count and k > exact_max
            and all(d in (-1.0, 0.0, 1.0) for d in data)):
        wins = data.count(1.0)
        p, greater, less = _binary_sign_probabilities(wins, k - wins)
        details.update(p_greater=greater, p_less=less,
                       minimum_attainable_p_two_sided=math.ldexp(1.0, 1 - k))
        return TestResult(
            p_value=p,
            statistic=statistic,
            permutation_distribution="exact_binomial",
            details=details,
            warnings=tuple(warnings),
            **base,
        )
    if 0 < k <= exact_max:
        details["minimum_attainable_p_two_sided"] = 2 / 2**k
    elif k > exact_max:
        details["minimum_attainable_p_two_sided"] = 1 / (permutations + 1)
    if k == 0:
        warnings.append(
            StatWarning("all_differences_zero", f"All {unit} are zero; p = 1.0.")
        )
        details.update({"p_greater": 1.0, "p_less": 1.0})
        return TestResult(
            p_value=1.0,
            statistic=0.0 if clusters is None else statistic,
            permutation_distribution="exact_enumeration",
            permutations=1,
            details=details,
            warnings=tuple(warnings),
            **base,
        )
    # Exact integer arithmetic: every float is a dyadic rational, so scaling by a common
    # power of two makes all signed sums exact (no drift over 2^k Gray-code steps).
    ratios = [d.as_integer_ratio() for d in nonzero]
    denominator = max(den for _, den in ratios)
    denom_bits = denominator.bit_length() - 1
    ints = [num << (denom_bits - den.bit_length() + 1) for num, den in ratios]
    s_obs = sum(ints)
    tau_s = int(Fraction(1e-12 * max(1.0, math.fsum(abs(d) for d in nonzero))) * denominator)
    abs_obs = abs(s_obs) - tau_s
    ge_thresh = s_obs - tau_s
    le_thresh = s_obs + tau_s
    if k <= exact_max:
        # Gray-code enumeration of all 2^k sign patterns of the non-zero differences.
        signs = [1] * k
        current = s_obs
        count_two = 1
        count_ge = 1
        count_le = 1
        total = 1 << k
        for i in range(1, total):
            j = (i & -i).bit_length() - 1
            current -= 2 * signs[j] * ints[j]
            signs[j] = -signs[j]
            if abs(current) >= abs_obs:
                count_two += 1
            if current >= ge_thresh:
                count_ge += 1
            if current <= le_thresh:
                count_le += 1
        details.update(
            {
                "p_greater": count_ge / total,
                "p_less": count_le / total,
                "sign_patterns": total,
            }
        )
        return TestResult(
            p_value=count_two / total,
            statistic=statistic,
            permutation_distribution="exact_enumeration",
            permutations=total,
            details=details,
            warnings=tuple(warnings),
            **base,
        )
    # Singleton clusters are independent items; preserve the item-level random stream.
    purpose = "permutation" if n == item_count else "cluster_permutation"
    rng = derive_stream(analysis_seed, purpose, metric, arm_a, arm_b)
    count_two, count_ge, count_le = _monte_carlo_sign_flip(
        ints, permutations, rng.getrandbits, abs_obs, ge_thresh, le_thresh
    )
    p = (1 + count_two) / (permutations + 1)
    details.update(
        {
            "p_greater": (1 + count_ge) / (permutations + 1),
            "p_less": (1 + count_le) / (permutations + 1),
        }
    )
    return TestResult(
        p_value=p,
        statistic=statistic,
        permutation_distribution="monte_carlo",
        permutations=permutations,
        monte_carlo_se=math.sqrt(p * (1 - p) / permutations),
        details=details,
        warnings=tuple(warnings),
        **base,
    )


def adjust_p_values(p_values: Sequence[float], method: str = "holm") -> AdjustedPValues:
    """Adjust a family of p-values: ``"holm"`` (default), ``"bh"`` or ``"none"``."""
    raw = [float(p) for p in p_values]
    for p in raw:
        if not 0.0 <= p <= 1.0 or math.isnan(p):
            raise ValueError("p-values must lie in [0, 1]")
    k = len(raw)
    warnings: list[StatWarning] = []
    if method == "none":
        warnings.append(
            StatWarning("no_multiplicity_correction", "p-values are not adjusted.")
        )
        return AdjustedPValues("none", tuple(raw), tuple(raw), k, tuple(warnings))
    order = sorted(range(k), key=lambda i: (raw[i], i))
    adjusted = [0.0] * k
    if method == "holm":
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (k - rank) * raw[i]))
            adjusted[i] = running
    elif method == "bh":
        warnings.append(
            StatWarning(
                "controls_fdr_not_fwer",
                "Benjamini-Hochberg controls the false discovery rate, not the "
                "familywise error rate.",
            )
        )
        running = 1.0
        for rank in range(k - 1, -1, -1):
            i = order[rank]
            running = min(running, min(1.0, k * raw[i] / (rank + 1)))
            adjusted[i] = running
    else:
        raise ValueError("method must be 'holm', 'bh' or 'none'")
    return AdjustedPValues(method, tuple(raw), tuple(adjusted), k, tuple(warnings))
