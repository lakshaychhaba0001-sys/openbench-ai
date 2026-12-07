"""Paired percentile bootstrap confidence intervals (plan section 1.5)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from openbench.performance import compute_percentile
from openbench.stats._numeric import stdev as exact_stdev
from openbench.stats._validation import finite_floats, require_int
from openbench.stats.results import ConfidenceInterval, StatWarning
from openbench.stats.rng import derive_stream

DEFAULT_RESAMPLES = 10_000
MIN_RECOMMENDED_RESAMPLES = 1_000
METHOD = "paired_percentile_bootstrap"


def _cluster_totals(
    values: Sequence[float], clusters: Sequence[str | int],
) -> list[tuple[float, int]]:
    """Return each cluster's sum and size, ordered by label for reproducible sampling."""
    if isinstance(clusters, (str, bytes)) or len(clusters) != len(values):
        raise ValueError("clusters must have one label per value")
    groups: dict[str | int, list[float]] = {}
    for label, value in zip(clusters, values, strict=True):
        if isinstance(label, bool) or not isinstance(label, (int, str)) or (
            isinstance(label, str) and not label.strip()
        ):
            raise ValueError("cluster labels must be non-empty strings or integers")
        groups.setdefault(label, []).append(value)
    # Integers and strings have distinct identities (e.g. 1 and "1").
    ordered = sorted(groups, key=lambda label: (isinstance(label, str), label))
    return [(math.fsum(groups[label]), len(groups[label])) for label in ordered]


def cluster_warnings(count: int) -> list[StatWarning]:
    """Warn when group-level inference relies on fewer than 20 independent clusters."""
    if count < 20:
        return [StatWarning("few_clusters", f"Only {count} independent clusters; "
                            "inference can be unstable with fewer than 20.")]
    return []


def _validate(values: Sequence[float], confidence_level: float, resamples: int) -> list[float]:
    if not 0.5 <= confidence_level <= 0.999:
        raise ValueError("confidence_level must be within [0.5, 0.999]")
    require_int("resamples", resamples, minimum=1)
    return finite_floats("values", values)


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    confidence_level: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    analysis_seed: int = 0,
    metric: str = "",
    arm_a: str = "",
    arm_b: str = "",
    strata: Sequence[str] | None = None,
    clusters: Sequence[str | int] | None = None,
) -> ConfidenceInterval:
    """Percentile bootstrap CI for the mean of ``values``.

    ``values`` are per-item values (one model) or paired differences y_B - y_A, already
    aligned, filtered and sorted by item ID by the caller. With ``strata``, resampling is
    done within each stratum, keeping each stratum's size, using one stream per stratum
    (purpose ``stratum:<label>``). With ``clusters``, draw whole clusters with replacement
    and divide the sampled sum by the number of items in that draw.
    """
    data = _validate(values, confidence_level, resamples)
    require_int("analysis_seed", analysis_seed)
    n = len(data)
    # Validate strata before any early return (audit finding F-003).
    labels = None if strata is None else [str(label) for label in strata]
    if labels is not None and len(labels) != n:
        raise ValueError("strata must have one label per value")
    if clusters is not None and strata is not None:
        raise ValueError("strata and clusters cannot be combined")
    blocks = None if clusters is None else _cluster_totals(data, clusters)
    warnings: list[StatWarning] = []
    if blocks is not None:
        warnings.extend(cluster_warnings(len(blocks)))
    if resamples < MIN_RECOMMENDED_RESAMPLES:
        warnings.append(
            StatWarning(
                "few_resamples",
                f"Only {resamples} bootstrap resamples; at least "
                f"{MIN_RECOMMENDED_RESAMPLES} are recommended.",
            )
        )
    common = {
        "confidence_level": confidence_level,
        "method": METHOD if blocks is None else "cluster_percentile_bootstrap",
        "resamples": resamples,
        "sample_count": n,
        "analysis_seed": analysis_seed,
        "stratified": strata is not None,
    }
    estimate = math.fsum(data) / n if n else None
    if n < 2 or (blocks is not None and len(blocks) < 2):
        return ConfidenceInterval(
            estimate=estimate,
            lower=None,
            upper=None,
            standard_error=None,
            unavailable_reason="insufficient_items" if blocks is None else "insufficient_clusters",
            warnings=tuple(warnings),
            **common,
        )
    if all(v == data[0] for v in data):
        warnings.append(
            StatWarning(
                "degenerate_zero_variance",
                "All values are equal; the interval is a single point.",
            )
        )
        return ConfidenceInterval(
            estimate=estimate,
            lower=data[0],
            upper=data[0],
            standard_error=0.0,
            warnings=tuple(warnings),
            **common,
        )

    means: list[float] = []
    # One cluster per item is the item bootstrap, including its seeded draw order.
    if blocks is not None and len(blocks) < n:
        rng = derive_stream(analysis_seed, "cluster_bootstrap", metric, arm_a, arm_b)
        for _ in range(resamples):
            draw = [rng.choice(blocks) for _ in blocks]
            means.append(math.fsum(total for total, _ in draw) / sum(size for _, size in draw))
    elif labels is None:
        rng = derive_stream(analysis_seed, "bootstrap", metric, arm_a, arm_b)
        getrandbits = rng.getrandbits
        bit_len = n.bit_length()
        fsum = math.fsum
        for _ in range(resamples):
            sample = []
            append = sample.append
            for _ in range(n):
                r = getrandbits(bit_len)
                while r >= n:
                    r = getrandbits(bit_len)
                append(data[r])
            means.append(fsum(sample) / n)
    else:
        groups: dict[str, list[float]] = {}
        for label, value in zip(labels, data, strict=True):
            groups.setdefault(label, []).append(value)
        streams = {
            label: derive_stream(analysis_seed, f"stratum:{label}", metric, arm_a, arm_b)
            for label in groups
        }
        ordered = sorted(groups)
        for _ in range(resamples):
            parts: list[float] = []
            for label in ordered:
                group = groups[label]
                size = len(group)
                randrange = streams[label].randrange
                parts.extend(group[randrange(size)] for _ in range(size))
            means.append(math.fsum(parts) / n)

    alpha = 1.0 - confidence_level
    ordered_means = sorted(means)
    lower = compute_percentile(ordered_means, 100.0 * alpha / 2.0)
    upper = compute_percentile(ordered_means, 100.0 * (1.0 - alpha / 2.0))
    se = exact_stdev(means) if len(means) > 1 else None
    return ConfidenceInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        standard_error=se,
        warnings=tuple(warnings),
        **common,
    )


def paired_bootstrap_ci(
    differences: Sequence[float],
    **kwargs: object,
) -> ConfidenceInterval:
    """Percentile bootstrap CI for the mean paired difference (alias of
    :func:`bootstrap_mean_ci` applied to aligned differences y_B - y_A)."""
    return bootstrap_mean_ci(differences, **kwargs)  # type: ignore[arg-type]
