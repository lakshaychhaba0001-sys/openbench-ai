"""Independent reference distributions for inference with whole passages as the sampling unit."""

from __future__ import annotations

import itertools
import math
import random

import pytest

np = pytest.importorskip("numpy")
stats = pytest.importorskip("scipy.stats")

from openbench.stats.bootstrap import bootstrap_mean_ci  # noqa: E402
from openbench.stats.tests import mcnemar_exact, sign_flip_test  # noqa: E402


def test_cluster_bootstrap_matches_all_whole_passage_draws() -> None:
    groups = [[1.0], [-0.75, -0.25], [0.0, 0.25, 0.5, 0.25]]
    values = [value for group in groups for value in group]
    clusters = [label for label, group in enumerate(groups) for _ in group]
    # Enumerate all 27 ordered draws, including repeated passages and varying item counts.
    distribution = [
        np.mean(np.concatenate(draw))
        for draw in itertools.product(groups, repeat=len(groups))
    ]
    # The 10th and 90th percentiles fall well inside jumps of this discrete distribution.
    expected = np.quantile(distribution, [0.1, 0.9], method="inverted_cdf")
    result = bootstrap_mean_ci(
        values, clusters=clusters, confidence_level=0.8, resamples=4000, analysis_seed=17
    )
    assert result.estimate == pytest.approx(np.mean(values))
    assert (result.lower, result.upper) == pytest.approx(expected)


def test_cluster_sign_flip_matches_whole_passage_swaps() -> None:
    groups = [[0.5, 0.5, 0.5, 0.5], [-0.5], [0.25, 0.25], [0.25]]
    values = [value for group in groups for value in group]
    labels = [label for label, group in enumerate(groups) for _ in group]
    swapped_means = [
        np.mean([sign * value for sign, group in zip(signs, groups, strict=True) for value in group])
        for signs in itertools.product((-1, 1), repeat=len(groups))
    ]
    expected = np.mean(np.abs(swapped_means) >= abs(np.mean(values)))
    exact = sign_flip_test(values, clusters=labels)
    assert exact.permutation_distribution == "exact_enumeration"
    assert exact.p_value == expected

    # Force sampling for this small case so its Monte Carlo error has an exact benchmark.
    draws = 999
    options = dict(clusters=labels, exact_max=0, permutations=draws, analysis_seed=19)
    sampled = sign_flip_test(values, **options)
    assert sampled.permutation_distribution == "monte_carlo"
    assert sampled.p_value == sign_flip_test(values, **options).p_value
    sampling_error = math.sqrt(expected * (1 - expected) / draws)
    assert sampled.p_value == pytest.approx(expected, abs=5 * sampling_error)
    corrected_count = sampled.p_value * (draws + 1)
    assert corrected_count == pytest.approx(round(corrected_count))


def test_cluster_sign_flip_type_i_under_shared_passage_effect() -> None:
    """Exact null calibration: one fair sign per passage, shared by both of its items."""
    passages = 9
    labels = [label for label in range(passages) for _ in range(2)]
    clustered_rejections = itemwise_rejections = 0
    # A sign pattern's p-values depend only on the number of positive passages. Weight each
    # representative by its multiplicity to cover all 512 equiprobable null datasets.
    for positive in range(passages + 1):
        values = [1.0 if label < positive else -1.0 for label in labels]
        clustered = sign_flip_test(values, clusters=labels).p_value
        itemwise = sign_flip_test(values).p_value
        assert clustered == pytest.approx(stats.binomtest(positive, passages).pvalue)
        assert itemwise == pytest.approx(stats.binomtest(positive * 2, passages * 2).pvalue)
        weight = math.comb(passages, positive)
        if clustered <= 0.05:
            clustered_rejections += weight
        if itemwise <= 0.05:
            itemwise_rejections += weight
    assert (clustered_rejections, itemwise_rejections) == (20, 92)


def test_simulated_size_under_correlated_binary_null() -> None:
    """Simulate paired binary outcomes under exchangeability of whole passages."""
    rng = random.Random(90)
    trials, passages, items_per_passage = 1200, 12, 4
    alpha = 0.05
    labels = [label for label in range(passages) for _ in range(items_per_passage)]
    clustered_rejections = itemwise_rejections = 0
    for _ in range(trials):
        differences = []
        for _ in range(passages):
            # Each passage favors either arm equally. Within it, questions independently
            # favor that same arm with probability 0.85 (pairwise correlation 0.49).
            passage_sign = rng.choice((-1, 1))
            differences.extend(
                passage_sign if rng.random() < 0.85 else -passage_sign
                for _ in range(items_per_passage)
            )
        challenger_wins = differences.count(1)
        baseline_wins = len(differences) - challenger_wins
        if sign_flip_test(differences, clusters=labels).p_value <= alpha:
            clustered_rejections += 1
        if mcnemar_exact(challenger_wins, baseline_wins).p_value <= alpha:
            itemwise_rejections += 1

    # For independent trials of any level-alpha test this upper count is exceeded with
    # probability at most 0.001. Exact discrete tests may legitimately reject less often.
    upper_count = stats.binom.ppf(0.999, trials, alpha)
    assert clustered_rejections <= upper_count < itemwise_rejections
