"""Planned early looks against an independent implementation, and the calibration limits."""

from __future__ import annotations

import os

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from fractions import Fraction  # noqa: E402

import _ref_sequential as ref  # noqa: E402

from openbench.stats.sequential import (  # noqa: E402
    _is_tie,
    _stopping_differences,
    plan_looks,
)

slow = pytest.mark.skipif(not os.environ.get("OPENBENCH_RUN_SLOW"), reason="set OPENBENCH_RUN_SLOW=1")


def test_stopping_lines_match_the_reference() -> None:
    rng = np.random.default_rng(20261224)
    for tasks in (40, 53, 90, 160, 500):
        for looks in (3, 4, 5):
            steps = np.diff([0, *ref.look_points(tasks, looks)])
            assert tuple(np.cumsum(steps)) == plan_looks(tasks, looks, gap=0.1).points
            for psi in (0.02, 0.2, 0.6, 1.0):
                for _ in range(4):
                    path = tuple(int(x) for x in np.cumsum(rng.binomial(steps, psi)))
                    lines, used = _stopping_differences(path, Fraction(1, 20), looks)
                    expected, total = ref.stopping_lines(path, looks)
                    assert lines == expected
                    assert float(used) == pytest.approx(total, abs=1e-12)
                    assert used <= Fraction(1, 20)


CASES = [
    # tasks, looks, share only the weaker model solves
    (40, 3, 0.01),
    (41, 3, 0.01),
    (45, 4, 0.25),
    (60, 3, 0.07),
    pytest.param(40, 5, 0.01, marks=slow),
    pytest.param(75, 4, 0.03, marks=slow),
    pytest.param(130, 3, 0.15, marks=slow),
]


@pytest.mark.parametrize(("tasks", "looks", "only_a"), CASES)
def test_clearly_better_is_found_with_at_least_a_fifth_fewer_tasks(tasks, looks, only_a) -> None:
    gap = ref.clearly_better_gap(tasks, only_a)
    result = ref.better_by_paths(tasks, looks, only_a + gap, only_a)
    assert result["saving"] >= 0.20
    assert result["found"] >= 0.85
    equal = ref.better_by_paths(tasks, looks, 0.1, 0.1)
    assert equal["found"] + equal["wrong_way"] <= 0.05


def test_the_misses_that_the_docs_name() -> None:
    """Savings below a fifth: outside the range, and inside it when A solves nothing alone."""
    cases = (
        (30, 3, 0.01, 0.199),
        (32, 3, 0.01, 0.199),
        (20, 2, 0.02, 0.07),
        (50, 2, 0.02, 0.15),
        (41, 3, 0.0, 0.188),
        (85, 3, 0.0, 0.199),
        (42, 4, 0.0, 0.199),
    )
    for tasks, looks, only_a, saving in cases:
        gap = ref.clearly_better_gap(tasks, only_a)
        result = ref.better_by_paths(tasks, looks, only_a + gap, only_a)
        assert result["saving"] == pytest.approx(saving, abs=0.006)
        assert result["saving"] < 0.20


@pytest.mark.parametrize(
    ("tasks", "looks", "gap"),
    [(40, 3, 0.25), pytest.param(60, 4, 0.25, marks=slow), pytest.param(75, 3, 0.15, marks=slow)],
)
def test_wrong_tied_stays_within_alpha_over_all_looks(tasks, looks, gap) -> None:
    """Every table of the real tie test, at a true difference exactly as large as the gap."""
    plan = plan_looks(tasks, looks, gap=gap)
    regions = []
    for n, level in zip(plan.points, plan.tie_levels, strict=True):
        region = np.zeros((n + 1, n + 1), dtype=bool)
        if level > 0:
            for b in range(n + 1):
                for c in range(b + 1):
                    if b + c <= n:
                        region[b, c] = region[c, b] = _is_tie(b, c, n, gap, level)
        regions.append(region)
    assert regions[-1].any()
    for only_a in (0.0, 0.01, 0.03, 0.08, 0.15, 0.25):
        assert ref.tied_over_looks(plan.points, regions, only_a + gap, only_a) <= 0.05
