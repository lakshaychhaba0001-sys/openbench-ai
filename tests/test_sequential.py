"""Planned early looks (openbench.stats.sequential)."""

from __future__ import annotations

import json
import random
from fractions import Fraction
from functools import lru_cache

import pytest

from openbench.stats import mcnemar_exact, sequential, tost_paired_binary_exact
from openbench.stats.sequential import (
    _stopping_differences,
    check_looks,
    plan_looks,
)

ALPHA = Fraction(1, 20)


def test_plan_fixes_points_and_levels() -> None:
    plan = plan_looks(100, 4, gap=0.1)
    assert plan.points == (25, 50, 75, 100)
    assert plan.better_levels == pytest.approx((0.0125, 0.025, 0.0375, 0.05))
    # 0.9^25 and 0.9^50 are above 0.005 / 3, so no result there can be a tie.
    assert 0.9**50 > 0.005 / 3 >= 0.9**75
    assert plan.tie_levels == pytest.approx((0.0, 0.0, 0.005 / 3, 0.05 - 0.005 / 3))
    assert plan_looks(41, 3, gap=0.1).points == (14, 28, 41)
    json.dumps(plan.to_dict(), allow_nan=False)


@pytest.mark.parametrize("tasks", [40, 77, 200, 500])
@pytest.mark.parametrize("looks", [3, 4, 5])
@pytest.mark.parametrize("gap", [0.03, 0.1, 0.25])
@pytest.mark.parametrize("alpha", [0.05, 0.05 / 3])
def test_tie_levels_never_add_up_to_more_than_alpha(tasks, looks, gap, alpha) -> None:
    plan = plan_looks(tasks, looks, gap=gap, alpha=alpha)
    assert sum(plan.tie_levels) == pytest.approx(alpha, rel=1e-12)
    assert plan.tie_levels[-1] >= 0.9 * alpha * (1 - 1e-12)
    assert plan.points[-1] == tasks and list(plan.points) == sorted(set(plan.points))


@pytest.mark.parametrize("gap", [0.1, 0.25])
@pytest.mark.parametrize("n", [3, 8])
def test_no_result_is_a_tie_where_the_plan_skips_the_tie_test(gap: float, n: int) -> None:
    smallest = min(
        tost_paired_binary_exact(b, c, n, gap, compute_interval=False).p_tost
        for b in range(n + 1)
        for c in range(n + 1 - b)
    )
    assert smallest >= (1 - gap) ** n * (1 - 1e-12)


@pytest.mark.parametrize(
    ("tasks", "looks", "words"),
    [
        (100, 2, "3, 4 or 5"),
        (100, 1, "3, 4 or 5"),
        (100, 6, "3, 4 or 5"),
        (39, 3, "at least 40 tasks"),
        (501, 3, "at most 500 tasks"),
    ],
)
def test_outside_the_calibrated_range_is_refused(tasks: int, looks: int, words: str) -> None:
    with pytest.raises(ValueError, match=words):
        plan_looks(tasks, looks, gap=0.1)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, float("nan"), float("inf")])
def test_bad_gap_and_alpha_are_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="gap"):
        plan_looks(100, 3, gap=bad)
    with pytest.raises(ValueError, match="alpha"):
        plan_looks(100, 3, gap=0.1, alpha=bad)


def test_wrong_types_are_refused() -> None:
    with pytest.raises(ValueError, match="alpha"):
        plan_looks(100, 3, gap=0.1, alpha=0.1)
    for kwargs in ({"gap": True}, {"gap": "0.1"}, {"gap": 0.1, "alpha": True}):
        with pytest.raises(TypeError):
            plan_looks(100, 3, **kwargs)
    with pytest.raises(TypeError):
        plan_looks(100.0, 3, gap=0.1)
    with pytest.raises(TypeError):
        check_looks({"tasks": 100}, [(1, 1)])


@pytest.mark.parametrize(
    ("counts", "words"),
    [
        ([], "1 to 3 looks"),
        ([(0, 0)] * 4, "1 to 3 looks"),
        ([(5, 2), (4, 3)], "go down at look 2"),
        ([(15, 6)], "look 1 adds 21 disagreements, but only 20"),
        ([(5, 5), (25, 6)], "look 2 adds 21 disagreements, but only 20"),
        ([(-1, 2)], "b at look 1"),
    ],
)
def test_impossible_counts_are_refused(counts, words: str) -> None:
    with pytest.raises(ValueError, match=words):
        check_looks(plan_looks(60, 3, gap=0.1), counts)


@pytest.mark.parametrize("path", [(3, 9, 14), (0, 8, 13), (6, 7, 12), (4, 4, 11, 14), (2, 6, 9, 12, 15)])
def test_error_matches_a_list_of_every_coin_flip_sequence(path: tuple[int, ...]) -> None:
    """Two equal models: count the sequences of flips that stop, one by one."""
    looks = len(path)
    lines, used = _stopping_differences(path, ALPHA, looks)
    stopped = [0] * looks
    for bits in range(1 << path[-1]):
        for j, m in enumerate(path):
            lead = abs(2 * bin(bits & ((1 << m) - 1)).count("1") - m)
            if lines[j] is not None and lead >= lines[j]:
                stopped[j] += 1
                break
    total = Fraction(0)
    for j, count in enumerate(stopped):
        total += Fraction(count, 1 << path[-1])
        assert total <= ALPHA * (j + 1) / looks
    assert total == used


def test_the_stopping_line_is_as_wide_as_the_level_allows() -> None:
    """One step lower at any look would use more error than allowed by then."""
    lines, _ = _stopping_differences((12, 25, 40), ALPHA, 3)
    assert lines == [10, 13, 14]
    # Look 1 alone: 11 of 12 is allowed (26 / 4096), 10 of 12 is not (158 / 4096).
    assert Fraction(26, 4096) <= ALPHA / 3 < Fraction(158, 4096)


def test_the_line_doesnt_depend_on_later_looks() -> None:
    full, _ = _stopping_differences((5, 11, 20, 31, 44), ALPHA, 5)
    for k in range(1, 5):
        assert _stopping_differences((5, 11, 20, 31, 44)[:k], ALPHA, 5)[0] == full[:k]


def test_outcomes() -> None:
    plan = plan_looks(60, 3, gap=0.1)
    first = check_looks(plan, [(6, 1)])
    assert (first.outcome, first.winner, first.next_point, first.tasks_used) == ("continue", None, 40, 20)
    second = check_looks(plan, [(6, 1), (13, 2)])
    assert (second.outcome, second.winner, second.look, second.tasks_used) == ("better", "b", 2, 40)
    assert second.next_point is None
    mirror = check_looks(plan, [(1, 6), (2, 13)])
    assert (mirror.outcome, mirror.winner, mirror.look) == ("better", "a", 2)
    last = check_looks(plan, [(3, 2), (5, 4), (8, 5)])
    assert (last.outcome, last.winner, last.look, last.next_point) == ("not_settled", None, 3, None)
    assert last.steps[-1]["result"] == "not_settled"
    json.dumps(second.to_dict(), allow_nan=False)


def test_a_tie_is_tested_first_and_can_stop_early() -> None:
    plan = plan_looks(300, 3, gap=0.25)
    assert plan.tie_levels[0] > 0
    result = check_looks(plan, [(3, 3)])
    assert (result.outcome, result.winner, result.tasks_used) == ("tied", None, 100)
    # A real lead that is well inside the gap is still a tie.
    lead = check_looks(plan, [(9, 0)])
    assert lead.steps[0]["lead_needed"] <= 9
    assert lead.outcome == "tied"


def test_the_first_settled_look_decides() -> None:
    plan = plan_looks(60, 3, gap=0.1)
    early = check_looks(plan, [(9, 0)])
    assert early.outcome == "better"
    assert check_looks(plan, [(9, 0), (9, 9), (9, 20)]) == early


def test_a_look_is_stricter_than_the_plain_test() -> None:
    """8 to 1 passes the plain test at 5% but not at a first look."""
    assert mcnemar_exact(8, 1).p_value <= 0.05
    assert check_looks(plan_looks(60, 3, gap=0.1), [(8, 1)]).outcome == "continue"


def test_smaller_alpha_is_never_easier() -> None:
    paths = random.Random(5)
    for _ in range(50):
        path = sorted(paths.randint(0, 60) for _ in range(3))
        wide, _ = _stopping_differences(path, ALPHA, 3)
        narrow, _ = _stopping_differences(path, ALPHA / 3, 3)
        if wide[0] is None:
            assert narrow[0] is None
        elif narrow[0] is not None:
            assert narrow[0] >= wide[0]


def test_seeded_simulation_of_the_whole_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """Equal models are called different, and models a gap apart are called tied, at most 5%."""
    monkeypatch.setattr(sequential, "_is_tie", lru_cache(maxsize=None)(sequential._is_tie))
    plan = plan_looks(60, 3, gap=0.25)
    tries = 1500
    seen: dict[tuple[tuple[int, int], ...], str] = {}

    def share(q01: float, q10: float, wanted: str, seed: int) -> float:
        rng, hits = random.Random(seed), 0
        for _ in range(tries):
            counts, b, c = [], 0, 0
            for task in range(1, 61):
                u = rng.random()
                b += u < q01
                c += q01 <= u < q01 + q10
                if task in plan.points:
                    counts.append((b, c))
            key = tuple(counts)
            if key not in seen:
                seen[key] = check_looks(plan, counts).outcome
            hits += seen[key] == wanted
        return hits / tries

    # Three standard errors above 5% is 6.7% for 1,500 tries.
    assert share(0.15, 0.15, "better", 11) <= 0.067
    assert share(0.30, 0.05, "tied", 12) <= 0.067
    assert share(0.45, 0.05, "better", 13) >= 0.9
