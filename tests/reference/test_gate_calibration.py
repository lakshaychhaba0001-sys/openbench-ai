"""How often the check against a baseline is wrong when the truth is known (openbench.gate).

Two mistakes matter: failing a candidate that does as well as the baseline, and passing one that is
worse by the whole gap. Each may happen at most ``ALPHA`` of the time, over all candidates.

* One candidate: the error rates are **computed**, by adding up the probability of every outcome.
* Three candidates: seeded simulations with task-by-task results.

The slow part runs with OPENBENCH_RUN_SLOW=1. It needs no extra library.
"""

from __future__ import annotations

import functools
import math
import os
import random

import pytest

from openbench import gate
from openbench.stats import binary_exact_p_lower

ALPHA = 0.05
slow = pytest.mark.skipif(not os.environ.get("OPENBENCH_RUN_SLOW"), reason="set OPENBENCH_RUN_SLOW=1")


@functools.cache
def step_p(won: int, lost: int, n: int, gap: float) -> float:
    """The smallest of alpha/3, alpha/2 and alpha at which the real test passes, else 1.

    Holm's method for up to three candidates asks only these questions, and asking them is much
    quicker than working out the p-value.
    """
    for parts in (3, 2, 1):
        level = ALPHA / parts
        if binary_exact_p_lower(won, lost, n, -gap, decision_alpha=level).p_value <= level:
            return level * (1 - 1e-12)
    return 1.0


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(
        gate, "_p_no_worse", lambda row, gap, alpha, candidates: step_p(row["only_candidate"], row["only_baseline"], row["tasks"], gap)
    )


def result(n: int, lost: int, won: int, gap: float) -> str:
    outcomes = {
        "base": {t: float(not lost <= t < lost + won) for t in range(n)},
        "new": {t: float(t >= lost) for t in range(n)},
    }
    return gate.compare_with_baseline(outcomes, baseline="base", gap=gap, alpha=ALPHA)[0]["result"]


@pytest.mark.parametrize("gap", [0.1, 0.2])
def test_the_quick_question_gives_the_same_result(monkeypatch, gap):
    cases = [(n, lost, won) for n in (14, 30, 45) for lost in range(0, 14, 3) for won in (0, 2, 6) if lost + won <= n]
    real = [result(*case, gap) for case in cases]
    monkeypatch.setattr(
        gate, "_p_no_worse", lambda row, gap, alpha, candidates: step_p(row["only_candidate"], row["only_baseline"], row["tasks"], gap)
    )
    assert [result(*case, gap) for case in cases] == real
    assert len(set(real)) >= 3


def error_rates(n: int, gap: float, disagree: float) -> tuple[float, float, float, float]:
    """``P(fail | equally good)``, ``P(pass | worse by the gap)``, and how often it is right:
    ``P(pass | equally good)`` and ``P(fail | worse by the gap)``."""
    log = [math.lgamma(k + 1) for k in range(n + 1)]

    def probability(lost: int, won: int, p_lost: float, p_won: float) -> float:
        rest = 1.0 - p_lost - p_won
        if (won and p_won <= 0) or (n - lost - won and rest <= 0):
            return 0.0
        value = log[n] - log[lost] - log[won] - log[n - lost - won] + (lost * math.log(p_lost) if lost else 0.0)
        value += won * math.log(p_won) if won else 0.0
        value += (n - lost - won) * math.log(rest) if n - lost - won else 0.0
        return math.exp(value)

    equal = (disagree / 2, disagree / 2)
    behind = ((disagree + gap) / 2, max(0.0, (disagree - gap) / 2))
    wrong_fail = wrong_pass = right_pass = right_fail = 0.0
    for lost in range(n + 1):
        for won in range(n + 1 - lost):
            same, worse = probability(lost, won, *equal), probability(lost, won, *behind)
            if max(same, worse) < 1e-8:
                wrong_fail, wrong_pass = wrong_fail + same, wrong_pass + worse
                continue
            found = result(n, lost, won, gap)
            if found == gate.WORSE:
                wrong_fail, right_fail = wrong_fail + same, right_fail + worse
            if found in gate.PASSING:
                wrong_pass, right_pass = wrong_pass + worse, right_pass + same
    return wrong_fail, wrong_pass, right_pass, right_fail


#: (tasks, gap, share of tasks they disagree on): the rates that docs/statistical_methodology.md shows.
COMPUTED = {
    (20, 0.2, 0.2): (0.009, 0.012, 0.462, 0.370),
    (20, 0.2, 0.3): (0.016, 0.027, 0.368, 0.314),
    (20, 0.2, 0.5): (0.023, 0.034, 0.292, 0.233),
    (40, 0.2, 0.2): (0.020, 0.028, 0.819, 0.924),
    (40, 0.2, 0.3): (0.027, 0.039, 0.701, 0.691),
    (40, 0.2, 0.5): (0.033, 0.044, 0.541, 0.489),
    (60, 0.1, 0.1): (0.016, 0.014, 0.670, 0.729),
    (60, 0.1, 0.2): (0.027, 0.042, 0.486, 0.430),
    (60, 0.1, 0.3): (0.032, 0.044, 0.378, 0.332),
    (100, 0.1, 0.1): (0.023, 0.024, 0.885, 0.976),
    (100, 0.1, 0.2): (0.032, 0.047, 0.694, 0.675),
    (100, 0.1, 0.3): (0.035, 0.047, 0.555, 0.515),
}


def test_what_the_example_with_30_tasks_lets_through(quick):
    """The README of examples/github_actions says about 8 times in 10, and 3 to 6 times in 10.

    Its job fails only for a candidate that is worse. One that is behind by ``loss`` gets through in
    every other case. The two disagree on ``loss`` of the tasks, or on up to 20 points more.
    """
    for loss, low, high in ((0.1, 0.82, 0.85), (0.2, 0.25, 0.57)):
        for extra in (0.0, 0.1, 0.2):
            p_lost, p_won = loss + extra / 2, extra / 2
            stopped = sum(
                math.comb(30, lost) * math.comb(30 - lost, won) * p_lost**lost * p_won**won
                * (1 - p_lost - p_won) ** (30 - lost - won)
                for lost in range(31) for won in range(31 - lost)
                if (won == 0 or p_won) and result(30, lost, won, 0.1) == gate.WORSE
            )
            assert low <= 1 - stopped <= high, (loss, extra, 1 - stopped)


@slow
@pytest.mark.parametrize("case", COMPUTED, ids=str)
def test_error_rates_for_one_candidate(quick, case):
    rates = error_rates(*case)
    assert max(rates[:2]) <= ALPHA
    assert [round(rate, 3) for rate in rates] == pytest.approx(COMPUTED[case], abs=0.0011)


def simulate(n: int, gap: float, behind: tuple[float, ...], tries: int, seed: int) -> tuple[float, float]:
    """How often some candidate is wrongly failed, and some candidate wrongly passed.

    Half of the tasks are easy (solved 90% of the time) and half are harder (60%). Candidate ``i``
    solves each kind less often by ``behind[i]``, which is 0 or the gap.
    """
    rng = random.Random(seed)
    models = {"base": 0.0, **{f"c{i}": loss for i, loss in enumerate(behind)}}
    wrong_fail = wrong_pass = 0
    for _ in range(tries):
        outcomes = {
            m: {t: float(rng.random() < (0.9 if t % 2 else 0.6) - loss) for t in range(n)} for m, loss in models.items()
        }
        rows = gate.compare_with_baseline(outcomes, baseline="base", gap=gap, alpha=ALPHA)
        wrong_fail += any(r["result"] == gate.WORSE and models[r["model"]] == 0 for r in rows)
        wrong_pass += any(r["result"] in gate.PASSING and models[r["model"]] > 0 for r in rows)
    return wrong_fail / tries, wrong_pass / tries


#: (tasks, gap, how far each candidate is behind): wrongly failed, wrongly passed.
SIMULATED = {
    (40, 0.2, (0.0, 0.0, 0.0)): (0.018, 0.0),
    (40, 0.2, (0.2, 0.2, 0.2)): (0.0, 0.032),
    (100, 0.1, (0.0, 0.0, 0.0)): (0.027, 0.0),
    (100, 0.1, (0.1, 0.1, 0.1)): (0.0, 0.034),
    (100, 0.1, (0.0, 0.1, 0.1)): (0.029, 0.035),
}
TRIES = 4000


@slow
@pytest.mark.parametrize("case", SIMULATED, ids=str)
def test_error_rates_for_three_candidates(quick, case):
    rates = simulate(*case, tries=TRIES, seed=11)
    assert max(rates) <= ALPHA + 3 * math.sqrt(ALPHA * (1 - ALPHA) / TRIES)
    assert rates == pytest.approx(SIMULATED[case], abs=0.002)
