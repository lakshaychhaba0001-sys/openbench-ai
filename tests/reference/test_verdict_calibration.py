"""How often the verdict is wrong when the truth is known (openbench.verdict).

Two mistakes matter: calling a model "better" when both solve equally many tasks in the long
run, and calling a pair "tied" when the true difference is as large as the chosen gap. Each may
happen at most ``ALPHA`` of the time.

* Two models: the error rates are **computed**, not simulated, by adding up the probability of
  every possible outcome.
* Two and three models: seeded simulations that go through :func:`openbench.verdict.decide`
  with task-by-task results.

The slow part runs with OPENBENCH_RUN_SLOW=1. It needs no extra library.
"""

from __future__ import annotations

import functools
import itertools
import math
import os
import random
from dataclasses import replace

import pytest

from openbench import verdict
from openbench.stats import binary_exact_p_lower, binary_exact_p_upper, tost_paired_binary_exact

ALPHA = 0.05
slow = pytest.mark.skipif(not os.environ.get("OPENBENCH_RUN_SLOW"), reason="set OPENBENCH_RUN_SLOW=1")

#: One result object to copy; its numbers are replaced.
TEMPLATE = tost_paired_binary_exact(0, 0, 2, margin=0.5, compute_interval=False)


@functools.cache
def step_p_tie(only_b: int, only_a: int, n: int, gap: float, alpha: float) -> float:
    """The smallest of alpha/6, alpha/5 ... alpha at which the exact tie test passes, else 1.

    Holm's method for up to six pairs only asks these questions, and asking them is much
    quicker than computing the p-value. The test below checks it against the real function.
    """
    for parts in range(6, 0, -1):
        level = alpha / parts
        if all(
            r.p_value <= level
            for r in (
                binary_exact_p_upper(only_b, only_a, n, gap, decision_alpha=level),
                binary_exact_p_lower(only_b, only_a, n, -gap, decision_alpha=level),
            )
        ):
            return level * (1 - 1e-12)
    return 1.0


@pytest.fixture
def quick(monkeypatch):
    """Skip what doesn't change the decision: exact digits of p_tie and the number of extra tasks."""
    monkeypatch.setattr(
        verdict, "_tie_test",
        lambda only_b, only_a, n, gap, alpha: replace(TEMPLATE, p_tost=step_p_tie(only_b, only_a, n, gap, alpha)),
    )
    monkeypatch.setattr(verdict, "_more_tasks", lambda *args: (None, False))


def decide_counts(n: int, only_a: int, only_b: int, gap: float) -> str:
    outcomes = {
        "a": {f"t{t}": float(t < only_a) for t in range(n)},
        "b": {f"t{t}": float(only_a <= t < only_a + only_b) for t in range(n)},
    }
    return verdict.decide(outcomes, gap=gap, alpha=ALPHA, resamples=1)["outcome"]


def error_rates(n: int, gap: float, disagreements: tuple[float, ...]) -> dict[float, tuple[float, float]]:
    """``{disagreement: (P(better | no difference), P(tied | difference = gap))}``, two models.

    Outcomes too rare to matter in any row are not tested; they count as mistakes.
    """
    log = [math.lgamma(k + 1) for k in range(n + 1)]

    def probability(b: int, c: int, p01: float, p10: float) -> float:
        rest = 1.0 - p01 - p10
        if (c and p10 <= 0) or (n - b - c and rest <= 0):
            return 0.0
        value = log[n] - log[b] - log[c] - log[n - b - c] + b * math.log(p01)
        value += c * math.log(p10) if c else 0.0
        value += (n - b - c) * math.log(rest) if n - b - c else 0.0
        return math.exp(value)

    truths = {d: ((d / 2, d / 2), ((d + gap) / 2, max(0.0, (d - gap) / 2))) for d in disagreements}
    wrong = {d: [0.0, 0.0] for d in disagreements}
    for b in range(n + 1):
        for c in range(n + 1 - b):
            weights = {d: [probability(b, c, *truth) for truth in truths[d]] for d in disagreements}
            rare = max(max(w) for w in weights.values()) < 1e-7
            outcome = None if rare else decide_counts(n, c, b, gap)
            for d, (equal, apart) in weights.items():
                wrong[d][0] += equal if outcome in ("better", None) else 0.0
                wrong[d][1] += apart if outcome in ("tied", None) else 0.0
    return {d: (rates[0], rates[1]) for d, rates in wrong.items()}


def simulate(
    n: int, gap: float, behind: tuple[float, ...], tries: int, seed: int, missing: str | None = None
) -> dict[str, float]:
    """Error rates over ``tries`` invented tests.

    Half of the tasks are easy (solved 90% of the time) and half are harder (60%). Model ``i``
    solves each kind less often by ``behind[i]``.

    ``missing`` takes marks of the last model away: ``"some"`` drops 3 in 10 at random, ``"hard"`` 8 in 10 on the
    harder tasks, ``"wrong"`` 8 in 10 of those it got wrong, and ``"all"`` every one.
    """
    rng = random.Random(seed)
    arms = [chr(ord("a") + i) for i in range(len(behind))]
    truth = dict(zip(arms, behind, strict=True))
    wrong_better = wrong_tied = settled = pairs_said = 0
    for _ in range(tries):
        outcomes = {
            a: {f"t{t}": float(rng.random() < (0.9 if t % 2 else 0.6) - truth[a]) for t in range(n)}
            for a in arms
        }
        last = outcomes[arms[-1]]
        for t, solved in enumerate(list(last.values())):
            chance = {
                None: 0.0, "some": 0.3, "hard": 0.0 if t % 2 else 0.8, "wrong": 0.0 if solved else 0.8, "all": 1.0,
            }[missing]
            if rng.random() < chance:
                last[f"t{t}"] = None
        payload = verdict.decide(outcomes, gap=gap, alpha=ALPHA, resamples=1)
        pairs_said += sum(p["result"] != "not_settled" for p in payload["pairs"])
        better = tied = False
        for p in payload["pairs"]:
            apart = abs(truth[p["a"]] - truth[p["b"]])
            better |= p["result"] == "better" and apart == 0
            tied |= p["result"] == "tied" and apart >= gap - 1e-9
        wrong_better += better
        wrong_tied += tied
        settled += payload["outcome"] != "not_settled"
    return {
        "better": wrong_better / tries, "tied": wrong_tied / tries, "settled": settled / tries,
        "pairs said": pairs_said / tries,
    }


@pytest.mark.parametrize(
    ("n", "only_b", "only_a", "gap"),
    [(20, 4, 1, 0.3), (20, 1, 1, 0.3), (40, 2, 2, 0.2), (40, 3, 2, 0.2), (40, 5, 3, 0.2), (60, 1, 0, 0.1)],
)
def test_quick_tie_answer_agrees_with_the_real_one(n, only_b, only_a, gap):
    p = verdict._tie_test(only_b, only_a, n, gap, ALPHA).p_tost
    step = step_p_tie(only_b, only_a, n, gap, ALPHA)
    for parts in range(6, 0, -1):
        assert (p <= ALPHA / parts) == (step <= ALPHA / parts)


def test_error_rates_of_a_small_test(quick):
    for better, tied in error_rates(12, 0.3, (0.3, 0.6)).values():
        assert better <= ALPHA and tied <= ALPHA


def test_small_simulation(quick):
    assert simulate(24, 0.2, (0.0, 0.0), 150, seed=1)["better"] <= ALPHA
    assert simulate(24, 0.2, (0.0, 0.2), 150, seed=2)["tied"] <= ALPHA


def test_a_model_without_marks_leaves_the_others_as_safe_as_before(quick):
    assert simulate(24, 0.3, (0.0, 0.0, 0.0), 100, seed=3, missing="wrong")["better"] <= ALPHA
    assert simulate(24, 0.3, (0.0, 0.3, 0.0), 100, seed=4, missing="all")["tied"] <= ALPHA


@slow
@pytest.mark.parametrize("missing", ["some", "hard", "wrong", "all"])
@pytest.mark.parametrize(("n", "behind", "seed"), [
    (60, (0.0, 0.0, 0.0), 41), (60, (0.0, 0.0, 0.2), 42), (60, (0.0, 0.2, 0.0), 43),
    (60, (0.0, 0.0, 0.0, 0.0), 44), (60, (0.0, 0.0, 0.0, 0.2), 45), (100, (0.0, 0.0, 0.0), 46),
])
def test_error_rates_when_the_last_model_lacks_marks(quick, monkeypatch, n, behind, seed, missing):
    monkeypatch.setattr(verdict, "_gaps_can_settle", lambda *args: False)  # says what helps, and never changes a result
    rates = simulate(n, 0.2, behind, 1_000, seed, missing)
    assert rates["better"] <= ALPHA and rates["tied"] <= ALPHA
    assert rates["pairs said"] > 0.2  # the models with every mark are still told apart, or found to be tied


@slow
@pytest.mark.parametrize(("n", "gap"), [(20, 0.2), (40, 0.2), (60, 0.1)])
def test_error_rates_of_two_models(quick, n, gap):
    for better, tied in error_rates(n, gap, (0.2, 0.3, 0.5)).values():
        assert better <= ALPHA and tied <= ALPHA


@slow
@pytest.mark.parametrize(
    ("n", "gap", "behind", "seed"),
    [
        (40, 0.2, (0.0, 0.0), 11),
        (40, 0.2, (0.0, 0.2), 12),
        (100, 0.1, (0.0, 0.0), 13),
        (100, 0.1, (0.0, 0.1), 14),
        (40, 0.2, (0.0, 0.0, 0.0), 15),
        (40, 0.2, (0.0, 0.0, 0.2), 16),
        (40, 0.2, (0.0, 0.2, 0.4), 17),
        (100, 0.1, (0.0, 0.0, 0.0), 18),
        (100, 0.1, (0.0, 0.0, 0.1), 19),
    ],
)
def test_error_rates_in_simulation(quick, n, gap, behind, seed):
    rates = simulate(n, gap, behind, 1_500, seed)
    assert rates["better"] <= ALPHA and rates["tied"] <= ALPHA


def conclusion(payload: dict) -> tuple:
    running = tuple(sorted(m["arm_id"] for m in payload["models"] if m["candidate"]))
    return payload["outcome"], payload["recommended"], running


@slow
@pytest.mark.parametrize(("arms", "tests", "seed"), [("ab", 1_500, 31), ("abc", 700, 32)])
def test_no_way_to_fill_the_gaps_changes_a_result(quick, monkeypatch, arms, tests, seed):
    """Missing results: whatever the verdict says holds for every value that they could have had."""
    monkeypatch.setattr(verdict, "_more_tasks", lambda *args: (None, False))
    rng = random.Random(seed)
    costs = {a: (float(i), "USD") for i, a in enumerate(arms)}
    said = held_back = agree = silent = needlessly = 0
    for _ in range(tests):
        n, gap = rng.choice([8, 12, 16, 24]), rng.choice([0.2, 0.3, 0.4, 0.5])
        rates = [rng.choice([0.2, 0.5, 0.8, 0.95, 1.0])] * len(arms)
        if rng.random() < 0.5:
            rates = [rng.choice([0.2, 0.5, 0.8, 0.95, 1.0]) for _ in arms]
        full = {a: {f"t{t}": float(rng.random() < rate) for t in range(n)} for a, rate in zip(arms, rates, strict=True)}
        cells = [(a, t) for a in arms for t in full[a]]
        wrong = [(a, t) for a, t in cells if a == "a" and not full[a][t]]
        # Often only wrong answers of one model have no mark.
        cells = wrong[:4] if wrong and rng.random() < 0.6 else rng.sample(cells, rng.randint(1, 5))
        decide = functools.partial(verdict.decide, gap=gap, alpha=ALPHA, costs=costs, resamples=1)
        seen = decide({a: {t: None if (a, t) in cells else v for t, v in full[a].items()} for a in arms})
        fillings = set()
        for values in itertools.product((0.0, 1.0), repeat=len(cells)):
            filled = {a: dict(row) for a, row in full.items()}
            for (a, t), value in zip(cells, values, strict=True):
                filled[a][t] = value
            fillings.add(conclusion(decide(filled)))
        # Every filling gives this one result, whether or not the marks that are there show it.
        settled = len(fillings) == 1 and next(iter(fillings))[0] in ("better", "tied")
        agree += settled
        if seen["outcome"] in ("better", "tied"):
            said += 1
            assert fillings == {conclusion(seen)}
        else:
            shown = seen["missing"]["result_without_them"]  # by the marks that are there
            held_back += shown in ("better", "tied")
            silent += settled
            needlessly += settled and next(iter(fillings))[0] == shown
    assert said > 100 and held_back > 50
    # Two models: a result that the marks show, and that no filling changes, is always said.
    assert len(arms) > 2 or needlessly == 0
    # Seldom, every filling agrees and nothing is said. The marks alone can be too few to show it, and with
    # several pairs Holm's method gets the worst p-value of every pair at once, which is a little strict.
    assert silent <= 0.07 * agree
