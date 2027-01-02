"""Fixed-sample calibration of net monetary benefit. Re-run the table with OPENBENCH_RUN_CALIBRATION=1."""

from __future__ import annotations

import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from openbench.spend import TaskCost
from openbench.stats.rng import derive_stream
from openbench.worth import net_benefit

# Fixed before simulating. The 2.5 SE cases measure power, the 3.5 SE normal cases test it.
TESTS = 4_000
DRAWS = 1_000
MIN_COVERAGE = {"normal": 0.90, "paired": 0.90, "rare": 0.85}
MAX_ERROR = 0.035
MIN_POWER = 0.90
CASES = [
    (case, n, shift)
    for case in MIN_COVERAGE
    for n in (80, 200)
    for shift in (0, -2.5, 2.5)
] + [("normal", n, shift) for n in (80, 200) for shift in (-3.5, 3.5)]
DOCS = Path(__file__).resolve().parents[2] / "docs" / "statistical_methodology.md"
USD = frozenset({"USD"})

# Counts out of 4,000 comparisons for each (case, tasks, shift in population SE).
# In order: covered, interval above zero, interval below zero, no range.
RECORDED = {
    ("normal", 80, 0): (3821, 89, 90, 0),
    ("normal", 80, -2.5): (3821, 0, 2728, 0),
    ("normal", 80, 2.5): (3824, 2728, 0, 0),
    ("normal", 200, 0): (3802, 99, 99, 0),
    ("normal", 200, -2.5): (3798, 0, 2730, 0),
    ("normal", 200, 2.5): (3800, 2776, 0, 0),
    ("paired", 80, 0): (3787, 113, 100, 0),
    ("paired", 80, -2.5): (3829, 0, 2719, 0),
    ("paired", 80, 2.5): (3811, 2703, 0, 0),
    ("paired", 200, 0): (3802, 97, 101, 0),
    ("paired", 200, -2.5): (3786, 0, 2777, 0),
    ("paired", 200, 2.5): (3807, 2805, 0, 0),
    ("rare", 80, 0): (3817, 101, 82, 0),
    ("rare", 80, -2.5): (3801, 0, 2744, 0),
    ("rare", 80, 2.5): (3835, 2730, 0, 0),
    ("rare", 200, 0): (3787, 115, 98, 0),
    ("rare", 200, -2.5): (3806, 0, 2812, 0),
    ("rare", 200, 2.5): (3814, 2840, 0, 0),
    ("normal", 80, -3.5): (3785, 0, 3705, 0),
    ("normal", 80, 3.5): (3806, 3732, 0, 0),
    ("normal", 200, -3.5): (3811, 0, 3724, 0),
    ("normal", 200, 3.5): (3823, 3731, 0, 0),
}


def standard_error(case, n):
    if case == "normal":
        return 1 / math.sqrt(n)
    # D = solved B - solved A, L = length. E[D - .05 L] = 0.
    # E[D²] = (.5 + .32)/2, E[DL] = .1 * 1.5/2. A constant price shift changes neither.
    q = 0.02 if case == "rare" else 0
    second_length = 1.25 * math.exp(0.7**2) * (1 + 899 * q) / (1 + 29 * q) ** 2
    return math.sqrt((0.41 - 0.1 * 0.075 + 0.05**2 * second_length) / n)


def invented(rng, case, n, truth):
    a, b, ca, cb = {}, {}, {}, {}
    for i in range(n):
        t = f"t{i:03d}"
        if case == "normal":
            a[t] = b[t] = 1
            z = rng.gauss(0, 1)
            x, y = max(z, 0), max(-z, 0)
        else:
            hard = rng.random() < 0.5
            a[t] = int(rng.random() < (0.5 if hard else 0.8))
            b[t] = int(rng.random() < (0.6 if hard else 0.8))
            length = (1.5 if hard else 0.5) * math.exp(0.7 * rng.gauss(0, 1) - 0.7**2 / 2)
            if case == "rare":
                length *= (30 if rng.random() < 0.02 else 1) / 1.58
            x, y = 0.025 * length, 0.075 * length
        # Move the population mean by a known amount. Both costs stay nonnegative.
        ca[t] = TaskCost(x + max(truth, 0), USD, False)
        cb[t] = TaskCost(y + max(-truth, 0), USD, False)
    return a, b, ca, cb


def measure(a, b, ca, cb, seed, draws=DRAWS):
    return net_benefit(
        a, b, costs_a=ca, costs_b=cb, arm_a="a", arm_b="b", task_ids=a,
        value_per_solved=1, resamples=draws, analysis_seed=seed,
    )


def study(job, tests=TESTS):
    case, n, shift = job
    truth = shift * standard_error(case, n)
    rng = random.Random(f"worth/{case}/{n}/{shift}")
    covered = yes = no = absent = 0
    for seed in range(tests):
        row = measure(*invented(rng, case, n, truth), seed)
        if row["interval"] is None:
            absent += 1
        else:
            low, high = row["interval"]
            covered += low <= truth <= high
            yes += low > 0
            no += high < 0
        assert row["decision"] == "not_settled"
    return covered, yes, no, absent


def check_rates(job, counts):
    case, _, shift = job
    covered, yes, no, absent = counts
    assert covered / TESTS >= MIN_COVERAGE[case], job
    assert yes + no + absent <= TESTS
    if shift == 0:
        assert max(yes, no) / TESTS <= MAX_ERROR, job
    if abs(shift) == 3.5:
        assert (yes if shift > 0 else no) / TESTS >= MIN_POWER, job


@pytest.mark.parametrize("seed", range(21))
def test_against_numpy(seed):
    np = pytest.importorskip("numpy")
    n = 80
    a, b, ca, cb = invented(random.Random(seed), "rare" if seed % 2 else "paired", n, 0.01)
    # Same resampling indices for 20 comparisons, plus a separate stream with more draws.
    draws = 20_000 if seed == 0 else DRAWS
    row = measure(a, b, ca, cb, seed, draws)
    d = np.array([(b[t] - cb[t].amount) - (a[t] - ca[t].amount) for t in sorted(a)])
    if seed == 0:
        samples = np.random.default_rng(1).choice(d, (draws, n))
    else:
        rng = derive_stream(seed, "bootstrap", "cost_per_task", "a", "b")
        samples = d[np.array(rng.choices(range(n), k=draws * n)).reshape(draws, n)]
    se = d.std(ddof=1) / math.sqrt(n)
    t = (samples.mean(1) - d.mean()) / (samples.std(1, ddof=1) / math.sqrt(n))
    lo, hi = np.percentile(t, [2.5, 97.5])
    both = np.percentile(abs(t), 95)
    expected = [d.mean() - max(hi, both) * se, d.mean() + max(-lo, both) * se]
    assert row["nmb"] == pytest.approx(d.mean(), abs=1e-9)
    # Allow for Monte Carlo variation only when the reference draws are independent.
    assert row["interval"] == pytest.approx(expected, abs=0.1 * se if seed == 0 else 1e-9)


def test_frozen_results_meet_the_prespecified_limits():
    assert set(RECORDED) == set(CASES)
    for job, counts in RECORDED.items():
        check_rates(job, counts)


def test_the_table_in_the_methodology():
    lines = DOCS.read_text(encoding="utf-8").splitlines()
    for case, label in (("normal", "Normal"), ("paired", "Paired"), ("rare", "Rare long answers")):
        for n in (80, 200):
            coverage = min(counts[0] for (name, size, _), counts in RECORDED.items() if (case, n) == (name, size))
            _, yes, no, _ = RECORDED[case, n, 0]
            cells = [label, str(n), f"{coverage / TESTS:.1%}", f"{yes / TESTS:.2%}", f"{no / TESTS:.2%}"]
            for shift in (2.5, 3.5):
                if (case, n, shift) in RECORDED:
                    negative = RECORDED[case, n, -shift][2] / TESTS
                    positive = RECORDED[case, n, shift][1] / TESTS
                    cells.append(f"{negative:.1%} / {positive:.1%}")
                else:
                    cells.append("—")
            assert "| " + " | ".join(cells) + " |" in lines


@pytest.mark.parametrize("job", [("paired", 80, 0), ("rare", 80, 2.5)])
def test_quick_replay(job):
    # Re-run a short prefix of both cost and quality scenarios in ordinary CI.
    n = 100
    for actual, recorded in zip(study(job, n), RECORDED[job], strict=True):
        rate = recorded / TESTS
        assert actual / n == pytest.approx(rate, abs=4 * math.sqrt(rate * (1 - rate) / n))


@pytest.mark.skipif(not os.environ.get("OPENBENCH_RUN_CALIBRATION"), reason="set OPENBENCH_RUN_CALIBRATION=1")
def test_full_calibration():
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        for job, found in zip(CASES, pool.map(study, CASES), strict=True):
            check_rates(job, found)
            assert found == RECORDED[job], job


# Additional stress check, outside the grid above. With identical marks and equal expected
# costs, only B has a rare expensive tail. These are observed errors, not acceptable limits.
ONE_SIDED_TAIL = {80: (525, 0), 200: (228, 0), 500: (89, 3)}
MORE_DRAWS = (528, 0)


def test_the_methodology_reports_both_directions_of_the_stress_check():
    lines = DOCS.read_text(encoding="utf-8").splitlines()
    for n, (yes, no) in ONE_SIDED_TAIL.items():
        assert f"| {n} | {yes} ({yes / 2000:.2%}) | {no} ({no / 2000:.2%}) |" in lines
    assert f"{MORE_DRAWS[0]} of 2,000 ({MORE_DRAWS[0] / 2000:.2%})" in " ".join(lines)


def asymmetric_errors(n, draws=DRAWS, tests=2_000):
    marks = {f"t{i:03d}": 1 for i in range(n)}
    yes = no = 0
    for seed in range(tests):
        rng = random.Random(f"worth/asymmetric/{n}/{seed}")
        ca, cb = {}, {}
        for t in marks:
            shared = rng.gauss(0, 1)
            x = math.exp(0.7 * math.sqrt(0.5) * (shared + rng.gauss(0, 1)))
            y = math.exp(0.7 * math.sqrt(0.5) * (shared + rng.gauss(0, 1)))
            ca[t] = TaskCost(x, USD, False)
            cb[t] = TaskCost(y * (30 if rng.random() < 0.02 else 1) / 1.58, USD, False)
        row = measure(marks, marks, ca, cb, seed, draws)
        assert row["decision"] == "not_settled"
        if row["interval"] is not None:
            low, high = row["interval"]
            yes += low > 0
            no += high < 0
    return yes, no


def test_small_one_sided_tail_replay():
    # The first 20 seeded samples already expose intervals on the wrong side of zero.
    assert asymmetric_errors(80, tests=20) == (4, 0)


@pytest.mark.skipif(not os.environ.get("OPENBENCH_RUN_CALIBRATION"), reason="set OPENBENCH_RUN_CALIBRATION=1")
def test_reproduce_the_limit_with_one_sided_tail():
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        # Repeat the very same 80-task samples with ten times as many bootstrap draws.
        extra = pool.submit(asymmetric_errors, 80, 10_000)
        for n, errors in zip(ONE_SIDED_TAIL, pool.map(asymmetric_errors, ONE_SIDED_TAIL), strict=True):
            assert errors == ONE_SIDED_TAIL[n], n
        assert extra.result() == MORE_DRAWS
