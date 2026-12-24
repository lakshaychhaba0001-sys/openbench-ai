"""How often the 95% range of a cost difference holds the true difference (openbench.cost_difference).

Token counts are invented: many short answers and a few long ones, for two models on the same tasks.
A normal run checks one easy and one hard case. The whole table takes about 10 minutes of computing:

    OPENBENCH_RUN_CALIBRATION=1 pytest tests/reference/test_cost_difference_calibration.py
"""

from __future__ import annotations

import math
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from openbench.cost_difference import MIN_TASKS, cost_difference
from openbench.spend import TaskCost

SIZES = (80, 100, 200)
TESTS = 2_000
DOCS = Path(__file__).resolve().parents[2] / "docs" / "statistical_methodology.md"

#: name in the docs: (spread of the length, chance of a very long answer, times longer, price of B to A)
CASES = {
    "short answers": (0.5, 0.0, 1, 3.0),
    "short and long answers": (1.0, 0.0, 1, 3.0),
    "short and long answers, same cost": (1.0, 0.0, 1, 1.0),
    "a few very long answers": (1.5, 0.0, 1, 3.0),
    "1 answer in 20 is 20 times longer": (0.7, 0.05, 20, 3.0),
    "1 answer in 50 is 30 times longer": (0.7, 0.02, 30, 3.0),
}
#: Share of 2,000 invented tests whose range held the true difference, by number of tasks.
RECORDED = {
    "short answers": (0.9645, 0.9565, 0.959),
    "short and long answers": (0.9515, 0.9525, 0.95),
    "short and long answers, same cost": (0.9665, 0.97, 0.9555),
    "a few very long answers": (0.9145, 0.906, 0.9175),
    "1 answer in 20 is 20 times longer": (0.8885, 0.9045, 0.945),
    "1 answer in 50 is 30 times longer": (0.827, 0.842, 0.8845),
}


def invented(rng: random.Random, tasks: int, case: str) -> tuple[dict[str, TaskCost], dict[str, TaskCost]]:
    spread, rare, longer, price = CASES[case]
    a, b = {}, {}
    for i in range(tasks):
        shared = rng.gauss(0, 1)  # a task that needs a long answer needs it from both models
        for costs, rate in ((a, 1.0), (b, price)):
            tokens = 400 * math.exp(spread * math.sqrt(0.5) * (shared + rng.gauss(0, 1)))
            tokens *= longer if rng.random() < rare else 1
            costs[f"t{i:03d}"] = TaskCost(rate * tokens / 1e6, frozenset({"USD"}), False)
    return a, b


def share_held(job: tuple[str, int, int]) -> float:
    case, tasks, tests = job
    spread, rare, longer, price = CASES[case]
    true = 400e-6 * math.exp(spread**2 / 2) * (1 + rare * (longer - 1)) * (price - 1)
    rng, held = random.Random(f"{case}/{tasks}"), 0
    for test in range(tests):
        a, b = invented(rng, tasks, case)
        row = cost_difference(a, b, arm_a="a", arm_b="b", task_ids=a, resamples=1_000, analysis_seed=test)
        held += row["interval"][0] <= true <= row["interval"][1]
    return held / tests


@pytest.mark.parametrize("case", ["short answers", "1 answer in 50 is 30 times longer"], ids=["short", "rare-long"])
def test_a_short_run_agrees_with_the_recorded_table(case) -> None:
    recorded = RECORDED[case][0]
    assert share_held((case, SIZES[0], 200)) == pytest.approx(recorded, abs=4 * math.sqrt(recorded * (1 - recorded) / 200))


def test_the_table_in_the_docs_is_the_recorded_one() -> None:
    text = DOCS.read_text(encoding="utf-8")
    for case, shares in RECORDED.items():
        row = re.search(rf"^\| {re.escape(case)}[^|]*\| (.+) \|$", text, re.M | re.I)
        assert row and row[1].split(" | ") == [f"{100 * share:.0f}%" for share in shares], case


def test_the_fewest_tasks_keep_the_range_near_what_it_says() -> None:
    """The rule behind MIN_TASKS: right 9 times in 10 or more, unless rare answers cost very much more."""
    assert SIZES[0] == MIN_TASKS
    assert all(share >= 0.9 for case, shares in RECORDED.items() if "times longer" not in case for share in shares)


def test_the_range_is_the_one_that_numpy_gets() -> None:
    np = pytest.importorskip("numpy")
    a, b = invented(random.Random(7), 80, "short and long answers")
    row = cost_difference(a, b, arm_a="a", arm_b="b", task_ids=a, resamples=20_000)
    d = np.array([b[t].amount - a[t].amount for t in sorted(a)])
    drawn = d[np.random.default_rng(1).integers(0, 80, size=(20_000, 80))]
    unit = d.std(ddof=1) / math.sqrt(80)
    t = (drawn.mean(1) - d.mean()) / (drawn.std(1, ddof=1) / math.sqrt(80))
    low, high = np.percentile(t, [2.5, 97.5])
    both = np.percentile(abs(t), 95)
    expected = [d.mean() - max(high, both) * unit, d.mean() + max(-low, both) * unit]
    assert row["interval"] == pytest.approx(expected, abs=0.1 * unit)


@pytest.mark.skipif(not os.environ.get("OPENBENCH_RUN_CALIBRATION"), reason="set OPENBENCH_RUN_CALIBRATION=1")
def test_the_whole_table() -> None:
    jobs = [(case, tasks, TESTS) for case in CASES for tasks in SIZES]
    with ProcessPoolExecutor() as pool:
        shares = dict(zip(jobs, pool.map(share_held, jobs), strict=True))
    found = {case: tuple(shares[case, tasks, TESTS] for tasks in SIZES) for case in CASES}
    for case, shares in RECORDED.items():
        assert found[case] == pytest.approx(shares, abs=0.002), case
