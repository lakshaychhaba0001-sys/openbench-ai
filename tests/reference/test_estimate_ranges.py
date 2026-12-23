"""Do the ranges of ``openbench.estimate`` hold the truth as often as they claim?

The jobs are invented, so this checks the arithmetic of the range, not whether the method works
on real answers. That test is in ``docs/estimating_a_big_task.md``.

Protocol, fixed before the first run:

* A job has 10 sections, 1 to 4 of them hard. Two are tested, one of each kind.
* Three worlds. ``steady``: tokens follow size closely. ``noisy``: they follow it loosely, and
  hard sections differ a lot from job to job. ``unrelated``: tokens and time have nothing to do
  with size, and one section in ten uses four times as much, so the estimates are poor.
* For each replicate, one new job is estimated with a range from 10, 11 and 20 finished jobs.
* Pass, for cost, time and marks in every cell: the share of true totals inside the range is
  at least ``0.80 - 2 * SE`` with ``SE = sqrt(0.8 * 0.2 / replicates)``, and within 4 standard
  errors of ``rank / (finished + 1)``, the exact value for split conformal ranges.

The normal suite runs 200 replicates of each world. ``OPENBENCH_RUN_SLOW=1`` runs 2,000. To print the
numbers: ``PYTHONPATH=src python tests/reference/test_estimate_ranges.py``.
"""

from __future__ import annotations

import math
import os
import random
from fractions import Fraction

import pytest

from openbench.estimate import (
    FinishedJob,
    Measured,
    Part,
    choose_parts,
    conformal_rank,
    predict_whole,
    replay_finished_job,
)
from openbench.performance import PricingConfig

WORLDS = ("steady", "noisy", "unrelated")
FINISHED = (10, 11, 20)
QUANTITIES = {"cost": "actual_cost", "seconds": "actual_seconds", "marks_share": "actual_marks_share"}
PRICES = PricingConfig(prompt_cost_per_1k_tokens=0.002, completion_cost_per_1k_tokens=0.01)
SLOW = os.environ.get("OPENBENCH_RUN_SLOW") == "1"
REPLICATES = 2000 if SLOW else 200


def invented_job(rng: random.Random, world: str) -> tuple[list[Part], list[Measured]]:
    part_noise = {"steady": 0.10, "noisy": 0.40, "unrelated": 0.30}[world]
    hard_factor = 1.4 if world == "steady" else rng.uniform(0.8, 3.0)
    job_rate = 1.4 * rng.lognormvariate(0.0, 0.2)
    job_skill = rng.uniform(0.4, 0.95)
    hard = set(rng.sample(range(10), rng.randint(1, 4)))
    parts, measured = [], []
    for i in range(10):
        size = max(50, round(rng.lognormvariate(math.log(700), 0.4)))
        output = size * job_rate * rng.lognormvariate(0.0, part_noise)
        if world == "unrelated":
            output = 1000 * rng.lognormvariate(0.0, part_noise) * (4 if rng.random() < 0.1 else 1)
        if i in hard:
            output *= hard_factor
        marks = job_skill - (0.15 if i in hard else 0.0) + rng.gauss(0.0, 0.1)
        parts.append(Part(f"s{i}", size, "hard" if i in hard else "typical"))
        measured.append(
            Measured(
                f"s{i}", 200 + 0.3 * size, output,
                1.0 + output / 50 * rng.lognormvariate(0.0, 0.15), min(1.0, max(0.0, marks)),
            )
        )
    return parts, measured


def two_tested(parts: list[Part]) -> set[str]:
    ids = {part.id for part in choose_parts(parts, 1e-6).parts}
    assert len(ids) == 2
    return ids


def finished(rng: random.Random, world: str, job_id: str) -> FinishedJob:
    parts, measured = invented_job(rng, world)
    return replay_finished_job(job_id, parts, measured, two_tested(parts), PRICES)


def run_world(world: str, replicates: int) -> dict[tuple[int, str], float]:
    """Return the share of true totals inside the range, by finished jobs and quantity."""
    inside = {(count, name): 0 for count in FINISHED for name in QUANTITIES}
    for replicate in range(replicates):
        rng = random.Random(f"openbench-estimate-v1|{world}|{replicate}")
        parts, measured = invented_job(rng, world)
        truth = replay_finished_job("new", parts, measured, two_tested(parts), PRICES)
        tested = [item for item in measured if item.part_id in two_tested(parts)]
        jobs = [finished(rng, world, f"job{i}") for i in range(max(FINISHED))]
        for count in FINISHED:
            result = predict_whole(parts, tested, PRICES, jobs[:count])
            for name, field in QUANTITIES.items():
                limits = result[name]["range"]
                inside[count, name] += limits["low"] <= getattr(truth, field) <= limits["high"]
    return {cell: hits / replicates for cell, hits in inside.items()}


def limits_for(count: int, replicates: int) -> tuple[float, float, float]:
    """Return the exact expected share and the lowest and highest share that pass."""
    exact = conformal_rank(count) / (count + 1)
    spread = 4 * math.sqrt(exact * (1 - exact) / replicates)
    lowest = max(0.80 - 2 * math.sqrt(0.8 * 0.2 / replicates), exact - spread)
    return exact, lowest, exact + spread


@pytest.mark.parametrize("world", WORLDS)
def test_ranges_hold_the_truth_about_80_percent_of_the_time(world):
    for (count, name), share in run_world(world, REPLICATES).items():
        _, lowest, highest = limits_for(count, REPLICATES)
        assert lowest <= share <= highest, (world, count, name, share)


@pytest.mark.parametrize("world", WORLDS)
def test_a_record_checked_against_itself_always_has_10_of_12_inside(world):
    """Leave-one-out counts are fixed by arithmetic, so they are no evidence for the method."""
    for seed in range(20):
        jobs = [finished(random.Random(f"loo|{world}|{seed}|{i}"), world, f"j{i}") for i in range(12)]
        errors = [max(j.actual_cost / j.predicted_cost, j.predicted_cost / j.actual_cost) for j in jobs]
        rank = conformal_rank(11)
        inside = [
            error <= sorted(errors[:i] + errors[i + 1:])[rank - 1] for i, error in enumerate(errors)
        ]
        assert sum(inside) == 10


def test_rank_and_range_match_an_independent_calculation():
    np = pytest.importorskip("numpy")
    for count in range(10, 200):
        need = Fraction(8, 10) * (count + 1)
        assert conformal_rank(count) == next(k for k in range(1, count + 1) if k >= need)
    # b is large, so that what a and c already used doesn't cut the range short.
    parts = [Part("a", 3), Part("b", 50), Part("c", 7, "hard")]
    tested = [Measured("a", 1000, 2000, 6, 0.5), Measured("c", 500, 3000, 10, 0.25)]
    generator = np.random.default_rng(7)
    for count in (10, 13, 37):
        predicted = generator.lognormal(0, 1, count)
        actual = predicted * generator.lognormal(0.1, 0.5, count)
        jobs = [
            FinishedJob(f"j{i}", float(p), float(a))
            for i, (p, a) in enumerate(zip(predicted, actual, strict=True))
        ]
        cost = predict_whole(parts, tested, PRICES, jobs)["cost"]
        scores = np.sort(np.abs(np.log(actual / predicted)))
        half_width = scores[np.argmax(np.arange(1, count + 1) >= 0.8 * (count + 1) - 1e-9)]
        assert cost["range"]["low"] == pytest.approx(cost["amount"] * np.exp(-half_width), rel=1e-12)
        assert cost["range"]["high"] == pytest.approx(cost["amount"] * np.exp(half_width), rel=1e-12)


def test_spread_of_one_record_matches_the_numbers_in_the_docs():
    """The share of new jobs inside one record's range follows a beta distribution."""
    beta = pytest.importorskip("scipy.stats").beta
    for count, low, high in ((10, 0.61, 0.96), (20, 0.66, 0.93)):
        rank = conformal_rank(count)
        middle_90 = beta(rank, count + 1 - rank).ppf([0.05, 0.95])
        assert [round(float(x), 2) for x in middle_90] == [low, high]


if __name__ == "__main__":
    for each_world in WORLDS:
        for (jobs_done, quantity), found in run_world(each_world, 2000).items():
            expected, least, most = limits_for(jobs_done, 2000)
            verdict = "pass" if least <= found <= most else "FAIL"
            print(f"{each_world:10} {jobs_done:3} {quantity:12} {found:.4f}  "
                  f"exact {expected:.4f}  allowed {least:.4f} to {most:.4f}  {verdict}")
