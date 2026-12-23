"""Can each line of the big-task test pass when estimates are good and fail when they are bad?

The test itself is in ``docs/estimating_a_big_task.md``. This file applies its lines to invented
jobs. It says how much each line can tell us, and nothing about real answers.

Protocol, fixed before the first run:

* A trial has some number of jobs, each a report of 10 sections (1 to 4 of them hard) done by two
  models. One typical and one hard section are tested.
* ``good``: tokens and time follow size closely, hard sections use 1.4 times as much, the second
  model uses 1.5 times the tokens of the first, and each model has its own level of marks in
  each job. ``between``: the same, but tokens follow size loosely and hard sections differ a lot
  from job to job. ``bad``: tokens, time and marks have nothing to do with size, kind or model, one
  section in ten uses four times as much, and a section gets all of its marks or none.
* 1,000 trials in each world. A line "means something" with a number of jobs when it passes in at
  least 80% of the good trials and in at most 10% of the bad ones.
* 12 jobs first, then 16, 20, 24, 32 and 48, to see how many each line needs.

Added after the first run, so not part of the protocol: how the results change when tokens per word
vary more or less than in ``good`` (``spread``), and when one ``bad`` model is always dearer (``dearer``).

The normal suite runs 40 trials of 12 jobs, and ``OPENBENCH_RUN_SLOW=1`` runs 1,000. To print the numbers:
``PYTHONPATH=src python tests/reference/test_estimate_trial_lines.py good`` (or ``between``, ``bad``,
``extra``).
"""

from __future__ import annotations

import math
import os
import random
import sys
from collections import Counter
from statistics import median

import pytest

from openbench.estimate import (
    FinishedJob,
    Measured,
    Part,
    choose_parts,
    conformal_rank,
    replay_finished_job,
)
from openbench.performance import PricingConfig

PRICES = PricingConfig(prompt_cost_per_1k_tokens=0.002, completion_cost_per_1k_tokens=0.01)
WORLDS = ("good", "between", "bad")
JOB_COUNTS = (12, 16, 20, 24, 32, 48)
SECTIONS = 10
OPEN = "can't tell"
TRIALS = 1000 if os.environ.get("OPENBENCH_RUN_SLOW") == "1" else 40

#: One model's result for one job: the replayed job, and the guesses that ignore size.
Result = tuple[FinishedJob, float, float]


def invented_job(
    rng: random.Random, world: str, name: str, *, spread: float | None = None, dearer: float = 1.0
) -> list[Result]:
    """Return one job as done by two models.

    ``spread`` is how much tokens per word vary from section to section (0.1 in ``good``, 0.4 in
    ``between``). ``dearer`` makes the second model of a ``bad`` job use that many times the tokens.
    """
    if spread is None:
        spread = 0.1 if world == "good" else 0.4
    hard = set(rng.sample(range(SECTIONS), rng.randint(1, 4)))
    parts = [
        Part(f"s{i}", max(50, round(rng.lognormvariate(math.log(700), 0.4))),
             "hard" if i in hard else "typical")
        for i in range(SECTIONS)
    ]
    tested = {part.id for part in choose_parts(parts, 1e-6).parts}
    hard_factor = rng.uniform(0.8, 3.0) if world == "between" else 1.4
    results = []
    for model_factor in (1.0, 1.5):
        rate = 1.4 * model_factor * rng.lognormvariate(0.0, 0.2)
        level = rng.uniform(0.4, 0.95)
        measured = []
        for part in parts:
            if world == "bad":
                output = 1000 * rng.lognormvariate(0.0, 0.6) * (4 if rng.random() < 0.1 else 1)
                output *= dearer if model_factor > 1 else 1.0
                marks = float(rng.random() < 0.6)
            else:
                output = part.size * rate * rng.lognormvariate(0.0, spread)
                output *= hard_factor if part.kind == "hard" else 1.0
                marks = min(1.0, max(0.0, level + rng.gauss(0.0, 0.1)))
            seconds = 1.0 + output / 50 * rng.lognormvariate(0.0, 0.1)
            measured.append(Measured(part.id, 200 + 0.3 * part.size, output, seconds, marks))
        job = replay_finished_job(name, parts, measured, tested, PRICES)
        seen = [item for item in measured if item.part_id in tested]
        cost = [0.002 * item.input_tokens / 1000 + 0.01 * item.output_tokens / 1000 for item in seen]
        results.append((job, SECTIONS * sum(cost) / len(cost),
                        SECTIONS * sum(item.seconds for item in seen) / len(seen)))
    return results


def off(guess: float, truth: float) -> float:
    return max(guess / truth, truth / guess)


def narrow_enough(errors: list[float]) -> bool:
    """Half of the leave-one-out ranges have a top at most 1.6 times their bottom."""
    rank = conformal_rank(len(errors) - 1)
    ratios = [sorted(errors[:i] + errors[i + 1:])[rank - 1] ** 2 for i in range(len(errors))]
    return 2 * sum(ratio <= 1.6 for ratio in ratios) >= len(errors)


def right_often_enough(calls: list[bool], right: int, of: int) -> str:
    if len(calls) < 6:
        return OPEN
    return "pass" if sum(calls) * of >= right * len(calls) else "fail"


def read_lines(trial: list[list[Result]]) -> dict[str, str]:
    """Apply the lines of the test to one trial."""
    lines: dict[str, str] = {}
    for label, field, guess in (("cost", "cost", 1), ("time", "seconds", 2)):
        narrow, better = [], []
        for model in (0, 1):
            rows = [job[model] for job in trial]
            truth = [getattr(row[0], f"actual_{field}") for row in rows]
            errors = [
                off(getattr(row[0], f"predicted_{field}"), true)
                for row, true in zip(rows, truth, strict=True)
            ]
            blind = [off(row[guess], true) for row, true in zip(rows, truth, strict=True)]
            narrow.append(narrow_enough(errors))
            better.append(median(errors) < median(blind))
        lines[f"{label}: narrow enough"] = "pass" if all(narrow) else "fail"
        lines[f"{label}: better than guessing"] = "pass" if all(better) else "fail"
    dearer, marks = [], []
    for (a, *_), (b, *_) in trial:
        if max(a.actual_cost, b.actual_cost) > 1.1 * min(a.actual_cost, b.actual_cost):
            dearer.append((a.predicted_cost - b.predicted_cost) * (a.actual_cost - b.actual_cost) > 0)
        gap = a.actual_marks_share - b.actual_marks_share
        if round(abs(gap), 9) >= 0.1:
            marks.append((a.predicted_marks_share - b.predicted_marks_share) * gap > 0)
    lines["cost: which model is dearer"] = right_often_enough(dearer, 5, 6)
    lines["marks: who did better"] = right_often_enough(marks, 8, 10)
    return lines


def run_world(
    world: str, trials: int, job_counts: tuple[int, ...], **changes: float
) -> dict[int, dict[str, Counter]]:
    found: dict[int, dict[str, Counter]] = {count: {} for count in job_counts}
    for number in range(trials):
        rng = random.Random(f"openbench-trial-lines-v1|{world}|{number}")
        jobs = [invented_job(rng, world, f"j{i}", **changes) for i in range(max(job_counts))]
        for count in job_counts:
            lines = read_lines(jobs[:count])
            for kind in ("cost", "time"):
                own = [value for name, value in lines.items() if name.startswith(kind)]
                lines[f"{kind}: every line"] = "pass" if set(own) == {"pass"} else "not passed"
            for name, value in lines.items():
                found[count].setdefault(name, Counter())[value] += 1
    return found


@pytest.fixture(scope="module")
def passed() -> dict[str, dict[str, float]]:
    """The share of trials of 12 jobs that passed each line, by world."""
    return {
        world: {name: values["pass"] / TRIALS for name, values in run_world(world, TRIALS, (12,))[12].items()}
        for world in ("good", "bad")
    }


def test_every_line_can_pass_and_can_fail(passed):
    for name, share in passed["good"].items():
        assert share >= 0.6, name
        assert passed["bad"][name] <= 0.35, name


def test_bad_estimates_never_pass_every_cost_or_time_line(passed):
    assert passed["bad"]["cost: every line"] == passed["bad"]["time: every line"] == 0


@pytest.mark.skipif(TRIALS < 1000, reason="set OPENBENCH_RUN_SLOW=1 for 1,000 trials")
def test_rates_match_the_page(passed):
    """Within 3 points, which leaves room for other computers' rounding and nothing else."""
    page = {
        "cost: narrow enough": (1.00, 0.00), "cost: better than guessing": (0.94, 0.16),
        "cost: which model is dearer": (0.99, 0.10), "cost: every line": (0.93, 0.00),
        "time: narrow enough": (0.95, 0.00), "time: better than guessing": (0.83, 0.16),
        "time: every line": (0.79, 0.00), "marks: who did better": (0.91, 0.07),
    }
    assert set(page) == set(passed["good"])
    for name, (good, bad) in page.items():
        assert passed["good"][name] == pytest.approx(good, abs=0.03), name
        assert passed["bad"][name] == pytest.approx(bad, abs=0.03), name


@pytest.mark.skipif(TRIALS < 1000, reason="set OPENBENCH_RUN_SLOW=1 for 1,000 trials")
def test_the_two_warnings_on_the_page_hold():
    uneven = run_world("good", TRIALS, (12,), spread=0.2)[12]
    assert uneven["cost: every line"]["pass"] / TRIALS == pytest.approx(0.34, abs=0.05)
    assert uneven["time: every line"]["pass"] / TRIALS == pytest.approx(0.18, abs=0.05)
    dear = run_world("bad", TRIALS, (12,), dearer=3.0)[12]
    assert dear["cost: which model is dearer"]["pass"] / TRIALS == pytest.approx(0.86, abs=0.05)
    assert dear["cost: every line"]["pass"] == 0


def test_a_line_with_fewer_than_six_jobs_cannot_tell():
    assert right_often_enough([True] * 5, 5, 6) == OPEN
    assert right_often_enough([True] * 5 + [False], 5, 6) == "pass"
    assert right_often_enough([True] * 4 + [False] * 2, 5, 6) == "fail"


def test_one_good_model_does_not_carry_the_other():
    good = invented_trial("good")
    bad = invented_trial("bad")
    assert read_lines(good)["cost: narrow enough"] == "pass"
    mixed = [[a[0], b[1]] for a, b in zip(good, bad, strict=True)]
    assert read_lines(mixed)["cost: narrow enough"] == "fail"


def invented_trial(world: str) -> list[list[Result]]:
    rng = random.Random(f"openbench-trial-lines-v1|{world}|0")
    return [invented_job(rng, world, f"j{i}") for i in range(12)]


if __name__ == "__main__":
    if sys.argv[1:] == ["extra"]:
        for size in (0.05, 0.1, 0.15, 0.2, 0.25):
            row = run_world("good", 1000, (12,), spread=size)[12]
            print(f"tokens per word vary by {size:4.0%}: every cost line "
                  f"{row['cost: every line']['pass'] / 10:5.1f}%, every time line "
                  f"{row['time: every line']['pass'] / 10:5.1f}%")
        for times in (1.0, 2.0, 3.0, 5.0):
            row = run_world("bad", 1000, (12,), dearer=times)[12]
            print(f"bad, one model {times:.0f} times as dear: which model is dearer "
                  f"{row['cost: which model is dearer']['pass'] / 10:5.1f}%, every cost line "
                  f"{row['cost: every line']['pass'] / 10:5.1f}%")
        sys.exit()
    for each_world in sys.argv[1:] or WORLDS:
        for count, lines in run_world(each_world, 1000, JOB_COUNTS).items():
            for name, values in lines.items():
                print(f"{each_world:8} {count:3} jobs  {name:30} pass {values['pass'] / 10:5.1f}%  "
                      f"can't tell {values[OPEN] / 10:5.1f}%")
