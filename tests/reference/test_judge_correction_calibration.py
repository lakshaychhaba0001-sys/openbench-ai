"""Simulation of the corrected solved rate (``openbench.judge_check.corrected_rates``).

Two invented models answer ``tasks`` tasks. People's result is the truth. The judge calls a solved
answer solved with probability ``sees_solved``, and an unsolved one solved with probability
``too_kind``, so it can be kinder to one model than to the other. People mark a random part.

A 95% interval passes when it holds the truth in 93% to 97% of 2,000 tries. ``RECORDED`` holds what
came out, including the settings that fall short; ``docs/statistical_methodology.md`` prints the
same numbers, next to a wider study. The full grid takes about 20 minutes:

    OPENBENCH_RUN_CALIBRATION=1 python -m pytest tests/reference/test_judge_correction_calibration.py

``OPENBENCH_RUN_SLOW=1`` repeats only the main setting, and the normal run a shorter version of it.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import pytest

from openbench.judge_check import corrected_rates

DOCS = Path(__file__).resolve().parents[2] / "docs" / "statistical_methodology.md"
SEED = 20261223
TRIES = 2_000
RESAMPLES = 1_000


@dataclass(frozen=True)
class Setting:
    solved: tuple[float, float]       # true solved rate of model a and model b
    too_kind: tuple[float, float]     # P(judge says solved | not solved)
    sees_solved: tuple[float, float]  # P(judge says solved | solved)
    tasks: int = 200
    left_open: tuple[float, float] = (0.0, 0.0)  # share of the wrong answers that people leave open


SETTINGS = {
    "kind_to_one": Setting((0.6, 0.6), (0.05, 0.4), (0.95, 0.95)),
    "slightly_kind": Setting((0.7, 0.6), (0.1, 0.25), (0.95, 0.95)),
    "careful_judge": Setting((0.7, 0.6), (0.05, 0.05), (0.97, 0.97)),
    "nearly_all_solved": Setting((0.9, 0.85), (0.1, 0.4), (0.95, 0.98)),
    "many_tasks": Setting((0.9, 0.85), (0.1, 0.4), (0.95, 0.98), tasks=1_000),
    # The truth is at one end of the range: every open answer is wrong.
    "few_open": Setting((0.6, 0.6), (0.05, 0.4), (0.95, 0.95), left_open=(0.0, 0.1)),
    "many_open": Setting((0.7, 0.6), (0.1, 0.25), (0.95, 0.95), left_open=(0.0, 0.5)),
    "open_for_both": Setting((0.7, 0.6), (0.05, 0.05), (0.97, 0.97), left_open=(0.2, 0.2)),
}


def one_try(setting: Setting, marked: int, rng: random.Random) -> tuple[dict, dict]:
    judge: dict[str, dict[str, float]] = {"a": {}, "b": {}}
    people: dict[str, dict[str, float | None]] = {"a": {}, "b": {}}
    # Tasks are independent of each other, so the first ``marked`` ones are a random draw.
    for i in range(setting.tasks):
        shared = rng.random()  # half of the tasks are equally hard for both models
        alike = rng.random() < 0.5
        for k, arm in enumerate("ab"):
            truth = (shared if alike else rng.random()) < setting.solved[k]
            chance = setting.sees_solved[k] if truth else setting.too_kind[k]
            judge[arm][f"t{i:04d}"] = float(rng.random() < chance)
            if i < marked:
                left_open = not truth and setting.left_open[k] and rng.random() < setting.left_open[k]
                people[arm][f"t{i:04d}"] = None if left_open else float(truth)
    return judge, people


def simulate(name: str, marked: int, tries: int = TRIES, resamples: int = RESAMPLES) -> dict[str, float]:
    """Coverage of the three intervals (a, b, b minus a) and the average difference b minus a."""
    setting = SETTINGS[name]
    truth = (*setting.solved, setting.solved[1] - setting.solved[0])
    rng = random.Random(f"{SEED}|{name}|{marked}")
    held = [0, 0, 0]
    plain, corrected = [], []
    for seed in range(tries):
        judge, people = one_try(setting, marked, rng)
        result = corrected_rates(judge, people, sampling="simple_random_tasks", analysis_seed=seed, resamples=resamples)
        pair = result["pairs"][0]
        intervals = [*(m["interval"] for m in result["models"]), pair["interval"]]
        for k, (low, high) in enumerate(intervals):
            held[k] += low - 1e-9 <= truth[k] <= high + 1e-9
        plain.append(pair["judge_difference"])
        corrected.append(pair["corrected_difference"])
    return {
        "a": round(100 * held[0] / tries, 1),
        "b": round(100 * held[1] / tries, 1),
        "difference": round(100 * held[2] / tries, 1),
        "plain": round(100 * math.fsum(plain) / tries, 1),
        "corrected": round(100 * math.fsum(corrected) / tries, 1),
    }


#: (setting, marked tasks): results of ``simulate`` with TRIES and RESAMPLES.
RECORDED = {
    ("kind_to_one", 30): {"a": 94.5, "b": 93.3, "difference": 93.9, "plain": 14.0, "corrected": -0.1},
    ("kind_to_one", 50): {"a": 94.5, "b": 94.0, "difference": 94.7, "plain": 14.1, "corrected": 0.2},
    ("kind_to_one", 100): {"a": 95.6, "b": 95.2, "difference": 95.3, "plain": 14.0, "corrected": -0.1},
    ("slightly_kind", 30): {"a": 92.8, "b": 92.8, "difference": 94.7, "plain": -2.5, "corrected": -10.0},
    ("slightly_kind", 50): {"a": 94.5, "b": 95.6, "difference": 94.8, "plain": -2.5, "corrected": -9.8},
    ("slightly_kind", 100): {"a": 95.7, "b": 95.2, "difference": 95.4, "plain": -2.5, "corrected": -10.1},
    ("careful_judge", 30): {"a": 93.8, "b": 93.8, "difference": 93.0, "plain": -9.1, "corrected": -10.1},
    ("careful_judge", 50): {"a": 95.1, "b": 95.1, "difference": 95.3, "plain": -9.2, "corrected": -10.0},
    ("careful_judge", 100): {"a": 95.0, "b": 96.2, "difference": 95.8, "plain": -9.2, "corrected": -9.8},
    ("nearly_all_solved", 30): {"a": 91.7, "b": 89.0, "difference": 92.2, "plain": 2.9, "corrected": -4.9},
    ("nearly_all_solved", 50): {"a": 94.6, "b": 94.5, "difference": 94.5, "plain": 2.9, "corrected": -5.0},
    ("nearly_all_solved", 100): {"a": 95.3, "b": 95.1, "difference": 95.3, "plain": 2.9, "corrected": -5.1},
    ("many_tasks", 50): {"a": 89.2, "b": 92.3, "difference": 92.8, "plain": 2.7, "corrected": -4.9},
    ("many_tasks", 100): {"a": 93.7, "b": 93.5, "difference": 93.7, "plain": 2.8, "corrected": -5.0},
}


#: With open answers the range can only be too wide, because the truth lies between its ends. In the first two
#: settings every open answer is wrong, so the truth is at one end for the difference. In the third, both models have
#: some, so it is at one end for each rate and in the middle for the difference. The middle of the range,
#: ``corrected``, isn't the true difference then.
RECORDED_OPEN = {
    ("few_open", 50): {"a": 94.5, "b": 95.2, "difference": 95.2, "plain": 14.1, "corrected": 2.2},
    ("few_open", 100): {"a": 95.7, "b": 94.9, "difference": 95.7, "plain": 14.0, "corrected": 2.0},
    ("many_open", 50): {"a": 94.8, "b": 93.7, "difference": 94.0, "plain": -2.5, "corrected": 0.3},
    ("many_open", 100): {"a": 95.5, "b": 94.3, "difference": 95.0, "plain": -2.4, "corrected": 0.1},
    ("open_for_both", 50): {"a": 96.0, "b": 94.5, "difference": 99.5, "plain": -9.2, "corrected": -8.9},
    ("open_for_both", 100): {"a": 93.9, "b": 95.2, "difference": 99.9, "plain": -9.3, "corrected": -9.1},
}


def passes(row: dict[str, float]) -> bool:
    return all(93.0 <= row[key] <= 97.0 for key in ("a", "b", "difference"))


def test_main_setting_passes_with_30_marked_tasks():
    row = RECORDED["kind_to_one", 30]
    assert passes(row)
    assert row["plain"] > 13            # the judge puts model b 14 points ahead of an equal one
    assert abs(row["corrected"]) < 0.5  # and the correction takes that away


def test_which_settings_pass_and_which_fall_short():
    assert {key for key, row in RECORDED.items() if not passes(row)} == {
        ("slightly_kind", 30),
        ("nearly_all_solved", 30),
        ("many_tasks", 50),
    }


def test_corrected_difference_is_right_on_average_in_every_setting():
    for (name, marked), row in RECORDED.items():
        a, b = SETTINGS[name].solved
        assert row["corrected"] == pytest.approx(100 * (b - a), abs=0.5), (name, marked)


def test_the_interval_with_open_answers_holds_the_truth():
    for (name, marked), row in RECORDED_OPEN.items():
        assert min(row["a"], row["b"], row["difference"]) >= 93.0, (name, marked)
        assert name == "open_for_both" or row["difference"] <= 97.0  # and isn't wider than it has to be


def test_docs_print_the_recorded_numbers():
    text = DOCS.read_text(encoding="utf-8")
    for (name, marked), row in {**RECORDED, **RECORDED_OPEN}.items():
        cells = f"{row['a']:.1f}% / {row['b']:.1f}% / {row['difference']:.1f}%"
        assert cells in text, (name, marked)


def test_short_simulation():
    row = simulate("kind_to_one", 30, tries=200, resamples=300)
    assert row["plain"] > 12
    assert abs(row["corrected"]) < 2.5  # four standard errors
    assert min(row["a"], row["b"], row["difference"]) >= 88


def test_short_simulation_with_open_answers():
    row = simulate("many_open", 50, tries=150, resamples=300)
    assert min(row["a"], row["b"], row["difference"]) >= 86


@pytest.mark.skipif(not os.environ.get("OPENBENCH_RUN_SLOW"), reason="set OPENBENCH_RUN_SLOW=1")
def test_main_setting_repeats_exactly():
    assert simulate("kind_to_one", 30) == RECORDED["kind_to_one", 30]


@pytest.mark.skipif(not os.environ.get("OPENBENCH_RUN_SLOW"), reason="set OPENBENCH_RUN_SLOW=1")
def test_a_setting_with_open_answers_repeats_exactly():
    assert simulate("many_open", 50) == RECORDED_OPEN["many_open", 50]


@pytest.mark.skipif(not os.environ.get("OPENBENCH_RUN_CALIBRATION"), reason="set OPENBENCH_RUN_CALIBRATION=1")
@pytest.mark.parametrize(("name", "marked"), [*RECORDED, *RECORDED_OPEN])
def test_full_grid_repeats_exactly(name, marked):
    assert simulate(name, marked) == {**RECORDED, **RECORDED_OPEN}[name, marked]
