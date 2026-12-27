"""How often the note on split marks stands beside right and wrong results (openbench.people_verdict.leans_to).

Two people mark every answer. Each of them slips on 1 in 20 answers, and takes a share of some models' wrong answers
for right. Tasks on which they are split are left out. The note says that the result rests on leaving them out. With
three models or more, one model often has clearly more split answers than another one by chance. So the note also asks
that splits this uneven are rare by chance, and "before" is without that.

The slow part runs with OPENBENCH_RUN_SLOW=1. It needs no extra library.
"""

from __future__ import annotations

import os
import random
from dataclasses import replace

import pytest
from test_verdict_calibration import TEMPLATE, step_p_tie

from openbench import people_verdict, verdict
from openbench.people_verdict import MORE_SPLITS, UNEVEN_SPLITS, leans_to, settled_against
from openbench.verdict import SPLIT, OutcomeDetails, decide, result_holds

slow = pytest.mark.skipif(not os.environ.get("OPENBENCH_RUN_SLOW"), reason="set OPENBENCH_RUN_SLOW=1")
SLIP = 0.05


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """Skip what doesn't change the decision: exact digits of p_tie and the number of extra tasks."""
    monkeypatch.setattr(
        verdict, "_tie_test",
        lambda only_b, only_a, n, gap, alpha: replace(TEMPLATE, p_tost=step_p_tie(only_b, only_a, n, gap, alpha)),
    )
    monkeypatch.setattr(verdict, "_more_tasks", lambda *args: (None, False))


def note(payload, people, outcomes, why) -> bool:
    """Whether the note stands beside this result."""
    for arm in leans_to(people, [m["arm_id"] for m in payload["models"] if m["candidate"]]):
        settled = outcomes if payload["outcome"] == "better" else settled_against(outcomes, why, arm)
        if not result_holds(payload, settled, OutcomeDetails()):
            return True
    return False


def shares(monkeypatch, tasks: int, gap: float, solved: tuple[float, ...], fooled: tuple[float, ...], tests: int, seed: int):
    """``{outcome: (share of tests with it, share of these with the note before, and now)}``."""
    rng = random.Random(seed)
    arms = [chr(ord("a") + i) for i in range(len(solved))]
    seen: dict[str, list[int]] = {}
    for _ in range(tests):
        outcomes: dict[str, dict[str, float | None]] = {a: {} for a in arms}
        why: dict[str, dict[str, str]] = {a: {} for a in arms}
        for t in range(tasks):
            hard = rng.random()
            for a, rate, share in zip(arms, solved, fooled, strict=True):
                right = (hard if rng.random() < 0.5 else rng.random()) < rate
                marks = [rng.random() >= SLIP if right else rng.random() < share for _ in range(2)]
                outcomes[a][f"t{t}"] = float(marks[0]) if marks[0] == marks[1] else None
                if marks[0] != marks[1]:
                    why[a][f"t{t}"] = SPLIT
        splits = {a: len(why[a]) for a in arms}
        if max(splits.values()) >= max(UNEVEN_SPLITS, 2 * min(splits.values())):
            continue  # then the split answers count as open, and there is no note
        kept = [t for t in outcomes["a"] if all(row[t] is not None for row in outcomes.values())]
        payload = decide({a: {t: row[t] for t in kept} for a, row in outcomes.items()}, gap=gap, resamples=1)
        if payload["outcome"] == "not_settled":
            continue
        people = {"split_counts_as_open": False, "split_answers": splits}
        counts = seen.setdefault(payload["outcome"], [0, 0, 0])
        counts[0] += 1
        with monkeypatch.context() as patch:
            patch.setattr(people_verdict, "SPLITS_BY_CHANCE", 1.0)
            counts[1] += note(payload, people, outcomes, why)
        counts[2] += note(payload, people, outcomes, why)
    return {outcome: (n / tests, before / n, now / n) for outcome, (n, before, now) in seen.items()}


def test_the_note_stands_beside_fewer_right_ties_of_three_models(monkeypatch):
    said, before, now = shares(monkeypatch, 100, 0.2, (0.8, 0.8, 0.8), (SLIP,) * 3, 60, seed=1)["tied"]
    assert said > 0.3 and before > 0.15 and now < before / 2


def test_two_models_keep_their_rule(monkeypatch):
    _, before, now = shares(monkeypatch, 100, 0.2, (0.8, 0.8), (SLIP,) * 2, 60, seed=2)["tied"]
    assert before == now > 0
    assert MORE_SPLITS == 1.5


THIRD = 1 / 3


@slow
@pytest.mark.parametrize(("tasks", "gap", "solved", "fooled", "outcome", "at_most"), [
    pytest.param(200, 0.15, (0.8,) * 3, (SLIP,) * 3, "tied", 0.25, id="right-tie-of-three"),
    pytest.param(200, 0.15, (0.8,) * 4, (SLIP,) * 4, "tied", 0.2, id="right-tie-of-four"),
    pytest.param(100, 0.1, (0.85, 0.6, 0.6), (SLIP,) * 3, "better", 0.05, id="right-winner-of-three"),
    pytest.param(100, 0.1, (0.85, 0.6, 0.6, 0.6), (SLIP,) * 4, "better", 0.05, id="right-winner-of-four"),
])
def test_right_results_with_the_note(monkeypatch, tasks, gap, solved, fooled, outcome, at_most):
    said, before, now = shares(monkeypatch, tasks, gap, solved, fooled, 300, seed=11)[outcome]
    assert said > 0.2 and now <= at_most and now <= 0.7 * before


@slow
@pytest.mark.parametrize(("tasks", "gap", "solved", "fooled", "outcome"), [
    pytest.param(200, 0.15, (0.75, 0.6, 0.6), (SLIP, SLIP, 0.25), "tied", id="wrong-tie"),
    pytest.param(200, 0.15, (0.75, 0.75, 0.6), (SLIP, SLIP, 0.25), "tied", id="wrong-tie-of-the-last"),
    pytest.param(200, 0.1, (0.6,) * 3, (SLIP, THIRD, SLIP), "better", id="wrong-winner"),
])
def test_wrong_results_keep_the_note(monkeypatch, tasks, gap, solved, fooled, outcome):
    said, before, now = shares(monkeypatch, tasks, gap, solved, fooled, 1_500, seed=12)[outcome]
    assert said > 0.01 and now >= 0.7 and now >= before - 0.1
