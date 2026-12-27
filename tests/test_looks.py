"""openbench.looks: what a test with planned early looks says, also when results are missing."""

from __future__ import annotations

import itertools
import random

import pytest

from openbench.exceptions import ConfigurationError
from openbench.looks import LookTest, look_at
from openbench.looks import tested_before as say_tested_before
from openbench.stats.sequential import BETTER, CONTINUE, NOT_SETTLED, TIED, check_looks, plan_looks


def _fill(row, values):
    """``row`` with its gaps filled from ``values``."""
    rest = iter(values)
    return [next(rest) if x is None else x for x in row]


def _usual(plan, a, b):
    """What check_looks says, from the rows of both models."""
    counts = []
    for tasks in plan.points[: plan.points.index(len(a)) + 1]:
        pairs = list(zip(a, b, strict=True))[:tasks]
        counts.append((sum(y > x for x, y in pairs), sum(x > y for x, y in pairs)))
    result = check_looks(plan, counts)
    return result.outcome, result.winner


def _rows(chance, plan, looks, rate_a, rate_b):
    size = plan.points[looks - 1]
    return [[float(chance.random() < rate) for _ in range(size)] for rate in (rate_a, rate_b)]


@pytest.mark.parametrize("looks", [3, 4, 5])
def test_without_gaps_it_is_the_calibrated_rule(looks):
    plan = plan_looks(60, looks, gap=0.2)
    chance = random.Random(looks)
    seen = set()
    for _ in range(150):
        rate = chance.choice([0.5, 0.7, 0.95])
        a, b = _rows(chance, plan, chance.randint(1, looks), rate, chance.choice([rate, 0.3, 0.97]))
        view = look_at(plan, a, b)
        assert (view.outcome, view.winner) == _usual(plan, a, b)
        assert not view.gaps_could_settle
        seen.add(view.outcome)
    assert {BETTER, TIED, CONTINUE} <= seen


def test_with_gaps_it_stops_only_if_every_way_to_fill_them_stops_the_same():
    """Compared with the plain rule on every one of the filled tables."""
    plan = plan_looks(45, 3, gap=0.25)
    chance = random.Random(7)
    seen = set()
    for _ in range(250):
        rate = chance.choice([0.6, 0.9, 1.0])
        a, b = _rows(chance, plan, chance.randint(1, 3), rate, chance.choice([rate, 0.2, 0.5, 1.0]))
        cells = [(row, i) for row in (a, b) for i in range(len(a))]
        for row, i in chance.sample(cells, chance.randint(1, 6)):
            row[i] = None
        gaps = a.count(None), b.count(None)
        results = {
            _usual(plan, _fill(a, ways[: gaps[0]]), _fill(b, ways[gaps[0]:]))
            for ways in itertools.product((0.0, 1.0), repeat=sum(gaps))
        }
        view = look_at(plan, a, b)
        if view.outcome in (BETTER, TIED):
            assert results == {(view.outcome, view.winner)}
        else:
            assert len(results) > 1 or results in ({(CONTINUE, None)}, {(NOT_SETTLED, None)})
        if view.gaps_could_settle:
            assert any(outcome in (BETTER, TIED) for outcome, _ in results)
        seen.add((view.outcome, view.gaps_could_settle))
    assert {(BETTER, False), (TIED, False), (CONTINUE, True), (CONTINUE, False)} <= seen


def test_a_gap_never_turns_a_result_into_another_when_it_is_filled_later():
    """A test that stopped with gaps still says the same after somebody has filled them."""
    plan = plan_looks(60, 3, gap=0.2)
    a, b = [0.0] * 20, [1.0] * 20
    a[3] = b[7] = None
    assert look_at(plan, a, b).outcome == BETTER
    for x, y in itertools.product((0.0, 1.0), repeat=2):
        assert look_at(plan, _fill(a, [x]), _fill(b, [y])).winner == "b"


def test_so_many_gaps_that_not_all_ways_can_be_tried_settle_nothing():
    plan = plan_looks(500, 5, gap=0.1)
    view = look_at(plan, [None] * 500, [1.0] * 250 + [None] * 250)
    assert view.outcome == NOT_SETTLED and view.gaps_could_settle


def test_the_steps_say_what_each_look_saw():
    plan = plan_looks(60, 3, gap=0.2)
    a, b = [1.0, 0.0] * 20, [1.0, 0.0] * 20
    a[0] = None
    view = look_at(plan, a, b)
    assert [step["tasks"] for step in view.steps] == [20, 40]
    assert [step["open_tasks"] for step in view.steps] == [1, 1]
    assert [step["result"] for step in view.steps] == [CONTINUE, view.outcome]


def test_the_number_of_tasks_must_be_one_of_the_looks():
    plan = plan_looks(60, 3, gap=0.2)
    for size in (0, 19, 21):
        with pytest.raises(ValueError, match="looks"):
            look_at(plan, [1.0] * size, [1.0] * size)


def _test(**changes):
    return LookTest.draw("looks_1", plan_looks(45, 3, gap=0.2), "accuracy", [f"t{i}" for i in range(45)], seed=5, **changes)


def test_the_order_is_random_and_the_same_for_the_same_seed():
    test = _test()
    assert sorted(test.order) == sorted(f"t{i}" for i in range(45))
    assert test.order != tuple(f"t{i}" for i in range(45))
    assert test == LookTest.draw("looks_1", test.plan, "accuracy", list(reversed(test.order)), seed=5)
    assert test.tasks_at(1) == test.order[:15] and test.tasks_at(3) == test.order and test.tasks_at(0) == ()


@pytest.mark.parametrize(("known", "tests", "comparisons", "start"), [
    (1, 0, 1, "1 of these 200 tasks in 1 usual comparison."),
    (12, 2, 0, "12 of these 200 tasks in 2 tests with early looks."),
    (200, 1, 3, "all of these 200 tasks in 1 test with early looks and 3 usual comparisons."),
    (0, 1, 0, "some of these 200 tasks in 1 test with early looks."),  # a plan from before they were counted
])
def test_the_sentence_says_how_many_tasks_were_known(known, tests, comparisons, start):
    text = say_tested_before(200, known, tests, comparisons)
    assert text.startswith(f"These two models were already asked {start} If you chose the models or the tasks by those answers,")
    assert text.endswith("A task that is shared by accident does no harm.") == (known != 200)


def test_a_stored_plan_comes_back_and_a_changed_one_is_refused():
    test = _test(earlier_tests=2, earlier_comparisons=1, known_tasks=7)
    block = test.to_dict(1)
    assert LookTest.from_dict(block) == test
    for name, value in (
        ("points", [10, 30, 45]), ("order", block["order"][:-1]), ("order", ["t0"] * 45), ("model", 2), ("looks", 7),
        ("alpha", 0.2), ("gap", None), ("tasks", 46),
    ):
        with pytest.raises(ConfigurationError, match="early looks"):
            LookTest.from_dict({**block, name: value})
    del block["order"]
    with pytest.raises(ConfigurationError, match="can't be read"):
        LookTest.from_dict(block)
