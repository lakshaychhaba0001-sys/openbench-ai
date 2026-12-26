"""The maths set with marks for each step, and its results worked out a second time."""

from __future__ import annotations

import re
from fractions import Fraction
from itertools import pairwise, product
from math import exp, factorial, log
from pathlib import Path

import pytest

from openbench.checklist import marks_available, score_checklist
from openbench.dataset import DatasetLoader
from openbench.quality import DatasetAuditor

ROOT = Path(__file__).resolve().parents[1]
STEPS = ROOT / "datasets/mathematics_steps/steps.jsonl"
PROOF = "mathematics_048"
SEVERAL_RESULTS = "mathematics_051"


@pytest.fixture(scope="module")
def records():
    return {record.id: record for record in DatasetLoader.load(STEPS)}


def test_every_task_keeps_the_rules_of_the_set(records):
    assert list(records) == [f"mathematics_{n:03d}" for n in range(36, 56)]
    assert [record.difficulty for record in records.values()] == ["easy"] * 5 + ["medium"] * 9 + ["hard"] * 6
    for record in records.values():
        assert record.category == "mathematics"
        assert record.has_reference
        assert 3 <= len(record.checklist) <= 6, record.id
        assert record.prompt.endswith("Show your working.") == (record.id != PROOF)
        must_pass = [point.id for point in record.checklist if point.must_pass]
        expected = {PROOF: ["remainders"], SEVERAL_RESULTS: ["one", "none", "infinite"]}
        assert must_pass == expected.get(record.id, ["final"]), record.id
        assert all(point.marks for point in record.checklist), record.id


def test_a_slip_in_the_result_keeps_most_marks_but_is_not_solved(records):
    for record in records.values():
        found = {point.id: True for point in record.checklist}
        assert score_checklist(record.checklist, found)["solved"]
        if record.id in (PROOF, SEVERAL_RESULTS):
            continue
        slip = score_checklist(record.checklist, {**found, "final": False})
        assert not slip["solved"]
        assert slip["marks_earned"] / marks_available(record.checklist) >= 0.6, record.id
        guess = score_checklist(record.checklist, {**dict.fromkeys(found, False), "final": True})
        assert not guess["solved"], record.id


def test_the_older_maths_folder_keeps_its_35_tasks():
    assert len(DatasetLoader.load(ROOT / "datasets/mathematics")) == 35


def test_audit_of_the_set_finds_only_its_size():
    report = DatasetAuditor().audit(STEPS).to_dict()
    assert {finding["check_id"] for finding in report["findings"]} == {"DQ013"}


def test_the_catalog_page_gives_each_level_its_tasks(records):
    page = (ROOT / "docs/dataset_catalog.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `(easy|medium|hard)` \| (\d{3}) to (\d{3}) \|", page, flags=re.MULTILINE)
    assert len(rows) == 3
    for level, first, last in rows:
        ids = [record.id[-3:] for record in records.values() if record.difficulty == level]
        assert (ids[0], ids[-1]) == (first, last)


# -- every result once more, from the task's text alone: by search, counting, exact fractions or
#    small steps, and never by the route of the sample answer ---------------------------------


def _bike():
    original = next(Fraction(cents, 100) for cents in range(100_000) if cents * 85 == 57_800 * 100)
    return f"{float(original - 578 * Fraction(9, 10)):.2f}"


def _quizzes():
    sixth = next(x for x in range(999) if Fraction(5 * 72 + x, 6) == 75)
    return str(next(x for x in range(999) if Fraction(5 * 72 + sixth + x, 7) >= 76))


def _slabs():
    path = sum(not (3 <= x < 31 and 3 <= y < 21) for x in range(34) for y in range(24))
    return str(-(-path // 12) * 27)


def _lake():
    distance = next(d for d in range(1, 999) if Fraction(d, 20) + Fraction(d, 12) == 4)
    return str(Fraction(2 * distance, 4))


def _shares():
    fits = [(a, a + 30, 2 * (a + 30)) for a in range(391) if a + a + 30 + 2 * (a + 30) == 390]
    assert len(fits) == 1
    return fits[0]


def _hall():
    rows = seats = 0
    while seats < 930:
        rows += 1
        last = 18 + 3 * (rows - 1)
        seats += last
    assert (rows, seats) == (20, 930)
    return str(last)


def _bags():
    draws = [("A", c) for _ in range(2) for c in "RRRBB"] + [("B", c) for _ in range(4) for c in "RBBBB"]
    red = [bag for bag, colour in draws if colour == "R"]
    return str(Fraction(red.count("A"), len(red)))


def _codes():
    return str(sum(1 in code and 6 in code for code in product(range(1, 7), repeat=4)))


def _root():
    # sqrt(2x + 7) - (x - 4) is concave, so it has at most two zeros. Both sides are compared exactly.
    fits = [q for q in (Fraction(n, 4) for n in range(-14, 400)) if q >= 4 and 2 * q + 7 == (q - 4) ** 2]
    return "x = " + str(*fits)


def _tangents():
    # P = (0, y) lies on the tangent at A = (5, 12) when P - A is perpendicular to A.
    y = next(Fraction(n, 12) for n in range(999) if -5 * 5 + (Fraction(n, 12) - 12) * 12 == 0)
    return str(y - 12)


def _three_solutions():
    def count(k):
        values = [x**3 - 6 * x * x + 9 * x + 2 - k for x in (-1000, 1, 3, 1000)]
        return values.count(0) + sum(a * b < 0 for a, b in pairwise(values))

    inside = [k for k in (Fraction(n, 10) for n in range(-99, 199)) if count(k) == 3]
    assert (inside[0], inside[-1]) == (Fraction(21, 10), Fraction(59, 10)) and len(inside) == 39
    return "2 < k < 6"


def _area():
    width = 5 / 20_000
    strips = sum(abs(x + 4 - (x * x - 2 * x)) for x in (-1 + (n + 0.5) * width for n in range(20_000)))
    assert strips * width == pytest.approx(125 / 6, abs=1e-6)
    return "125/6"


def _inequality():
    grid = [Fraction(n, 20) for n in range(-300, 301) if n != -20]
    assert [x for x in grid if (x - 3) / (x + 1) >= 2] == [x for x in grid if -5 <= x < -1]
    return "-5 <= x < -1"


def _integral():
    n = 1000
    values = [(3 * k / n + 1) * exp(2 * k / n) for k in range(n + 1)]
    simpson = (values[0] + values[-1] + 4 * sum(values[1:-1:2]) + 2 * sum(values[2:-1:2])) / (3 * n)
    assert simpson == pytest.approx((5 * exp(2) + 1) / 4, abs=1e-9)
    return "(5e^2 + 1)/4"


def _matrix():
    x, y = 4, 1
    for n in range(30):
        assert (x, y) == (3 * 5**n + 2**n, 3 * 5**n - 2 ** (n + 1))
        x, y = 4 * x + y, 2 * x + 3 * y
    return "(3 x 5^n + 2^n, 3 x 5^n - 2"  # The rest is written as 2^(n+1) or as 2 x 2^n.


def _divisible():
    return str(sum(n * (n + 1) % 35 == 0 for n in range(1, 201)))


def _limit():
    x = Fraction(1, 10**9)
    top = sum((3 * x) ** n / factorial(n) for n in range(2, 9))
    bottom = -sum((-1) ** n * (2 * x) ** (2 * n) / factorial(2 * n) for n in range(1, 6))
    assert abs(top / bottom - Fraction(9, 4)) < Fraction(1, 10**8)
    return "9/4"


def _tank():
    salt, minutes, step = 10.0, 0.0, 0.001
    while salt < 25:
        middle = salt + step / 2 * (4 * 0.15 - 4 * salt / 200)
        salt += step * (4 * 0.15 - 4 * middle / 200)
        minutes += step
    assert minutes == pytest.approx(50 * log(4), abs=0.01)
    return str(round(minutes))


RESULTS = {
    36: _bike, 37: _quizzes, 38: _slabs, 39: _lake, 41: _hall, 42: _bags, 43: _codes, 44: _root, 45: _tangents,
    46: _three_solutions, 47: _area, 49: _inequality, 50: _integral, 52: _matrix, 53: _divisible, 54: _limit,
    55: _tank,
}


@pytest.mark.parametrize("number", RESULTS)
def test_the_result_holds_when_it_is_worked_out_in_another_way(records, number):
    record = records[f"mathematics_{number:03d}"]
    result = re.compile(r"(?<![\w.])" + re.escape(RESULTS[number]()) + r"(?![\w/]|\.\d)")
    final = next(point for point in record.checklist if point.id == "final")
    assert result.search(final.text), final.text
    assert result.search(record.expected_answer)


def test_the_shares_hold(records):
    ana, ben, chen = _shares()
    record = records["mathematics_040"]
    assert record.checklist[-1].text == f"Says that Ana gets {ana}, Ben {ben} and Chen {chen} euros"
    assert f"Ana gets {ana} euros, Ben gets {ben} euros and Chen gets {chen} euros" in record.expected_answer


def test_the_claim_of_the_proof_holds():
    # The sum modulo 25 depends only on n modulo 25.
    assert {sum((n + k) ** 2 for k in range(5)) % 25 for n in range(25)} == {5, 10, 15}


def test_the_cases_of_the_linear_system_hold():
    first, second = (1, 1, 1), (1, 2, 3)
    for a in range(-9, 10):
        third = (1, 3, a)
        determinant = sum(
            first[i] * (second[(i + 1) % 3] * third[(i + 2) % 3] - second[(i + 2) % 3] * third[(i + 1) % 3])
            for i in range(3)
        )
        assert (determinant != 0) == (a != 5)  # Exactly one solution, whatever b is.
    # For a = 5 the left side of the third equation is twice the second minus the first. So it fits the
    # other two only when b is twice 3 minus 2, and then the solutions of those two are all solutions.
    assert tuple(2 * q - p for p, q in zip(first, second, strict=True)) == (1, 3, 5)
    assert 2 * 3 - 2 == 4
    for t in range(-9, 10):
        x, y, z = 1 + t, 1 - 2 * t, t
        assert (x + y + z, x + 2 * y + 3 * z, x + 3 * y + 5 * z) == (2, 3, 4)
