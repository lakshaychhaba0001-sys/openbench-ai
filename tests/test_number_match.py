"""number_match: judge a number by its value, not by the way it is written."""

from __future__ import annotations

import json
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from openbench import DatasetLoader
from openbench.cli import main
from openbench.dataset import DatasetRecord
from openbench.exceptions import MetricError
from openbench.metrics import (
    METRIC_REGISTRY,
    AccuracyMetric,
    FieldMatchMetric,
    MetricResult,
    NumberMatchMetric,
    create_metric,
)
from openbench.metrics.number_match import MAX_NUMBER_LENGTH, parse_number

ROOT = Path(__file__).resolve().parents[1]
MATHS_FILES = sorted((ROOT / "datasets" / "mathematics").glob("*.jsonl"))


def _record(expected: str, **metadata: Any) -> DatasetRecord:
    return DatasetRecord(
        id="num_001",
        category="mathematics",
        prompt="How much?",
        expected_answer=expected,
        metadata=metadata,
    )


def _judge(expected: str, response: str, **options: Any) -> MetricResult:
    result = NumberMatchMetric(**options).compute_item(_record(expected), response)
    assert result is not None
    assert result.score == (1.0 if result.passed else 0.0)
    return result


# --- the two faults this metric is for -------------------------------------------------------


def test_the_two_faults_of_text_matching_are_gone_and_accuracy_is_unchanged() -> None:
    record = _record("8.75")
    accuracy = AccuracyMetric()
    assert accuracy.compute_item(record, "8.750").passed is False
    assert accuracy.compute_item(record, "It is not 8.75, it is 9.").passed is True

    assert _judge("8.75", "8.750").passed is True
    assert _judge("8.75", "It is not 8.75, it is 9.").passed is False


# --- same value, other spelling --------------------------------------------------------------


@pytest.mark.parametrize(
    ("expected", "response"),
    [
        ("8.75", "8.75"),
        ("8.75", "8.750"),
        ("8.75", "35/4"),
        ("8.75", "35 / 4"),
        ("35/4", "8.75"),
        ("8.75", r"\frac{35}{4}"),
        ("8.75", r"\dfrac{ 35 }{ 4 }"),
        ("-3/4", r"\frac{-3}{4}"),
        ("-3/4", r"-\frac{3}{4}"),
        ("1250", "1,250"),
        ("1,250", "1250"),
        ("1250", "1{,}250"),
        ("1250.5", "1,250.50"),
        ("1234567", "1,234,567"),
        ("100000", "1,00,000"),
        ("1,00,000", "100,000"),
        ("1234567", "12,34,567"),
        ("12345678", "1,23,45,678"),
        ("1000000000", "1,00,00,00,000"),
        ("100000", "1{,}00{,}000"),
        ("-1234567.5", "\u221212,34,567.50"),
        ("100000", "The total comes to \u20b91,00,000."),
        ("1234567", "The answer is 12,34,567, so they can pay."),
        ("50000", "1,00,000/2"),
        ("0.5", ".5"),
        ("1500", "1.5e3"),
        ("7", "007"),
    ],
)
def test_equal_values_pass(expected: str, response: str) -> None:
    assert _judge(expected, response).passed is True


@pytest.mark.parametrize(
    ("expected", "response"),
    [
        ("1,250", "1.25"),
        ("1.25", "1,250"),
        ("1/3", "0.3333333333333333"),
        ("18", "180"),
        ("8.75", "8.7500001"),
        ("100000000000000000000000001", "100000000000000000000000000"),
    ],
)
def test_other_values_fail(expected: str, response: str) -> None:
    assert _judge(expected, response).passed is False


# --- minus signs -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "response",
    [
        "-4",
        "\u22124",  # typographic minus
        "\u20134",  # en dash
        "The change is \u22124 points.",
        "x = -4",
        "x = - 4",
        "Answer: \u2212 4",
        "$-4$",
        "(-4)",
        "**-4**",
        "-$4",
        r"\boxed{-4}",
        r"\boxed{ - 4}",
        "\u7b54\u6848\u662f-4",
        "2 - 6 = -4",
    ],
)
def test_minus_sign_is_kept(response: str) -> None:
    assert _judge("-4", response).passed is True
    assert _judge("4", response).passed is False


@pytest.mark.parametrize(
    "response",
    ["10-4", "5\u20134", "x-4", "(x)-4", "- 4 apples", "The result \u2013 4", "COVID-4"],
)
def test_a_line_between_two_things_is_not_a_minus_sign(response: str) -> None:
    assert _judge("4", response).passed is True


# --- which number counts ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "rule", "number"),
    [
        (r"So 3 + 6 = 9, giving \boxed{8.75}. Check: 1 = 1.", "boxed", "8.75"),
        (r"\boxed{1} and then \boxed{2}", "boxed", "2"),
        (r"\boxed{x_1 = 5}", "boxed", "5"),
        (r"\boxed{\displaystyle\frac{35}{4}}", "boxed", r"\frac{35}{4}"),
        (r"\boxed{12 \text{ km}^{2}}", "boxed", "12"),
        ("The answer is 9, and there were 3 steps.", "answer_marker", "9"),
        ("The Answer is **9**. I used 3 steps.", "answer_marker", "9"),
        ("**Answer:** 9 (after 3 steps)", "answer_marker", "9"),
        ("**Answer**: 9 (after 3 steps)", "answer_marker", "9"),
        ("The answer is 1. Wait, the answer is 2, not 3.", "answer_marker", "2"),
        ("3 + 4 = 7 apples in 2 bags", "answer_marker", "7"),
        ("The answer is x = 5", "answer_marker", "5"),
        ("We have 3 boxes of 4, so there are 12.", "last_number", "12"),
        ("The answer is not 8.75, it is 9.", "last_number", "9"),
        ("x != 8.75, so it must be 9", "last_number", "9"),
        ("9 is what the answer is", "last_number", "9"),
        ("The area is 12 m^2.", "last_number", "12"),
        ("It is 12, see table R2 and x_1.", "last_number", "12"),
        ("The total comes to ...12", "last_number", "12"),
        ("no idea", "none", None),
        ("", "none", None),
    ],
)
def test_the_rule_and_the_number_it_finds(response: str, rule: str, number: str | None) -> None:
    details = _judge("8.75", response).details
    assert (details["rule"], details["response_number"]) == (rule, number)


@pytest.mark.parametrize(
    ("response", "number"),
    [
        ("The answer is 19. Check: 6 \u00d7 19 - 12 = 102.", "19"),
        ("**Answer:** 19\n\nCheck: 6(19) - 12 = 102", "19"),
        ("Answer: x = - 4\nCheck: 1 = 1", "- 4"),
        ("So the answer is **19** (check: 102 = 102).", "19"),
        ("The answer is $-4$ - check: 1 = 1", "-4"),
        ("The answer is 19 because 6 \u00d7 19 - 12 = 102.", "19"),
        (r"The answer is \(\frac{35}{4}\). Check: 1 = 1", r"\frac{35}{4}"),
        ("The answer is 9. Check: 1 = 1. I hope this answer is clear.", "9"),
    ],
)
def test_a_check_after_a_plain_answer_does_not_replace_it(response: str, number: str) -> None:
    details = _judge("19", response).details
    assert (details["rule"], details["response_number"]) == ("answer_marker", number)


@pytest.mark.parametrize(
    ("response", "number"),
    [
        ("The answer is 3 \u00d7 4 = 12", "12"),
        ("The answer is 3*4 = 12", "12"),
        ("The answer is 3 x 4 = 12", "12"),
        (r"The answer is $3 \times 4 = 12$.", "12"),
        ("The answer is 7(6) = 42", "42"),
        ("The answer is 60 km \u00d7 3 = 180 km.", "180"),
        ("The answer is 5x = 45, so x = 9.", "9"),
        ("The answer is 9. No, the answer is x + 1 = 10.", "10"),
        ("Answer:\n3 \u00d7 4 = 12\n12 + 5 = 17", "17"),
        ("Answer: First, 3 \u00d7 4 = 12. Then 12 + 5 = 17.", "17"),
        ("Answer:\n1. The speed is 65 km/h.\n2. The distance = 260 km.", "260"),
        ("The answer is found by multiplying 15 by 12. 15 \u00d7 12 = 180.", "180"),
    ],
)
def test_a_working_after_the_answer_phrase_is_read_to_its_end(response: str, number: str) -> None:
    details = _judge("19", response).details
    assert (details["rule"], details["response_number"]) == ("answer_marker", number)


def test_known_loss_a_correction_that_does_not_repeat_the_phrase_is_missed() -> None:
    details = _judge("15", "The answer is 12. Wait, that is wrong: 3 \u00d7 5 = 15.").details
    assert details["response_number"] == "12"


def test_a_box_without_a_number_is_the_final_answer_all_the_same() -> None:
    result = _judge("8.75", r"It is not 8.75. \boxed{\text{no solution}}")
    assert result.passed is False
    assert result.details["rule"] == "boxed"
    assert result.details["response_number"] is None


def test_a_box_that_was_cut_off_is_ignored() -> None:
    result = _judge("12", r"The answer is 12, so \boxed{")
    assert result.passed is True
    assert result.details["rule"] == "answer_marker"


# --- numbers that can't be read --------------------------------------------------------------


@pytest.mark.parametrize("response", ["1/0", "The answer is 1/0.", r"\boxed{\frac{1}{0}}", "0/0.0"])
def test_division_by_zero_is_a_wrong_answer(response: str) -> None:
    for expected in ("1", "0"):
        result = _judge(expected, response)
        assert result.passed is False
        assert result.details["response_number"] is not None
        assert result.details["response_value"] is None


@pytest.mark.parametrize("response", ["3 1/2", r"3\frac{1}{2}", "3\u00bd", "It takes 3 1/2 hours"])
def test_mixed_numbers_are_out_of_scope_and_never_right(response: str) -> None:
    for expected in ("3.5", "3", "1/2", "2"):
        assert _judge(expected, response).passed is False


def test_percent_signs_are_out_of_scope_and_ignored() -> None:
    assert _judge("50", "50%").passed is True
    assert _judge("0.5", "50%").passed is False


@pytest.mark.parametrize(
    "response",
    [
        "9" * 200_000,
        "0." + "3" * 200_000,
        "1/" + "9" * 200_000,
        "1e" + "9" * 200_000,
        "1e999999999",
        "1,111" * 40_000,
        "1" + ",11" * 60_000,
        "11,11," * 30_000 + "x",
        "1,11,111;" * 20_000,
        "1 " * 100_000 + "x",
        "1" + " " * 200_000 + "x",
        r"\boxed{" * 40_000,
        r"1\frac{" * 40_000,
        "answer " * 40_000,
        "answer is " * 40_000,
        "answer: x" * 40_000,
        "answer: " + "* " * 100_000 + "x",
        "=" * 200_000,
    ],
    ids=lambda response: f"{response[:8]}_{len(response)}",
)
def test_very_long_replies_are_wrong_and_quick(response: str) -> None:
    started = time.perf_counter()
    result = _judge("8.75", response)
    assert time.perf_counter() - started < 10
    assert result.passed is False
    assert len(result.details["response_number"] or "") <= MAX_NUMBER_LENGTH


@pytest.mark.skipif(not hasattr(sys, "get_int_max_str_digits"), reason="no digit limit here")
def test_the_longest_number_that_is_read_stays_below_pythons_digit_limit() -> None:
    longest = "9" * 495 + "e999/." + "0" * 480 + "1e-999"
    assert len(longest) < MAX_NUMBER_LENGTH
    result = _judge(longest, longest)
    assert result.passed is True


# --- the expected answer ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "expected",
    ["6x+4", "Yes", "R2", "50%", "3 1/2", "1/0", "1, 2", "8.75 kg", "1,25", "1-2", "", "9" * 5000,
     "1,00", "1,00,00", "1, 00, 000", "1,00,0000", "100,00,000", "0,00,000", "1,00,000,000", "1,000,00,000", "1,00,000,5"],
    ids=lambda expected: expected[:8] or "empty",
)
def test_expected_answer_that_is_not_one_number_has_no_result(expected: str) -> None:
    assert parse_number(expected) is None
    assert NumberMatchMetric().compute_item(_record(expected), "6") is None


@pytest.mark.parametrize(
    ("response", "number"),
    [
        ("1,00", "00"),
        ("1,00,00", "00"),
        ("1, 00, 000", "000"),
        ("1,00,000,000", "000"),
        ("1,00,0000", "0000"),
        ("5,1,00,000", "000"),
        ("1,234,56", "56"),
    ],
)
def test_other_groups_are_read_piece_by_piece_as_before(response: str, number: str) -> None:
    assert _judge("100000", response).details["response_number"] == number


def test_results_from_before_the_indian_grouping_have_another_version() -> None:
    assert NumberMatchMetric.version == FieldMatchMetric.version == "0.2.0"


def test_parse_number_is_exact() -> None:
    assert parse_number(" 8.750 ") == Fraction(35, 4)
    assert parse_number("\u22121,250") == -1250
    assert parse_number("+5") == 5
    assert parse_number("0.1") == Fraction(1, 10)


def test_accepted_answers_that_are_numbers_count_too() -> None:
    metric = NumberMatchMetric()
    record = _record("8.75", accepted_answers=["nine", "9"])
    first = metric.compute_item(record, "35/4")
    second = metric.compute_item(record, "It is 9.0")
    third = metric.compute_item(record, "nine")
    assert first is not None and first.details["matched_answer"] == "8.75"
    assert second is not None and second.details["matched_answer"] == "9"
    assert third is not None and third.passed is False
    # A number among the accepted answers doesn't make a text answer a number task.
    assert metric.compute_item(_record("nine", accepted_answers=["9"]), "9") is None


# --- tolerance -------------------------------------------------------------------------------


def test_tolerance_is_absolute_exact_and_includes_its_edge() -> None:
    assert _judge("0.3", "0.4", tolerance=0.1).passed is True
    assert _judge("0.3", "0.2", tolerance=0.1).passed is True
    assert _judge("0.3", "0.4000001", tolerance=0.1).passed is False
    assert _judge("1/3", "0.333", tolerance=0.001).passed is True
    assert _judge("10", "11", tolerance=1).passed is True


@pytest.mark.parametrize("tolerance", [-1, -0.5, float("nan"), float("inf"), True, "0.1", None])
def test_bad_tolerance_is_refused(tolerance: Any) -> None:
    with pytest.raises(MetricError, match="tolerance"):
        NumberMatchMetric(tolerance=tolerance)


# --- built-in tasks, registry and command line -----------------------------------------------


def test_every_built_in_maths_answer_that_is_a_number_passes_against_itself() -> None:
    assert MATHS_FILES
    metric = NumberMatchMetric()
    left_out = []
    passed = 0
    for path in MATHS_FILES:
        for record in DatasetLoader.load(path).records:
            for response in (record.expected_answer, f"The answer is {record.expected_answer}."):
                result = metric.compute_item(record, response)
                if result is None:
                    left_out.append(record.expected_answer)
                else:
                    assert result.passed, (record.id, response)
                    passed += 1
    assert set(left_out) == {"6x+4"}
    assert passed == 68


def test_registry_and_config_summary() -> None:
    assert METRIC_REGISTRY["number_match"] is NumberMatchMetric
    metric = create_metric("number_match", tolerance=0.01)
    assert isinstance(metric, NumberMatchMetric)
    assert metric.score_kind == "binary"
    assert metric.config_summary()["tolerance"] == 0.01


def test_evaluate_counts_the_left_out_item(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    records = [
        {"id": "num_001", "category": "mathematics", "prompt": "35 / 4?", "expected_answer": "8.75"},
        {"id": "num_002", "category": "mathematics", "prompt": "5 + 4?", "expected_answer": "9"},
        {"id": "num_003", "category": "mathematics", "prompt": "Expand 2(3x+2).", "expected_answer": "6x+4"},
    ]
    answers = {"num_001": "8.750", "num_002": "It is not 9, it is 10.", "num_003": "6x+4"}
    dataset = tmp_path / "numbers.jsonl"
    dataset.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    responses = tmp_path / "responses.json"
    responses.write_text(
        json.dumps(
            {
                "model_name": "example-model",
                "model_version": "1",
                "responses": [{"id": k, "response": v} for k, v in answers.items()],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    code = main(
        ["evaluate", "--dataset", str(dataset), "--responses", str(responses),
         "--metrics", "number_match", "--output", str(out_dir)]
    )
    assert code == 0, capsys.readouterr().err
    report = next(
        data
        for data in (json.loads(p.read_text(encoding="utf-8")) for p in out_dir.rglob("*.json"))
        if "aggregate_results" in data
    )
    aggregate = report["aggregate_results"]["number_match"]
    assert aggregate["score"] == 0.5
    assert aggregate["total_items"] == 2
    assert aggregate["details"]["unscored_items"] == 1
