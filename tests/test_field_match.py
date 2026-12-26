"""field_match: facts pulled out of a text, scored field by field without a judge model."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from openbench import DatasetLoader
from openbench.adapters.mock import MockModelProvider
from openbench.cli import main
from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import EvaluationConfig, Evaluator, ModelResponseSet, ResponseItem
from openbench.exceptions import ConfigurationError, MetricError
from openbench.experiments import ExperimentManager
from openbench.metrics import METRIC_REGISTRY, FieldMatchMetric, MetricResult, create_metric
from openbench.metrics.field_match import MAX_EXTRA_FIELDS_LISTED, MAX_SHOWN_LENGTH
from openbench.metrics.normalization import NormalizationConfig

ROOT = Path(__file__).resolve().parents[1]
INVOICE = {
    "customer": "Ada Example",
    "email": "ada@example.com",
    "amount": 1250.5,
    "due_date": "2026-03-04",
}


def _record(expected: Any, item_id: str = "extract_001", **metadata: Any) -> DatasetRecord:
    answer = expected if isinstance(expected, str) else json.dumps(expected)
    return DatasetRecord(item_id, "data_extraction", "Pull out the facts.", answer, metadata)


def _score(expected: Any, response: str, metric: FieldMatchMetric | None = None) -> MetricResult:
    result = (metric or FieldMatchMetric()).compute_item(_record(expected), response)
    assert result is not None
    return result


def _results(result: MetricResult) -> dict[str, str]:
    return {field["field"]: field["result"] for field in result.details["fields"]}


# --- partly right answers --------------------------------------------------------------------


def test_a_partly_right_answer_says_which_field_failed() -> None:
    result = _score(INVOICE, '{"customer": "Ada Example", "amount": "1,250.50", "due_date": "2026-04-03"}')
    assert result.score == 0.5
    assert result.passed is False
    assert result.details == {
        "read_as": "json",
        "fields_right": 2,
        "fields_expected": 4,
        "fields": [
            {"field": "customer", "result": "right", "compared_as": "text",
             "expected": "Ada Example", "found": "Ada Example"},
            {"field": "email", "result": "missing", "compared_as": "text",
             "expected": "ada@example.com", "found": None},
            {"field": "amount", "result": "right", "compared_as": "number",
             "expected": "1250.5", "found": "1,250.50"},
            {"field": "due_date", "result": "wrong", "compared_as": "date",
             "expected": "2026-03-04", "found": "2026-04-03"},
        ],
        "extra_fields": [],
        "extra_field_count": 0,
    }


@pytest.mark.parametrize("response", [
    json.dumps(INVOICE),
    json.dumps(INVOICE, indent=2),
    f"```json\n{json.dumps(INVOICE)}\n```",
    f"Here are the facts: {json.dumps(INVOICE)}\nTell me if you need more.",
    f'Format: {{"customer": "...", "email": "..."}}\n\n{json.dumps(INVOICE)}',
    f"For f{{x}} and \\frac{{1}}{{2}}: {json.dumps(INVOICE)}",
    f"[{json.dumps(INVOICE)}]",
    "customer: Ada Example\nemail: ada@example.com\namount: 1250.50\ndue_date: 2026-03-04",
    "Due date: 2026-03-04\r\nAMOUNT: 1,250.5\r\nE_mail: x\r\nEmail:ada@example.com\r\nCustomer:  ada  example ",
    "- **Customer:** Ada Example\n- **Email**: `ada@example.com`\n* Amount: **1250.5**\n1. Due-Date: \"2026-03-04\"",
    'The result:\n\ncustomer: Ada Example\nemail: ada@example.com\namount: 1250.5\ndue date: 2026-03-04\n\nDone.',
])
def test_forms_of_a_fully_right_answer(response: str) -> None:
    result = _score(INVOICE, response)
    assert (result.score, result.passed) == (1.0, True), result.details


@pytest.mark.parametrize("response", [
    "", "   ", "I can't find any of that.", "{", '{"customer": ', "[]", "{}", "null", "12",
    '{"customer": "Ada Example", "amount": 1250.5,}',  # broken JSON is not repaired
    '{\n"customer": "Ada Example",\n"amount": 1250.5\n',
    "| customer | Ada Example |",
])
def test_nothing_readable_scores_zero_with_every_field_missing(response: str) -> None:
    result = _score(INVOICE, response)
    assert (result.score, result.passed) == (0.0, False)
    assert set(_results(result).values()) == {"missing"}


def test_extra_fields_are_listed_and_cost_nothing() -> None:
    result = _score({"city": "Oslo"}, '{"Zip": "0150", "city": "Oslo", "token": "abc", "zip": "0151"}')
    assert result.score == 1.0
    assert result.details["extra_fields"] == ["Zip", "token"]

    many = "city: Oslo\n" + "".join(f"extra {i}: x\n" for i in range(200))
    details = _score({"city": "Oslo"}, many).details
    assert details["extra_field_count"] == 200
    assert details["extra_fields"] == [f"extra {i}" for i in range(MAX_EXTRA_FIELDS_LISTED)]


@pytest.mark.parametrize("response", [
    "city: Oslo\ncity: Bergen", "city: Bergen\nCity: Oslo", '{"city": "Oslo", "City": "Bergen"}',
    '{"city": "Bergen", "city": "Oslo"}',
])
def test_a_field_given_twice_is_right_only_if_both_are(response: str) -> None:
    result = _score({"city": "Oslo"}, response)
    assert result.score == 0.0
    assert result.details["fields"][0]["found"] == "Bergen"
    assert _score({"city": "Oslo"}, "city: Oslo\nCity: oslo").score == 1.0


def test_the_last_json_object_with_an_expected_field_counts() -> None:
    draft_then_final = '{"city": "Bergen"}\nWait, no:\n{"city": "Oslo"}\n{"confidence": 1}'
    assert _score({"city": "Oslo"}, draft_then_final).score == 1.0
    # An object that is only the value of a line doesn't hide the lines.
    lines = 'place: {"city": "Oslo"}\nyear: 1998'
    assert _score({"place": {"city": "Oslo"}, "year": 1998}, lines).score == 1.0


def test_a_name_may_be_a_number_and_a_line_without_a_name_is_passed_over() -> None:
    result = _score({"1": "Oslo", "2": "Bergen"}, "1: Oslo\n2: Bergen\n: x\n--: y\nhttps://example.com")
    assert result.score == 1.0
    assert result.details["extra_fields"] == []


# --- how values are compared -----------------------------------------------------------------


@pytest.mark.parametrize(("expected", "found", "kind", "right"), [
    # Numbers, by value and exactly.
    (8.75, "8.750", "number", True), ("8.75", "35/4", "number", True), (1250, "1,250", "number", True),
    (100000, "1,00,000", "number", True), ("12,34,567", "1,234,567", "number", True), (100000, "1,00,00", "number", False),
    (-4, "\u22124", "number", True), (1250, "1.25", "number", False), (0.1, "0.1000000000000000001", "number", False),
    (9007199254740993, "9007199254740992", "number", False), (1, "1/0", "number", False),
    (50, "50%", "number", False), (1250, "$1,250", "number", False), (5, "5 kg", "number", False),
    (5, "five", "number", False), (7, "007", "number", True),
    # Dates, only as YYYY-MM-DD.
    ("2026-03-04", "2026-03-04", "date", True), ("2026-03-04", "4 March 2026", "date", False),
    ("2026-03-04", "2026-3-4", "date", False), ("2026-03-04", "2026-03-04T00:00:00", "date", False),
    ("2026-02-30", "2026-02-30", "text", True),
    # A code with a leading zero is not a number.
    ("01234", "01234", "text", True), ("01234", "1234", "text", False), ("0.5", ".5", "number", True),
    # Text, with the usual normalisation.
    ("Ada Example", "ADA  example", "text", True), ("Ada Example", "Ada", "text", False),
    ("5 kg", "5 kg", "text", True), ("5 kg", "5", "text", False), ("N/A", "null", "text", False),
    # True and false.
    (True, "True", "true_false", True), (True, "false", "true_false", False), (True, "yes", "true_false", False),
    (True, "1", "true_false", False), (1, "true", "number", False),
    # Nothing to find.
    (None, "", "empty", True), (None, "null", "empty", True), ("", "", "empty", True),
    (None, "Oslo", "empty", False), ("Oslo", "", "text", False), (None, "none", "empty", False),
])
def test_values_in_lines(expected: Any, found: str, kind: str, right: bool) -> None:
    result = _score({"value": expected}, f"value: {found}")
    assert result.details["fields"][0]["compared_as"] == kind
    assert result.passed is right


@pytest.mark.parametrize(("expected", "found", "right"), [
    (8.75, 8.75, True), ("8.75", 8.75, True), (8.75, "8.75", True), (10**400, 10**400, True),
    (True, True, True), (True, "true", True), ("true", True, True), (1, True, False), (0, False, False),
    (None, None, True), (None, "", True), (None, "Oslo", False), (None, 0, False), (0, None, False),
    ("Oslo", ["Oslo"], False), ("Oslo", {"Oslo": 1}, False), ("", [], False),
    (["a", 2], ["A", "2.0"], True), (["a", "b"], ["b", "a"], False), (["a"], ["a", "b"], False),
    (["a"], "a", False), ([], [], True), ([], None, False),
    ({"city": "Oslo", "zip": "0150"}, {"zip": "0150", "City": "oslo", "note": "x"}, True),
    ({"city": "Oslo", "zip": "0150"}, {"city": "Oslo"}, False), ({"city": "Oslo"}, "Oslo", False),
    ({"city": None}, {}, False),
])
def test_values_in_json(expected: Any, found: Any, right: bool) -> None:
    assert _score({"value": expected}, json.dumps({"value": found})).passed is right


def _units(expected: Any, found: Any, **options: Any) -> tuple[str, Any]:
    record = _record("", expected_fields={"x": expected})
    result = FieldMatchMetric(**options).compute_item(record, json.dumps({"x": found}))
    field = result.details["fields"][0]
    return field["result"], field.get("units_left_out")


@pytest.mark.parametrize(("expected", "found", "unit"), [
    (1250, "$1,250", "$"), (1250, "1250 USD", "USD"), (1250, "\u20ac 1250", "\u20ac"), (12, "12 kg", "kg"),
    (1250, "1250\u20ac", "\u20ac"), (1250, "usd 1250", "usd"), (1250, "US$1,250.00", "US$"), (1250, "CHF\u00a01250", "CHF"),
    (100000, "\u20b91,00,000", "\u20b9"), (500, "Rs.500", "Rs."), (500, "Rs 500", "Rs"), (0.5, "$.5", "$"),
    (-5, "-$5", "$"), (-5, "$-5", "$"), (-5, "\u2212 \u20ac5", "\u20ac"), (-5, "-5 \u00b0C", "\u00b0C"),
    (12, "12kg", "kg"), (12, "12 KG.", "KG"), (5, "5 minutes", "minutes"), (5, "5 m\u00b2", "m\u00b2"), (5, "5 m2", "m2"),
    (60, "60 km/h", "km/h"), (50, "50%", "%"), (0.5, "1/2 h", "h"), (1500, "1.5e3 m", "m"), (3, "3 items", "items"),
    (5, "5 \u00b5g", "\u00b5g"), (5, "5 \u03bcg", "\u03bcg"), (5, "5 try", None), (5, "5 TRY", "TRY"),
])
def test_a_unit_beside_a_number_counts_only_with_the_option(expected: Any, found: str, unit: str | None) -> None:
    assert _units(expected, found) == ("wrong", None)
    assert _units(expected, found, units="strict") == ("wrong", None)
    assert _units(expected, found, units="ignore") == (("right", [unit]) if unit else ("wrong", []))


@pytest.mark.parametrize("found", [
    "$5 USD", "$$5", "5 kg kg", "5 k", "5k", "5K", "5M", "$5M", "5 million", "5 lakh", "5 bn", "5 T", "5 or 6", "5 not",
    "not 5", "try 5", "kg 5", "min 5", "5 PM", "5th", "5x", "5 boxes", "kg", "$", "5 $ 6", "$-", "--$5", "-$-5", "(5)",
    "$5.", "about $5", "$5 per item", "1/0 kg", "$" * 100_000, "5" * 100_000 + " kg", "5" + " " * 100_000 + "kg",
], ids=lambda found: found[:16])
def test_what_the_option_still_refuses(found: str) -> None:
    assert _units(5, found, units="ignore") == ("wrong", [])


def test_the_option_leaves_every_other_comparison_alone() -> None:
    # An expected value that has a unit is text.
    for expected, found, result in [
        ("5 lb", "5 kg", "wrong"), ("5 lb", "5", "wrong"), ("5 lb", "5 LB", "right"), ("$5", "\u20ac5", "wrong"),
        ("50%", "50", "wrong"), ("01234", "1234 m", "wrong"), ("2026-03-04", "2026-03-04 h", "wrong"),
        (None, "$", "wrong"), (True, "true m", "wrong"), (5, "5", "right"), (5, 5, "right"), (5, None, "wrong"),
    ]:
        assert _units(expected, found, units="ignore") == (result, []), (expected, found)
        assert _units(expected, found)[0] == result, (expected, found)


def test_the_details_name_every_unit_left_out_right_or_wrong() -> None:
    assert _units(12, "$13", units="ignore") == ("wrong", ["$"])
    assert _units([1, 2, 3], ["1 kg", "2 lb", "3 kg"], units="ignore") == ("right", ["kg", "lb"])
    assert _units({"a": 5}, {"a": "5 h"}, units="ignore") == ("right", ["h"])
    record = _record("", expected_fields={"x": 5, "y": 6})
    result = FieldMatchMetric(units="ignore").compute_item(record, "x: 5 kg\nx: 5 lb")
    assert [(f["result"], f["units_left_out"]) for f in result.details["fields"]] == [
        ("right", ["kg", "lb"]), ("missing", []),
    ]


def test_the_units_option_is_named_only_when_it_is_on() -> None:
    assert "units" not in FieldMatchMetric().config_summary()
    metric = create_metric("field_match", units="ignore")
    assert metric.config_summary()["units"] == "ignore"
    assert "5 minutes" in metric.limitation_note and "5 minutes" not in FieldMatchMetric.limitation_note
    for wrong in ("loose", True, None, ["ignore"]):
        with pytest.raises(MetricError, match="units must be 'strict' or 'ignore'"):
            create_metric("field_match", units=wrong)


def test_an_empty_value_has_to_be_given() -> None:
    assert _results(_score({"city": "Oslo", "phone": None}, '{"city": "Oslo"}')) == {
        "city": "right", "phone": "missing",
    }


def test_normalization_applies_to_text_but_never_to_numbers_or_dates() -> None:
    metric = FieldMatchMetric(NormalizationConfig(strip_punctuation=True))
    assert _score({"v": "St. Olav"}, "v: St Olav", metric).score == 1.0
    assert _score({"v": 1.5}, "v: 15", metric).score == 0.0
    assert _score({"v": "2026-03-04"}, "v: 20260304", metric).score == 0.0
    assert _score({"v": "?"}, "v: !", metric).score == 0.0
    strict = FieldMatchMetric(NormalizationConfig(case_sensitive=True))
    assert _score({"v": "Oslo"}, "v: oslo", strict).score == 0.0
    assert _score({"v": True}, "V: True", strict).score == 1.0


# --- where the expected fields come from -----------------------------------------------------


def test_expected_answer_may_be_lines() -> None:
    expected = "Customer: Ada Example\n\n**Due date:** 2026-03-04\nPhone:"
    result = _score(expected, '{"customer": "Ada Example", "due_date": "2026-03-04", "phone": null}')
    assert result.score == 1.0
    assert list(_results(result)) == ["Customer", "Due date", "Phone"]


@pytest.mark.parametrize("expected", [
    "Oslo", "6x+4", "42", "[1, 2]", '["a"]', "{}", '{"a": 1,}', "It starts at 10:30", "https://example.com",
    "city: Oslo\nThat is in Norway.", "city: Oslo\nCity: Bergen", '{"a_b": 1, "a b": 2}', '{"a": 1, "a": 1}',
])
def test_an_answer_without_clear_fields_is_left_out(expected: str) -> None:
    assert FieldMatchMetric().compute_item(_record(expected), "city: Oslo") is None


def test_expected_fields_win_over_the_expected_answer() -> None:
    record = _record("city: Bergen", expected_fields={"city": "Oslo"})
    metric = FieldMatchMetric()
    result = metric.compute_item(record, "city: Oslo")
    assert result is not None and result.score == 1.0


def test_a_checklist_task_without_an_answer_is_scored_from_expected_fields(tmp_path: Path) -> None:
    checklist = [{"id": "polite", "text": "Polite and easy to read"}]
    own = {"id": "own", "category": "c", "prompt": "Reply.",
           "metadata": {"checklist": checklist, "expected_fields": {"city": "Oslo", "year": 1998}}}
    other = {"id": "other", "category": "c", "prompt": "Reply.", "metadata": {"checklist": checklist}}

    path = tmp_path / "own.jsonl"
    path.write_text(json.dumps(own) + "\n", encoding="utf-8")
    dataset = DatasetLoader.load(path)
    responses = ModelResponseSet("m", "1", [ResponseItem("own", "city: Oslo\nyear: 1999")])
    result = Evaluator(config=EvaluationConfig(metric_names=["field_match"])).evaluate(dataset, responses)
    assert result.aggregate_results["field_match"].score == 0.5

    path.write_text(json.dumps(own) + "\n" + json.dumps(other) + "\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match=r"1 of 2 task\(s\) have none .*'other'"):
        create_metric("field_match").check_records(DatasetLoader.load(path).records)


@pytest.mark.parametrize(("raw", "problem"), [
    ([], "must be an object"), ({}, "at least one field"), ("city: Oslo", "must be an object"), (0, "must be an object"),
    ({"due date": 1, "Due_Date": 2}, "two names"), ({"a": {1, 2}}, "can't be read as JSON"),
])
def test_malformed_expected_fields_are_refused_by_name(raw: Any, problem: str) -> None:
    record = _record("city: Oslo", expected_fields=raw)
    with pytest.raises(ConfigurationError, match=f"'extract_001'.*expected_fields.*{problem}"):
        FieldMatchMetric().check_records([record])
    with pytest.raises(MetricError, match=problem):
        FieldMatchMetric().compute_item(record, "city: Oslo")


def test_a_dataset_without_any_fields_stops_before_the_first_request(tmp_path: Path) -> None:
    dataset = Dataset("d", [_record("Oslo", "a"), _record("42", "b")], "memory://d")
    provider = MockModelProvider()
    with pytest.raises(ConfigurationError, match=r"needs expected fields, but none of the 2 task\(s\)"):
        ExperimentManager(tmp_path / "runs").execute_and_record(
            dataset, provider, EvaluationConfig(metric_names=["field_match"])
        )
    assert provider.call_counts == {}
    assert not (tmp_path / "runs").exists()
    # One task with fields is enough; the others are left out.
    FieldMatchMetric().check_records([*dataset.records, _record("city: Oslo", "c")])


# --- hostile input, registry and command line ------------------------------------------------


def test_very_long_replies_are_read_quickly_and_stay_small_in_the_details() -> None:
    size = 200_000
    replies = [
        "{" * size, '{"' * (size // 2), '{"a":' * (size // 5), '{"a\\"' * (size // 5), '{"a": ' + "[" * size,
        "value: " + '"' * size, "value: " + "*" * size, "- " * (size // 2) + "value: x", "value: " + "[" * size,
        "value: x\n" * (size // 9), '{"value": ' + "1" * size + "}", "value: " + "1" * size, "_" * size + ": x",
        "value: " + '{"x":' * 500 + "1" + "}" * 500, '{"value": 1}' * (size // 12), "a:" * (size // 2),
    ]
    start = time.monotonic()
    for reply in replies:
        result = _score({"value": 12, "x": "y"}, reply)
        assert result.score == 0.0
        assert len(json.dumps(result.to_dict())) < 5 * MAX_SHOWN_LENGTH + 1000
    assert time.monotonic() - start < 20


def test_built_in_json_answers_are_right_against_themselves() -> None:
    records = DatasetLoader.load(ROOT / "datasets" / "structured_output" / "sample.jsonl").records
    metric = FieldMatchMetric()
    for record in records:
        result = metric.compute_item(record, record.expected_answer)
        assert result is not None and result.passed, record.id
    assert len(records) == 20


def test_registry_and_config_summary() -> None:
    assert METRIC_REGISTRY["field_match"] is FieldMatchMetric
    metric = create_metric("field_match", normalization=NormalizationConfig(case_sensitive=True))
    assert isinstance(metric, FieldMatchMetric)
    assert metric.score_kind == "bounded_continuous"
    assert metric.config_summary()["normalization"]["case_sensitive"] is True


def test_evaluate_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    records = [
        _record({"api_key": "Oslo", "amount": 12}, "extract_001"),
        _record("customer: Ada Example\nemail: ada@example.com", "extract_002"),
        _record("Oslo", "extract_003"),
        _record("city: Oslo", "extract_004"),
    ]
    answers = {
        "extract_001": '{"api_key": "Oslo", "amount": 13}',
        "extract_002": "customer: Ada Example\nemail: ada@example.com",
        "extract_003": "Oslo",
    }
    dataset = tmp_path / "facts.jsonl"
    dataset.write_text("".join(json.dumps(r.to_dict()) + "\n" for r in records), encoding="utf-8")
    responses = tmp_path / "responses.json"
    responses.write_text(json.dumps({
        "model_name": "example-model", "model_version": "1",
        "responses": [{"id": k, "response": v} for k, v in answers.items()],
    }), encoding="utf-8")
    out_dir = tmp_path / "out"
    code = main(["evaluate", "--dataset", str(dataset), "--responses", str(responses),
                 "--metrics", "field_match", "--output", str(out_dir)])
    assert code == 0, capsys.readouterr().err
    report = next(
        data for data in (json.loads(p.read_text(encoding="utf-8")) for p in out_dir.rglob("*.json"))
        if "aggregate_results" in data
    )
    aggregate = report["aggregate_results"]["field_match"]
    # Half of the first, all of the second, nothing for the one with no reply; the third is left out.
    assert aggregate["score"] == 0.5
    assert (aggregate["total_items"], aggregate["passed_items"]) == (3, 1)
    assert aggregate["details"]["unscored_items"] == 1
    fields = report["individual_results"][0]["metrics"]["field_match"]["details"]["fields"]
    # The name of a field is a value in the details, so secret scrubbing leaves it alone.
    assert [(f["field"], f["result"], f["found"]) for f in fields] == [
        ("api_key", "right", "Oslo"), ("amount", "wrong", "13"),
    ]
