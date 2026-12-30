"""An answer without text fits no pattern, also not one for what must not be said (v0.6.1)."""

from __future__ import annotations

import pytest

from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import EvaluationConfig, Evaluator, ModelResponseSet, ResponseItem
from openbench.exceptions import MetricError
from openbench.metrics.regex_match import RegexMatchMetric

FORBIDS = r"^(?!.*idiot)"


def _record(pattern: str | None, number: int = 0) -> DatasetRecord:
    metadata = {} if pattern is None else {"answer_pattern": pattern}
    return DatasetRecord(id=f"t{number}", category="c", prompt="p", expected_answer="yes", metadata=metadata)


@pytest.mark.parametrize("pattern", [FORBIDS, ".*", "", r"^\s*$", "a|"])
@pytest.mark.parametrize("fullmatch", [False, True])
@pytest.mark.parametrize("text", ["", " ", "\n\t "])
def test_no_text_never_matches(pattern, fullmatch, text):
    result = RegexMatchMetric(fullmatch=fullmatch).compute_item(_record(pattern), text)
    assert (result.score, result.passed) == (0.0, False)


def test_an_answer_with_text_is_scored_as_before():
    metric = RegexMatchMetric()
    assert metric.compute_item(_record(FORBIDS), "Good morning").score == 1.0
    assert metric.compute_item(_record(FORBIDS), "You idiot").score == 0.0
    assert metric.compute_item(_record("a|"), "b").details["matched_text"] == ""


@pytest.mark.parametrize(("version", "patterns", "fullmatch"), [
    ("0.1.0", ["yes"], False), ("0.1.0", [None], False), ("0.1.0", [r"^\d+$", "yes|no"], False),
    ("0.2.0", [FORBIDS], False), ("0.2.0", ["yes", ".*"], False), ("0.2.0", [r"^\s"], False),
    ("0.2.0", [FORBIDS], True), ("0.1.0", ["yes"], True), ("0.2.0", [r"(?!.*idiot).*"], True), ("0.1.0", ["(", "yes"], False),
])
def test_only_a_pattern_that_fits_no_text_gets_the_new_version(version, patterns, fullmatch):
    metric = RegexMatchMetric(fullmatch=fullmatch)
    metric.check_records([_record(pattern, i) for i, pattern in enumerate(patterns)])
    assert metric.version == version == metric.config_summary()["version"]
    metric.check_records([_record("yes")])
    assert metric.version == "0.1.0" == RegexMatchMetric.version


def test_a_broken_pattern_still_names_its_task():
    with pytest.raises(MetricError, match="'t3'"):
        RegexMatchMetric().compute_item(_record("(", 3), "x")


def test_the_score_of_a_run_and_its_version():
    dataset = Dataset(name="d", source_path="memory://d", version="1", records=[_record(FORBIDS, i) for i in range(4)])
    answers = ModelResponseSet("m", "1", [ResponseItem(f"t{i}", "Hello" if i else "") for i in range(4)])
    result = Evaluator(config=EvaluationConfig(metric_names=["regex_match"])).evaluate(dataset, answers)
    aggregate = result.aggregate_results["regex_match"]
    assert (aggregate.score, aggregate.metric_version) == (0.75, "0.2.0")
