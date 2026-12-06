"""The optional ``prepare_items`` hook and the opt-in ``None`` item result of BaseMetric."""

from __future__ import annotations

import pytest

from openbench.dataset import Dataset, DatasetRecord
from openbench.evalstats import compute_evaluation_statistics
from openbench.evaluator import EvaluationConfig, Evaluator, ModelResponseSet, ResponseItem
from openbench.exceptions import ConfigurationError
from openbench.itemscores import METRIC_UNAVAILABLE, collect_item_scores
from openbench.metrics.base import BaseMetric, MetricResult
from openbench.reporting import ReportGenerator


class FakeMetric(BaseMetric):
    """Scores 1.0 for 'good' and returns None for 'flaky' when allowed."""

    name = "fake"
    score_kind = "binary"

    def __init__(self, allow_none: bool = True) -> None:
        self.allows_missing_item_result = allow_none
        self.prepared: list[str] | None = None

    def prepare_items(self, items):
        self.prepared = [rec.id for rec, _ in items]

    def compute_item(self, record, response_text):
        if response_text == "flaky":
            return None
        ok = response_text == "good"
        return MetricResult(metric_name=self.name, score=1.0 if ok else 0.0, passed=ok)


class PlainMetric(BaseMetric):
    name = "plain"

    def compute_item(self, record, response_text):
        return MetricResult(metric_name=self.name, score=1.0, passed=True)


def _dataset() -> Dataset:
    recs = [
        DatasetRecord(id=i, category=c, prompt="p", expected_answer="x", metadata={"difficulty": d})
        for i, c, d in [("a", "c1", "easy"), ("b", "c1", "hard"), ("c", "c2", "easy"), ("d", "c2", "easy"), ("e", "c2", "easy")]
    ]
    return Dataset(name="ds", records=recs, source_path="memory://ds")


def _responses(**by_id: str) -> ModelResponseSet:
    return ModelResponseSet(
        model_name="m", model_version="1", model_provider="t",
        responses=[ResponseItem(id=k, response=v) for k, v in by_id.items()],
    )


def test_hook_sees_valid_present_responses_before_scoring() -> None:
    metric = FakeMetric()
    # "d" is missing, "e" is empty (invalid): neither reaches the hook.
    Evaluator(config=EvaluationConfig(), metrics=[metric]).evaluate(
        _dataset(), _responses(a="good", b="bad", c="good", e="  ")
    )
    assert metric.prepared == ["a", "b", "c"]


def test_default_hook_changes_nothing() -> None:
    result = Evaluator(config=EvaluationConfig(), metrics=[PlainMetric()]).evaluate(
        _dataset(), _responses(a="x", b="x")
    )
    agg = result.aggregate_results["plain"]
    assert agg.total_items == 5 and agg.evaluated_items == 2
    assert "unscored_items" not in agg.details
    assert not any("returned no result" in w for w in result.warnings)


def test_none_items_are_left_out_not_zero_and_are_reported() -> None:
    # a good, b flaky (None), c bad, d missing, e good. total 5, unscored 1 -> denominator 4.
    result = Evaluator(config=EvaluationConfig(), metrics=[FakeMetric()]).evaluate(
        _dataset(), _responses(a="good", b="flaky", c="bad", e="good")
    )
    agg = result.aggregate_results["fake"]
    assert agg.total_items == 4
    assert agg.evaluated_items == 3
    assert agg.score == pytest.approx(2 / 4)  # the missing item "d" still counts as 0.0
    assert agg.details["unscored_items"] == 1
    assert any("'fake' returned no result for 1 item" in w for w in result.warnings)
    # category and difficulty aggregates subtract the same item
    assert result.category_breakdown["c1"]["metrics"]["fake"] == pytest.approx(1.0)  # a only
    # "hard" has only the unscored item b: not available, not 0.0 (maintainer request in #253)
    assert result.difficulty_breakdown["hard"]["metrics"]["fake"] is None
    assert any("difficulty 'hard'" in w and "n/a, not 0.0" in w for w in result.warnings)
    assert "n/a" in ReportGenerator.to_markdown(result)
    by_id = {i.id: i for i in result.individual_results}
    assert "fake" not in by_id["b"].metrics and by_id["b"].status == "evaluated"


def test_none_without_opt_in_is_an_error() -> None:
    with pytest.raises(ConfigurationError, match="allows_missing_item_result"):
        Evaluator(config=EvaluationConfig(), metrics=[FakeMetric(allow_none=False)]).evaluate(
            _dataset(), _responses(a="flaky")
        )


def test_consumers_handle_an_item_without_the_metric(tmp_path) -> None:
    from openbench.evaluator import EvaluationResult

    result = Evaluator(config=EvaluationConfig(), metrics=[FakeMetric()]).evaluate(
        _dataset(), _responses(a="good", b="flaky", c="bad", e="good")
    )
    # reporting.py
    csv_text = ReportGenerator.to_csv(result)
    assert "fake_score" in csv_text
    assert ReportGenerator.to_markdown(result)
    assert ReportGenerator.to_json(result)
    # saved result round trip
    again = EvaluationResult.from_dict(result.to_dict())
    assert "fake" not in {i.id: i for i in again.individual_results}["b"].metrics
    # itemscores.py
    obs = collect_item_scores([result], "fake")
    assert obs["b"].statuses == (METRIC_UNAVAILABLE,)
    # evalstats.py
    assert compute_evaluation_statistics(result, resamples=50)["metrics"]["fake"]
