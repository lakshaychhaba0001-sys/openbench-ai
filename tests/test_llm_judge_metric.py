"""The ``llm_judge`` metric, run end to end against a fake (mock-provider) judge."""

from __future__ import annotations

import json

import pytest

from openbench.adapters.mock import MockModelProvider
from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import EvaluationConfig, Evaluator, ModelResponseSet, ResponseItem
from openbench.exceptions import ConfigurationError, MetricError
from openbench.metrics import create_metric
from openbench.metrics.llm_judge import LLMJudgeMetric, parse_score


def _dataset() -> Dataset:
    recs = [
        DatasetRecord(id=i, category=c, prompt=f"question {i}", expected_answer="ref", metadata={"difficulty": d})
        for i, c, d in [("a", "c1", "easy"), ("b", "c1", "hard"), ("c", "c2", "easy"), ("d", "c2", "easy"), ("e", "c2", "easy")]
    ]
    return Dataset(name="ds", records=recs, source_path="memory://ds")


def _responses(**by_id: str) -> ModelResponseSet:
    return ModelResponseSet(
        model_name="m", model_version="1", model_provider="t",
        responses=[ResponseItem(id=k, response=v) for k, v in by_id.items()],
    )


def _metric(tmp_path, response_map, **kw) -> LLMJudgeMetric:
    judge = MockModelProvider(model_name="judge-x", response_map=response_map, use_expected_answer=False, **kw.pop("mock", {}))
    return LLMJudgeMetric(judge=judge, cache_dir=str(tmp_path / "judge-cache"), **kw)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("4", 4), ("4\nbecause", 4), ("**4**", 4), ("4.", 4), ("4 4", 4), ("\n\n3", 3), ("4/5", None), ("3 or 4", None),
     ("4.5", None), ("0", None), ("6", None), ("good", None), ("", None)],
)
def test_parse_score_is_strict(text, expected) -> None:
    assert parse_score(text, 1, 5) == expected


def test_scores_normalised_and_failures_left_out(tmp_path, capsys) -> None:
    # a=5, b unparsed, c=3, e=1 ; d is missing, so it is penalised as 0.0 in the overall.
    metric = _metric(tmp_path, {"a": "5", "b": "good answer", "c": "3", "e": "1"})
    result = Evaluator(config=EvaluationConfig(), metrics=[metric]).evaluate(
        _dataset(), _responses(a="r", b="r", c="r", e="r")
    )
    agg = result.aggregate_results["llm_judge"]
    # normalised: 1.0, 0.5, 0.0 ; denominator 5 - 1 unscored = 4
    assert agg.score == pytest.approx((1.0 + 0.5 + 0.0) / 4)
    assert agg.details["unscored_items"] == 1
    assert agg.details["judge_failed_items"] == 1
    assert agg.details["judge_calls"] == 4
    assert any("'llm_judge' returned no result for 1 item" in w for w in result.warnings)
    by_id = {i.id: i for i in result.individual_results}
    assert "llm_judge" not in by_id["b"].metrics
    assert by_id["a"].metrics["llm_judge"].passed and not by_id["e"].metrics["llm_judge"].passed
    # a group where every item failed is n/a, not 0.0
    assert result.difficulty_breakdown["hard"]["metrics"]["llm_judge"] is None
    assert "4 judge call(s) planned" in capsys.readouterr().err


def test_empty_and_invalid_responses_are_not_sent_and_score_zero(tmp_path) -> None:
    metric = _metric(tmp_path, {"a": "5"})
    result = Evaluator(config=EvaluationConfig(), metrics=[metric]).evaluate(
        _dataset(), _responses(a="r", c="   ")
    )
    assert metric._judge_stats["judge_calls"] == 1
    item = {i.id: i for i in result.individual_results}["c"].metrics["llm_judge"]
    assert item.score == 0.0 and item.details["judged"] is False


def test_all_judge_calls_failing_is_an_error(tmp_path) -> None:
    metric = _metric(tmp_path, {}, mock={"fail_on_ids": ["a", "b"]})
    with pytest.raises(ConfigurationError, match="failed on all 2"):
        Evaluator(config=EvaluationConfig(), metrics=[metric]).evaluate(_dataset(), _responses(a="r", b="r"))


def test_second_run_reuses_the_judge_cache_and_it_is_separate(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    first = _metric(tmp_path, {"a": "4", "b": "2"})
    Evaluator(config=EvaluationConfig(), metrics=[first]).evaluate(_dataset(), _responses(a="r", b="r"))
    assert first.judge.call_counts == {"a": 1, "b": 1}
    second = _metric(tmp_path, {"a": "4", "b": "2"})
    Evaluator(config=EvaluationConfig(), metrics=[second]).evaluate(_dataset(), _responses(a="r", b="r"))
    assert second.judge.call_counts == {}
    assert second._judge_stats["cached_judge_calls"] == 2
    assert (tmp_path / "judge-cache").exists() and not (tmp_path / ".openbench_cache").exists()


def test_changed_rubric_does_not_reuse_cache(tmp_path) -> None:
    Evaluator(config=EvaluationConfig(), metrics=[_metric(tmp_path, {"a": "4"})]).evaluate(_dataset(), _responses(a="r"))
    other = _metric(tmp_path, {"a": "4"}, rubric="Score only brevity.")
    Evaluator(config=EvaluationConfig(), metrics=[other]).evaluate(_dataset(), _responses(a="r"))
    assert other.judge.call_counts == {"a": 1}


def test_prompt_shows_reference_only_when_asked(tmp_path) -> None:
    rec = DatasetRecord(id="a", category="c", prompt="Q?", expected_answer="SECRET-REF", metadata={})
    assert "SECRET-REF" not in _metric(tmp_path, {}).build_prompt(rec, "resp")
    assert "SECRET-REF" in _metric(tmp_path, {}, show_reference=True).build_prompt(rec, "resp")


def test_config_summary_records_provenance_and_no_prices_by_default(tmp_path) -> None:
    metric = _metric(tmp_path, {})
    summary = metric.config_summary()
    judge = summary["judge"]
    assert judge["model_name"] == "judge-x" and judge["prompt_version"] == "rubric-v1"
    assert len(judge["prompt_sha256"]) == 64 and judge["scale"] == [1, 5]
    assert metric.pricing is None
    json.dumps(summary)
    assert _metric(tmp_path, {}, scale_max=10).prompt_sha256() != metric.prompt_sha256()


def test_prices_are_user_supplied_only(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="both"):
        _metric(tmp_path, {}, prompt_cost_per_1k_tokens=1.0)
    priced = _metric(tmp_path, {"a": "3"}, prompt_cost_per_1k_tokens=1.0, completion_cost_per_1k_tokens=2.0)
    Evaluator(config=EvaluationConfig(), metrics=[priced]).evaluate(_dataset(), _responses(a="r"))
    assert priced._judge_stats["judge_estimated_cost"]["currency"] == "USD"


@pytest.mark.parametrize("bad", [{"scale_min": 5, "scale_max": 5}, {"parsing": "loose"}, {"pass_threshold": 2},
                                 {"rubric": "x", "rubric_file": "y"}])
def test_invalid_options(tmp_path, bad) -> None:
    with pytest.raises(ConfigurationError):
        _metric(tmp_path, {}, **bad)


def test_registered_and_needs_a_judge_model() -> None:
    with pytest.raises(ConfigurationError, match="model"):
        create_metric("llm_judge")
    with pytest.raises(MetricError):
        create_metric("llm_judge", nope=1)


def test_provider_judge_built_from_options(tmp_path) -> None:
    metric = create_metric("llm_judge", provider="mock", model="judge-y", timeout_seconds=5)
    assert metric.judge.model_name == "judge-y" and metric.judge.provider_name == "mock"


def test_downstream_readers_treat_a_judge_failure_as_unavailable(tmp_path) -> None:
    from openbench.evalstats import compute_evaluation_statistics
    from openbench.itemscores import METRIC_UNAVAILABLE, collect_item_scores
    from openbench.reporting import ReportGenerator

    metric = _metric(tmp_path, {"a": "5", "b": "oops", "c": "2"})
    result = Evaluator(config=EvaluationConfig(), metrics=[metric]).evaluate(
        _dataset(), _responses(a="r", b="r", c="r")
    )
    assert collect_item_scores([result], "llm_judge")["b"].statuses == (METRIC_UNAVAILABLE,)
    assert compute_evaluation_statistics(result, resamples=50)["metrics"]["llm_judge"]
    assert "n/a" in ReportGenerator.to_markdown(result)  # category c1.. hard group has only b
    assert ReportGenerator.to_csv(result) and ReportGenerator.to_json(result)
