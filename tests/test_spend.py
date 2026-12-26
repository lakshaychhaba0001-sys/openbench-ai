"""Cost and time per model and per solved task, on hand-worked stored runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from _v040_helpers import correct_answers, evaluate, write_dataset
from openbench import (
    DatasetLoader,
    EvaluationConfig,
    ExecutionConfig,
    ExperimentManager,
    MockModelProvider,
    PricingConfig,
    ResponseCache,
    ResponseItem,
)
from openbench.metrics.base import AggregateMetricResult
from openbench.metrics.llm_judge import LLMJudgeMetric
from openbench.paired import ComparisonArm
from openbench.spend import arm_spend

# Item i (1 to 4) uses 1000 * i prompt tokens and 100 completion tokens, and takes i seconds.
# At 0.5 per 1,000 in and 2 per 1,000 out: 0.7 + 1.2 + 1.7 + 2.2 = 5.8.
PRICES = PricingConfig(0.5, 2.0)
METRIC = "exact_match"


class HandWorked(MockModelProvider):
    """Mock provider with a known token count and time per item."""

    def __init__(self, *args, no_tokens=(), **kwargs) -> None:
        super().__init__(*args, simulated_latency_ms=0.0, **kwargs)
        self.no_tokens = set(no_tokens)

    def generate_one(self, record):
        reply = super().generate_one(record).response
        i = int(record.id[-3:])
        usage = {"prompt_tokens": 1000 * i, "completion_tokens": 100, "total_tokens": 1000 * i + 100}
        return ResponseItem(record.id, reply, i * 1000.0, None if record.id in self.no_tokens else usage)


@pytest.fixture
def data(tmp_path):
    return DatasetLoader.load(str(write_dataset(tmp_path / "items.jsonl", 4)))


@pytest.fixture
def manager(tmp_path):
    return ExperimentManager(tmp_path / "exp")


def _provider(wrong=(), **kwargs):
    return HandWorked("m", response_map={f"item_{i:03d}": "wrong" for i in wrong}, **kwargs)


def _run(manager, data, provider, *, pricing=PRICES, cache=None, **execution):
    config = ExecutionConfig(use_cache=cache is not None, pricing=pricing, **execution)
    record, _, _ = manager.execute_and_record(
        data, provider, EvaluationConfig(metric_names=[METRIC]), config, cache
    )
    return record.run_id


def _spend(manager, identifier, metric=METRIC):
    return arm_spend(ComparisonArm.from_experiments(manager, identifier), manager, metric=metric)


def _edit_performance(manager, run_id, change) -> None:
    path = Path(manager.load_run_record(run_id).run_dir) / "performance.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_single_run_matches_the_hand_worked_numbers(manager, data):
    run = _run(manager, data, _provider(wrong=[1, 2]))
    assert _spend(manager, run) == {
        "arm_id": run,
        "metric": METRIC,
        "answers": 4,
        "cached_answers": 0,
        "failed_requests": 0,
        "solved_answers": 2,
        "cost_per_task": 1.45,
        "cost_per_solved": 2.9,
        "cost_per_solved_note": None,
        "cost_total": 5.8,
        "cost_note": None,
        "currency": "USD",
        "price_source": None,
        "tokens_in_per_task": 2500.0,
        "tokens_out_per_task": 100.0,
        "token_source": "provider_reported",
        "timed_answers": 4,
        "median_seconds": 2.5,
        "p95_seconds": 3.85,
        "judge_calls": 0,
        "judge_cost": None,
        "judge_currency": None,
    }


def test_total_agrees_with_the_run_and_a_tiny_cost_is_not_rounded_to_zero(manager, data):
    run = _run(manager, data, _provider())
    stored = manager.load_performance(run)["estimated_cost"]["estimated_total_cost"]
    assert _spend(manager, run)["cost_total"] == pytest.approx(stored, abs=1e-6)

    tiny = _run(manager, data, _provider(), pricing=PricingConfig(1e-9, 0.0))
    assert manager.load_performance(tiny)["estimated_cost"]["estimated_total_cost"] == 0
    assert _spend(manager, tiny)["cost_total"] == 1e-8


def test_none_solved(manager, data):
    spend = _spend(manager, _run(manager, data, _provider(wrong=[1, 2, 3, 4])))
    assert spend["solved_answers"] == 0
    assert spend["cost_per_solved"] is None
    assert spend["cost_per_solved_note"] == "none solved"
    assert spend["cost_total"] == 5.8


def test_metric_that_was_not_computed_is_not_none_solved(manager, data):
    run = _run(manager, data, _provider())
    spend = arm_spend(ComparisonArm.from_experiments(manager, run), manager)
    assert spend["metric"] == "checklist_solved"
    assert spend["solved_answers"] is None
    assert spend["cost_per_solved"] is None
    assert spend["cost_per_solved_note"] == "not scored"
    assert spend["cost_per_task"] == 1.45


def test_an_answer_without_a_mark_is_in_no_cost_per_solved_task(manager, data):
    arm = ComparisonArm.from_experiments(manager, _run(manager, data, _provider(wrong=[2])))
    del arm.evaluations[0].individual_results[3].metrics[METRIC]
    spend = arm_spend(arm, manager, metric=METRIC)
    assert (spend["answers"], spend["solved_answers"]) == (4, 2)
    assert (spend["cost_per_task"], spend["cost_total"]) == (1.45, 5.8)
    assert spend["cost_per_solved"] == pytest.approx((0.7 + 1.2 + 1.7) / 2)


def test_no_prices_keeps_tokens_and_time(manager, data):
    spend = _spend(manager, _run(manager, data, _provider(), pricing=None))
    assert spend["cost_note"] == spend["cost_per_solved_note"] == "no prices"
    for key in ("cost_per_task", "cost_per_solved", "cost_total", "currency"):
        assert spend[key] is None
    assert spend["tokens_in_per_task"] == 2500.0
    assert spend["median_seconds"] == 2.5


def test_free_model_costs_zero_not_unknown(manager, data):
    spend = _spend(manager, _run(manager, data, _provider(), pricing=PricingConfig(0.0, 0.0)))
    assert spend["cost_per_task"] == spend["cost_per_solved"] == spend["cost_total"] == 0.0
    assert spend["cost_note"] is None


def test_cached_answers_cost_the_same_and_have_no_time(tmp_path, manager, data):
    cache = ResponseCache(cache_dir=str(tmp_path / "cache"))
    fresh = _spend(manager, _run(manager, data, _provider(), cache=cache))
    again = _spend(manager, _run(manager, data, _provider(), cache=cache))
    assert again["cached_answers"] == again["answers"] == 4
    assert again["cost_total"] == fresh["cost_total"] == 5.8
    assert fresh["timed_answers"] == 4
    assert again["timed_answers"] == 0
    assert again["median_seconds"] is None and again["p95_seconds"] is None


def test_partly_cached_run_times_only_fresh_answers(tmp_path, manager, data):
    cache = ResponseCache(cache_dir=str(tmp_path / "cache"))
    _run(manager, data, _provider(fail_on_ids=["item_003", "item_004"]), cache=cache)
    spend = _spend(manager, _run(manager, data, _provider(), cache=cache))
    assert (spend["cached_answers"], spend["timed_answers"]) == (2, 2)
    assert spend["median_seconds"] == 3.5


def test_resumed_run_does_not_time_answers_that_came_from_the_cache(tmp_path, manager, data):
    cache = ResponseCache(cache_dir=str(tmp_path / "cache"))
    broken = _provider(fail_on_ids=["item_003", "item_004"])
    _run(manager, data, broken, cache=cache)
    run = _run(manager, data, broken, cache=cache)
    manager.resume_run(run, _provider(), cache=cache)
    rows = manager.load_performance(run)["per_request_telemetry"]
    assert [(r["latency_ms"], r["cache_hit"]) for r in rows[:2]] == [(0.0, False)] * 2
    spend = _spend(manager, run)
    assert (spend["answers"], spend["timed_answers"], spend["median_seconds"]) == (4, 2, 3.5)
    assert spend["cost_total"] == 5.8


def test_failed_requests_do_not_make_a_model_look_cheaper(manager, data):
    spend = _spend(manager, _run(manager, data, _provider(fail_on_ids=["item_004"])))
    assert (spend["answers"], spend["failed_requests"], spend["solved_answers"]) == (3, 1, 3)
    assert spend["cost_total"] == 3.6  # 0.7 + 1.2 + 1.7
    assert spend["cost_per_task"] == spend["cost_per_solved"] == 1.2


def test_run_where_every_request_failed(manager, data):
    run = _run(manager, data, _provider(fail_on_ids=[r.id for r in data.records]))
    spend = _spend(manager, run)
    assert (spend["answers"], spend["failed_requests"]) == (0, 4)
    assert spend["cost_per_task"] is spend["cost_total"] is spend["cost_per_solved"] is None
    assert spend["token_source"] == "unavailable"


def test_answers_without_tokens_leave_the_total_unknown(manager, data):
    spend = _spend(manager, _run(manager, data, _provider(no_tokens=["item_004"])))
    assert spend["cost_per_task"] == 1.2  # the average of the three that are known
    assert spend["tokens_in_per_task"] == 2000.0
    assert spend["cost_total"] is None and spend["cost_per_solved"] is None
    assert spend["cost_note"] == "some answers have no price or no token counts"


def test_no_tokens_at_all_is_told_apart_from_no_prices(manager, data):
    ids = [r.id for r in data.records]
    spend = _spend(manager, _run(manager, data, _provider(no_tokens=ids)))
    assert spend["cost_note"] == "no token counts"
    assert spend["token_source"] == "unavailable"
    assert spend["tokens_in_per_task"] is None
    assert spend["cost_per_task"] is None
    assert spend["median_seconds"] == 2.5


def test_a_stored_0_for_an_answer_with_text_is_unknown_and_not_free(manager, data):
    """Runs from before v0.6.0 can hold the 0 of a server that doesn't count. An empty answer really has 0."""
    empty = {data.records[0].id: ""}
    run = _run(manager, data, HandWorked("m", response_map=empty))

    def zeros(payload):
        for row in payload["per_request_telemetry"]:
            row["completion_tokens"] = 0

    _edit_performance(manager, run, zeros)
    spend = _spend(manager, run)
    assert spend["answers"] == 4
    assert spend["cost_per_task"] == 0.5  # the empty answer: 1,000 tokens in, 0 out
    assert spend["cost_total"] is None
    assert spend["cost_note"] == "some answers have no price or no token counts"


def test_estimated_tokens_are_labelled(manager, data):
    ids = [r.id for r in data.records]
    estimated = _run(manager, data, _provider(no_tokens=ids), estimate_missing_tokens=True)
    assert _spend(manager, estimated)["token_source"] == "locally_estimated"
    mixed = _run(manager, data, _provider(no_tokens=ids[:1]), estimate_missing_tokens=True)
    assert _spend(manager, mixed)["token_source"] == "mixed_provider_and_estimated"


def test_repeat_group_adds_costs_and_keeps_the_averages(manager, data):
    group = manager.execute_repeated(
        data,
        _provider(wrong=[1, 2]),
        3,
        evaluation_config=EvaluationConfig(metric_names=[METRIC]),
        execution_config=ExecutionConfig(use_cache=False, pricing=PRICES),
    )
    spend = _spend(manager, group.repeat_group_id)
    assert (spend["answers"], spend["solved_answers"], spend["timed_answers"]) == (12, 6, 12)
    assert spend["cost_total"] == 17.4  # 3 * 5.8
    assert spend["cost_per_task"] == 1.45
    assert spend["cost_per_solved"] == 2.9


def test_different_currencies_are_never_added(manager, data):
    runs = [
        _run(manager, data, _provider()),
        _run(manager, data, _provider(), pricing=PricingConfig(0.5, 2.0, "EUR")),
    ]
    arms = [ComparisonArm.from_experiments(manager, run) for run in runs]
    both = ComparisonArm(
        "both", "m", arms[0].evaluations + arms[1].evaluations,
        run_records=arms[0].run_records + arms[1].run_records,
    )
    spend = arm_spend(both, manager, metric=METRIC)
    assert spend["cost_note"] == spend["cost_per_solved_note"] == "different currencies"
    for key in ("cost_per_task", "cost_per_solved", "cost_total", "currency"):
        assert spend[key] is None


def test_one_repetition_without_prices_leaves_the_total_unknown(manager, data):
    runs = [_run(manager, data, _provider()), _run(manager, data, _provider(), pricing=None)]
    arms = [ComparisonArm.from_experiments(manager, run) for run in runs]
    both = ComparisonArm(
        "both", "m", arms[0].evaluations + arms[1].evaluations,
        run_records=arms[0].run_records + arms[1].run_records,
    )
    spend = arm_spend(both, manager, metric=METRIC)
    assert spend["cost_per_task"] == 1.45
    assert spend["cost_total"] is None and spend["cost_per_solved"] is None


def test_evaluation_file_has_no_cost_or_time(tmp_path):
    path = evaluate(
        write_dataset(tmp_path / "d.jsonl", 4), correct_answers(4, wrong=(1,)), "m", tmp_path / "a.json"
    )
    spend = arm_spend(ComparisonArm.from_evaluation_file(path), None, metric=METRIC)
    assert (spend["answers"], spend["solved_answers"]) == (4, 3)
    assert spend["cost_note"] == spend["cost_per_solved_note"] == "no run data"
    assert spend["cost_per_task"] is None and spend["median_seconds"] is None


@pytest.mark.parametrize("bad", [float("nan"), -1, "7", True, None])
def test_damaged_numbers_are_unknown_not_zero(manager, data, bad):
    run = _run(manager, data, _provider())

    def damage(payload):
        payload["per_request_telemetry"][3].update(prompt_tokens=bad, latency_ms=bad)

    _edit_performance(manager, run, damage)
    spend = _spend(manager, run)
    assert spend["cost_per_task"] == 1.2
    assert spend["cost_total"] is None
    assert spend["timed_answers"] == 3


def test_unreadable_performance_file(manager, data):
    run = _run(manager, data, _provider())
    (Path(manager.load_run_record(run).run_dir) / "performance.json").write_text("{", encoding="utf-8")
    spend = _spend(manager, run)
    assert (spend["answers"], spend["cost_note"]) == (4, "no run data")


def test_judge_cost_from_a_real_judge_run_stays_apart(tmp_path, manager, data, monkeypatch):
    def build(*_args, **_kwargs):
        return MockModelProvider(
            "judge-x", response_map={r.id: "5" for r in data.records}, use_expected_answer=False
        )

    monkeypatch.setattr(LLMJudgeMetric, "_build_judge", build)
    config = EvaluationConfig(
        metric_names=[METRIC, "llm_judge"],
        metric_options={
            "llm_judge": {
                "model": "judge-x",
                "cache_dir": str(tmp_path / "judge-cache"),
                "prompt_cost_per_1k_tokens": 1.0,
                "completion_cost_per_1k_tokens": 10.0,
                "currency": "EUR",
            }
        },
    )
    record, evaluation, _ = manager.execute_and_record(
        data, _provider(), config, ExecutionConfig(use_cache=False, pricing=PRICES)
    )
    details = evaluation.aggregate_results["llm_judge"].details
    expected = details["judge_prompt_tokens"] / 1000 + details["judge_completion_tokens"] / 100
    spend = _spend(manager, record.run_id)
    assert spend["judge_calls"] == 4
    assert spend["judge_cost"] == pytest.approx(expected) and expected > 0
    assert spend["judge_currency"] == "EUR"
    assert (spend["cost_total"], spend["currency"]) == (5.8, "USD")


def _judge_details(calls=4, cost=PRICES, model="judge-x"):
    details = {"judge": {"model_name": model}, "judge_calls": calls, "judge_failed_items": 0,
               "judge_prompt_tokens": 1000, "judge_completion_tokens": 100}
    if cost is not None:
        details["judge_estimated_cost"] = cost.estimate_cost(1000, 100)
    return details


@pytest.mark.parametrize(
    ("solved", "marks", "calls", "cost", "currency"),
    [
        (_judge_details(), _judge_details(), 4, 0.7, "USD"),  # one shared judge, counted once
        (_judge_details(), _judge_details(model="judge-y"), 8, 1.4, "USD"),
        (_judge_details(), _judge_details(model="judge-y", cost=None), 8, None, None),
        (_judge_details(), _judge_details(cost=PricingConfig(0.5, 2.0, "EUR")), 8, None, None),
        (_judge_details(calls=0), {}, 0, None, None),
    ],
)
def test_checklist_metrics_that_share_a_judge_count_once(
    manager, data, solved, marks, calls, cost, currency
):
    arm = ComparisonArm.from_experiments(manager, _run(manager, data, _provider()))
    for name, details in (("checklist_solved", solved), ("checklist", marks)):
        arm.evaluations[0].aggregate_results[name] = AggregateMetricResult(
            name, "0.1.0", 1.0, 4, 4, 4, details
        )
    spend = arm_spend(arm, manager, metric=METRIC)
    assert (spend["judge_calls"], spend["judge_cost"], spend["judge_currency"]) == (calls, cost, currency)


def test_result_is_plain_json_and_reading_changes_nothing(manager, data):
    run = _run(manager, data, _provider())
    before = {p.name: p.read_bytes() for p in Path(manager.load_run_record(run).run_dir).iterdir()}
    spend = _spend(manager, run)
    assert json.loads(json.dumps(spend, allow_nan=False)) == spend == _spend(manager, run)
    assert {p.name: p.read_bytes() for p in Path(manager.load_run_record(run).run_dir).iterdir()} == before
