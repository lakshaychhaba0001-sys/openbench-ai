"""Estimated token counts keep their label in the cache, on resume and in stored responses."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from _v040_helpers import write_dataset
from openbench import (
    DatasetLoader,
    EvaluationConfig,
    Evaluator,
    ExecutionConfig,
    ExperimentManager,
    MockModelProvider,
    ResponseCache,
    ResponseLoader,
)

CONFIG = EvaluationConfig(metric_names=["exact_match"])


@pytest.fixture
def data(tmp_path):
    return DatasetLoader.load(str(write_dataset(tmp_path / "items.jsonl", 4)))


@pytest.fixture
def manager(tmp_path):
    return ExperimentManager(tmp_path / "exp")


def _run(manager, data, tmp_path, *, reported=False, estimate=True, fail=()):
    """One run that reads the cache from disk, as a new process would."""
    provider = MockModelProvider("m", report_tokens=reported, fail_on_ids=list(fail))
    cache = ResponseCache(cache_dir=str(tmp_path / "cache"))
    record, _, _ = manager.execute_and_record(
        data, provider, CONFIG, ExecutionConfig(estimate_missing_tokens=estimate), cache
    )
    return record


def _usage(manager, record):
    return manager.load_performance(record.run_id)["token_usage_summary"]


def _cache_lines(tmp_path):
    text = (tmp_path / "cache" / "cache_entries.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.split("\n") if line]


def _responses(record):
    path = Path(record.run_dir) / "responses.json"
    return path, json.loads(path.read_text(encoding="utf-8"))["responses"]


@pytest.mark.parametrize("estimate", [True, False])
def test_estimates_from_the_cache_stay_estimates(tmp_path, manager, data, estimate):
    first = _run(manager, data, tmp_path)
    again = _run(manager, data, tmp_path, estimate=estimate)
    assert manager.load_performance(again.run_id)["cached_requests"] == 4
    assert _usage(manager, first)["source"] == _usage(manager, again)["source"] == "locally_estimated"
    assert "estimation_disclaimer" in _usage(manager, again)
    assert _usage(manager, first)["total_tokens"] == _usage(manager, again)["total_tokens"]
    # The cached copy is stored with its label again, so a third step still knows.
    assert {r["token_source"] for r in _responses(again)[1]} == {"locally_estimated"}


def test_resumed_estimates_stay_estimates(tmp_path, manager, data):
    record = _run(manager, data, tmp_path, fail=["item_003", "item_004"])
    provider = MockModelProvider("m", report_tokens=True)
    manager.resume_run(record.run_id, provider, cache=ResponseCache(enabled=False))
    usage = _usage(manager, record)
    assert usage["source"] == "mixed_provider_and_estimated"
    assert (usage["locally_estimated_count"], usage["provider_reported_count"]) == (2, 2)


def test_evaluating_stored_responses_again_keeps_the_label(tmp_path, manager, data):
    path, _ = _responses(_run(manager, data, tmp_path))
    response_set = ResponseLoader.load_file(path)
    result = Evaluator(config=CONFIG).evaluate(data, response_set)
    record = manager.register_external_evaluation(data, response_set, result)
    assert _usage(manager, record)["source"] == "locally_estimated"


def test_reported_counts_are_stored_as_before(tmp_path, manager, data):
    record = _run(manager, data, tmp_path, reported=True)
    assert all("token_source" not in row for row in _cache_lines(tmp_path) + _responses(record)[1])
    assert _usage(manager, _run(manager, data, tmp_path, reported=True))["source"] == "provider_reported"


def test_entries_stored_without_a_label_are_read_as_before(tmp_path, manager, data):
    record = _run(manager, data, tmp_path)
    for path in (tmp_path / "cache" / "cache_entries.jsonl", _responses(record)[0]):
        text = path.read_text(encoding="utf-8").replace('"token_source": "locally_estimated"', '"x": 1')
        path.write_text(text, encoding="utf-8")
    assert _usage(manager, _run(manager, data, tmp_path))["source"] == "provider_reported"
    assert [i.token_source for i in ResponseLoader.load_file(_responses(record)[0]).responses] == [None] * 4


@pytest.mark.parametrize("label", ["provider_reported", "tiktoken", 7, None, ["locally_estimated"]])
def test_other_labels_in_a_response_file_are_ignored(tmp_path, label):
    path = tmp_path / "responses.json"
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    entry = {"id": "a", "response": "r", "token_usage": usage, "token_source": label}
    path.write_text(
        json.dumps({"model_name": "m", "model_version": "1", "responses": [entry]}), encoding="utf-8"
    )
    item = ResponseLoader.load_file(path).responses[0]
    assert item.token_source is None
    assert item.token_usage == usage


@pytest.mark.parametrize("estimate", [True, False])
def test_an_answer_with_0_tokens_has_no_token_counts(tmp_path, manager, data, monkeypatch, estimate):
    """Some servers send a usage of 0. Such a model would look free, and so the cheaper one."""
    ask = MockModelProvider.generate_one

    def generate_one(self, record):
        item = ask(self, record)
        return dataclasses.replace(item, token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})

    monkeypatch.setattr(MockModelProvider, "generate_one", generate_one)
    record = _run(manager, data, tmp_path, reported=True, estimate=estimate)
    usages = [item.get("token_usage") for item in _responses(record)[1]]
    if estimate:
        assert all(usage["completion_tokens"] > 0 for usage in usages)
        assert _usage(manager, record)["provider_reported_count"] == 0
    else:
        assert usages == [None] * len(usages)
