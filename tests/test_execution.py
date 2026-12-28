"""Unit tests for ExecutionEngine: retries, exponential backoff, timeouts, concurrency, and caching."""

from __future__ import annotations

import threading
from pathlib import Path

from openbench.adapters import GenerationConfig, MockModelProvider
from openbench.cache import ResponseCache
from openbench.dataset import Dataset, DatasetRecord
from openbench.execution import ExecutionConfig, ExecutionEngine, RetryPolicy


def _three_item_dataset() -> Dataset:
    return Dataset(
        name="exec_test_ds",
        source_path="memory://exec_test_ds",
        version="0.3.0",
        records=[
            DatasetRecord(id="e1", category="reasoning", prompt="P1?", expected_answer="A1"),
            DatasetRecord(id="e2", category="reasoning", prompt="P2?", expected_answer="A2"),
            DatasetRecord(id="e3", category="reasoning", prompt="P3?", expected_answer="A3"),
        ],
    )


def test_execution_engine_retries_transient_failures_and_succeeds(tmp_path: Path) -> None:
    """ExecutionEngine retries transient connection errors according to RetryPolicy and records retry counts."""
    ds = _three_item_dataset()
    mock = MockModelProvider(
        model_name="retry-mock",
        transient_failures_by_id={"e2": 2},
        simulated_latency_ms=0.5,
    )
    cfg = ExecutionConfig(
        concurrency=1,
        use_cache=False,
        retry_policy=RetryPolicy(max_attempts=3, initial_backoff_seconds=0.005),
    )
    engine = ExecutionEngine(provider=mock, config=cfg)
    outcome = engine.execute_dataset(ds)

    assert len(outcome.completed_record_ids) == 3
    assert len(outcome.failed_record_ids) == 0
    assert outcome.performance_report.retry_count == 2
    assert mock.call_counts["e2"] == 3


def test_execution_engine_handles_timeouts_and_permanent_failures() -> None:
    """ExecutionEngine classifies timeouts and permanent failures without crashing the rest of the batch."""
    ds = _three_item_dataset()
    mock = MockModelProvider(
        model_name="failure-mock",
        timeout_on_ids=["e1"],
        fail_on_ids=["e3"],
        simulated_latency_ms=0.5,
    )
    cfg = ExecutionConfig(
        concurrency=2,
        use_cache=False,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=0.005, retry_on_timeouts=False),
    )
    engine = ExecutionEngine(provider=mock, config=cfg)
    outcome = engine.execute_dataset(ds)

    assert outcome.completed_record_ids == ["e2"]
    assert sorted(outcome.failed_record_ids) == ["e1", "e3"]
    assert outcome.performance_report.timeout_count == 1
    assert outcome.performance_report.failed_requests == 2
    # e1 timed out with retry_on_timeouts=False -> only 1 attempt; e3 failed twice -> 1 retry
    assert mock.call_counts["e1"] == 1
    assert mock.call_counts["e3"] == 2


def test_execution_engine_cache_isolation_and_reuse(tmp_path: Path) -> None:
    """ResponseCache reuses responses for identical configs and never reuses across different models or temperatures."""
    ds = _three_item_dataset()
    cache = ResponseCache(cache_dir=tmp_path / "cache", enabled=True)

    mock1 = MockModelProvider(
        model_name="model-alpha",
        generation_config=GenerationConfig(temperature=0.0),
        simulated_latency_ms=0.5,
    )
    engine1 = ExecutionEngine(provider=mock1, config=ExecutionConfig(use_cache=True), cache=cache)

    # First run: all 3 are cache misses
    out1 = engine1.execute_dataset(ds)
    assert out1.performance_report.cached_requests == 0
    assert mock1.call_counts == {"e1": 1, "e2": 1, "e3": 1}

    # Second run with identical model & generation config: all 3 are cache hits (provider not called again)
    out2 = engine1.execute_dataset(ds)
    assert out2.performance_report.cached_requests == 3
    assert mock1.call_counts == {"e1": 1, "e2": 1, "e3": 1}

    # Third run with different temperature (0.7): cache keys differ -> 0 cache hits
    mock_temp = MockModelProvider(
        model_name="model-alpha",
        generation_config=GenerationConfig(temperature=0.7),
        simulated_latency_ms=0.5,
    )
    engine_temp = ExecutionEngine(provider=mock_temp, config=ExecutionConfig(use_cache=True), cache=cache)
    out3 = engine_temp.execute_dataset(ds)
    assert out3.performance_report.cached_requests == 0
    assert mock_temp.call_counts == {"e1": 1, "e2": 1, "e3": 1}


def test_execution_engine_cancellation_support() -> None:
    """Setting cancel_event stops execution of remaining pending records gracefully."""
    ds = _three_item_dataset()
    cancel_event = threading.Event()
    cancel_event.set()

    mock = MockModelProvider(model_name="cancel-mock")
    engine = ExecutionEngine(provider=mock, config=ExecutionConfig(use_cache=False))
    outcome = engine.execute_dataset(ds, cancel_event=cancel_event)

    assert outcome.was_cancelled is True
    assert len(outcome.completed_record_ids) == 0


def test_an_answer_that_cant_be_cached_is_kept_and_not_asked_again(tmp_path: Path, capsys) -> None:
    """A full disk or a folder that can't be written to isn't a failed request: the answer is paid for."""
    blocked = tmp_path / "cache"
    blocked.write_text("a file where the cache folder should be", encoding="utf-8")
    mock = MockModelProvider(model_name="paid")
    engine = ExecutionEngine(provider=mock, config=ExecutionConfig(concurrency=2), cache=ResponseCache(cache_dir=blocked))
    outcome = engine.execute_dataset(_three_item_dataset())

    assert outcome.failed_record_ids == [] and len(outcome.response_set.responses) == 3
    assert mock.call_counts == {"e1": 1, "e2": 1, "e3": 1}
    said = capsys.readouterr().err
    assert said.count("new answers can't be kept in the cache") == 1 and "pay for them again" in said


def test_a_full_disk_stops_the_asking_and_leaves_no_half_line_in_the_cache(tmp_path: Path, monkeypatch, capsys) -> None:
    """Half a line would make every answer kept before it unreadable."""
    ds = _three_item_dataset()
    mock = MockModelProvider(model_name="paid")
    ExecutionEngine(provider=mock, cache=ResponseCache(cache_dir=tmp_path)).execute_dataset(ds)
    index = tmp_path / "cache_entries.jsonl"
    kept = index.read_bytes()
    real_open = Path.open

    def full_disk(self: Path, mode: str = "r", *args, **kwargs):
        handle = real_open(self, mode, *args, **kwargs)
        if self != index or "a" not in mode:
            return handle
        write = handle.write

        class Full:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                handle.close()

            def write(self, text: str) -> None:
                write(text[:20])
                handle.flush()
                raise OSError(28, "No space left on device")

        return Full()

    monkeypatch.setattr(Path, "open", full_disk)
    other = MockModelProvider(model_name="other")
    cache = ResponseCache(cache_dir=tmp_path)
    outcome = ExecutionEngine(provider=other, cache=cache).execute_dataset(ds)
    monkeypatch.undo()

    # What was answered counts. The rest isn't asked, because it couldn't be kept.
    assert cache.not_stored and outcome.completed_record_ids == ["e1"] and other.call_counts == {"e1": 1}
    said = capsys.readouterr().err
    assert said.count("No space left on device") == 1 and "No more are asked for now" in said
    assert index.read_bytes() == kept
    again = ExecutionEngine(provider=mock, cache=ResponseCache(cache_dir=tmp_path)).execute_dataset(ds)
    assert sum(mock.call_counts.values()) == 3 and again.failed_record_ids == []
