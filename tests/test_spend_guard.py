"""A cost limit that holds while requests are being sent (offline, with providers that overspend).

Each fake provider keeps the bill that a real one would send, whatever it reports. The tests
compare that bill with the limit, and not with what OpenBench believes was used.
"""

from __future__ import annotations

import json
import random
import shutil
import socket
import threading
import time
import urllib.error
from pathlib import Path

import pytest

from openbench.adapters._http import request_json
from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter, GenerationConfig
from openbench.cache import ResponseCache
from openbench.cli import main
from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import ResponseItem
from openbench.exceptions import ConfigurationError, OpenBenchError, ProviderRateLimitError
from openbench.execution import ExecutionConfig, ExecutionEngine, RetryPolicy
from openbench.experiments import ExperimentManager
from openbench.performance import PricingConfig, ceiling_tokens
from openbench.spend_guard import SpendGuard, SpendLimitError

PRICE = PricingConfig(1.0, 1.0)  # 1 for every 1,000 tokens, so amounts are easy to follow


class Provider(BaseModelAdapter):
    """Bills ``output`` tokens for each request, and answers, fails or reports as told."""

    provider_name = "fake"

    def __init__(self, act=None, *, output: int = 10, max_tokens: int = 100, model_name: str = "m") -> None:
        super().__init__(model_name=model_name, model_version="1", generation_config=GenerationConfig(max_tokens=max_tokens))
        self.act = act or (lambda record, output: self.reply(record, output))
        self.output = output
        self.bill = 0.0
        self.sent: list[str] = []
        self.lock = threading.Lock()

    @staticmethod
    def reply(record: DatasetRecord, output: int, **usage: int) -> ResponseItem:
        usage = usage or {"prompt_tokens": 1, "completion_tokens": output, "total_tokens": 1 + output}
        return ResponseItem(id=record.id, response="yes", latency_ms=1.0, token_usage=usage)

    def charge(self, prompt: int, output: int) -> None:
        with self.lock:
            self.bill += (prompt + output) / 1000

    def generate_one(self, record: DatasetRecord) -> ResponseItem:
        with self.lock:
            self.sent.append(record.id)
        self.charge(1, self.output)
        return self.act(record, self.output)


def _records(count: int) -> list[DatasetRecord]:
    return [DatasetRecord(f"r{i:03}", "c", "word", "yes", {}) for i in range(count)]


def _execute(provider: Provider, guard: SpendGuard | None, count: int = 20, *, concurrency: int = 1, attempts: int = 3):
    config = ExecutionConfig(
        pricing=PRICE, concurrency=concurrency, use_cache=False,
        retry_policy=RetryPolicy(max_attempts=attempts, initial_backoff_seconds=0),
    )
    dataset = Dataset(name="d", records=_records(count), source_path="memory://d")
    return ExecutionEngine(provider, config, ResponseCache(enabled=False), spend_guard=guard).execute_dataset(dataset)


ONE = (ceiling_tokens("word") + 100) / 1000  # the most that one request can cost


# -- the rule ---------------------------------------------------------------------------------


def test_a_request_that_no_longer_fits_is_not_sent() -> None:
    guard = SpendGuard(1.0)
    first = guard.reserve(PRICE, prompt_tokens=100, max_tokens=500)
    first.answered({"prompt_tokens": 90, "completion_tokens": 310, "total_tokens": 400})
    assert guard.spent == pytest.approx(0.4) and not guard.stopped
    guard.reserve(PRICE, prompt_tokens=100, max_tokens=500).answered({"prompt_tokens": 1, "completion_tokens": 1})
    with pytest.raises(SpendLimitError, match="can cost up to 0.6 USD, which no longer fits"):
        guard.reserve(PRICE, prompt_tokens=100, max_tokens=500, label="p/m")
    assert guard.stopped and "0.402 of 1.0 USD used" in guard.message()
    with pytest.raises(SpendLimitError):  # stopped is stopped, also for a cheap request
        guard.reserve(PRICE, prompt_tokens=0, max_tokens=1)


def test_what_an_attempt_counts() -> None:
    def spent(close) -> tuple[float, float, int]:
        guard = SpendGuard(10)
        ticket = guard.reserve(PRICE, prompt_tokens=100, max_tokens=900)
        close(ticket)
        close(ticket)  # a ticket counts once
        return round(guard.spent, 9), round(guard.assumed, 9), guard.failed_attempts

    refused = OpenBenchError("HTTP 401")
    refused.request_refused = True
    assert spent(lambda t: t.failed(TimeoutError("timed out"))) == (1.0, 1.0, 1)
    assert spent(lambda t: t.failed(ValueError("no JSON"))) == (1.0, 1.0, 1)
    assert spent(lambda t: t.failed(ProviderRateLimitError("429"))) == (0.0, 0.0, 1)
    assert spent(lambda t: t.failed(refused)) == (0.0, 0.0, 1)
    assert spent(lambda t: t.not_sent()) == (0.0, 0.0, 0)
    # No token counts, or half of them, are the most it can be. Thinking may stand in the total only.
    assert spent(lambda t: t.answered(None)) == (1.0, 1.0, 0)
    assert spent(lambda t: t.answered({"prompt_tokens": 5})) == (1.0, 1.0, 0)
    assert spent(lambda t: t.answered({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 500})) == (0.5, 0.0, 0)
    assert spent(lambda t: t.answered({"prompt_tokens": 100, "completion_tokens": 5, "reasoning_tokens": 800})) == (0.9, 0.0, 0)
    # A server that writes 0 didn't count. A prompt and an answer always have a token.
    assert spent(lambda t: t.answered({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})) == (1.0, 1.0, 0)
    assert spent(lambda t: t.answered({"prompt_tokens": 0, "completion_tokens": 50})) == (1.0, 1.0, 0)
    assert spent(lambda t: t.answered({"prompt_tokens": 100, "completion_tokens": 0})) == (1.0, 1.0, 0)
    # What is above the limit of one answer counts as well, even where the prompt wasn't counted.
    assert spent(lambda t: t.answered({"prompt_tokens": 0, "completion_tokens": 2000})) == (2.1, 2.1, 0)


def test_a_model_that_took_more_is_expected_to_do_so_again() -> None:
    guard = SpendGuard(1.0)
    guard.reserve(PRICE, prompt_tokens=10, max_tokens=90, label="p/m").answered({"prompt_tokens": 410, "completion_tokens": 5})
    ticket = guard.reserve(PRICE, prompt_tokens=10, max_tokens=90, label="p/m")
    assert ticket.amount == pytest.approx(0.5)  # 400 hidden prompt tokens more
    ticket.not_sent()
    assert guard.reserve(PRICE, prompt_tokens=10, max_tokens=90, label="p/other").amount == pytest.approx(0.1)


def test_a_provider_that_counts_more_than_expected_every_time_stays_under_the_limit() -> None:
    # 8 tokens more than max_tokens isn't stopped, so later requests have to allow for it.
    prompt = ceiling_tokens("word")
    provider = Provider(
        lambda record, output: Provider.reply(record, output, prompt_tokens=prompt, completion_tokens=output), output=108
    )
    guard = SpendGuard(limit=9 * (ONE + 0.008) + ONE + 0.002)
    _execute(provider, guard)
    assert len(provider.sent) == 9 and guard.spent <= guard.limit


def test_the_system_prompt_is_part_of_a_request() -> None:
    provider, plain = Provider(), Provider()
    provider.system_prompt = "Answer in one word."
    guard = SpendGuard(limit=5)
    extra = guard.reserve_for(provider, PRICE, "word").amount - guard.reserve_for(plain, PRICE, "word").amount
    assert extra == pytest.approx(ceiling_tokens("Answer in one word.") / 1000)


def test_a_request_waiting_for_its_turn_is_not_sent_after_a_stop(monkeypatch) -> None:
    guard = SpendGuard(limit=5)

    class Limiter:
        total_wait_seconds = 0.0

        def acquire(self) -> None:
            if provider.sent:  # another answer stops the run while this request waits
                guard.reserve(PRICE, prompt_tokens=1, max_tokens=1).answered({"prompt_tokens": 1, "completion_tokens": 500})

    monkeypatch.setattr("openbench.execution.RequestRateLimiter", lambda *_, **__: Limiter())
    provider = Provider()
    config = ExecutionConfig(pricing=PRICE, use_cache=False, max_requests_per_minute=60)
    dataset = Dataset(name="d", records=_records(5), source_path="memory://d")
    ExecutionEngine(provider, config, ResponseCache(enabled=False), spend_guard=guard).execute_dataset(dataset)
    assert provider.sent == ["r000"] and guard.stopped
    assert guard.spent == pytest.approx(0.011 + 0.501)  # what was set aside for the second is back


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), True, "5"])
def test_a_limit_is_a_number(bad) -> None:
    with pytest.raises(ConfigurationError):
        SpendGuard(bad)


def test_prices_must_be_known_and_in_the_guards_currency() -> None:
    guard = SpendGuard(1.0, "USD")
    assert guard.covers(PricingConfig(1, 1, "usd")) and not guard.covers(PricingConfig(1, 1, "EUR")) and not guard.covers(None)
    with pytest.raises(ConfigurationError, match="needs prices in USD"):
        guard.reserve(None, prompt_tokens=1, max_tokens=1)
    with pytest.raises(ConfigurationError, match="needs token prices in USD for fake/m"):
        ExecutionEngine(Provider(), ExecutionConfig(), spend_guard=guard)


def test_a_limit_equal_to_the_ceiling_lets_everything_through() -> None:
    provider = Provider(output=100)
    outcome = _execute(provider, SpendGuard(round(20 * ONE, 6)))
    assert len(outcome.completed_record_ids) == 20 and outcome.stopped_by_limit is None


# -- providers that overspend (the two cases of the review) -----------------------------------


@pytest.mark.parametrize("concurrency", [1, 4])
def test_a_provider_that_ignores_max_tokens_is_stopped_at_once(concurrency) -> None:
    provider = Provider(output=700)  # max_tokens is 100
    limit = 20 * ONE
    outcome = _execute(provider, SpendGuard(limit), concurrency=concurrency)
    assert "wrote 700 tokens for one answer, although max_tokens is 100" in outcome.stopped_by_limit
    assert "doesn't keep to max_tokens" in outcome.stopped_by_limit
    assert len(provider.sent) <= concurrency and provider.bill < limit
    assert outcome.completed_record_ids  # what was paid for is kept
    # Without a guard, as before: everything is sent, and the bill is far above the limit.
    provider = Provider(output=700)
    assert _execute(provider, None).stopped_by_limit is None
    assert provider.bill > 6 * limit


def test_thinking_that_is_only_in_the_total_counts_too() -> None:
    provider = Provider(lambda r, out: Provider.reply(r, out, prompt_tokens=1, completion_tokens=5, total_tokens=1 + out), output=700)
    outcome = _execute(provider, SpendGuard(20 * ONE))
    assert len(provider.sent) == 1 and "wrote 700 tokens" in outcome.stopped_by_limit


def test_a_few_tokens_above_max_tokens_do_not_stop_a_run() -> None:
    provider = Provider(output=101)
    assert len(_execute(provider, SpendGuard(100)).completed_record_ids) == 20


@pytest.mark.parametrize("concurrency", [1, 6])
def test_timed_out_answers_that_are_billed_stay_under_the_limit(concurrency) -> None:
    def late(record, output):
        raise TimeoutError("timed out")

    provider = Provider(late, output=100)
    limit = 20 * ONE
    guard = SpendGuard(limit)
    outcome = _execute(provider, guard, concurrency=concurrency)
    assert provider.bill <= guard.spent <= limit + 1e-6
    assert len(provider.sent) == 20 and guard.failed_attempts == 20  # not 3 times 20
    assert outcome.stopped_by_limit and "counted at the most it can be" in guard.message()
    telemetry = outcome.performance_report.per_request_telemetry
    assert sum(row.attempts for row in telemetry) == 20 and len(telemetry) < 20
    unguarded = Provider(late, output=100)
    _execute(unguarded, None)
    assert unguarded.bill > 2 * limit


@pytest.mark.parametrize("seed", range(12))
def test_the_bill_never_passes_the_limit(seed) -> None:
    rng = random.Random(seed)
    lock = threading.Lock()
    provider = Provider(max_tokens=100)

    def act(record, _):
        with lock:
            output, kind, wait = rng.randint(1, 100), rng.random(), rng.random() / 2000
        provider.charge(0, output)
        time.sleep(wait)
        if kind < 0.25:
            raise TimeoutError("timed out")
        if kind < 0.35:
            return ResponseItem(id=record.id, response="yes", latency_ms=1.0)  # billed, not reported
        return Provider.reply(record, output)

    provider.act, provider.output = act, 0
    limit = rng.uniform(0.2, 3.0)
    guard = SpendGuard(limit)
    outcome = _execute(provider, guard, count=60, concurrency=rng.choice([1, 2, 8, 16]))
    assert provider.bill <= guard.spent + 1e-9 <= limit + 2e-6
    assert (len(outcome.completed_record_ids) == 60) or outcome.stopped_by_limit or outcome.failed_record_ids


def test_parallel_requests_wait_for_each_other_instead_of_stopping_early() -> None:
    provider = Provider(lambda r, out: (time.sleep(0.002), Provider.reply(r, out))[1], output=1)
    # Room for two at the most they can cost, and for all of them at what they do cost.
    outcome = _execute(provider, SpendGuard(2 * ONE), concurrency=8)
    assert len(outcome.completed_record_ids) == 20 and outcome.stopped_by_limit is None


def test_one_guard_for_two_models() -> None:
    guard = SpendGuard(3 * ONE)
    first, second = Provider(output=100, model_name="a"), Provider(output=100, model_name="b")
    assert _execute(first, guard, count=2).stopped_by_limit is None
    outcome = _execute(second, guard, count=2)
    assert len(first.sent) == 2 and len(second.sent) == 1 and "fake/b" in outcome.stopped_by_limit


def test_cached_answers_are_free(tmp_path) -> None:
    provider = Provider(output=100)
    dataset = Dataset(name="d", records=_records(5), source_path="memory://d")
    cache = ResponseCache(cache_dir=str(tmp_path / "c"))
    ExecutionEngine(provider, ExecutionConfig(pricing=PRICE), cache).execute_dataset(dataset)
    guard = SpendGuard(0)
    outcome = ExecutionEngine(provider, ExecutionConfig(pricing=PRICE), cache, spend_guard=guard).execute_dataset(dataset)
    assert len(outcome.completed_record_ids) == 5 and guard.spent == 0 and not guard.stopped


@pytest.mark.parametrize(("status", "refused"), [(401, True), (404, True), (408, False), (500, False), (200, False)])
def test_http_errors_say_whether_the_request_was_refused(status, refused) -> None:
    with pytest.raises(ConfigurationError) as caught:
        request_json("POST", "https://a.example.com", {}, {}, timeout_seconds=1, connection_error_cls=ConfigurationError,
                     transport_fn=lambda *_: (status, {}, "no JSON"), unreachable_template="{reason}")
    assert caught.value.request_refused is refused


@pytest.mark.parametrize(
    ("reason", "refused"),
    [(ConnectionRefusedError(), True), (socket.gaierror(), True), (ConnectionResetError(), False)],
)
def test_a_request_that_reached_nobody_is_not_counted(monkeypatch, reason, refused) -> None:
    def urlopen(*_, **__):
        raise urllib.error.URLError(reason)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(ConfigurationError) as caught:
        request_json("POST", "https://a.example.com", {}, {}, timeout_seconds=1, connection_error_cls=ConfigurationError,
                     transport_fn=None, unreachable_template="{reason}")
    assert caught.value.request_refused is refused


# -- the run command --------------------------------------------------------------------------


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Fake model and judge for the command line. ``world.model.act`` can be changed between runs."""

    class World:
        model = Provider(output=50)
        judge = Provider(output=50, model_name="j")

    def adapter(shared: Provider, provider_name: str):
        class Adapter(BaseModelAdapter):
            def __init__(self, model_name, model_version="1", generation_config=None, timeout_seconds=30.0) -> None:
                super().__init__(model_name=model_name, model_version=model_version, generation_config=generation_config)

            def generate_one(self, record):
                return shared.generate_one(record)

        Adapter.provider_name = provider_name
        return Adapter

    world = World()
    world.judge.act = lambda record, output: ResponseItem(
        id=record.id, response="4", latency_ms=1.0, token_usage={"prompt_tokens": 1, "completion_tokens": output}
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(PROVIDER_REGISTRY, "fake_model", adapter(world.model, "fake_model"))
    monkeypatch.setitem(PROVIDER_REGISTRY, "fake_judge", adapter(world.judge, "fake_judge"))
    rows = [{"id": f"r{i}", "category": "c", "prompt": "word", "expected_answer": "yes"} for i in range(10)]
    (tmp_path / "d.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    prices = {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 1.0}
    (tmp_path / "p.json").write_text(json.dumps({"m": prices, "j": prices}), encoding="utf-8")
    return world


RUN = ["run", "--dataset", "d.jsonl", "--provider", "fake_model", "--model", "m", "--max-tokens", "100",
       "--pricing-file", "p.json", "--metrics", "exact_match"]
JUDGED = [*RUN[:-1], "llm_judge", "--judge-model", "fake_judge=j", "--judge-max-tokens", "16"]


def _only_run():
    (record,) = ExperimentManager("experiments").list_runs()
    return record, ExperimentManager("experiments").load_performance(record.run_id)


def _slow_then_fine(world, failures: int) -> None:
    """The first ``failures`` requests time out, and are billed in full."""
    def act(record, output):
        if len(world.model.sent) <= failures:
            world.model.charge(0, 50)
            raise TimeoutError("timed out")
        return Provider.reply(record, output)

    world.model.act = act


def test_a_stopped_run_keeps_its_answers_and_goes_on_later(world, capsys) -> None:
    _slow_then_fine(world, 9)
    limit = 10 * ONE  # the ceiling, so the run may start
    assert main([*RUN, "--max-cost", str(limit)]) == 1
    captured = capsys.readouterr()
    assert "Stopped by --max-cost: the next request to fake_model/m can cost up to" in captured.err
    assert "openbench runs resume run_" in captured.err and "counted at the most it can be" in captured.err
    record, performance = _only_run()
    spend = performance["cost_limit"]
    assert record.status == "partial" and 0 < record.completed_items < 10
    assert world.model.bill <= spend["used_in_all"] <= limit and spend["stopped"]
    assert spend["counted_at_most"] == pytest.approx(9 * ONE)
    assert record.execution_configuration["max_cost"] == limit
    done, sent = record.completed_items, len(world.model.sent)

    # The limit is kept with the run, so nothing more is sent under it.
    resume = ["runs", "resume", record.run_id]
    assert main(resume) == 1 and len(world.model.sent) == sent
    assert "Stopped by --max-cost" in capsys.readouterr().err

    # A higher limit counts what was used, failed attempts included.
    assert main([*resume, "--max-cost", str(spend["used_in_all"] + ONE)]) == 1
    assert len(world.model.sent) > sent
    record, performance = _only_run()
    assert world.model.bill <= performance["cost_limit"]["used_in_all"] <= spend["used_in_all"] + ONE
    assert performance["cost_limit"]["used_by_run"] == pytest.approx(performance["cost_limit"]["used_in_all"])
    assert record.completed_items > done
    assert main([*resume, "--max-cost", "10"]) == 0
    record, performance = _only_run()
    assert record.status == "completed" and performance["cost_limit"]["stopped"] is None
    assert performance["cost_limit"]["used_in_all"] == pytest.approx(world.model.bill, abs=0.6)
    assert len(world.model.sent) == 9 + 10  # no answer was asked for twice
    capsys.readouterr()
    assert main(["runs", "show", record.run_id]) == 0
    assert " of 10.0 USD used\n" in capsys.readouterr().out
    assert main(["runs", "verify", record.run_id]) == 0


def test_a_judge_that_is_stopped_keeps_the_answers_and_finishes_later(world, capsys) -> None:
    broken = True

    def judge(record, output):
        if broken and len(world.judge.sent) > 2:
            raise TimeoutError("timed out")
        return ResponseItem(id=record.id, response="4", latency_ms=1.0, token_usage={"prompt_tokens": 1, "completion_tokens": 16})

    world.judge.act, world.judge.output, world.model.output = judge, 16, 100
    assert main([*JUDGED, "--max-cost", "9", "--dry-run"]) == 0
    out = capsys.readouterr().out
    ceiling = float(next(row for row in out.splitlines() if row.startswith("Estimated cost ceiling")).split()[3])
    assert main([*JUDGED, "--max-cost", str(ceiling)]) == 1
    assert "the next request to fake_judge/j can cost up to" in capsys.readouterr().err
    record, performance = _only_run()
    assert (record.status, record.completed_items) == ("partial", 10)
    assert world.model.bill + world.judge.bill <= performance["cost_limit"]["used_in_all"] <= ceiling
    sent = len(world.judge.sent)
    assert 10 < sent < 2 + 8 * 3

    broken = False
    assert main(["runs", "resume", record.run_id, "--max-cost", "9"]) == 0
    record, _ = _only_run()
    assert record.status == "completed" and record.aggregate_scores["llm_judge"] == 0.75
    # No answer was asked for again, and the two that were judged came from the judge's cache.
    assert len(world.model.sent) == 10 and len(world.judge.sent) == sent + 8


@pytest.mark.parametrize("failures", [19, 30])  # 30 is every try of the first repetition
def test_the_limit_holds_for_all_repetitions_together(world, capsys, failures) -> None:
    _slow_then_fine(world, failures)
    limit = 30 * ONE
    assert main([*RUN, "--repetitions", "3", "--max-cost", str(limit)]) == 1
    manager = ExperimentManager("experiments")
    (group,) = manager.list_groups()
    group_id = group["repeat_group_id"]
    assert f"runs resume {group_id} --max-cost LIMIT" in capsys.readouterr().err
    runs = manager.list_runs()
    assert len(runs) == 2 if failures == 30 else len(runs) < 3 or any(run.status != "completed" for run in runs)
    spends = [manager.load_performance(run.run_id)["cost_limit"] for run in runs]
    assert len({spend["budget_id"] for spend in spends}) == 1
    assert max(spend["used_in_all"] for spend in spends) == pytest.approx(sum(spend["used_by_run"] for spend in spends))
    assert world.model.bill <= limit

    assert main(["runs", "resume", group_id]) == 1
    assert world.model.bill <= limit
    assert main(["runs", "resume", group_id, "--max-cost", "20"]) == 0
    spends = [manager.load_performance(run.run_id)["cost_limit"] for run in manager.list_runs()]
    assert len(spends) == 3 and world.model.bill <= max(spend["used_in_all"] for spend in spends) <= 20
    assert manager.verify_group(group_id)["valid"]


def test_a_run_that_ignores_max_tokens_is_stopped_and_exits_1(world, capsys) -> None:
    world.model.output = 700
    assert main([*RUN, "--max-cost", "5"]) == 1
    err = capsys.readouterr().err
    assert "fake_model/m wrote 700 tokens for one answer, although max_tokens is 100" in err
    assert "Used: 0.701 of 5.0 USD." in err and "1 of 10 answers are kept" in err
    assert "A higher limit won't help" in err and "runs resume" not in err
    assert world.model.sent == ["r0"]


def test_a_stop_in_the_first_repetition_says_how_to_go_on(world, capsys) -> None:
    _slow_then_fine(world, 100)
    assert main([*RUN, "--repetitions", "2", "--max-cost", str(20 * ONE)]) == 1
    captured = capsys.readouterr()
    (group,) = ExperimentManager("experiments").list_groups()
    assert "Error" not in captured.err and "variance analysis" not in captured.out
    assert f"Used: {20 * ONE:.1f} of" in captured.err and f"runs resume {group['repeat_group_id']} --max-cost" in captured.err


@pytest.mark.parametrize("missing", [False, True])
def test_a_group_that_began_without_a_limit_has_one_budget_from_then_on(world, missing) -> None:
    """Its first repetition is finished, so it never stores the limit. The others do."""
    def late(record, output):
        world.model.charge(0, 50)
        raise TimeoutError("timed out")

    world.model.act = lambda record, output: Provider.reply(record, output) if len(world.model.sent) <= 12 else late(record, output)
    assert main([*RUN, "--repetitions", "3", "--max-attempts", "1"]) == 1
    manager = ExperimentManager("experiments")
    group_id = manager.list_groups()[0]["repeat_group_id"]
    if missing:
        for record in manager.list_runs():
            if record.repetition_index:
                shutil.rmtree(manager._run_dir(record.run_id))
    world.model.act = late
    earlier = world.model.bill
    limit = 12 * 0.051 + 5 * ONE  # the reported cost, and room for five tries
    assert main(["runs", "resume", group_id, "--max-cost", str(limit)]) == 1
    bill = world.model.bill
    assert earlier < bill <= earlier + 5 * ONE
    for again in ([], ["--max-cost", str(limit)], ["--max-cost", str(limit / 2)], []):
        assert main(["runs", "resume", group_id, *again]) == 1
    assert world.model.bill == bill
    # The limit given last is the one that is kept, for a single repetition too.
    guard = manager._limit_of_group(manager.list_runs(repeat_group_id=group_id)[0])
    assert guard["limit"] == pytest.approx(limit / 2)
    stopped = next(r.run_id for r in manager.list_runs() if r.status != "completed" and r.repetition_index == 2 - missing)
    assert main(["runs", "resume", stopped]) == 1 and world.model.bill == bill


def test_a_group_keeps_the_limit_that_was_given_last(world, capsys) -> None:
    def late_after_ten(record, output):
        if len(world.model.sent) > 10:
            raise TimeoutError("timed out")
        return Provider.reply(record, output)

    world.model.act = late_after_ten
    assert main([*RUN, "--repetitions", "2", "--max-cost", "2.4"]) == 1  # stops in the second one
    group_id = ExperimentManager("experiments").list_groups()[0]["repeat_group_id"]
    assert main(["runs", "resume", group_id, "--max-cost", "3"]) == 1
    sent = len(world.model.sent)
    capsys.readouterr()
    assert main(["runs", "resume", group_id]) == 1
    assert " of 3.0 USD." in capsys.readouterr().err and len(world.model.sent) == sent


def test_the_last_limit_counts_when_a_later_repetition_has_an_older_one(world, capsys) -> None:
    def second_one_fails(record, output):
        if len(world.model.sent) == 15:
            raise TimeoutError("timed out")
        return Provider.reply(record, output)

    world.model.act = second_one_fails
    assert main([*RUN, "--repetitions", "3", "--max-attempts", "1", "--max-cost", "9"]) == 1
    group_id = ExperimentManager("experiments").list_groups()[0]["repeat_group_id"]
    capsys.readouterr()
    for extra in (["--max-cost", "1"], []):  # stops in the second, and the third keeps the 9
        assert main(["runs", "resume", group_id, *extra]) == 1
        assert " of 1.0 USD." in capsys.readouterr().err and len(world.model.sent) == 30


def test_without_a_limit_nothing_is_guarded_or_stored(world, capsys) -> None:
    world.model.output = 700
    assert main(RUN) == 0
    record, performance = _only_run()
    assert len(world.model.sent) == 10
    assert "cost_limit" not in performance and "max_cost" not in record.execution_configuration
    assert main(["runs", "show", record.run_id]) == 0
    assert "Cost limit" not in capsys.readouterr().out


def test_a_limit_that_is_given_first_on_resume_counts_the_reported_cost(world, capsys) -> None:
    world.model.act = lambda record, output: Provider.reply(record, output) if record.id != "r9" else 1 / 0
    assert main([*RUN, "--max-attempts", "1"]) == 1
    record, _ = _only_run()
    world.model.act = lambda record, output: Provider.reply(record, output)
    used = 9 * 51 / 1000
    assert main(["runs", "resume", record.run_id, "--max-cost", str(used + ONE / 2)]) == 1
    assert "Used: 0.459 of" in capsys.readouterr().err and len(world.model.sent) == 10
    assert main(["runs", "resume", record.run_id, "--max-cost", str(used + ONE)]) == 0


NO_COUNTS = [
    pytest.param(lambda output: None, id="none"),
    pytest.param(lambda output: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, id="zeros"),
    pytest.param(lambda output: {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1}, id="only-the-question"),
]


def _half_done(world, usage, *extra: str) -> str:
    """A run without a limit that answered 5 of 10 tasks, each as long as allowed. ``usage`` is what its server reports."""
    def answer(record, output):
        return ResponseItem(id=record.id, response="yes", latency_ms=1.0, token_usage=usage(output))

    world.model.output = 100
    world.model.act = lambda record, output: answer(record, output) if record.id < "r5" else 1 / 0
    assert main([*RUN, "--max-attempts", "1", *extra]) == 1
    world.model.act = answer
    world.model.sent.clear()
    return _only_run()[0].run_id


@pytest.mark.parametrize("usage", NO_COUNTS)
def test_a_first_limit_counts_answers_without_token_counts_at_the_most(world, capsys, usage) -> None:
    run = _half_done(world, usage)
    world.model.bill = 5 * 0.101  # the failed requests weren't answered
    assert main(["runs", "resume", run, "--max-cost", str(5 * ONE + ONE / 2)]) == 1
    assert not world.model.sent  # no room for one more
    err = capsys.readouterr().err
    assert "Stopped by --max-cost: the next request to fake_model/m can cost up to" in err
    used = round(5 * ONE, 6)
    assert f"Used: {used} of" in err and f"Of that, {used} is counted at the most it can be" in err
    assert _only_run()[0].completed_items == 5

    limit = 8 * ONE + ONE / 2
    assert main(["runs", "resume", run, "--max-cost", str(limit)]) == 1
    assert len(world.model.sent) == 3 and world.model.bill <= limit
    assert main(["runs", "resume", run, "--max-cost", str(10 * ONE + 0.001)]) == 0


def test_a_first_limit_counts_estimated_tokens_at_the_most_too(world, capsys) -> None:
    Path("c.json").write_text(json.dumps({"name": "p", "performance": {"estimate_missing_tokens": True}}), encoding="utf-8")
    run = _half_done(world, lambda output: None, "--config", "c.json")
    assert _only_run()[1]["estimated_cost"]["estimated_total_cost"] < 5 * ONE
    assert main(["runs", "resume", run, "--max-cost", str(5 * ONE + ONE / 2)]) == 1
    assert not world.model.sent


def test_a_first_limit_leaves_out_answers_from_the_cache(world, capsys) -> None:
    world.model.act = lambda record, output: ResponseItem(record.id, "yes", 1.0) if record.id < "r5" else 1 / 0
    assert main([*RUN, "--max-attempts", "1"]) == 1  # fills the cache with 5 answers
    shutil.rmtree("experiments")
    assert main([*RUN, "--max-attempts", "1"]) == 1
    run = _only_run()[0].run_id
    manager = ExperimentManager("experiments")
    assert manager._used_without_limit(run) == (0.0, 0.0)
    # One more answer, which is paid for. After that, the run no longer says which came from the cache.
    world.model.act = lambda record, output: ResponseItem(record.id, "yes", 1.0) if record.id < "r6" else 1 / 0
    assert main(["runs", "resume", run]) == 1
    assert manager._used_without_limit(run) == pytest.approx((ONE, ONE))


def test_a_first_limit_counts_a_new_answer_that_took_no_time(world) -> None:
    """A provider of one's own may write 0 ms. That alone doesn't make it an answer from the cache."""
    world.model.act = lambda record, output: ResponseItem(record.id, "yes", 0.0) if record.id < "r5" else 1 / 0
    assert main([*RUN, "--max-attempts", "1"]) == 1
    assert ExperimentManager("experiments")._used_without_limit(_only_run()[0].run_id)[0] == pytest.approx(5 * ONE)


def test_a_first_limit_counts_every_run_of_a_group(world, capsys) -> None:
    world.model.act = lambda record, output: ResponseItem(record.id, "yes", 1.0) if record.id != "r9" else 1 / 0
    assert main([*RUN, "--max-attempts", "1", "--repetitions", "2"]) == 1
    group = ExperimentManager("experiments").list_runs()[0].repeat_group_id
    world.model.sent.clear()
    assert main(["runs", "resume", group, "--max-cost", str(18 * ONE + ONE / 2)]) == 1
    assert not world.model.sent


def test_a_first_limit_is_refused_when_the_most_is_not_known(world, capsys) -> None:
    run = _half_done(world, lambda output: None)
    tasks = Path("d.jsonl").read_text(encoding="utf-8")
    # An answer that is far longer than max_tokens shows that the others can be too.
    path = Path("experiments") / run / "performance.json"
    whole = path.read_text(encoding="utf-8")
    performance = json.loads(whole)
    performance["per_request_telemetry"][4].update(prompt_tokens=1, completion_tokens=500, total_tokens=501)
    path.write_text(json.dumps(performance), encoding="utf-8")
    assert main(["runs", "resume", run, "--max-cost", "50"]) == 2
    err = capsys.readouterr().err
    assert "the most that they can have cost isn't known: This provider doesn't keep to max_tokens." in err
    assert "nothing was sent. Resume the run without --max-cost, or start a new one." in err
    path.write_text(whole, encoding="utf-8")
    # The task of an answer is gone, so nobody knows how long its prompt was.
    Path("d.jsonl").write_text("".join(tasks.splitlines(keepends=True)[1:]), encoding="utf-8")
    assert main(["runs", "resume", run, "--max-cost", "50"]) == 2
    assert "isn't known" in capsys.readouterr().err
    assert not world.model.sent


@pytest.mark.parametrize("older", [False, True], ids=["now", "stored-before-the-count"])
@pytest.mark.parametrize("usage", NO_COUNTS)
def test_a_first_limit_counts_a_judge_without_token_counts(world, capsys, usage, older) -> None:
    world.judge.output = 60
    world.judge.act = lambda record, output: ResponseItem(record.id, "4", 1.0, token_usage=usage(output))
    world.model.act = lambda record, output: Provider.reply(record, output) if record.id != "r9" else 1 / 0
    options = {"provider": "fake_judge", "model": "j", "max_tokens": 60, "rubric": "Score it.",
               "prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 1.0}
    Path("c.json").write_text(
        json.dumps({"name": "p", "metrics": ["llm_judge"], "metric_options": {"llm_judge": options}}), encoding="utf-8"
    )
    assert main([*RUN[:-2], "--config", "c.json", "--max-attempts", "1"]) == 1
    run = _only_run()[0].run_id
    manager = ExperimentManager("experiments")
    details = manager.load_evaluation(run).aggregate_results["llm_judge"].details
    exact = details["judge_used"]
    assert exact == details["judge_used_at_most"] > 9 * 0.061 >= world.judge.bill
    if older:
        path = Path("experiments") / run / "evaluation.json"
        stored = json.loads(path.read_text(encoding="utf-8"))
        for key in ("judge_used", "judge_used_at_most"):
            del stored["aggregate_results"]["llm_judge"]["details"][key]
        path.write_text(json.dumps(stored), encoding="utf-8")
    used, at_most = manager._used_without_limit(run)
    model = 9 * 0.051
    assert at_most == pytest.approx(used - model) and at_most >= exact - 1e-9
    assert at_most == pytest.approx(exact) or older  # worked out from the longest answers that were allowed


def test_a_first_limit_counts_a_checklist_judge_without_token_counts(world, capsys) -> None:
    command = _with_a_checklist_judge(world, "USD")
    world.judge.act = lambda record, output: ResponseItem(id=record.id, response="1 | YES | yes", latency_ms=1.0)
    assert main(command) == 1
    results = ExperimentManager("experiments").load_evaluation(_only_run()[0].run_id).aggregate_results
    (used,) = [r.details["judge_used"] for r in results.values() if "judge_used" in r.details]  # shared calls count once
    spent, at_most = ExperimentManager("experiments")._used_without_limit(_only_run()[0].run_id)
    assert at_most == pytest.approx(used) == pytest.approx(spent - 9 * 0.051) and used > 9 * 0.051


def test_a_first_limit_counts_the_system_prompt(world, monkeypatch) -> None:
    run = _half_done(world, lambda output: None)
    path = Path("experiments") / run / "config.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["generation_configuration"]["system_prompt"] = "x" * 1000
    path.write_text(json.dumps(stored), encoding="utf-8")
    used, _ = ExperimentManager("experiments")._used_without_limit(run)
    assert used == pytest.approx(5 * (ONE + ceiling_tokens("x" * 1000) / 1000))


def test_a_first_limit_counts_marks_that_were_paid_before_the_last_resume(world, capsys) -> None:
    """After a resume, those marks come from the judge's cache."""
    assert main(_with_a_checklist_judge(world, "USD")) == 1
    run = _only_run()[0].run_id
    manager = ExperimentManager("experiments")
    used = manager._used_without_limit(run)
    assert used == pytest.approx((9 * 0.051 * 2, 0.0))
    assert main(["runs", "resume", run]) == 1  # r9 fails again
    assert len(world.judge.sent) == 9 and manager._used_without_limit(run) == pytest.approx(used)


def test_a_first_limit_leaves_out_marks_from_the_judges_cache(world, capsys) -> None:
    fails = [*_with_a_checklist_judge(world, "USD"), "--no-cache"]
    assert main(fails) == 1
    shutil.rmtree("experiments")
    assert main(fails) == 1  # the same answers, so every mark is in the cache
    assert len(world.judge.sent) == 9
    run = _only_run()[0].run_id
    assert ExperimentManager("experiments")._used_without_limit(run) == pytest.approx((9 * 0.051, 0.0))


def _with_a_checklist_judge(world, currency: str) -> list[str]:
    """Give the tasks a checklist and the judge prices in ``currency``. One answer in ten fails."""
    rows = [json.loads(row) for row in Path("d.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["metadata"] = {"checklist": [{"id": "a", "text": "Says yes"}]}
    Path("d.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    prices = json.loads(Path("p.json").read_text(encoding="utf-8"))
    prices["j"]["currency"] = currency
    Path("p.json").write_text(json.dumps(prices), encoding="utf-8")
    world.model.act = lambda record, output: Provider.reply(record, output) if record.id != "r9" else 1 / 0
    world.judge.act = lambda record, output: ResponseItem(
        id=record.id, response="1 | YES | yes", latency_ms=1.0, token_usage={"prompt_tokens": 1, "completion_tokens": output}
    )
    return [*RUN[:-1], "checklist_solved", "checklist", "--judge-model", "fake_judge=j", "--max-attempts", "1"]


def test_the_cost_before_a_first_limit_counts_shared_judge_calls_once(world, capsys) -> None:
    assert main(_with_a_checklist_judge(world, "USD")) == 1
    record, _ = _only_run()
    assert len(world.judge.sent) == 9 and record.aggregate_scores["checklist"] == 0.9
    assert main(["runs", "resume", record.run_id, "--max-cost", "0.95"]) == 1
    assert "Used: 0.918 of 0.95 USD." in capsys.readouterr().err  # 9 answers and 9 judge calls at 0.051


@pytest.mark.parametrize("repetitions", ["1", "2"])
def test_a_first_limit_is_refused_when_it_cannot_count_the_judge(world, capsys, repetitions) -> None:
    assert main([*_with_a_checklist_judge(world, "EUR"), "--repetitions", repetitions]) == 1
    run = ExperimentManager("experiments").list_runs()[0]
    target = run.repeat_group_id or run.run_id
    sent = len(world.model.sent), len(world.judge.sent)
    capsys.readouterr()
    world.model.act = lambda record, output: Provider.reply(record, output)
    assert main(["runs", "resume", target, "--max-cost", "100"]) == 2
    err = capsys.readouterr().err
    assert "--max-cost requires token prices for the judge too, in USD. It can't limit fake_judge/j" in err
    assert "because its prices are in EUR" in err and "without --max-cost" in err
    assert (len(world.model.sent), len(world.judge.sent)) == sent
    # Without a limit it goes on, and a finished run has nothing left that a limit could miss.
    assert main(["runs", "resume", target]) == 0
    sent = len(world.model.sent), len(world.judge.sent)
    assert main(["runs", "resume", target, "--max-cost", "100"]) == 0
    assert (len(world.model.sent), len(world.judge.sent)) == sent


def test_a_run_that_began_under_a_limit_says_again_that_its_judge_is_not_counted(world, capsys) -> None:
    options = {"provider": "fake_judge", "model": "unpriced", "rubric": "Score it."}
    Path("c.json").write_text(
        json.dumps({"name": "p", "metrics": ["llm_judge"], "metric_options": {"llm_judge": options}}), encoding="utf-8"
    )
    world.model.act = lambda record, output: Provider.reply(record, output) if record.id != "r9" else 1 / 0
    assert main([*RUN[:-2], "--config", "c.json", "--max-attempts", "1", "--max-cost", "5"]) == 1
    assert "does not limit the judge of llm_judge" in capsys.readouterr().err
    world.model.act = lambda record, output: Provider.reply(record, output)
    record, _ = _only_run()
    for extra in ([], ["--max-cost", "6"]):
        assert main(["runs", "resume", record.run_id, *extra]) == 0
    err = capsys.readouterr().err
    assert err.count("Note: --max-cost does not limit the judge of llm_judge with fake_judge/unpriced, because it has no prices") == 1
    assert "What it costs isn't in the amount used." in err


@pytest.mark.parametrize("bad", ["-1", "nan", "inf"])
def test_resume_refuses_a_limit_that_is_no_amount(world, capsys, bad) -> None:
    assert main(["runs", "resume", "run_x", f"--max-cost={bad}"]) == 2
    assert "--max-cost must be a finite number of 0 or more" in capsys.readouterr().err


def test_nothing_is_written_outside_the_run(world) -> None:
    assert main([*RUN, "--max-cost", "5"]) == 0
    assert {path.name for path in Path().iterdir()} == {"d.jsonl", "p.json", "experiments", ".openbench_cache"}
