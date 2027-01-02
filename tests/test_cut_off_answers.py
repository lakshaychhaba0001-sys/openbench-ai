"""Answers that reach the limit of output tokens: an empty one is missing, half of one is named (v0.6.0)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openbench import cli
from openbench.adapters import (
    AnthropicAdapter,
    GeminiAdapter,
    GenerationConfig,
    OllamaAdapter,
    OpenAICompatibleAdapter,
)
from openbench.cache import ResponseCache
from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import EvaluationConfig, EvaluationResult
from openbench.exceptions import NoRoomForAnswerError
from openbench.execution import ExecutionConfig, ExecutionEngine
from openbench.experiments import ExperimentManager
from openbench.paired import ComparisonArm, check_compatibility
from openbench.report_verdict import verdict_report

SETTINGS = GenerationConfig(max_tokens=300)


def _anthropic(text: str, cut: bool) -> dict:
    return {"content": [{"type": "text", "text": text}] if text else [], "stop_reason": "max_tokens" if cut else "end_turn"}


def _gemini(text: str, cut: bool) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": text}] if text else []}, "finishReason": "MAX_TOKENS" if cut else "STOP"}]}


def _openai(text: str, cut: bool) -> dict:
    return {"choices": [{"message": {"content": text or None}, "finish_reason": "length" if cut else "stop"}]}


def _ollama(text: str, cut: bool) -> dict:
    return {"response": text, "done": True, "done_reason": "length" if cut else "stop"}


PROVIDERS = [(AnthropicAdapter, _anthropic), (GeminiAdapter, _gemini), (OpenAICompatibleAdapter, _openai), (OllamaAdapter, _ollama)]


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "k")


def _adapter(kind, reply, model: str = "m"):
    """An adapter whose server answers with ``reply(prompt)``, and the list of its requests."""
    asked: list[str] = []

    def transport(method, url, payload, headers, timeout):
        text = json.dumps(payload)
        asked.append(text)
        return 200, {}, json.dumps(reply(text))

    if kind is OllamaAdapter:
        adapter = kind(model, generation_config=SETTINGS)
        adapter._http_request = lambda path, payload=None, **_: transport("POST", path, payload, {}, 0) and reply(json.dumps(payload))
    else:
        adapter = kind(model, transport_fn=transport, generation_config=SETTINGS)
    return adapter, asked


def _tasks(count: int = 6) -> Dataset:
    return Dataset(name="t", source_path="memory://t", version="1", records=[
        DatasetRecord(id=f"t{i}", category="c", prompt=f"task-{i}", expected_answer="yes") for i in range(count)
    ])


@pytest.mark.parametrize(("kind", "shape"), PROVIDERS)
def test_an_empty_answer_at_the_limit_is_missing_and_asked_only_once(kind, shape, tmp_path):
    adapter, asked = _adapter(kind, lambda _: shape("", True))
    outcome = ExecutionEngine(adapter, cache=ResponseCache(cache_dir=tmp_path)).execute_dataset(_tasks(1))
    assert outcome.failed_record_ids == ["t0"] and len(asked) == 1
    message = outcome.execution_logs[0]["error_message"]
    assert "all 300 output tokens" in message and "--max-tokens" in message
    with pytest.raises(NoRoomForAnswerError):
        adapter.generate_one(_tasks(1).records[0])


@pytest.mark.parametrize(("kind", "shape"), PROVIDERS)
def test_half_an_answer_is_kept_and_marked_also_from_the_cache(kind, shape, tmp_path):
    adapter, asked = _adapter(kind, lambda _: shape("yes, becau", True))
    for _ in range(2):
        outcome = ExecutionEngine(adapter, cache=ResponseCache(cache_dir=tmp_path)).execute_dataset(_tasks(1))
        [answer] = outcome.response_set.responses
        assert (answer.response, answer.cut_off, answer.to_dict()["cut_off"]) == ("yes, becau", True, True)
    assert len(asked) == 1
    whole, _ = _adapter(kind, lambda _: shape("yes", False))
    assert "cut_off" not in whole.generate_one(_tasks(1).records[0]).to_dict()


def test_an_empty_answer_that_ended_by_itself_is_still_an_answer():
    adapter, _ = _adapter(OpenAICompatibleAdapter, lambda _: _openai("", False))
    assert adapter.generate_one(_tasks(1).records[0]).response == ""


def _stored(manager: ExperimentManager, folder: Path, name: str, reply) -> ComparisonArm:
    adapter, _ = _adapter(OpenAICompatibleAdapter, reply, name)
    record, _, _ = manager.execute_and_record(
        _tasks(), adapter, EvaluationConfig(metric_names=["accuracy"]), ExecutionConfig(), cache=ResponseCache(cache_dir=folder / name)
    )
    return ComparisonArm.from_experiments(manager, record.run_id)


def test_the_run_and_the_verdict_say_how_many_were_cut_off(tmp_path):
    manager = ExperimentManager(experiments_root=tmp_path / "runs")
    cut = _stored(manager, tmp_path, "thinks", lambda text: _openai("no", "task-1" in text or "task-2" in text))
    whole = _stored(manager, tmp_path, "whole", lambda _: _openai("yes", False))
    sentence = "2 of 6 answers were cut off at the limit of 300 output tokens"
    [evaluation] = cut.evaluations
    assert any(sentence in warning for warning in evaluation.warnings)
    assert not any("cut off" in warning for warning in whole.evaluations[0].warnings)
    again = EvaluationResult.from_dict(json.loads(json.dumps(evaluation.to_dict())))
    assert sum(item.cut_off for item in again.individual_results) == 2
    report = check_compatibility(cut, whole, ["accuracy"], [f"t{i}" for i in range(6)])
    assert [w["code"] for w in report.warnings].count("answers_cut_off") == 1
    verdict = verdict_report([cut, whole], manager, gap=0.1, metric="accuracy")
    assert any(sentence in warning["message"] for warning in verdict["warnings"])


def test_an_empty_answer_at_the_limit_doesnt_count_against_the_model(tmp_path):
    manager = ExperimentManager(experiments_root=tmp_path / "runs")
    thinks = _stored(manager, tmp_path, "thinks", lambda _: _openai("", True))
    assert [item.status for item in thinks.evaluations[0].individual_results] == ["missing"] * 6


def test_run_says_it_on_standard_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    tasks = tmp_path / "t.jsonl"
    tasks.write_text("".join(
        json.dumps({"id": f"a{i}", "category": "c", "prompt": f"p{i}", "expected_answer": "yes"}) + "\n" for i in range(3)
    ), encoding="utf-8")
    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", lambda *_, **__: _openai("yes and", True))
    code = cli.main(["run", "--dataset", str(tasks), "--provider", "openai_compatible", "--model", "m"])
    assert code == 0
    assert "3 of 3 answers were cut off at the limit of 256 output tokens" in capsys.readouterr().err


def test_new_tests_leave_room_to_think():
    from openbench.adapters.base import ROOM_TO_THINK
    from openbench.suite import Suite

    assert ROOM_TO_THINK == 2048 == Suite.__dataclass_fields__["max_tokens"].default


def _judge_that_only_thinks(monkeypatch) -> list[int]:
    limits: list[int] = []

    def request(self, method, path, payload=None):
        if self.model_name != "judge":
            return _openai("yes" if self.model_name == "good" else "no", False)
        limits.append(payload["max_tokens"])
        return _openai("1" if payload["max_tokens"] > 1000 else "", payload["max_tokens"] <= 1000)

    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", request)
    return limits


def _task_file(count: int) -> str:
    path = Path("t.jsonl")
    path.write_text("".join(
        json.dumps({"id": f"a{i:02}", "category": "c", "prompt": f"p{i}", "expected_answer": "yes"}) + "\n" for i in range(count)
    ), encoding="utf-8")
    return str(path)


def test_openbench_judge_stops_early_and_names_the_option(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    limits = _judge_that_only_thinks(monkeypatch)
    for model in ("good", "bad"):
        assert cli.main(["run", "--dataset", _task_file(20), "--provider", "openai_compatible", "--model", model]) == 0
    runs = [record.run_id for record in ExperimentManager().list_runs()]
    judge = ["judge", "--runs", *runs, "--judge-provider", "openai_compatible", "--judge-model", "judge", "--resamples", "100"]
    assert cli.main([*judge, "--max-tokens", "8"]) != 0
    said = capsys.readouterr().err
    assert limits == [8] * 8 and "all 8 output tokens" in said and "--max-tokens" in said
    assert cli.main(judge) == 0  # the usual room is plenty
    assert limits[8:] == [4096] * 40


def test_a_judge_gets_more_room_on_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    limits = _judge_that_only_thinks(monkeypatch)
    run = ["run", "--dataset", _task_file(2), "--provider", "openai_compatible", "--model", "good", "--metrics", "llm_judge",
           "--judge-model", "judge"]
    cli.main([*run, "--judge-max-tokens", "16"])
    assert "--judge-max-tokens" in capsys.readouterr().err and limits == [16, 16]
    assert cli.main(run) == 0 and limits[2:] == [4096, 4096]
    assert cli.main([*run, "--judge-max-tokens", "0"]) == 2


def test_pick_and_the_verdict_dont_suggest_to_pay_for_the_same_again(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", lambda self, method, path, payload=None: _openai(
        "" if self.model_name == "thinks" and int(payload["messages"][-1]["content"][1:]) % 2 else "yes",
        self.model_name == "thinks",
    ))
    pick = ["pick", "--tasks", _task_file(12), "--provider", "openai_compatible", "--models", "thinks", "good", "--gap", "0.2",
            "--yes", "--resamples", "100"]
    cli.main(pick)
    out, err = capsys.readouterr()
    assert "Use a higher --max-tokens" in err and "asks only for those that are missing" not in err
    assert "sending failed requests again" not in out + err
