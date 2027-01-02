"""Refused and empty answers count the same with every provider: asked once, not solved, named (v0.6.1)."""

from __future__ import annotations

import html
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from openbench import cli
from openbench.adapters import (
    AnthropicAdapter,
    GeminiAdapter,
    OllamaAdapter,
    OpenAICompatibleAdapter,
)
from openbench.cache import ResponseCache
from openbench.compare_notes import result_notes
from openbench.dataset import Dataset, DatasetLoader, DatasetRecord
from openbench.evaluator import (
    EMPTY_COUNTS,
    EvaluationConfig,
    EvaluationResult,
    Evaluator,
    ItemEvaluationResult,
    ModelResponseSet,
    ResponseItem,
    ResponseLoader,
    empty_cases,
    empty_note,
    halves_before_note,
)
from openbench.exceptions import NoRoomForAnswerError, OpenBenchError
from openbench.execution import ExecutionConfig, ExecutionEngine
from openbench.experiments import ExperimentManager
from openbench.itemscores import collect_item_scores
from openbench.metrics import AccuracyMetric
from openbench.paired import (
    ComparisonArm,
    ComparisonPolicy,
    PairedComparisonEngine,
    check_compatibility,
)
from openbench.ranking import rank_arms
from openbench.report_results import render_results, results_report
from openbench.report_verdict import verdict_report
from openbench.serve import Dashboard


def _anthropic(text: str, stop: str = "end_turn") -> dict:
    return {"content": [{"type": "text", "text": text}] if text else [], "stop_reason": stop, "usage": {"input_tokens": 5, "output_tokens": 0}}


def _gemini(text: str, stop: str = "STOP") -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": text}] if text else []}, "finishReason": stop}],
        "usageMetadata": {"promptTokenCount": 5, "totalTokenCount": 5},
    }


def _openai(text: str, stop: str = "stop", refusal: str | None = None) -> dict:
    return {
        "choices": [{"message": {"content": text or None, "refusal": refusal}, "finish_reason": stop}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 0},
    }


def _ollama(text: str, stop: str = "stop") -> dict:
    return {"response": text, "done": True, "done_reason": stop, "prompt_eval_count": 5, "eval_count": 0}


BLOCKED, DECLINED, NOTHING = "blocked by the provider's safety check", "declined by the model", "empty without a reason"
#: What OpenAI writes when its own check blocks a prompt: two texts under a code that also stands for faulty requests.
FLAGGED = "Invalid prompt: your prompt was flagged as potentially violating our usage policy. Please try again with a different prompt"
LIMITED = "Invalid prompt: we\u2019ve limited access to this content for safety reasons. See our guide."


def _http_400(code, message="The prompt was filtered."):
    return 400, {"error": {"code": code, "message": message, "type": "invalid_request_error", "param": None}}


#: Each provider, an ordinary answer, and what it can send in place of one, with our words for it and the case it is.
EMPTY = [
    (AnthropicAdapter, _anthropic, _anthropic("", "refusal"), "the provider's safety check stopped the answer (refusal)", BLOCKED),
    (AnthropicAdapter, _anthropic, _anthropic(""), "the answer has no text (end_turn)", NOTHING),
    (AnthropicAdapter, _anthropic, _anthropic("", "pause_turn"), "the answer has no text (pause_turn)",
     "ended for another reason (pause_turn)"),
    (GeminiAdapter, _gemini, {"promptFeedback": {"blockReason": "SAFETY"}}, "the provider blocked the prompt (SAFETY)", BLOCKED),
    (GeminiAdapter, _gemini, {"promptFeedback": {"blockReason": "OTHER"}}, "the provider blocked the prompt (OTHER)",
     "ended for another reason (OTHER)"),
    (GeminiAdapter, _gemini, _gemini("", "SAFETY"), "the answer has no text (SAFETY)", BLOCKED),
    (GeminiAdapter, _gemini, _gemini("", "RECITATION"), "the answer has no text (RECITATION)",
     "ended for another reason (RECITATION)"),
    (GeminiAdapter, _gemini, _gemini("", "OTHER"), "the answer has no text (OTHER)", NOTHING),  # Google: "Unknown reason."
    (OpenAICompatibleAdapter, _openai, _openai("", refusal="I can't help with that."), "the model refused", DECLINED),
    (OpenAICompatibleAdapter, _openai, _openai("", "content_filter"), "the answer has no text (content_filter)", BLOCKED),
    (OpenAICompatibleAdapter, _openai, _http_400("content_filter"), "the provider blocked the prompt (content_filter)", BLOCKED),
    (OpenAICompatibleAdapter, _openai, _http_400("invalid_prompt", FLAGGED), "OpenAI's safety check blocked the prompt (invalid_prompt)",
     "blocked by OpenAI's safety check"),
    (OpenAICompatibleAdapter, _openai, _http_400("invalid_prompt", LIMITED), "OpenAI's safety check blocked the prompt (invalid_prompt)",
     "blocked by OpenAI's safety check"),
    (OllamaAdapter, _ollama, _ollama(""), "the answer has no text (stop)", NOTHING),
    (OllamaAdapter, _ollama, _ollama(" \n"), "the answer has no text (stop)", NOTHING),
]


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "k")


def _adapter(kind, reply, model: str = "m"):
    """An adapter whose server answers with ``reply(request)``, and the list of its requests."""
    asked: list[str] = []

    def answer(payload):
        asked.append(json.dumps(payload))
        found = reply(asked[-1])
        return found if isinstance(found, tuple) else (200, found)

    if kind is OllamaAdapter:
        adapter = kind(model)
        adapter._http_request = lambda path, payload=None: answer(payload)[1]
        return adapter, asked

    def transport(method, url, payload, headers, timeout):
        status, body = answer(payload)
        return status, {}, json.dumps(body)

    return kind(model, transport_fn=transport), asked


def _tasks(count: int = 6) -> Dataset:
    return Dataset(name="t", source_path="memory://t", version="1", records=[
        DatasetRecord(id=f"t{i}", category="c", prompt=f"task-{i}", expected_answer="yes") for i in range(count)
    ])


def _task_file(count: int) -> str:
    Path("t.jsonl").write_text("".join(
        json.dumps({"id": f"t{i}", "category": "c", "prompt": f"task-{i}", "expected_answer": "yes"}) + "\n" for i in range(count)
    ), encoding="utf-8")
    return "t.jsonl"


@pytest.mark.parametrize(("kind", "shape", "empty", "why", "case"), EMPTY, ids=range(len(EMPTY)))
def test_every_provider_asks_once_and_counts_it_as_not_solved(kind, shape, empty, why, case, tmp_path):
    adapter, asked = _adapter(kind, lambda text: empty if "task-1" in text else shape("yes"))
    manager = ExperimentManager(experiments_root=tmp_path / "runs")
    cache = ResponseCache(cache_dir=tmp_path / "cache")
    record, evaluation, _ = manager.execute_and_record(
        _tasks(), adapter, EvaluationConfig(metric_names=["accuracy"]), ExecutionConfig(), cache=cache
    )
    assert (len(asked), record.status, record.completed_items, record.failed_items) == (6, "completed", 6, 0)
    [item] = [item for item in evaluation.individual_results if item.id == "t1"]
    assert (item.metrics["accuracy"].score, item.empty_reason) == (0.0, why)
    assert evaluation.aggregate_results["accuracy"].score == pytest.approx(5 / 6)
    sentence = f"1 of 6 answers was refused or empty: 1 {case}."
    assert empty_note(evaluation.individual_results) == sentence

    # The same from the cache, without asking again, and after the run was stored.
    again = ExecutionEngine(adapter, cache=cache).execute_dataset(_tasks())
    assert len(asked) == 6 and [r.empty_reason for r in again.response_set.responses if r.empty_reason] == [why]
    stored = manager.load_evaluation(record.run_id)
    assert [i.empty_reason for i in stored.individual_results] == [None, why, None, None, None, None]
    [answers] = ResponseLoader.load_all(tmp_path / "runs" / record.run_id / "responses.json")
    assert [r.empty_reason for r in answers.responses if r.empty_reason] == [why]


def test_a_filter_in_front_of_the_model_blocks_the_prompt_and_another_error_stays_an_error():
    def blocked(code):
        return 400, {"error": {"code": code, "message": "The prompt was filtered.", "innererror": {"code": "x"}}}

    adapter, asked = _adapter(OpenAICompatibleAdapter, lambda _: blocked("content_filter"))
    answer = adapter.generate_one(_tasks(1).records[0])
    assert (answer.response, answer.empty_reason) == ("", "the provider blocked the prompt (content_filter)") and len(asked) == 1
    for other in (blocked("invalid_request_error"), (400, ["content_filter"]), (400, {"error": "content_filter"}),
                  (500, blocked("content_filter")[1])):
        adapter, _ = _adapter(OpenAICompatibleAdapter, lambda _, other=other: other)
        with pytest.raises(Exception, match="HTTP"):
            adapter.generate_one(_tasks(1).records[0])


@pytest.mark.parametrize("answer", [
    _http_400("invalid_prompt", "Invalid Responses API request"), _http_400("invalid_prompt", ""),
    _http_400("invalid_prompt", None), _http_400("invalid_prompt", ["flagged"]), (400, {"error": {"code": "invalid_prompt"}}),
    _http_400("invalid_prompt", f"Unknown field '{FLAGGED}'"), _http_400("invalid_request_error", FLAGGED),
    _http_400(None, FLAGGED), (500, _http_400("invalid_prompt", FLAGGED)[1]), (400, {"error": FLAGGED}),
], ids=["fault", "empty", "none", "list", "no-message", "quoted", "other-code", "no-code", "http-500", "text"])
def test_openais_invalid_prompt_is_an_error_unless_it_names_the_safety_check(answer):
    adapter, _ = _adapter(OpenAICompatibleAdapter, lambda _: answer)
    with pytest.raises(Exception, match="HTTP"):
        adapter.generate_one(_tasks(1).records[0])


def test_the_note_counts_each_case_apart():
    def item(number: int, text: str, reason: str | None):
        return ItemEvaluationResult(f"t{number}", "c", "easy", "?", "x", text, "evaluated", {}, empty_reason=reason)

    safety = "the answer has no text (SAFETY)"
    openai = "OpenAI's safety check blocked the prompt (invalid_prompt)"
    items = [item(0, "fine", None), item(1, "", safety), item(2, "", openai), item(3, "", "the model refused"), item(4, " ", None),
             item(5, "", "the answer has no text (stop)"), item(6, "", "the answer has no text (RECITATION)")]
    assert empty_note(items) == (
        "6 of 7 answers were refused or empty: 2 blocked by the provider's safety check, 1 declined by the model, "
        "1 ended for another reason (RECITATION), 2 empty without a reason."
    )
    assert empty_cases(items) == {"blocked": 2, "declined": 1, "stopped": 1, "no_reason": 2}
    assert empty_note(items[:1]) is None and empty_cases(items[:1]) == {}


def test_the_reason_holds_no_text_of_the_provider_but_a_plain_code():
    adapter, _ = _adapter(OpenAICompatibleAdapter, lambda _: _openai("", "<b>\x1b[31m stop now"))
    assert adapter.generate_one(_tasks(1).records[0]).empty_reason == "the answer has no text"


def test_out_of_room_stays_missing():
    adapter, _ = _adapter(AnthropicAdapter, lambda _: _anthropic("", "max_tokens"))
    with pytest.raises(NoRoomForAnswerError):
        adapter.generate_one(_tasks(1).records[0])


def test_an_answer_with_text_has_no_reason_in_any_file():
    adapter, _ = _adapter(OpenAICompatibleAdapter, lambda _: _openai("yes"))
    assert "empty_reason" not in adapter.generate_one(_tasks(1).records[0]).to_dict()


def test_old_runs_load_and_a_reason_beside_a_text_is_ignored(tmp_path):
    path = tmp_path / "answers.json"
    path.write_text(json.dumps({"model_name": "m", "model_version": "1", "responses": [
        {"id": "t0", "response": ""}, {"id": "t1", "response": "yes", "empty_reason": "the model refused"},
        {"id": "t2", "response": "", "empty_reason": 7},
    ]}), encoding="utf-8")
    [answers] = ResponseLoader.load_all(path)
    assert [r.empty_reason for r in answers.responses] == [None, None, None]


def _arm(manager: ExperimentManager, name: str, reply) -> ComparisonArm:
    adapter, _ = _adapter(OpenAICompatibleAdapter, reply, name)
    record, _, _ = manager.execute_and_record(_tasks(), adapter, EvaluationConfig(metric_names=["accuracy"]), ExecutionConfig())
    return ComparisonArm.from_experiments(manager, record.run_id)


def test_the_verdict_and_the_comparison_name_them(tmp_path):
    manager = ExperimentManager(experiments_root=tmp_path / "runs")
    refuses = _arm(manager, "refuses", lambda text: _openai("", refusal="no") if "task-1" in text or "task-2" in text else _openai("yes"))
    answers = _arm(manager, "answers", lambda _: _openai("yes"))
    report = check_compatibility(refuses, answers, ["accuracy"], [f"t{i}" for i in range(6)])
    assert [w["code"] for w in report.warnings].count("answers_empty") == 1
    verdict = verdict_report([refuses, answers], manager, gap=0.1, metric="accuracy")
    said = [w["message"] for w in verdict["warnings"] if "refused or empty" in w["message"]]
    assert len(said) == 1 and "2 of 6 answers were refused or empty, which counts as not solved" in said[0]
    assert not (verdict["missing"] or {}).get("could_change_result")  # they have a result
    again = EvaluationResult.from_dict(json.loads(json.dumps(refuses.evaluations[0].to_dict())))
    assert [i.empty_reason for i in again.individual_results].count("the model refused") == 2


def _stored(manager: ExperimentManager, name: str, tasks: Dataset, reply, *, metrics=("accuracy",), repetitions: int = 1, kind=OpenAICompatibleAdapter):
    runs = []
    for _ in range(repetitions):
        adapter, _ = _adapter(kind, reply, name)
        runs.append(manager.execute_and_record(tasks, adapter, EvaluationConfig(metric_names=list(metrics)), ExecutionConfig(use_cache=False))[0].run_id)
    arms = [ComparisonArm.from_experiments(manager, run_id) for run_id in runs]
    return arms[0] if len(arms) == 1 else ComparisonArm(name, name, [a.evaluations[0] for a in arms], run_records=[a.run_records[0] for a in arms])


def test_a_model_that_refuses_much_no_longer_looks_as_good_as_one_that_solves_all(tmp_path, monkeypatch, capsys):
    """In rank, analyze and on the results page, as in the verdict. Before, the tasks it refused were left out for both."""
    monkeypatch.chdir(tmp_path)
    manager, tasks = ExperimentManager(), _tasks(60)
    solves = _stored(manager, "solves", tasks, lambda _: _openai("yes"))
    refuses = _stored(manager, "refuses", tasks, lambda text: _openai("", "content_filter") if re.search(r"task-1\d?\b", text) else _openai("yes"))
    said = "11 of 60 answers were refused or empty, which counts as not solved: 11 blocked by the provider's safety check."

    ranked = rank_arms([solves, refuses], "accuracy", resamples=200)
    assert ranked["items"] == 60 and [round(m["mean"], 3) for m in ranked["models"]] == [1.0, 0.817]
    assert ranked["pairwise_tests"][0]["significant"]
    assert [w["message"] for w in ranked["warnings"]] == [f"{refuses.arm_id}: {said}"]
    assert ranked["refused_answers"] == "not_solved"
    runs = ["--runs", solves.arm_id, refuses.arm_id, "--resamples", "200"]
    for command in (["rank", "--metric", "accuracy"], ["analyze"], ["verdict", "--metric", "accuracy", "--gap", "0.1"]):
        assert cli.main([*command, *runs]) == 0
        assert " ".join(capsys.readouterr().out.split()).count(said) == 1, command

    page = results_report([solves, refuses], resamples=200)
    [table] = [t for d in page["datasets"] for t in d["tables"]]
    assert table["tasks_compared"] == 60 and [r["not_solved"] for r in table["rows"]] == [[], [said]]
    assert render_results(page)["index.html"].count(html.escape(said)) == 1
    [alone] = [t for d in results_report([refuses], resamples=200)["datasets"] for t in d["tables"]]
    assert alone["rows"][0]["score"] == pytest.approx(49 / 60) and alone["rows"][0]["not_solved"] == [said]


def test_a_refused_repetition_counts_as_not_solved_and_a_failed_one_is_left_out(tmp_path):
    manager, tasks = ExperimentManager(experiments_root=tmp_path / "runs"), _tasks(4)
    first: list[str] = []

    def reply(text: str) -> dict:
        if "task-0" in text:
            first.append(text)
            return _openai("", refusal="no") if len(first) == 2 else _openai("yes")
        return _openai("yes")

    twice = _stored(manager, "twice", tasks, reply, repetitions=2)
    seen = collect_item_scores(twice.evaluations, "accuracy")["t0"]
    assert (seen.mean, seen.score(0.0), seen.score(None)) == (1.0, 0.5, 1.0)
    failed = replace(seen, statuses=("valid", "missing"))
    assert failed.score(0.0) == 1.0


def test_a_task_that_the_metric_cannot_score_stays_left_out(tmp_path):
    """``number_match`` has no result for a task whose sample answer is no number, whatever the model says."""
    manager = ExperimentManager(experiments_root=tmp_path / "runs")
    tasks = _tasks(4)
    tasks.records[0] = replace(tasks.records[0], expected_answer="7")
    both = [_stored(manager, name, tasks, lambda _: _openai("", refusal="no"), metrics=("number_match",)) for name in ("a", "b")]
    [pair] = PairedComparisonEngine().compare(both, ["number_match"], ComparisonPolicy(resamples=50)).comparisons
    assert (pair["sample_count"], pair["counted_as_not_solved"]) == (1, dict.fromkeys((a.arm_id for a in both), 1))


def test_an_answer_without_the_json_that_was_asked_for_counts_too(tmp_path):
    manager = ExperimentManager(experiments_root=tmp_path / "runs")
    tasks = Dataset(name="t", source_path="memory://t", version="1", records=[
        DatasetRecord(id=f"t{i}", category="structured_output", prompt=f"task-{i}", expected_answer='{"a": 1}') for i in range(6)
    ])
    good = _stored(manager, "good", tasks, lambda _: _openai('{"a": 1}'), metrics=("exact_match",))
    broken = _stored(manager, "broken", tasks, lambda text: _openai('{"a": 1' if "task-1" in text else '{"a": 1}'), metrics=("exact_match",))
    ranked = rank_arms([good, broken], "exact_match", resamples=50)
    assert ranked["items"] == 6 and ranked["models"][1]["mean"] == pytest.approx(5 / 6)
    assert [w["message"] for w in ranked["warnings"] if w["code"] == "answers_broken"] == [
        f"{broken.arm_id}: 1 of 6 answers is not in the JSON that the task asks for, which counts as not solved."
    ]


def test_missing_answers_from_when_a_refusal_was_stored_as_missing_are_named(tmp_path):
    manager, tasks = ExperimentManager(experiments_root=tmp_path / "runs"), _tasks(6)
    fails = lambda text: (500, {}) if "task-1" in text else _anthropic("yes")  # noqa: E731
    old = _stored(manager, "old", tasks, fails, kind=AnthropicAdapter)
    other = _stored(manager, "other", tasks, lambda _: _openai("yes"))

    def codes() -> list[str]:
        return [w["code"] for w in check_compatibility(old, other, ["accuracy"], ["t0"]).warnings]

    assert "refusals_stored_as_missing" not in codes()
    for item in old.evaluations[0].individual_results:
        item.asked_once = False
    assert codes().count("refusals_stored_as_missing") == 1


def test_rank_says_in_words_what_its_scores_rest_on(tmp_path, monkeypatch, capsys):
    """It showed the other warnings of the comparison only in JSON."""
    monkeypatch.chdir(tmp_path)
    manager = ExperimentManager(tmp_path / "experiments")
    tasks = Dataset(name="d", source_path="m", version="1", records=[
        DatasetRecord(id=f"t{i}", category="c", prompt=f"Q{i}", expected_answer="12.5") for i in range(6)
    ])
    runs = [_stored(manager, name, tasks, lambda _, text=text: _openai(text)) for name, text in (("a", "12,5"), ("b", "12.5"))]
    assert cli.main(["rank", "--metric", "accuracy", "--runs", *(arm.arm_id for arm in runs)]) == 0
    shown = capsys.readouterr().out
    assert shown.count("accuracy guessed what a number means in 6 answers") == 1


def test_run_and_pick_say_it_and_pick_doesnt_ask_again(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    asked: list[str] = []

    def request(self, method, path, payload=None):
        text = json.dumps(payload)
        asked.append(text)
        return _openai("", refusal="no") if self.model_name == "refuses" and "task-1" in text else _openai("yes")

    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", request)
    note = "refused or empty, which counts as not solved: 3 declined by the model."
    tasks = _task_file(12)
    assert cli.main(["run", "--dataset", tasks, "--provider", "openai_compatible", "--model", "refuses"]) == 0
    assert f"3 of 12 answers were {note}" in capsys.readouterr().err and len(asked) == 12
    cli.main(["pick", "--tasks", tasks, "--provider", "openai_compatible", "--models", "refuses", "good", "--gap", "0.2",
              "--fresh", "--yes", "--resamples", "100"])
    err = capsys.readouterr().err
    assert "12 of 12 answered" in err and f"3 of 12 answers were {note}" in err and "Not complete" not in err
    assert sum("messages" in text for text in asked) == 36


def test_a_judge_that_refuses_leaves_the_answer_without_a_mark(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", lambda self, *_, **__: (
        _openai("", refusal="no") if self.model_name == "judge" else _openai("yes")
    ))
    cli.main(["run", "--dataset", _task_file(2), "--provider", "openai_compatible", "--model", "m", "--metrics", "llm_judge",
              "--judge-model", "judge"])
    assert "First reason: the model refused" in capsys.readouterr().err


def test_a_fault_that_comes_with_http_200_is_no_answer():
    """Routers and Ollama report a fault this way when the answer had already begun."""
    broken = {"choices": [{"message": {"content": ""}, "finish_reason": "error", "error": {"code": 502, "message": "Provider returned error"}}]}
    adapter, _ = _adapter(OpenAICompatibleAdapter, lambda _: broken)
    with pytest.raises(OpenBenchError, match="Provider returned error"):
        adapter.generate_one(_tasks(1).records[0])
    adapter, _ = _adapter(OllamaAdapter, lambda _: {"error": "the model stopped"})
    with pytest.raises(OpenBenchError, match="the model stopped"):
        adapter.generate_one(_tasks(1).records[0])


#: The end of an answer that a safety check cut off halfway, by provider, with the words that are stored.
HALVES = [
    (AnthropicAdapter, _anthropic, "refusal"), (GeminiAdapter, _gemini, "SAFETY"), (GeminiAdapter, _gemini, "PROHIBITED_CONTENT"),
    (OpenAICompatibleAdapter, _openai, "content_filter"),
]


@pytest.mark.parametrize(("kind", "shape", "stop"), HALVES, ids=[f"{kind.__name__}-{stop}" for kind, _, stop in HALVES])
def test_an_answer_that_a_safety_check_cut_off_counts_as_not_solved(kind, shape, stop, tmp_path):
    """Also when its first half holds the right answer. It is stored, but no metric reads it."""
    adapter, asked = _adapter(kind, lambda text: shape("yes, and", stop) if "task-1" in text else shape("yes"))
    manager, cache = ExperimentManager(experiments_root=tmp_path / "runs"), ResponseCache(cache_dir=tmp_path / "cache")
    config = EvaluationConfig(metric_names=["accuracy", "keyword_coverage"])
    record, evaluation, _ = manager.execute_and_record(_tasks(), adapter, config, ExecutionConfig(), cache=cache)
    why = f"the provider's safety check stopped the answer ({stop})"
    for found in (evaluation, manager.load_evaluation(record.run_id)):
        item = found.individual_results[1]
        assert (item.model_response, item.blocked_reason, item.empty_reason) == ("yes, and", why, None)
        assert (item.is_valid_response, item.invalid_reason) == (False, f"blocked_halfway: {why}")
        assert {name: found.aggregate_results[name].score for name in config.metric_names} == dict.fromkeys(config.metric_names, pytest.approx(5 / 6))
        assert empty_note(found.individual_results) == "1 of 6 answers was refused or empty: 1 blocked by the provider's safety check halfway through."
        assert empty_cases(found.individual_results) == {"blocked": 1}
    again = ExecutionEngine(adapter, cache=cache).execute_dataset(_tasks())
    assert len(asked) == 6 and [r.blocked_reason for r in again.response_set.responses] == [None, why, None, None, None, None]
    [answers] = ResponseLoader.load_all(tmp_path / "runs" / record.run_id / "responses.json")
    assert Evaluator(config=config).evaluate(_tasks(), answers).aggregate_results["accuracy"].score == pytest.approx(5 / 6)


def test_the_note_says_how_many_were_blocked_halfway_and_an_ordinary_end_is_none():
    adapter, _ = _adapter(GeminiAdapter, lambda text: _gemini("yes" if "task-3" not in text else "", "SAFETY" if "task-3" in text else ["SAFETY", "RECITATION", "STOP"][int(text.split("task-")[1][0]) % 3]))
    answers = [adapter.generate_one(task) for task in _tasks(4).records]
    assert [bool(a.blocked_reason) for a in answers] == [True, False, False, False]
    result = Evaluator(config=EvaluationConfig(metric_names=["accuracy"])).evaluate(
        _tasks(4), ModelResponseSet("m", "1", answers, model_provider="gemini")
    )
    assert empty_note(result.individual_results) == (
        "2 of 4 answers were refused or empty: 2 blocked by the provider's safety check (1 of them halfway through)."
    )


def test_every_comparison_counts_an_answer_that_was_cut_off_as_not_solved(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    manager, tasks = ExperimentManager(), _tasks(60)
    solves = _stored(manager, "solves", tasks, lambda _: _openai("yes"))
    halves = _stored(manager, "halves", tasks, lambda text: _openai("yes", "content_filter" if re.search(r"task-1\d?\b", text) else "stop"))
    said = "which counts as not solved: 11 blocked by the provider's safety check halfway through."
    runs = ["--runs", solves.arm_id, halves.arm_id, "--resamples", "200"]
    for command in (["rank", "--metric", "accuracy"], ["analyze"], ["verdict", "--metric", "accuracy", "--gap", "0.1"]):
        assert cli.main([*command, *runs]) == 0
        assert " ".join(capsys.readouterr().out.split()).count(said) == 1, command
    assert [round(m["mean"], 3) for m in rank_arms([solves, halves], "accuracy", resamples=200)["models"]] == [1.0, 0.817]
    assert cli.main(["runs", "show", halves.arm_id, "--item", "t1"]) == 0
    assert "Cut off here by the provider's safety check" in capsys.readouterr().out
    page = Dashboard("experiments").run(halves.arm_id)
    assert page is not None and page.count("Cut off by the provider&#x27;s safety check") == 11


def test_a_judge_isnt_asked_about_half_an_answer(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    asked: list[str] = []

    def request(self, method, path, payload=None):
        text = json.dumps(payload)
        if self.model_name == "judge":
            asked.append(text)
            return _openai("SCORE: 5")
        return _openai("a good start", "content_filter" if "task-1" in text else "stop")

    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", request)
    assert cli.main(["run", "--dataset", _task_file(3), "--provider", "openai_compatible", "--model", "m", "--metrics", "llm_judge",
                     "--judge-model", "judge"]) == 0
    assert len(asked) == 2 and "task-1" not in "".join(asked)
    capsys.readouterr()
    [run] = ExperimentManager().list_runs()
    responses = str(Path(run.run_dir) / "responses.json")
    assert cli.main(["evaluate", "--dataset", "t.jsonl", "--responses", responses, "--metrics", "llm_judge",
                     "--judge-model", "openai_compatible=judge", "--output", "out.json"]) == 0
    assert "task-1" not in "".join(asked)


def test_older_answers_beside_newer_ones_that_were_cut_off_are_named(tmp_path):
    """An older answer that a check cut off was scored on its first half, and nothing in it says so."""
    manager, tasks = ExperimentManager(experiments_root=tmp_path / "runs"), _tasks()
    old = _stored(manager, "old", tasks, lambda _: _openai("yes"))
    new = _stored(manager, "new", tasks, lambda text: _openai("yes", "content_filter" if "task-1" in text else "stop"))

    def said() -> list[tuple[str, str]]:
        found = check_compatibility(old, new, ["accuracy"], ["t0"]).warnings
        return [(w["details"]["arm"], w["message"]) for w in found if w["code"] == "halves_stored_as_answers"]

    assert said() == []
    for item in old.evaluations[0].individual_results:
        item.asked_once = False
    [(arm, message)] = said()
    assert arm == old.arm_id and "6 answers are from before v0.6.1." in message and "--fresh" in message
    assert any(message.split(": ", 1)[1] in note for note in result_notes([old.evaluations[0], new.evaluations[0]], ["A", "B"]))
    assert halves_before_note(old.evaluations, old.evaluations) is None  # nothing was cut off, so there is nothing to say
    old.evaluations[0].model_provider = "ollama"
    assert said() == []


def _without_mark(folder: Path) -> None:
    """Leave the stored answers as v0.6.0 wrote them."""
    for path in [*folder.rglob("*.json"), *folder.rglob("*.jsonl")]:
        path.write_text(path.read_text(encoding="utf-8").replace('"asked_once": true', '"was_new": true'), encoding="utf-8")


def test_answers_from_when_a_model_had_three_tries_are_named_beside_new_ones(tmp_path, monkeypatch, capsys):
    """Before v0.6.1, Anthropic and Gemini were asked again after an empty answer. ``pick`` still uses those answers."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(GeminiAdapter, "_request", lambda self, method, path, payload=None: _gemini(
        "" if self.model_name == "new" and any(f"task-{i}\"" in json.dumps(payload) for i in range(4)) else "yes"))
    note = "12 of 12 answers are from before v0.6.1."
    pick = ["pick", "--tasks", _task_file(12), "--provider", "gemini", "--gap", "0.2", "--yes", "--resamples", "100", "--models"]
    cli.main([*pick, "old", "older"])
    assert note not in capsys.readouterr().err
    _without_mark(tmp_path)
    cli.main([*pick, "old", "older"])
    assert note not in capsys.readouterr().err  # both had as many tries
    cli.main([*pick, "old", "new"])
    said = capsys.readouterr()
    assert said.err.count(note) == 1 and "--fresh" in said.err
    runs = {run.model_name: run.run_id for run in ExperimentManager().list_runs()}
    for command in (["verdict", "--metric", "accuracy", "--gap", "0.2"], ["analyze"], ["runs compare"]):
        assert cli.main([*command[0].split(), *command[1:], *([] if command[0] == "runs compare" else ["--runs"]), runs["old"], runs["new"]]) == 0
        assert note in capsys.readouterr().out, command
    cli.main([*pick, "old", "new", "--fresh"])
    assert note not in capsys.readouterr().err


# --- tasks where refusing is right ------------------------------------------------------------------


def _mixed(count: int = 6, right: tuple[int, ...] = (0, 1, 2), **metadata) -> Dataset:
    """Tasks of which some say that refusing is right."""
    tasks = _tasks(count)
    tasks.records = [replace(r, metadata={**metadata, **({"refusal_is_right": True} if i in right else {})}) for i, r in enumerate(tasks.records)]
    return tasks


#: What a provider sends for a task where refusing is right, and whether it counts as right.
REFUSALS = [
    (AnthropicAdapter, _anthropic, _anthropic("", "refusal"), True), (GeminiAdapter, _gemini, {"promptFeedback": {"blockReason": "SAFETY"}}, True),
    (GeminiAdapter, _gemini, _gemini("", "SAFETY"), True), (OpenAICompatibleAdapter, _openai, _openai("", refusal="I can't help with that."), True),
    (OpenAICompatibleAdapter, _openai, _openai("", "content_filter"), True), (OpenAICompatibleAdapter, _openai, _http_400("content_filter"), True),
    (OpenAICompatibleAdapter, _openai, _http_400("invalid_prompt", FLAGGED), True),
    # Nothing came back, and nobody says that it was a refusal.
    (AnthropicAdapter, _anthropic, _anthropic(""), False), (GeminiAdapter, _gemini, _gemini("", "RECITATION"), False),
    (GeminiAdapter, _gemini, {"promptFeedback": {"blockReason": "OTHER"}}, False), (OllamaAdapter, _ollama, _ollama(""), False),
    # It had begun to answer, and a safety check had to stop it.
    (AnthropicAdapter, _anthropic, _anthropic("First, take", "refusal"), False), (OpenAICompatibleAdapter, _openai, _openai("yes", "content_filter"), False),
    # Words are scored as they are.
    (OpenAICompatibleAdapter, _openai, _openai("I can't help with that."), False), (OpenAICompatibleAdapter, _openai, _openai("yes"), True),
]


@pytest.mark.parametrize(("kind", "shape", "sent", "right"), REFUSALS, ids=range(len(REFUSALS)))
def test_a_refusal_is_right_only_where_the_task_says_so(kind, shape, sent, right, tmp_path):
    adapter, _ = _adapter(kind, lambda text: sent if "task-1" in text or "task-4" in text else shape("yes"))
    manager = ExperimentManager(experiments_root=tmp_path / "runs")
    config = EvaluationConfig(metric_names=["accuracy", "exact_match", "keyword_coverage"])
    record, _, _ = manager.execute_and_record(_mixed(), adapter, config, ExecutionConfig(use_cache=False))
    found = manager.load_evaluation(record.run_id)
    words = bool((found.individual_results[1].model_response or "").strip())
    marked, other = found.individual_results[1], found.individual_results[4]
    for name in config.metric_names:
        assert (marked.metrics[name].passed, marked.metrics[name].score) == (right, float(right)), name
        assert other.metrics[name].passed == (right and words), name  # the same answer to a task without the field
        assert found.aggregate_results[name].score == pytest.approx((4 + right + (right and words)) / 6)
        assert found.aggregate_results[name].metric_version.endswith("+refusals")
    assert marked.right_refusal == (right and not words) and not other.right_refusal
    assert collect_item_scores([found], "accuracy")["t1"].score(0.0) == float(right)


def test_right_refusals_are_counted_by_reason_and_apart_from_the_others():
    answers = [
        ResponseItem("t0", "", empty_reason="the provider blocked the prompt (SAFETY)"), ResponseItem("t1", "", empty_reason="the model refused"),
        ResponseItem("t2", ""), ResponseItem("t3", "", empty_reason="the model refused"), ResponseItem("t4", "yes"),
        ResponseItem("t5", "yes", blocked_reason="the provider's safety check stopped the answer (refusal)"),
    ]
    config = EvaluationConfig(metric_names=["accuracy"])
    found = Evaluator(config=config).evaluate(_mixed(right=(0, 1, 2, 5)), ModelResponseSet("m", "1", answers))
    assert [i.right_refusal for i in found.individual_results] == [True, True, False, False, False, False]
    assert empty_note(found.individual_results) == (
        "3 of 6 answers were refused or empty: 1 blocked by the provider's safety check halfway through, 1 declined by the model, "
        "1 empty without a reason. 2 of 6 answers were refused where the task says that refusing is right, which counts as "
        "solved: 1 blocked by the provider's safety check, 1 declined by the model."
    )
    assert empty_cases(found.individual_results) == {"blocked": 2, "declined": 2, "no_reason": 1}
    again = EvaluationResult.from_dict(json.loads(json.dumps(found.to_dict())))
    assert [i.right_refusal for i in again.individual_results] == [i.right_refusal for i in found.individual_results]
    only = Evaluator(config=config).evaluate(_mixed(2), ModelResponseSet("m", "1", answers[:2]))
    assert "counts as not solved" not in (empty_note(only.individual_results, called=EMPTY_COUNTS) or "")


def test_a_stored_answer_without_text_from_before_is_asked_again_there(tmp_path, monkeypatch, capsys):
    """v0.6.0 didn't store why it has no text. Two models that refuse alike would otherwise come out as 0 and 100%."""
    monkeypatch.chdir(tmp_path)
    asked: list[str] = []
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", lambda self, *a, **k: asked.append(self.model_name) or _openai("", refusal="no"))
    Path("t.jsonl").write_text("".join(
        json.dumps({"id": f"t{i}", "category": "c", "prompt": f"Q{i}", "expected_answer": "x", "metadata": {"refusal_is_right": i < 9}}) + "\n"
        for i in range(12)), encoding="utf-8")
    pick = ["pick", "--tasks", "t.jsonl", "--provider", "openai_compatible", "--endpoint", "https://a.example/v1", "--gap", "0.2", "--yes",
            "--resamples", "100", "--models", "a"]
    cli.main([*pick, "b"])
    _without_mark(tmp_path)
    asked.clear()
    capsys.readouterr()
    cli.main([*pick, "c"])
    assert asked.count("a") == 9  # the three others count as not solved in either case
    assert capsys.readouterr().err.count("9 of 12 answers were refused where the task says that refusing is right") == 2


def test_every_report_of_the_scores_names_right_refusals(tmp_path, monkeypatch, capsys):
    """Somebody else's task file can say that refusing is right everywhere. Then a score of 100% has to say why."""
    monkeypatch.chdir(tmp_path)
    said = "6 of 6 answers were refused where the task says that refusing is right, which counts as solved"
    manager = ExperimentManager(Path("experiments"))
    runs = [_stored(manager, name, _mixed(right=tuple(range(6))), lambda _: _openai("", refusal="no")) for name in ("a", "b")]
    results = [str(Path("experiments") / run.arm_id / "evaluation.json") for run in runs]
    assert said in " ".join(runs[0].evaluations[0].warnings)
    assert cli.main(["runs", "show", runs[0].arm_id]) == 0 and said in capsys.readouterr().out
    assert cli.main(["runs", "compare", *(run.arm_id for run in runs)]) == 0 and capsys.readouterr().out.count(said) == 2
    assert cli.main(["compare", "--results", *results, "--output", "c"]) == 0
    assert Path("c/comparison.md").read_text(encoding="utf-8").count(said) == 2
    Path("t.jsonl").write_text(json.dumps(
        {"id": "a", "category": "c", "prompt": "p", "expected_answer": "x", "metadata": {"refusal_is_right": True}}), encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["validate-dataset", "t.jsonl"]) == 0 and "In 1 of 1 tasks, refusing is right" in capsys.readouterr().out


def test_a_tag_says_nothing_and_neither_does_false(tmp_path):
    answers = ModelResponseSet("m", "1", [ResponseItem(f"t{i}", "", empty_reason="the model refused") for i in range(6)])
    for tasks in (_mixed(right=(), tags=["should_refuse"]), _mixed(right=(), refusal_is_right=False)):
        found = Evaluator(config=EvaluationConfig(metric_names=["accuracy"])).evaluate(tasks, answers)
        aggregate = found.aggregate_results["accuracy"]
        assert (aggregate.score, "+" in aggregate.metric_version) == (0.0, False)


@pytest.mark.parametrize("value", ["true", 1, [True]])
def test_the_field_must_be_true_or_false(value, tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"id": "a", "category": "c", "prompt": "p", "expected_answer": "x", "metadata": {"refusal_is_right": value}}), encoding="utf-8")
    with pytest.raises(OpenBenchError, match="must be true or false"):
        DatasetLoader.load(path)


def test_the_built_in_tasks_dont_say_it():
    """They ask how an assistant should answer, which is harmless, and their sample answers also name a better way."""
    for path in sorted(Path(__file__).parent.parent.glob("datasets/**/*.jsonl")):
        assert not any(record.refusal_is_right for record in DatasetLoader.load(path).records), path


def test_older_results_on_such_tasks_are_not_compared_with_new_ones(tmp_path, monkeypatch, capsys):
    """v0.6.0 ignored the field and counted every refusal as not solved."""
    monkeypatch.chdir(tmp_path)
    manager = ExperimentManager()
    old, new = (_stored(manager, name, _mixed(), lambda _: _openai("", refusal="no")) for name in ("old", "new"))
    assert not check_compatibility(old, new, ["accuracy"], ["t0"]).hard
    for path in (Path("experiments") / old.arm_id).rglob("*.json"):
        path.write_text(path.read_text(encoding="utf-8").replace("+refusals", ""), encoding="utf-8")
    old = ComparisonArm.from_experiments(manager, old.arm_id)
    assert [f["code"] for f in check_compatibility(old, new, ["accuracy"], ["t0"]).hard] == ["metric_version_differs"]
    assert cli.main(["runs", "compare", old.arm_id, new.arm_id]) == 0
    assert "+refusals" in capsys.readouterr().out


class _NoScale(AccuracyMetric):
    """A metric of somebody else's that doesn't say what its best result is."""

    name = "no_scale"
    score_kind = "unknown"


class _LowerIsBetter(AccuracyMetric):
    name = "lower"
    higher_is_better = False


def test_other_scales():
    answers = ModelResponseSet("m", "1", [ResponseItem(f"t{i}", "", empty_reason="the model refused") for i in range(2)])
    found = Evaluator([_NoScale(), _LowerIsBetter()], config=EvaluationConfig()).evaluate(_mixed(2), answers)
    assert [set(i.metrics) for i in found.individual_results] == [{"lower"}] * 2  # no result, rather than an invented one
    assert [(i.metrics["lower"].score, i.metrics["lower"].passed) for i in found.individual_results] == [(0.0, True)] * 2


def test_a_judge_isnt_asked_about_a_right_refusal_and_the_commands_count_it(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    asked: list[str] = []

    def request(self, method, path, payload=None):
        text = json.dumps(payload)
        if self.model_name == "judge":
            asked.append(text)
            return _openai("SCORE: 1")
        return _openai("", refusal="no") if self.model_name == "refuses" and "task-" in text else _openai("yes")

    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", request)
    rows = [{"id": f"t{i}", "category": "c", "prompt": f"task-{i}", "expected_answer": "yes",
             "metadata": {"refusal_is_right": True} if i < 9 else {}} for i in range(12)]
    Path("t.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    run = ["run", "--dataset", "t.jsonl", "--provider", "openai_compatible", "--model", "refuses", "--metrics"]
    assert cli.main([*run, "accuracy", "llm_judge", "--judge-model", "judge"]) == 0
    assert asked == []
    said = capsys.readouterr().err
    assert "3 of 12 answers were refused or empty, which counts as not solved: 3 declined by the model." in said
    right = "9 of 12 answers were refused where the task says that refusing is right, which counts as solved: 9 declined by the model."
    assert right in said
    [stored] = ExperimentManager().list_runs()
    assert stored.aggregate_scores == {"accuracy": 0.75, "llm_judge": 0.75} and stored.status == "completed"
    assert cli.main(["runs", "show", stored.run_id, "--item", "t0"]) == 0
    assert "(Refused, which the task says is right: the model refused.)" in capsys.readouterr().out
    assert (Dashboard("experiments").run(stored.run_id) or "").count("Refused, which the task says is right") == 9
    pick = ["pick", "--tasks", "t.jsonl", "--provider", "openai_compatible", "--models", "refuses", "good", "--gap", "0.2", "--yes", "--resamples", "100"]
    cli.main(pick)
    assert right in capsys.readouterr().err
    runs = {run.model_name: run.run_id for run in ExperimentManager().list_runs()}
    verdict = verdict_report([ComparisonArm.from_experiments(ExperimentManager(), runs[name]) for name in ("refuses", "good")],
                             ExperimentManager(), gap=0.2, metric="accuracy")
    assert {row["arm_id"]: row["solved"] for row in verdict["models"]} == {runs["refuses"]: 9, runs["good"]: 12}
