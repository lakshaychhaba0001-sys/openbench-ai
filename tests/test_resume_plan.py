"""``runs resume`` says what is left to pay before it asks a model or a judge (v0.6.0). All offline."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from openbench.adapters.base import PROVIDER_REGISTRY, GenerationConfig
from openbench.cache import ResponseCache
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.evaluator import EvaluationConfig, Evaluator, ResponseItem
from openbench.experiments import ExperimentManager, ResumeSettingsError
from openbench.performance import ceiling_tokens
from test_spend_guard import ONE, RUN, Provider, world  # noqa: F401

JUDGE = {"provider": "fake_judge", "model": "j", "max_tokens": 50, "rubric": "Score it.",
         "prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 1.0}
CHECKLIST = {"provider": "fake_judge", "model": "j", "prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 1.0}


def _answers(world, until: str) -> None:  # noqa: F811
    """The model answers the tasks before ``until``. Any other request fails."""
    world.model.act = lambda record, output: Provider.reply(record, output) if record.id < until else 1 / 0


def _profile(metrics: list[str], options: dict | None = None) -> list[str]:
    Path("c.json").write_text(
        json.dumps({"name": "p", "metrics": metrics, "metric_options": options or {}}), encoding="utf-8"
    )
    return [*RUN[:-2], "--config", "c.json", "--max-attempts", "1"]


def _only() -> str:
    record = ExperimentManager("experiments").list_runs()[0]
    return record.repeat_group_id or record.run_id


WHO = ["What is sent:", "  the tasks in d.jsonl", "Who gets your tasks:", "  fake_model/m: the tasks, at a place its plugin decides"]


def _resume(world, capsys, *extra: str, code: int = 0) -> tuple[str, int, int]:  # noqa: F811
    """What a resume wrote to standard error before its first request, and the requests it then sent."""
    seen: list[str] = []
    for provider in (world.model, world.judge):
        provider.sent.clear()

        def act(record, output, usual=provider.act):
            seen.append(capsys.readouterr().err)
            return usual(record, output)

        provider.act = act
    assert main(["runs", "resume", _only(), *extra]) == code
    first = seen[0] if seen else capsys.readouterr().err
    world.said = "".join(seen)
    return first, len(world.model.sent), len(world.judge.sent)


def _amounts(text: str) -> dict[str, float]:
    return {name: float(amount) for name, amount in re.findall(r"^Estimated (.*?)cost ceiling: ([\d.]+) USD", text, re.M)}


def test_a_run_says_what_is_left_before_the_first_request(world, capsys) -> None:  # noqa: F811
    _answers(world, "r7")
    assert main([*RUN, "--max-attempts", "1"]) == 1
    _answers(world, "s")
    capsys.readouterr()
    text, sent, _ = _resume(world, capsys)
    assert sent == 3
    assert text.splitlines() == [
        *WHO,
        "Still to ask: 3 request(s) to fake_model/m. What is stored or cached isn't paid again.",
        f"Estimated cost ceiling: {round(3 * ONE, 6)} USD (prompt tokens estimated locally; completions counted at max_tokens)",
    ]
    # Finished, there is nothing left to say.
    text, sent, _ = _resume(world, capsys)
    assert sent == 0 and "Still to ask" not in text and "ceiling" not in text


def test_standard_output_and_exit_codes_stay(world, capsys) -> None:  # noqa: F811
    _answers(world, "r7")
    assert main([*RUN, "--max-attempts", "1"]) == 1
    capsys.readouterr()
    assert main(["runs", "resume", _only()]) == 1
    captured = capsys.readouterr()
    assert "\nStill to ask: 3 request(s)" in captured.err
    assert "Still to ask" not in captured.out and "ceiling" not in captured.out


def test_without_prices_no_amount_is_said(world, capsys) -> None:  # noqa: F811
    _answers(world, "r7")
    unpriced = [word for word in RUN if word not in ("--pricing-file", "p.json")]
    assert main([*unpriced, "--max-attempts", "1"]) == 1
    capsys.readouterr()
    text, sent, _ = _resume(world, capsys, code=1)
    assert sent == 3 and text.splitlines() == WHO


def test_answers_in_the_cache_are_not_counted(world, capsys) -> None:  # noqa: F811
    _answers(world, "r5")
    assert main([*RUN, "--max-attempts", "1"]) == 1
    first = _only()
    shutil.copytree(Path("experiments") / first, "kept")
    _answers(world, "r8")
    assert main(["runs", "resume", first]) == 1
    # The run as it was before, so the cache knows three answers that the run doesn't have.
    shutil.rmtree(Path("experiments") / first)
    shutil.copytree("kept", Path("experiments") / first)
    _answers(world, "s")
    capsys.readouterr()
    text, sent, _ = _resume(world, capsys)
    assert sent == 2 and "Still to ask: 2 request(s)" in text
    assert _amounts(text) == {"": pytest.approx(2 * ONE)}


def _judge_prompt(answer: str) -> int:
    (judge,) = Evaluator(config=EvaluationConfig(metric_names=["llm_judge"], metric_options={"llm_judge": JUDGE})).metrics
    return ceiling_tokens(judge.build_prompt(DatasetLoader.load("d.jsonl").records[0], answer))


@pytest.mark.parametrize("limit", [None, "5"])
def test_the_judge_is_counted_for_new_answers_and_lost_marks(world, capsys, limit) -> None:  # noqa: F811
    """Seven answers are stored. The judge failed on two of them, and its other marks are in its cache."""
    _answers(world, "r7")
    usual = world.judge.act
    world.judge.act = lambda record, output: usual(record, output) if record.id not in ("r1", "r4") else 1 / 0
    assert main(_profile(["llm_judge"], {"llm_judge": JUDGE})) == 1
    _answers(world, "s")
    world.judge.act = usual
    capsys.readouterr()
    text, sent, judged = _resume(world, capsys, *(["--max-cost", limit] if limit else []))
    assert (sent, judged) == (3, 5)
    assert "\nStill to ask: 3 request(s) to fake_model/m, and up to 5 judge call(s). " in text
    assert "(llm_judge: up to 5 call(s) with fake_judge/j)" in text
    amounts = _amounts(text)
    assert amounts["model "] == pytest.approx(3 * ONE)
    assert amounts[""] == pytest.approx(amounts["model "] + amounts["judge "], abs=2e-6)
    assert "(model and judge; prompt tokens estimated locally; completions counted at max_tokens)" in text
    # The judge's own line, which comes before its first call, says the same. The new answers are short.
    assert "llm_judge: 10 judge call(s) planned with fake_judge/j, 5 of them free from its cache; estimated" in world.said
    assert f"cost ceiling {round((5 * _judge_prompt('yes') + 5 * 50) / 1000, 6)} USD (estimate" in world.said
    # Two answers of 3 letters and three that can be 100 tokens long, each with a mark of up to 50 tokens.
    most = 2 * _judge_prompt("yes") + 3 * (_judge_prompt("") + 100) + 5 * 50
    assert amounts["judge "] == pytest.approx(most / 1000)


@pytest.mark.parametrize("per_point", [False, True])
def test_two_checklist_metrics_share_their_calls(world, capsys, per_point) -> None:  # noqa: F811
    rows = [json.loads(row) for row in Path("d.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["metadata"] = {"checklist": [{"id": "a", "text": "Says yes"}, {"id": "b", "text": "Is short"}]}
    Path("d.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    world.judge.act = lambda record, output: ResponseItem(
        id=record.id, response="1 | YES | yes\n2 | YES | yes", latency_ms=1.0,
        token_usage={"prompt_tokens": 1, "completion_tokens": output},
    )
    _answers(world, "r7")
    options = {**CHECKLIST, "per_point": per_point}
    assert main(_profile(["checklist_solved", "checklist"], {"checklist": options})) == 1
    _answers(world, "s")
    capsys.readouterr()
    text, sent, judged = _resume(world, capsys)
    calls = 6 if per_point else 3
    assert (sent, judged) == (3, calls)
    assert f"3 request(s) to fake_model/m, and up to {calls} judge call(s)." in text
    assert text.count("Estimated judge cost ceiling") == 1
    whole, free = (20, 14) if per_point else (10, 7)
    assert f"checklist judge: {whole} call(s) planned with fake_judge/j, {free} of them free from its cache;" in world.said
    said = float(re.findall(r"free from its cache; estimated cost ceiling ([\d.]+) USD", world.said)[0])
    assert 0 < said < _amounts(text)["judge "]  # the new answers are shorter than they could be


def test_a_judge_without_prices_is_counted_and_left_out_of_the_amount(world, capsys) -> None:  # noqa: F811
    _answers(world, "r7")
    unpriced = {key: value for key, value in JUDGE.items() if "cost" not in key}
    prices = json.loads(Path("p.json").read_text(encoding="utf-8"))
    Path("p.json").write_text(json.dumps({"m": prices["m"]}), encoding="utf-8")
    assert main(_profile(["llm_judge"], {"llm_judge": unpriced})) == 1
    _answers(world, "s")
    capsys.readouterr()
    text, _, judged = _resume(world, capsys)
    assert judged == 3 and "and up to 3 judge call(s)" in text
    assert _amounts(text) == {"": pytest.approx(3 * ONE)} and "judge calls not included" in text


def test_a_group_says_it_once_for_all_repetitions(world, capsys) -> None:  # noqa: F811
    """One repetition is finished, one is half done, and one was never started."""
    assert main([*RUN, "--repetitions", "3", "--seed", "5"]) == 0
    group = _only()
    manager = ExperimentManager("experiments")
    first = {member.repetition_index: member.run_id for member in manager.load_group(group)["members"]}

    def take_back() -> None:
        now = {member.repetition_index: member.run_id for member in manager.load_group(group)["members"]}
        shutil.rmtree(Path("experiments") / now[2])
        half = Path("experiments") / first[1]
        answers = json.loads((half / "responses.json").read_text(encoding="utf-8"))
        answers["responses"] = answers["responses"][:4]
        (half / "responses.json").write_text(json.dumps(answers), encoding="utf-8")
        record = json.loads((half / "config.json").read_text(encoding="utf-8"))
        (half / "config.json").write_text(
            json.dumps({**record, "status": "partial", "completed_items": 4}), encoding="utf-8"
        )
        manager.rebuild_group_index(group)
        capsys.readouterr()

    take_back()
    # Each repetition finds its own answers in the cache, by its own seed.
    text, sent, _ = _resume(world, capsys)
    assert sent == 0 and "Still to ask" not in text
    take_back()
    ResponseCache().clear()
    text, sent, _ = _resume(world, capsys)
    assert sent == 16 and text.count("Still to ask") == 1
    assert "Still to ask: 16 request(s) to fake_model/m." in text and _amounts(text) == {"": pytest.approx(16 * ONE)}


def test_the_system_prompt_is_counted_and_a_refusal_comes_first(world, tmp_path) -> None:  # noqa: F811
    _answers(world, "r7")
    assert main([*RUN, "--max-attempts", "1"]) == 1
    manager = ExperimentManager("experiments")
    provider = _adapter("fake_model", "m", max_tokens=100)
    plans = []

    class StopError(Exception):
        pass

    def stop(plan) -> None:
        plans.append(plan)
        raise StopError

    world.model.sent.clear()
    for system_prompt in (None, "Answer in one word."):
        provider.system_prompt = system_prompt
        with pytest.raises(StopError):
            manager.resume_run(_only(), provider, cache=ResponseCache(enabled=False), on_plan=stop)
    more = 3 * ceiling_tokens("Answer in one word.") / 1000
    assert plans[1].ceiling.total == pytest.approx(plans[0].ceiling.total + more) and plans[0].requests == 3
    assert "system prompt included" in plans[1].lines()[-1] and not world.model.sent
    # Settings that don't fit the run are refused before anything is worked out.
    other = _adapter("fake_model", "m", max_tokens=100, extra_options={"reasoning_effort": "high"})
    with pytest.raises(ResumeSettingsError):
        manager.resume_run(_only(), other, on_plan=stop)
    assert len(plans) == 2


def _adapter(provider_name: str, model: str, **settings):
    return PROVIDER_REGISTRY[provider_name](model, generation_config=GenerationConfig(**settings))
