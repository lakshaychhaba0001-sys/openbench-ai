"""``openbench pick`` and openbench.pick: plan, limit, run and verdict."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

from openbench import (
    DatasetLoader,
    EvaluationConfig,
    ExecutionConfig,
    ExperimentManager,
    GenerationConfig,
    MockModelProvider,
    PricingConfig,
    ResponseItem,
)
from openbench.adapters import OpenAICompatibleAdapter
from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.cli import main
from openbench.exceptions import ConfigurationError
from openbench.judging import with_judge
from openbench.performance import ceiling_tokens
from openbench.pick import PickModel, choose_metric, plan_pick, run_pick
from openbench.shell import command_line

TASKS = 8
PRICES = {
    "good": {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 2.0},
    "bad": {"prompt_cost_per_1k_tokens": 3.0, "completion_cost_per_1k_tokens": 4.0},
    "judge": {"prompt_cost_per_1k_tokens": 5.0, "completion_cost_per_1k_tokens": 6.0},
}


class Fake(BaseModelAdapter):
    """Models and a judge without a network. The model's name says how it behaves.

    ``good`` solves every task, ``bad`` none, ``down`` fails on every request and ``shaky`` on
    the first two tasks. ``judge`` reads the answer, and ``broken-judge`` never answers in form.
    ``slow`` and ``slow-judge`` time out twice before each answer, and ``long`` doesn't keep to
    the most tokens it may write. At temperature 1.5 every model is ``bad``.
    """

    provider_name = "fake"
    asked: list[tuple[str, str]] = []

    def generate_one(self, record):
        name = "bad" if self.generation_config.temperature == 1.5 else self.model_name
        type(self).asked.append((name, record.id))
        if name == "down" or (name == "shaky" and record.id in {"t0", "t1"}):
            raise RuntimeError(f"{name} is not reachable")
        if name.startswith("slow") and type(self).asked.count((name, record.id)) % 3:
            raise TimeoutError(f"{name} timed out")
        if name.endswith("judge") and name != "broken-judge":
            answer = record.prompt.partition("=== ANSWER")[2].partition("=== END OF ANSWER")[0]
            reply = "1 | YES | Paris" if "Paris" in answer else "1 | NO |"
        elif name == "broken-judge":
            reply = "I would rather not say."
        else:
            # In its own words, so that the judge can't answer for one model from the cache of another.
            reply = "I don't know." if name == "bad" else f"It is Paris, says {name}."
        written = 5000 if name == "long" else 10
        usage = {"prompt_tokens": 100, "completion_tokens": written, "total_tokens": 100 + written}
        return ResponseItem(record.id, reply, 5.0, usage)


class OtherFake(Fake):
    provider_name = "otherfake"


@pytest.fixture(autouse=True)
def _fake(monkeypatch, tmp_path):
    monkeypatch.setitem(PROVIDER_REGISTRY, "fake", Fake)
    monkeypatch.setitem(PROVIDER_REGISTRY, "fk", Fake)
    monkeypatch.setitem(PROVIDER_REGISTRY, "otherfake", OtherFake)
    monkeypatch.setattr(Fake, "asked", [])
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def folder(count: int = TASKS, *, answers: bool = True, checklists: int = 0, name: str = "my_tasks") -> str:
    """Write a task folder with the capital of France, asked ``count`` times."""
    path = Path(name)
    path.mkdir()
    for i in range(count):
        (path / f"t{i}.md").write_text(f"What is the capital of France? Version {i}\n", encoding="utf-8")
        if answers:
            (path / f"t{i}.answer.md").write_text("Paris\n", encoding="utf-8")
        if i < checklists:
            (path / f"t{i}.checklist.md").write_text("- [2] Says that it is Paris\n", encoding="utf-8")
    return name


def prices(**changes) -> str:
    Path("prices.json").write_text(json.dumps({**PRICES, **changes}), encoding="utf-8")
    return "prices.json"


def pick(*words: str, models=("fake=good", "fake=bad"), tasks: str = "my_tasks", gap: str | None = "0.2") -> int:
    return main(["pick", "--tasks", tasks, "--models", *models, *(["--gap", gap] if gap else []), *words])


def stored() -> list:
    return ExperimentManager().list_runs()


def models_asked() -> list[str]:
    return list(dict.fromkeys(name for name, _ in Fake.asked))


def nothing_happened() -> bool:
    return not Fake.asked and not Path("experiments").exists() and not Path(".openbench_cache").exists()


# --- a whole comparison ------------------------------------------------------------------------


def test_a_folder_of_tasks_gives_a_verdict(capsys):
    folder()
    assert pick("--resamples", "200") == 0
    out, err = capsys.readouterr()
    assert "good solved more of these tasks: 8 of 8, against 0 for bad." in out
    assert len(out.splitlines()) == 1  # the whole report has a command of its own
    assert re.search(r"without asking a model again:\n  openbench verdict .* --output verdict.html\n", err)
    assert err.index("Plan: 2 models on 8 tasks") < err.index("Model 1 of 2: fake/good, 8 requests")
    assert "8 of 8 answered -> run_" in err
    runs = stored()
    assert len(runs) == 2 and {r.status for r in runs} == {"completed"}
    ids = {r.lineage["experiment_id"] for r in runs}
    assert len(ids) == 1 and ids.pop().startswith("pick_")


def test_the_printed_command_makes_the_same_verdict_without_asking(capsys):
    folder()
    assert pick("--resamples", "200", "--format", "json", "--alpha", "0.01") == 0
    out, err = capsys.readouterr()
    first = json.loads(out)  # nothing but the report on standard output
    asked = len(Fake.asked)
    command = next(line for line in err.splitlines() if line.startswith("  openbench verdict"))
    assert main([*shlex.split(command)[1:], "--format", "json"]) == 0
    second = json.loads(capsys.readouterr().out)
    for report in (first, second):
        report["provenance"].pop("generated_at")
    assert first == second
    assert len(Fake.asked) == asked


def test_checklists_are_marked_by_the_judge(capsys):
    folder(answers=False, checklists=TASKS)
    assert pick("--judge-model", "fake=judge", "--output", "out/verdict.html", "--resamples", "200") == 0
    out, err = capsys.readouterr()
    assert "good solved more of these tasks: 8 of 8" in out
    assert "<html" in Path("out/verdict.html").read_text(encoding="utf-8")
    assert "fake/judge (judge)" in err and "the tasks and every answer" in err
    assert Fake.asked.count(("judge", "t0")) == 2  # once for each model, not once for each metric


def test_repetitions_become_groups_with_one_experiment_id(capsys):
    folder(3)
    assert pick("--repetitions", "3", "--format", "json", "--resamples", "200") == 0
    payload = json.loads(capsys.readouterr().out)
    assert all(m["arm_id"].startswith("grp_") for m in payload["models"])
    assert len(Fake.asked) == 18
    assert len(stored()) == 6 and len({r.lineage["experiment_id"] for r in stored()}) == 1


def test_settings_reach_every_model_alike():
    folder(2)
    assert pick("--temperature", "0.5", "--max-tokens", "99", "--generation-seed", "7", "--timeout", "12",
                "--concurrency", "2", "--max-requests-per-minute", "60000", "--resamples", "200") == 0
    for run in stored():
        assert (run.generation_configuration["temperature"], run.generation_configuration["max_tokens"]) == (0.5, 99)
        assert run.lineage["generation_base_seed"] == 7
        assert run.execution_configuration["timeout_seconds"] == 12
        assert run.execution_configuration["concurrency"] == 2


# --- the plan and the limit --------------------------------------------------------------------


def ceiling_by_hand(judge: bool = False) -> float:
    """8 tasks, one repetition, replies of at most 2,048 tokens and judge replies of at most 1024."""
    records = list(DatasetLoader.load("my_tasks"))
    prompts = sum(ceiling_tokens(r.prompt) for r in records)
    total = prompts / 1000 * (1.0 + 3.0) + 8 * 2048 / 1000 * (2.0 + 4.0)
    if judge:
        evaluation = with_judge(EvaluationConfig(["checklist_solved"]), model="fake=judge")
        from openbench import Evaluator

        [metric] = Evaluator(config=evaluation).metrics
        shell = sum(ceiling_tokens(metric.checklist_judge.build_prompt(r, r.checklist, "")) for r in records)
        total += 2 * ((shell + 8 * 2048) / 1000 * 5.0 + 8 * 1024 / 1000 * 6.0)
    return total


@pytest.mark.parametrize("judge", [False, True])
def test_the_limit_covers_all_models_and_the_judge(judge, capsys):
    folder(checklists=TASKS if judge else 0)
    options = ["--pricing-file", prices(), "--resamples", "200", *(["--judge-model", "fake=judge"] if judge else [])]
    total = ceiling_by_hand(judge)
    assert pick(*options, "--max-cost", f"{total - 0.001:.6f}") == 2
    err = capsys.readouterr().err
    assert "which is more than the limit" in err and "Nothing was sent." in err
    assert nothing_happened()
    assert pick(*options, "--max-cost", f"{total + 0.001:.6f}") == 0


# --- the limit while it runs -------------------------------------------------------------------


def limited(*words: str, limit: float, models, **more_prices) -> int:
    """`pick` with replies of up to 256 tokens and a price for each model, 1 for every 1,000 tokens unless told otherwise."""
    each = {name.removeprefix("fake="): {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 1.0}
            for name in models}
    Path("prices.json").write_text(json.dumps({**each, **more_prices}), encoding="utf-8")
    return pick("--pricing-file", "prices.json", "--max-cost", str(limit), "--max-tokens", "256", "--resamples", "200", *words, models=models)


def used() -> list[dict]:
    manager = ExperimentManager()
    return [manager.load_performance(run.run_id)["cost_limit"] for run in stored()]


def test_a_stop_keeps_the_verdict_on_the_finished_models(capsys):
    folder()
    assert limited(limit=100, models=["fake=good", "fake=bad", "fake=long", "fake=other"]) == 1
    out, err = capsys.readouterr()
    assert "good solved more of these tasks: 8 of 8, against 0 for bad." in out and "long" not in out
    assert Fake.asked[-1] == ("long", "t0") and len(Fake.asked) == 17  # one answer was enough to notice
    assert "The limit of 100.0 USD holds for everything together." in err
    assert "Stopped by the cost limit: fake/long wrote 5000 tokens for one answer" in err
    assert "Not asked: fake/other." in err and "Not complete: fake/long (1 of 8 answered)" in err
    assert "the same command asks only for those that are missing. Its limit then counts from 0 again." in err
    assert len({spend["budget_id"] for spend in used()}) == 1  # one limit, not one for each model
    assert {run.status for run in stored()} == {"completed", "partial"}


def test_failed_tries_of_one_model_leave_less_for_the_next(capsys):
    folder()
    assert limited("--dry-run", "--format", "json", limit=100, models=["fake=slow", "fake=good"]) == 0
    limit = json.loads(capsys.readouterr().out)["cost_ceiling"]
    assert limited(limit=limit, models=["fake=slow", "fake=good"]) == 1
    out, err = capsys.readouterr()
    assert "Stopped by the cost limit: the next request to fake/slow can cost up to" in err
    assert models_asked() == ["slow"] and "Not asked: fake/good." in err and "No verdict" in err and not out
    assert max(spend["used_in_all"] for spend in used()) <= limit


def test_the_judge_uses_the_same_limit(capsys):
    folder(checklists=TASKS)
    models = ["fake=good", "fake=bad", "fake=other"]
    judge = {"slow-judge": {"prompt_cost_per_1k_tokens": 5.0, "completion_cost_per_1k_tokens": 5.0}}
    options = ["--judge-model", "fake=slow-judge"]
    assert limited("--dry-run", "--format", "json", *options, limit=9999, models=models, **judge) == 0
    limit = json.loads(capsys.readouterr().out)["cost_ceiling"]
    # Every mark takes three tries, so the money for three models is gone during the second.
    assert limited(*options, limit=limit, models=models, **judge) == 1
    out, err = capsys.readouterr()
    assert "Stopped by the cost limit: the next request to fake/slow-judge" in err
    assert "answered but not scored: the cost limit stopped the judge." in err
    assert re.search(r"Not complete: fake/bad \(8 of 8 answered, [1-7] marked\)", err) and "Not asked: fake/other." in err
    assert "good" in out  # only good and bad have marks: what they share is compared
    assert max(spend["used_in_all"] for spend in used()) <= limit


def test_a_run_that_was_cut_short_can_be_finished(capsys):
    folder()
    words = ["--repetitions", "2", "--experiments-dir", "my runs"]
    assert limited(*words, limit=60, models=["fake=good", "fake=long"]) == 1
    err = capsys.readouterr().err
    assert "To finish fake/long without asking for its answers again, with a limit that" in err
    line = next(line for line in err.splitlines() if "runs resume" in line)
    command = shlex.split(line.replace("LIMIT", "200"))
    Fake.asked.clear()
    main(command[1:])  # still stops, because this model doesn't get any shorter
    assert models_asked() == ["long"] and "of 200.0 USD" in capsys.readouterr().err


def test_the_printed_commands_work_in_the_windows_command_prompt(capsys, monkeypatch):
    monkeypatch.setattr("openbench.shell.command_line", partial(command_line, windows=True))
    folder()
    words = ["--repetitions", "2", "--experiments-dir", "my runs"]
    assert limited(*words, limit=60, models=["fake=good", "fake=bad", "fake=long"]) == 1
    lines = capsys.readouterr().err.splitlines()
    for command in ("runs resume", "verdict --runs"):
        line = next(line for line in lines if line.startswith(f"  openbench {command}"))
        assert '--experiments-dir "my runs"' in line and "'" not in line


def test_a_comparison_within_its_limit_says_what_it_used(capsys):
    folder(3)
    assert limited(limit=100, models=["fake=good", "fake=bad"]) == 0
    assert "\nThis run cost about 0.66 USD of your limit of 100.0 USD.\n" in capsys.readouterr().err  # 6 answers of 110 tokens


def test_a_limit_in_the_execution_settings_counts_too():
    models = [PickModel(Fake(model_name=name, model_version="1"), PricingConfig(1.0, 1.0)) for name in ("good", "bad")]
    plan = plan_pick(
        DatasetLoader.load(folder()), models, EvaluationConfig(metric_names=["accuracy"]), metric="accuracy", gap=0.2,
        execution=ExecutionConfig(max_cost=0.5),
    )
    assert plan.max_cost == 0.5 and "more than the limit of 0.5 USD" in plan.blockers()[0]


# --- the plan ----------------------------------------------------------------------------------


def test_the_ceiling_is_the_sum_of_two_dry_runs(capsys):
    folder(3)
    file = prices()
    assert pick("--dry-run", "--format", "json", "--pricing-file", file, "--repetitions", "3", gap=None) == 0
    plan = json.loads(capsys.readouterr().out)
    assert [m["requests"] for m in plan["models"]] == [9, 9] and plan["requests"] == 18
    amounts = []
    for model in ("good", "bad"):
        assert main(["run", "--dataset", "my_tasks", "--provider", "fake", "--model", model, "--repetitions", "3",
                     "--metrics", "accuracy", "--pricing-file", file, "--max-tokens", "2048", "--dry-run"]) == 0
        amounts.append(float(re.search(r"Estimated cost ceiling: ([\d.]+) USD", capsys.readouterr().out).group(1)))
    assert [m["cost_ceiling"] for m in plan["models"]] == amounts
    assert plan["cost_ceiling"] == pytest.approx(sum(amounts))
    assert nothing_happened()


def test_a_dry_run_shows_what_would_stop_a_real_one(capsys):
    folder()
    assert pick("--dry-run", "--max-cost", "0.01", "--pricing-file", prices(), gap=None) == 0
    out = capsys.readouterr().out
    assert "A real run would stop here: this could cost up to" in out
    assert "Nothing was sent." in out
    assert "good" in out and "Together" in out
    assert nothing_happened()


def test_a_limit_that_the_judge_takes_most_of_says_what_brings_it_down(capsys):
    folder(checklists=TASKS)
    Path("prices.json").write_text(json.dumps({
        name: {"prompt_cost_per_1k_tokens": 0, "completion_cost_per_1k_tokens": cost}
        for name, cost in (("good", 0.001), ("bad", 0.001), ("cheap", 0.0001), ("dear", 1))
    }), encoding="utf-8")
    advice = "Most of that is the judge, with each reply counted at its longest. In a test file, a lower max_tokens under judge"
    for judge, shown in (("dear", True), ("cheap", False)):
        assert pick("--judge-model", f"fake={judge}", "--max-cost", "0.0001",
                    "--pricing-file", "prices.json") == 2
        err = capsys.readouterr().err
        assert "more than the limit of 0.0001 USD." in err and "a lower --max-tokens" in err
        assert (advice in err) == shown
    assert nothing_happened()


def test_a_limit_needs_every_price_in_one_currency(capsys):
    folder()
    assert pick("--max-cost", "5") == 2
    assert "there is none for fake/good, fake/bad" in capsys.readouterr().err
    file = prices(bad={**PRICES["bad"], "currency": "EUR"})
    assert pick("--max-cost", "500", "--pricing-file", file) == 2
    assert "EUR and USD" in capsys.readouterr().err
    assert nothing_happened()
    # Without a limit, two currencies are no reason to stop, and they are never added.
    assert pick("--pricing-file", file, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "USD" in out and "EUR" in out and "Together" not in out


def test_a_free_model_can_be_under_a_limit_of_zero():
    folder(2)
    free = {"prompt_cost_per_1k_tokens": 0, "completion_cost_per_1k_tokens": 0}
    assert pick("--max-cost", "0", "--pricing-file", prices(good=free, bad=free), "--resamples", "200") == 0


def test_a_system_prompt_is_in_the_ceiling():
    data = DatasetLoader.load(folder(2))
    price = PricingConfig(1000.0, 0.0)
    totals = [
        plan_pick(data, [PickModel(OpenAICompatibleAdapter(name, system_prompt=text), price) for name in "ab"],
                  EvaluationConfig(["accuracy"]), metric="accuracy").total
        for text in (None, "Answer in one word.")
    ]
    assert totals[1] - totals[0] == pytest.approx(4 * ceiling_tokens("Answer in one word."))


@pytest.mark.parametrize("count, tasks, fewest", [(2, 5, 6), (3, 6, 7)])
def test_too_few_tasks_are_told_beforehand(count, tasks, fewest):
    data = DatasetLoader.load(folder(tasks))
    models = [PickModel(MockModelProvider(f"m{i}")) for i in range(count)]
    [note] = plan_pick(data, models, EvaluationConfig(["accuracy"]), metric="accuracy").warnings
    assert f"at least {fewest}" in note
    more = DatasetLoader.load(folder(fewest, name="more"))
    assert plan_pick(more, models, EvaluationConfig(["accuracy"]), metric="accuracy").warnings == ()


def test_tasks_that_the_metric_cant_score_are_told_beforehand(capsys):
    Path(folder(), "t3.answer.md").write_text("42", encoding="utf-8")
    Path("my_tasks", "t4.answer.md").write_text("8.75", encoding="utf-8")
    assert pick("--dry-run", "--metric", "number_match") == 0
    assert "can't score 6 of 8 tasks (for example 't0')" in capsys.readouterr().out
    assert not Fake.asked


def test_a_judge_that_is_also_compared_is_told(capsys):
    folder(checklists=TASKS)
    assert pick("--dry-run", "--judge-model", "fake=good") == 0
    assert "'good' is also the model that wrote the answers" in capsys.readouterr().out


def test_the_plan_says_where_the_tasks_go(capsys, monkeypatch):
    folder()
    options = ["--provider", "openai", "--endpoint", "https://api.example.com/v1", "--dry-run"]
    models = ["org/model:free", "openai_compatible=x=y"]
    assert pick(*options, "--api-key-env", "MY_KEY", models=models) == 0
    out = capsys.readouterr().out
    assert "openai_compatible/org/model:free: the tasks, at https://api.example.com/v1" in out
    assert "openai_compatible/x=y" in out
    assert "MY_KEY isn't set" in out
    monkeypatch.setenv("MY_KEY", "not-shown-anywhere")
    assert pick(*options, "--api-key-env", "MY_KEY", models=models) == 0
    out = capsys.readouterr().out
    assert "isn't set" not in out and "not-shown-anywhere" not in out


def test_a_missing_key_stops_everything_where_one_is_always_needed(capsys, monkeypatch):
    folder()
    models = ["fake=good", "anthropic=some-model"]
    assert pick(models=models) == 2
    assert "ANTHROPIC_API_KEY isn't set" in capsys.readouterr().err
    assert nothing_happened()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert pick("--dry-run", models=models) == 0
    assert "A real run would stop" not in capsys.readouterr().out


# --- refused before anything is sent -----------------------------------------------------------


@pytest.mark.parametrize("words, models, says", [
    ([], ["fake=good"], "at least two models"),
    ([], ["fake=good", "fake=good"], "fake/good is named twice"),
    ([], ["fake=good", "fk=good"], "fake/good is named twice"),
    ([], ["fake=good", "nowhere=x"], "Unknown model provider 'nowhere'"),
    ([], ["good", "fake=bad"], "which provider has the model 'good'"),
    ([], ["fake=", "fake=bad"], "--models must be NAME or PROVIDER=NAME"),
    (["--pricing-file", "prices.json"], ["fake=good", "fake=other"], "no entry for model 'other'"),
    (["--pricing-file", "missing.json"], ["fake=good", "fake=bad"], "missing.json"),
    (["--max-cost", "nan"], ["fake=good", "fake=bad"], "cost limit"),
    (["--max-cost", "-1"], ["fake=good", "fake=bad"], "cost limit"),
    (["--metric", "keyword_coverage"], ["fake=good", "fake=bad"], "solved or not solved"),
    (["--metric", "number_match"], ["fake=good", "fake=bad"], "'number_match' can't score 8 of 8 tasks"),
    (["--metric", "no_such"], ["fake=good", "fake=bad"], "Unknown metric"),
    (["--metric", "checklist_solved"], ["fake=good", "fake=bad"], "a judge model has to mark"),
    (["--metric", "checklist_solved", "--judge-model", "fake=judge"], ["fake=good", "fake=bad"], "needs a checklist"),
    (["--judge-model", "fake=judge"], ["fake=good", "fake=bad"], "uses no judge"),
    (["--temperature", "nan"], ["fake=good", "fake=bad"], "--temperature"),
    (["--timeout", "0"], ["fake=good", "fake=bad"], "timeout_seconds"),
    (["--max-requests-per-minute", "0"], ["fake=good", "fake=bad"], "max_requests_per_minute"),
    (["--alpha", "0.9"], ["fake=good", "fake=bad"], "alpha"),
    (["--resamples", "0"], ["fake=good", "fake=bad"], "resamples"),
    (["--endpoint", "https://x.example.com"], ["fake=good", "ollama=x"], "models of one provider"),
    (["--api-key-env", "MY_KEY"], ["openai=a", "gemini=b"], "never go to a provider"),
    (["--system-prompt-file", "prices.json"], ["openai=a", "ollama=b"], "doesn't work with ollama"),
    (["--system-prompt-file", "missing.txt"], ["openai=a", "openai=b"], "system prompt file not found"),
    (["--output", "my_tasks"], ["fake=good", "fake=bad"], "is a folder"),
    (["--output", "prices.json/verdict.html"], ["fake=good", "fake=bad"], "can't be made"),
    (["--experiments-dir", "prices.json"], ["fake=good", "fake=bad"], "is a file"),
])
def test_refused_before_the_first_request(words, models, says, capsys):
    folder()
    prices()
    assert pick(*words, models=models) == 2
    out, err = capsys.readouterr()
    assert says in err and out == ""
    assert nothing_happened()


def test_no_gap_explains_what_a_gap_is(capsys):
    folder()
    assert pick(gap=None) == 2
    assert "smallest difference in solved tasks" in capsys.readouterr().err
    assert nothing_happened()


def test_tasks_that_cant_be_compared(capsys):
    folder(1, name="one")
    assert pick(tasks="one") == 2
    assert "at least two tasks" in capsys.readouterr().err
    folder(4, checklists=3, name="mixed")
    assert pick(tasks="mixed") == 2
    assert "3 of 4 tasks have a checklist and the others don't (for example 't3')" in capsys.readouterr().err
    assert pick(tasks="nowhere") == 2
    assert nothing_happened()


def test_a_mix_with_answers_everywhere_can_name_its_metric():
    data = DatasetLoader.load(folder(4, checklists=3))
    assert choose_metric(data, "Accuracy") == ("accuracy", ["accuracy"])


# --- when something fails ----------------------------------------------------------------------


def test_one_failing_model_doesnt_stop_the_others(capsys):
    folder()
    assert pick("--resamples", "200", models=["fake=good", "fake=down", "fake=bad"]) == 1
    out, err = capsys.readouterr()
    assert models_asked() == ["good", "down", "bad"]
    assert "good solved more" in out and "down" not in out
    assert "Not complete: fake/down (0 of 8 answered)" in err
    assert "down is not reachable" in err


def test_a_model_that_misses_some_tasks_stays_in_the_verdict(capsys):
    folder()
    assert pick("--resamples", "200", "--format", "json", models=["fake=good", "fake=shaky", "fake=bad"]) == 1
    out, err = capsys.readouterr()
    payload = json.loads(out)
    assert len(payload["models"]) == 3 and payload["tasks_compared"] == 8
    # The other two are compared on all 8 tasks, and each of them with shaky on the 6 that it answered.
    assert sorted(p["tasks"] for p in payload["pairs"]) == [6, 6, 8]
    assert "Not complete: fake/shaky (6 of 8 answered)" in err
    whole = err.partition("only the models that answered everything:\n")[2].splitlines()[0]
    assert main(shlex.split(whole)[1:]) == 0
    assert "8 of 8" in capsys.readouterr().out


def test_with_one_model_left_there_is_no_verdict(capsys):
    folder()
    assert pick(models=["fake=down", "fake=good"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "fewer than two models gave answers" in err
    assert models_asked() == ["down", "good"]


def test_a_judge_that_always_fails_stops_before_the_next_model_is_paid(capsys):
    folder(checklists=TASKS)
    assert pick("--judge-model", "fake=broken-judge") == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert models_asked() == ["good", "broken-judge"]
    assert "Stopped at fake/good" in err and "Not asked: fake/bad." in err
    # With another judge, the answers that were paid for are used again.
    Fake.asked.clear()
    assert pick("--judge-model", "fake=judge", "--resamples", "200") == 0
    assert models_asked() == ["judge", "bad"]


def test_the_same_command_again_asks_only_for_what_is_missing(monkeypatch):
    folder()
    assert pick("--resamples", "200", models=["fake=good", "fake=shaky"]) == 1
    Fake.asked.clear()
    monkeypatch.setattr(Fake, "generate_one", lambda self, record: Fake.asked.append((self.model_name, record.id))
                        or ResponseItem(record.id, "It is Paris.", 5.0, None))
    assert pick("--resamples", "200", models=["fake=good", "fake=shaky"]) == 0
    assert sorted(Fake.asked) == [("shaky", "t0"), ("shaky", "t1")]


# --- from Python -------------------------------------------------------------------------------


def test_run_pick_checks_the_plan_itself(tmp_path):
    data = DatasetLoader.load(folder(2))
    models = [PickModel(Fake(name), PricingConfig(1.0, 1.0)) for name in ("good", "bad")]
    manager = ExperimentManager(tmp_path / "exp")
    over = plan_pick(data, models, EvaluationConfig(["accuracy"]), metric="accuracy", gap=0.1, max_cost=0.0)
    with pytest.raises(ConfigurationError, match="more than the limit"):
        run_pick(over, manager)
    with pytest.raises(ConfigurationError, match="needs a gap"):
        run_pick(plan_pick(data, models, EvaluationConfig(["accuracy"]), metric="accuracy"), manager)
    assert not Fake.asked and not (tmp_path / "exp").exists()


def test_filters_count_in_the_plan(tmp_path):
    data = DatasetLoader.load(folder(6))
    models = [PickModel(Fake(name, generation_config=GenerationConfig(max_tokens=10))) for name in ("good", "bad")]
    evaluation = EvaluationConfig(["accuracy"], selected_ids=["t1", "t2", "t4"])
    plan = plan_pick(data, models, evaluation, metric="accuracy", gap=0.3, resamples=200,
                     execution=ExecutionConfig(use_cache=False))
    assert (plan.tasks, plan.requests) == (3, 6)
    result = run_pick(plan, ExperimentManager(tmp_path / "exp"), experiment_id="mine")
    assert result.is_complete and result.experiment_id == "mine"
    assert result.report["tasks_compared"] == 3 and len(Fake.asked) == 6


def test_the_example_on_the_docs_page_works(capsys):
    page = (Path(__file__).parent.parent / "docs" / "pick.md").read_text(encoding="utf-8")
    code = page.partition("```python\n")[2].partition("```")[0]
    folder(3)
    exec(compile(code, "docs/pick.md", "exec"), {})
    out = capsys.readouterr().out
    assert "Plan: 2 models on 3 tasks" in out and "Not settled yet." in out


# --- one model with different settings ------------------------------------------------------------


def two_settings(first: float = 0.0, second: float = 1.5) -> list[PickModel]:
    return [
        PickModel(Fake(model_name="good", model_version="1", generation_config=GenerationConfig(temperature=value)),
                  variant=name)
        for name, value in (("calm", first), ("wild", second))
    ]


def test_one_model_can_be_compared_with_itself():
    manager = ExperimentManager()
    evaluation = EvaluationConfig(metric_names=["accuracy"])
    plan = plan_pick(DatasetLoader.load(folder()), two_settings(), evaluation, metric="accuracy", gap=0.2, resamples=200)
    assert [m["variant"] for m in plan.to_dict()["models"]] == ["calm", "wild"]
    result = run_pick(plan, manager)
    assert [run.label for run in result.runs] == ["fake/good [calm]", "fake/good [wild]"]
    assert "good [calm] solved more of these tasks: 8 of 8, against 0 for good [wild]." in result.report["sentences"][0]
    assert {run.lineage["variant"] for run in stored()} == {"calm", "wild"}


@pytest.mark.parametrize(("models", "says"), [
    (lambda: two_settings(second=0.0), r"\[calm\] and fake/good \[wild\] are the same model with the same settings"),
    (lambda: [replace(m, variant="a") for m in two_settings()], r"fake/good \[a\] is named twice"),
    (lambda: [replace(m, variant=None) for m in two_settings()], "fake/good is named twice"),
    (lambda: [replace(two_settings()[0], variant="two words"), two_settings()[1]], "Invalid variant name"),
])
def test_variants_that_say_nothing_are_refused_before_the_first_request(models, says):
    with pytest.raises(ConfigurationError, match=says):
        plan_pick(
            DatasetLoader.load(folder()), models(), EvaluationConfig(metric_names=["accuracy"]), metric="accuracy", gap=0.2
        )
    assert nothing_happened()


def test_variants_from_the_command_line(capsys):
    folder()
    assert pick("--resamples", "200", "--max-tokens", "50", "--variant", "calm", "--variant", "wild", "temperature=1.5",
                "max-tokens=99", models=["fake=good"]) == 0
    assert "good [calm] solved more" in capsys.readouterr().out.replace("\\", "")
    used = {run.lineage["variant"]: run.generation_configuration for run in stored()}
    assert (used["calm"]["temperature"], used["calm"]["max_tokens"]) == (0.0, 50)
    assert (used["wild"]["temperature"], used["wild"]["max_tokens"]) == (1.5, 99)


def test_variants_with_prompts_and_efforts_reach_the_provider():
    folder()
    Path("brief.txt").write_text("Be brief.\n", encoding="utf-8")
    Path("all.txt").write_text("Be kind.\n", encoding="utf-8")
    from openbench.cli import build_parser
    from openbench.commands.pick import _models

    args = build_parser().parse_args([
        "pick", "--tasks", "my_tasks", "--models", "m", "n", "--provider", "openai_compatible", "--system-prompt-file",
        "all.txt", "--variant", "brief", "system-prompt-file=brief.txt", "--variant", "deep", "reasoning-effort=high",
    ])
    found = [
        (m.label, m.provider.system_prompt, m.provider.generation_config.reasoning_effort) for m in _models(args)
    ]
    assert found == [
        ("openai_compatible/m [brief]", "Be brief.", None), ("openai_compatible/m [deep]", "Be kind.", "high"),
        ("openai_compatible/n [brief]", "Be brief.", None), ("openai_compatible/n [deep]", "Be kind.", "high"),
    ]


@pytest.mark.parametrize(("variants", "says"), [
    (["a", "a"], "fake/good [a] is named twice"),
    (["a"], "at least two models"),
    (["a", "b"], "fake/good [a] and fake/good [b] are the same model with the same settings"),
    (["a colour=red"], "'colour=red' isn't a setting. Write SETTING=VALUE"),
    (["a temperature"], "'temperature' isn't a setting. Write SETTING=VALUE"),
    (["a temperature=1 temperature=2"], "--variant a sets temperature twice"),
    (["a temperature=hot"], "temperature and max-tokens take a number"),
    (["a temperature=nan"], "--variant a: temperature must be a finite number, 0 or more"),
    (["a max-tokens=0"], "max-tokens must be 1 or more"),
    (["a reasoning-effort=max"], "reasoning-effort is one of low, medium, high"),
    (["a reasoning-effort=low", "b"], "'fake' does not take a reasoning effort"),
    (["a system-prompt-file=no.txt", "b"], "a system prompt file doesn't work with fake"),
])
def test_variants_that_cant_be_used(variants, says, capsys):
    folder()
    words = [word for variant in variants for word in ("--variant", *variant.split())]
    assert pick(*words, models=["fake=good"]) == 2
    assert says in capsys.readouterr().err
    assert nothing_happened()
