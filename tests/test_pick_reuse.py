"""``openbench pick`` with answers that are already stored (openbench.reuse)."""

from __future__ import annotations

import json
import re
import shlex
from datetime import datetime
from pathlib import Path

import pytest

import test_pick as base
from openbench import DatasetLoader, EvaluationConfig, ExperimentManager
from openbench.adapters.base import BaseModelAdapter
from openbench.cli import main
from openbench.exceptions import ConfigurationError
from openbench.performance import ceiling_tokens
from openbench.pick import PickModel, plan_pick, run_pick
from openbench.reuse import AnswerDays, answer_days, days_of
from test_pick import Fake, folder, models_asked, pick, prices, stored

_fake = base._fake  # the same stand-in models, in an empty folder

FAST = ("--resamples", "200")
GOOD_BAD = ("fake=good", "fake=bad")
THREE = (*GOOD_BAD, "fake=third")


def on_day(monkeypatch, day: str) -> None:
    """Let OpenBench believe that it is noon on ``day``."""

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat(f"{day}T12:00:00+00:00")

    for module in ("execution", "cache", "experiments"):
        monkeypatch.setattr(f"openbench.{module}.datetime", Frozen)


def plan_of(capsys, *words: str, **options) -> dict:
    """The plan as data, without anything being sent."""
    capsys.readouterr()
    before = len(Fake.asked)
    assert pick(*words, "--dry-run", "--format", "json", **options) == 0
    assert len(Fake.asked) == before
    return json.loads(capsys.readouterr().out)


# --- a third model later -----------------------------------------------------------------------


@pytest.mark.parametrize("repetitions", [1, 3])
@pytest.mark.parametrize("judged", [False, True])
def test_a_third_model_asks_only_that_model(repetitions, judged, capsys, monkeypatch):
    count = 4
    folder(count, checklists=count if judged else 0)
    words = (*FAST, "--repetitions", str(repetitions), *(["--judge-model", "fake=judge"] if judged else []))
    on_day(monkeypatch, "2026-12-21")
    assert pick(*words, models=GOOD_BAD) == 0
    before = {r.run_id for r in stored()}
    Fake.asked.clear()

    on_day(monkeypatch, "2026-12-23")
    plan = plan_of(capsys, *words, models=THREE)
    assert [m["requests"] for m in plan["models"]] == [0, 0, count * repetitions]
    assert [m["stored"]["answered_on"] for m in plan["models"][:2]] == [["2026-12-21"], ["2026-12-21"]]
    assert plan["judge_calls"] == (count * repetitions if judged else 0)

    assert pick(*words, "--format", "json", models=THREE) == 0
    out, err = capsys.readouterr()
    assert set(models_asked()) == ({"third", "judge"} if judged else {"third"})
    assert [name for name, _ in Fake.asked].count("third") == count * repetitions
    assert len({r.run_id for r in stored()} - before) == repetitions
    assert f"Model 1 of 3: fake/good, {count * repetitions} stored answers from 21 December 2026" in err

    report = json.loads(out)
    assert len(report["models"]) == 3 and report["tasks_compared"] == count
    [warning] = [w for w in report["warnings"] if w["code"] == "answers_from_different_days"]
    assert "good on 21 December 2026" in warning["message"] and "third on 23 December 2026" in warning["message"]


def test_the_same_command_again_asks_nothing(capsys):
    folder(3)
    assert pick(*FAST, "--repetitions", "3") == 0
    Fake.asked.clear()
    assert pick(*FAST, "--repetitions", "3", "--max-cost", "0", "--format", "json") == 0  # no price needed
    out, err = capsys.readouterr()
    assert not Fake.asked and len(stored()) == 6
    assert "Nobody gets your tasks: everything is stored." in err
    assert "answers_from_different_days" not in out


def test_tasks_with_accepted_answers_are_not_asked_twice():
    Path("tasks.jsonl").write_text("".join(json.dumps({
        "id": f"t{i}", "category": "general", "prompt": f"What is the capital of France? Version {i}",
        "expected_answer": "Paris", "metadata": {"accepted_answers": ["Lutetia"]},
    }) + "\n" for i in range(3)), encoding="utf-8")
    assert pick(*FAST, tasks="tasks.jsonl") == 0
    Fake.asked.clear()
    assert pick(*FAST, tasks="tasks.jsonl") == 0
    assert not Fake.asked and len(stored()) == 2


def test_fresh_asks_every_model_again():
    folder(3)
    assert pick(*FAST) == 0
    Fake.asked.clear()
    assert pick(*FAST, "--fresh") == 0
    assert len(Fake.asked) == 6 and len(stored()) == 4
    Fake.asked.clear()
    assert pick(*FAST, "--no-cache") == 0  # the name that `run` has for it
    assert len(Fake.asked) == 6


def test_the_newest_match_is_used(capsys, monkeypatch):
    folder(2)
    for day in ("2026-12-01", "2026-12-20", "2026-12-10"):
        on_day(monkeypatch, day)
        assert pick(*FAST, "--fresh") == 0
    assert {m["stored"]["answered_on"][0] for m in plan_of(capsys)["models"]} == {"2026-12-20"}


# --- never silently ----------------------------------------------------------------------------


CHANGES = {
    "temperature": (["--temperature", "0.7"], "other settings (temperature)"),
    "longest reply": (["--max-tokens", "99"], "other settings (max_tokens)"),
    "seed": (["--generation-seed", "5"], "another seed"),
    "repetitions": (["--repetitions", "2"], "it has 3 repetitions, not 2"),
    "more repetitions": (["--repetitions", "5"], "it has 3 repetitions, not 5"),
    "judge": (["--judge-model", "fake=other-judge"], "scored in another way"),
    "pass mark": (["--pass-mark", "0.9"], "scored in another way"),
    "metric": (["--metric", "exact_match"], "it wasn't scored by exact_match"),
}


@pytest.mark.parametrize("what", CHANGES)
def test_a_changed_setting_or_judge_is_never_reused(what, capsys):
    words, because = CHANGES[what]
    folder(3, checklists=3)
    judge = () if what == "metric" else ("--judge-model", "fake=judge")
    assert pick(*FAST, "--repetitions", "3", "--judge-model", "fake=judge") == 0
    plan = plan_of(capsys, "--repetitions", "3", *judge, *words)
    for model in plan["models"]:
        assert model["stored"] is None and model["requests"] == model["answers"] > 0
        assert because in model["stored_not_used_because"]
    assert pick("--repetitions", "3", *judge, *words, "--dry-run") == 0
    assert "stored answers aren't used, because" in capsys.readouterr().out


def with_prompt(prompt: str) -> PickModel:
    return PickModel(Fake(model_name="good", model_version="1", inference_config={"system_prompt": prompt}))


@pytest.mark.parametrize(("then", "now"), [
    ("The guest wifi password: sunflower", "The guest wifi password: marigold"),
    ("The guest wifi password: sunflower", "The guest wifi password: [REDACTED]"),
    ("The guest wifi password: sunflower", "The guest wifi password: sunflower"),
])
def test_a_prompt_that_isnt_stored_in_full_is_never_taken_for_the_same(then, now):
    manager = ExperimentManager()
    tasks = DatasetLoader.load(folder(2))
    other = PickModel(Fake(model_name="bad", model_version="1"))

    def plan(prompt: str):
        return plan_pick(tasks, [with_prompt(prompt), other], EvaluationConfig(metric_names=["accuracy"]),
                         metric="accuracy", gap=0.2, resamples=100, reuse_from=manager)

    run_pick(plan(then), manager)
    first, second = plan(now).models
    assert second.stored and not first.stored and first.requests == 2
    assert first.not_stored_because == (
        "part of a setting looks like a password or key and isn't stored, so it can't be compared (system_prompt)"
    )
    for file in Path("experiments").rglob("*"):
        assert file.is_dir() or "sunflower" not in file.read_text(encoding="utf-8")


def test_nobody_is_told_that_answers_are_kept_when_they_arent(capsys):
    from argparse import Namespace

    from openbench.cache import ResponseCache
    from openbench.commands.pick import _summary

    def shaky(prompt: str) -> PickModel:
        return PickModel(Fake(model_name="shaky", model_version="1", inference_config={"system_prompt": prompt}))

    tasks = DatasetLoader.load(folder(4))
    cache = ResponseCache()
    for prompt, kept in (("Be brief.", True), ("The guest wifi password: sunflower", False)):
        plan = plan_pick(tasks, [shaky(prompt)] + [PickModel(Fake(model_name="bad", model_version="1"))],
                         EvaluationConfig(metric_names=["accuracy"]), metric="accuracy", gap=0.2, resamples=100, cache=cache)
        result = run_pick(plan, ExperimentManager(), cache=cache)
        args = Namespace(fresh=False, experiments_dir=None, gap=0.2, alpha=0.05, resamples=100, seed=0, pricing_file=None,
                         output=None, format=None)
        text = "\n".join(_summary(args, plan, result))
        assert "Answers are kept in the cache" in text
        assert ("That doesn't hold for fake/shaky:" in text) is not kept


def test_a_judge_that_isnt_stored_in_full_is_never_taken_for_the_same(capsys):
    folder(2, checklists=2)
    assert pick(*FAST, "--repetitions", "2", "--judge-model", "fake=sk-aaaaaaaa-judge") == 0
    for judge in ("fake=sk-bbbbbbbb-judge", "fake=sk-aaaaaaaa-judge"):
        plan = plan_of(capsys, "--repetitions", "2", "--judge-model", judge)
        for model in plan["models"]:
            assert model["stored"] is None
            assert model["stored_not_used_because"].startswith("for the judge or metric, part of a setting looks like")


def test_the_name_of_a_judges_key_variable_doesnt_matter(capsys, monkeypatch):
    folder(2, checklists=2)
    monkeypatch.setattr(Fake, "__init__", lambda self, *a, api_key_env=None, **k: BaseModelAdapter.__init__(self, *a, **k))
    words = ("--judge-model", "fake=judge", "--judge-api-key-env", "MY_KEY")
    assert pick(*FAST, *words) == 0
    assert all(model["stored"] for model in plan_of(capsys, *words)["models"])


@pytest.mark.parametrize("change, because, asked", [
    (lambda: Path("my_tasks/t1.md").write_text("What is the capital of Italy?", encoding="utf-8"), "1 of 3 tasks", 1),
    (lambda: Path("my_tasks/t9.md").write_text("Capital of Spain?", encoding="utf-8")
     and Path("my_tasks/t9.answer.md").write_text("Madrid", encoding="utf-8"), "1 of 4 tasks", 1),
    (lambda: Path("my_tasks/t1.answer.md").write_text("Rome", encoding="utf-8"), "1 of 3 tasks", 0),
    (lambda: [p.unlink() for p in Path("my_tasks").glob("t1.*")], "more tasks than now", 0),
])
def test_changed_tasks(change, because, asked, capsys):
    """The stored run isn't used. With one repetition, the cache still has the unchanged answers."""
    folder(3)
    assert pick(*FAST) == 0
    change()
    for model in plan_of(capsys)["models"]:
        assert because in model["stored_not_used_because"]
        assert model["requests"] == asked
        assert model["answers_from_cache"] == model["answers"] - asked
    Fake.asked.clear()
    assert pick(*FAST) == 0
    assert len(Fake.asked) == 2 * asked


def test_a_changed_checklist_is_marked_again_without_asking_the_models(capsys):
    folder(3, checklists=3)
    judge = ("--judge-model", "fake=judge")
    assert pick(*FAST, *judge) == 0
    Path("my_tasks/t1.checklist.md").write_text("- [2] Says Paris, and nothing else\n", encoding="utf-8")
    plan = plan_of(capsys, *judge)
    assert [(m["requests"], m["answers_from_cache"], m["judges"][0]["calls"]) for m in plan["models"]] == [(0, 3, 3)] * 2
    Fake.asked.clear()
    assert pick(*FAST, *judge) == 0
    assert Fake.asked == [("judge", "t1")] * 2


@pytest.mark.parametrize("repetitions", ["1", "3"])
def test_a_stored_failure_is_asked_again(repetitions, capsys):
    folder(3)
    models = ("fake=good", "fake=shaky")
    assert pick(*FAST, "--repetitions", repetitions, models=models) == 1
    assert "asks only" in capsys.readouterr().err
    good, shaky = plan_of(capsys, "--repetitions", repetitions, models=models)["models"]
    assert good["requests"] == 0 and good["stored"]
    assert shaky["stored"] is None and "some of its answers are missing" in shaky["stored_not_used_because"]
    assert shaky["requests"] == (2 if repetitions == "1" else 9)


def test_answers_that_the_judge_never_got_are_marked_again(capsys, monkeypatch):
    folder(3, checklists=3)
    judge = ("--judge-model", "fake=judge")
    works = Fake.generate_one
    monkeypatch.setattr(Fake, "generate_one", lambda self, record: works(self, record) if
                        (self.model_name, record.id) != ("judge", "t0") else (_ for _ in ()).throw(RuntimeError("down")))
    assert pick(*FAST, *judge) == 0
    for model in plan_of(capsys, *judge)["models"]:
        assert "the judge couldn't be reached" in model["stored_not_used_because"]
        assert (model["requests"], model["judges"][0]["calls"]) == (0, 3)


def test_files_that_were_changed_by_hand_arent_used(capsys):
    folder(2)
    assert pick(*FAST, "--repetitions", "2") == 0
    file = Path(stored()[0].run_dir) / "evaluation.json"
    file.write_text(file.read_text(encoding="utf-8").replace("Paris", "Rome"), encoding="utf-8")
    plan = plan_of(capsys, "--repetitions", "2")
    assert sorted(bool(m["stored"]) for m in plan["models"]) == [False, True]
    assert "its files were changed after the run" in str(plan)


def test_a_model_on_other_tasks_is_not_mentioned(capsys):
    folder(2)
    assert pick(*FAST) == 0
    Path("other").mkdir()
    for name in ("x", "y"):
        Path(f"other/{name}.md").write_text(f"{name}?", encoding="utf-8")
        Path(f"other/{name}.answer.md").write_text("Paris", encoding="utf-8")
    assert [m["stored_not_used_because"] for m in plan_of(capsys, tasks="other")["models"]] == [None, None]


# --- money -------------------------------------------------------------------------------------


def test_the_total_counts_only_what_is_asked_now(capsys):
    folder(3)
    third = {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 0.0}
    words = ("--repetitions", "3", "--pricing-file", prices(third=third))
    assert pick(*FAST, *words) == 0
    alone = plan_of(capsys, "--fresh", *words, models=("fake=third", "fake=good"))["models"][0]["cost_ceiling"]
    plan = plan_of(capsys, *words, models=THREE)
    assert plan["cost_ceiling"] == alone
    # 9 answers with 100 tokens in and 10 out, at 1 and 2 per 1,000.
    assert plan["models"][0]["stored"]["cost_then"] == pytest.approx(9 * (0.1 + 0.02))
    assert pick(*words, "--dry-run", models=THREE) == 0
    out = capsys.readouterr().out
    assert re.search(r"fake/good +nothing to ask +9 stored answers from .*, paid then: 1\.08 USD", out)
    assert "Together now" in out
    # The limit is about the new money too. The stored answers of the others cost ten times that.
    assert pick(*FAST, *words, "--max-cost", "1", models=THREE) == 0
    assert "This run cost about 0.9 USD of your limit of 1.0 USD." in capsys.readouterr().err
    # With everything stored there is nothing to spend, whatever the limit is.
    assert pick(*FAST, *words, "--max-cost", "0", models=THREE) == 0


def test_a_limit_that_stops_leaves_stored_models_in_the_verdict(capsys):
    folder()
    limit = ("--pricing-file", prices(long={"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 1.0}),
             "--max-cost", "50", "--max-tokens", "256")
    assert pick(*FAST, *limit) == 0
    capsys.readouterr()
    assert pick(*FAST, *limit, models=("fake=long", "fake=good", "fake=bad")) == 1
    out, err = capsys.readouterr()
    assert "Stopped by the cost limit: fake/long wrote 5000 tokens" in err and "Not asked" not in err
    assert "good solved more of these tasks: 8 of 8" in out and "long" not in out


def test_a_variant_is_found_by_its_name_and_settings(capsys):
    folder(4)
    both = ("--variant", "calm", "--variant", "wild", "temperature=1.5")
    assert pick(*FAST, *both, models=("fake=good",)) == 0
    assert [bool(m["stored"]) for m in plan_of(capsys, *both, models=("fake=good",))["models"]] == [True, True]
    assert [m["stored_not_used_because"] for m in plan_of(capsys)["models"]] == ["its variant is named calm", None]
    renamed = ("--variant", "cool", "--variant", "wild", "temperature=1.0")
    found = plan_of(capsys, *renamed, models=("fake=good",))["models"]
    assert found[0]["stored_not_used_because"] == "its variant is named calm"
    assert "temperature" in found[1]["stored_not_used_because"]


def test_cached_answers_are_not_in_the_ceiling(capsys):
    folder(4)
    file = prices()
    assert pick(*FAST, "--pricing-file", file) == 0
    Path("my_tasks/t0.md").write_text("What is the capital of France?", encoding="utf-8")
    plan = plan_of(capsys, "--pricing-file", file)
    assert [m["requests"] for m in plan["models"]] == [1, 1]
    # One reply of 2,048 tokens at 2 and at 4, and one prompt at 1 and at 3, per 1,000.
    assert plan["cost_ceiling"] == pytest.approx(2.048 * 6 + ceiling_tokens("What is the capital of France?") / 1000 * 4)


def test_new_prices_are_used_for_stored_answers(capsys):
    folder(3)
    assert pick(*FAST) == 0
    capsys.readouterr()
    file = prices()
    assert pick(*FAST, "--format", "json", "--pricing-file", file) == 0
    out, err = capsys.readouterr()
    report = json.loads(out)
    assert sorted(report["repriced"]) == sorted(m["arm_id"] for m in report["models"])
    assert {m["label"]: m["cost_per_task"] for m in report["models"]} == pytest.approx({"good": 0.12, "bad": 0.34})
    command = next(line for line in err.splitlines() if line.startswith("  openbench verdict"))
    assert f"--pricing-file {file}" in command
    assert main([*shlex.split(command)[1:], "--format", "json"]) == 0
    again = json.loads(capsys.readouterr().out)
    assert again["models"] == report["models"]
    assert again["provenance"]["parameters_sha256"] == report["provenance"]["parameters_sha256"]
    assert main(shlex.split(command)[1:]) == 0
    assert "uses the prices given for this report" in capsys.readouterr().out


def test_verdict_refuses_a_pricing_file_without_the_model(capsys):
    folder(2)
    assert pick(*FAST, models=("fake=good", "fake=third")) == 0
    ids = [r.run_id for r in stored()]
    assert main(["verdict", "--runs", *ids, "--gap", "0.2", "--metric", "accuracy", "--pricing-file", prices()]) == 2
    assert "no entry for model 'third'" in capsys.readouterr().err


# --- when something fails ----------------------------------------------------------------------


def test_a_dead_judge_leaves_the_stored_models_in_the_verdict(capsys, monkeypatch):
    folder(8, checklists=8)
    judge = ("--judge-model", "fake=judge")
    assert pick(*FAST, *judge, models=GOOD_BAD) == 0
    capsys.readouterr()
    works = Fake.generate_one
    monkeypatch.setattr(Fake, "generate_one", lambda self, record: works(self, record) if self.model_name != "judge"
                        else (_ for _ in ()).throw(RuntimeError("down")))
    Fake.asked.clear()
    models = ("fake=third", "fake=good", "fake=fourth", "fake=bad")
    assert pick(*FAST, *judge, models=models) == 1
    out, err = capsys.readouterr()
    assert "Stopped at fake/third" in err and "Not asked: fake/fourth." in err
    assert models_asked() == ["third"]
    assert "good solved more of these tasks: 8 of 8, against 0 for bad." in out


def test_a_missing_key_doesnt_matter_for_stored_answers(capsys):
    """Nothing is sent to a model whose answers are stored, so nothing it needs is missing."""
    folder(2)
    data = DatasetLoader.load("my_tasks")

    class NeedsKey(Fake):
        provider_name = "gemini"
        _api_key_env = "GEMINI_API_KEY"

    manager = ExperimentManager()
    models = [PickModel(NeedsKey("good")), PickModel(Fake("bad"))]
    options = {"metric": "accuracy", "gap": 0.2}
    evaluation = EvaluationConfig(["accuracy"])
    assert plan_pick(data, models, evaluation, **options).blockers()
    manager.execute_repeated(data, models[0].provider, 1, evaluation_config=evaluation)
    plan = plan_pick(data, models, evaluation, reuse_from=manager, **options)
    assert plan.blockers() == [] and [service.who for service in plan.destinations] == ["fake/bad"]


def test_from_python_nothing_is_reused_unless_asked():
    folder(2)
    assert pick(*FAST) == 0
    data = DatasetLoader.load("my_tasks")
    plan = plan_pick(data, [PickModel(Fake(n)) for n in ("good", "bad")], EvaluationConfig(["accuracy"]), metric="accuracy")
    assert plan.requests == 4


def test_a_broken_cache_is_told_before_anything_is_sent(capsys):
    folder(2)
    Path(".openbench_cache").mkdir()
    Path(".openbench_cache/cache_entries.jsonl").write_text("{broken\n", encoding="utf-8")
    assert pick() == 2
    assert "Corrupted cache file" in capsys.readouterr().err
    assert not Fake.asked


# --- days --------------------------------------------------------------------------------------


def test_an_answer_from_the_cache_keeps_its_day(monkeypatch):
    folder(3)
    on_day(monkeypatch, "2026-12-20")
    assert pick(*FAST) == 0
    Path("my_tasks/t9.md").write_text("What is the capital of France, again?", encoding="utf-8")
    Path("my_tasks/t9.answer.md").write_text("Paris", encoding="utf-8")
    on_day(monkeypatch, "2026-12-23")
    assert pick(*FAST) == 0
    newest = [r.to_dict() for r in stored() if r.total_items == 4]
    assert [answer_days([r]) for r in newest] == [AnswerDays(("2026-12-20", "2026-12-23"))] * 2


def test_days_in_words():
    assert str(days_of(["2026-12-01T00:00:00Z"])) == "1 December 2026"
    assert str(days_of(["2026-12-02T10:00:00+00:00", "2026-01-05", None])) == "5 January 2026 to 2 December 2026 and an unknown day"
    assert str(days_of([None, "soon"])) == "an unknown day"
    assert answer_days([{"run_dir": "nowhere", "completed_items": 3}]) == AnswerDays((), 3)


def test_a_gap_is_still_needed_when_everything_is_stored():
    folder(2)
    assert pick(*FAST) == 0
    assert pick(gap=None) == 2
    with pytest.raises(ConfigurationError):
        plan_pick(DatasetLoader.load("my_tasks"), [PickModel(Fake("good"))], EvaluationConfig(["accuracy"]),
                  metric="accuracy", reuse_from=ExperimentManager())


def test_pasted_answers_have_no_day_and_no_price(capsys):
    folder()
    for name, answer in (("Model A", "Paris"), ("Model B", "Rome")):
        rows = "\n".join(f"t{i},{answer}" for i in range(8))
        Path("answers.csv").write_text(f"id,answer\n{rows}\n", encoding="utf-8")
        assert main(["import-answers", "answers.csv", "--format", "csv", "--tasks", "my_tasks", "--model-name", name]) == 0
    capsys.readouterr()
    runs = [run.run_id for run in stored()]
    words = ["verdict", "--runs", *runs, "--gap", "0.2", "--metric", "accuracy", "--resamples", "100", "--format", "json"]
    for more in ([], ["--pricing-file", prices()]):
        assert main([*words, *more]) == 0
        report = json.loads(capsys.readouterr().out)
        assert "answered_on" not in report and "repriced" not in report
        assert "answers_from_different_days" not in {warning["code"] for warning in report["warnings"]}
