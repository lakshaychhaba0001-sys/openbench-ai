"""``openbench pick --looks``: a comparison that may stop early, through the real command."""

from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from openbench import (
    DatasetLoader,
    EvaluationConfig,
    ExecutionConfig,
    ExperimentManager,
    GenerationConfig,
    PricingConfig,
    ResponseItem,
    interrupt,
)
from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.cli import main
from openbench.exceptions import ConfigurationError
from openbench.pick import PickModel, run_pick
from openbench.pick_looks import STOPPED, LookTestStillOpenError, _stored_tests, plan_with_looks
from openbench.report_verdict import verdict_report

TASKS = 60
MODELS = ("strong", "weak")


class Fake(BaseModelAdapter):
    """``strong`` and ``twin`` solve every task, ``weak`` none, and ``half`` every second one.

    ``fails`` holds the (model, task) pairs whose next request fails, and ``on_ask`` is called for every one.
    """

    provider_name = "fake"
    asked: list[tuple[str, str]] = []
    #: Said at the end of every answer.
    words = ""
    fails: set[tuple[str, str]] = set()
    on_ask = staticmethod(lambda count: None)

    def generate_one(self, record):
        cls = type(self)
        cls.asked.append((self.model_name, record.id))
        cls.on_ask(len(cls.asked))
        if (self.model_name, record.id) in cls.fails:
            raise RuntimeError("not reachable")
        if self.model_name.startswith("judge"):
            answer = record.prompt.partition("=== ANSWER")[2].partition("=== END OF ANSWER")[0]
            kept = "Paris" in answer and self.model_name != "judge-strict"
            return ResponseItem(record.id, "1 | YES | Paris" if kept else "1 | NO |", 5.0, {
                "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
            })
        solved = {"weak": False, "half": int(record.id[1:]) % 2 == 0}.get(self.model_name, True)
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
        answer = "It is Paris" if solved else "I don't know"
        return ResponseItem(record.id, f"{answer}, says {self.model_name}.{self.words}", 5.0, usage)


@pytest.fixture(autouse=True)
def _here(monkeypatch, tmp_path):
    monkeypatch.setitem(PROVIDER_REGISTRY, "fake", Fake)
    monkeypatch.setattr(Fake, "asked", [])
    monkeypatch.setattr(Fake, "words", "")
    monkeypatch.setattr(Fake, "fails", set())
    monkeypatch.setattr(Fake, "on_ask", staticmethod(lambda count: None))
    monkeypatch.chdir(tmp_path)
    rows = [{"id": f"t{i}", "category": "geo", "prompt": f"Question {i}?", "expected_answer": "Paris"} for i in range(TASKS)]
    Path("tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    price = {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 2.0}
    Path("prices.json").write_text(json.dumps({m: price for m in ("strong", "weak", "twin", "half", "judge", "judge-strict")}), encoding="utf-8")


def _pick(*options, models=MODELS):
    return main([
        "pick", "--tasks", "tasks.jsonl", "--provider", "fake", "--models", *models, "--gap", "0.2", "--looks", "3",
        "--pricing-file", "prices.json", "--concurrency", "1", "--max-tokens", "256", *options,
    ])


def _runs():
    """The runs of the newest test, in the order of the models."""
    return [str(run) for run in _stored_tests(ExperimentManager("experiments"))[-1].runs]


def _record(run_id):
    return ExperimentManager("experiments").load_run_record(run_id)


def _verdict(*options, runs=None, gap="0.2"):
    return main(["verdict", "--runs", *(runs or _runs()), "--gap", gap, "--metric", "accuracy", *options])


# ---------------------------------------------------------------------------
# One test
# ---------------------------------------------------------------------------


def test_a_clear_winner_stops_the_test_at_the_first_look(capsys):
    assert _pick("--yes") == 0
    shown = capsys.readouterr()
    assert "looks, after 20, 40 and 60 tasks, in a random order" in shown.err
    assert "Look 1 of 3: this settles it, so the other 40 tasks aren't asked." in shown.err
    assert "strong solved more of these tasks: 20 of 20, against 0 for weak." in shown.out
    assert "look 1 of 3 settled it, and 40 of its 60 tasks were never asked" in shown.out

    assert len(Fake.asked) == 40
    strong, weak = ([task for model, task in Fake.asked if model == name] for name in MODELS)
    assert set(strong) == set(weak) != {f"t{i}" for i in range(20)}, "the order should be random"
    block = _record(_runs()[0]).lineage["looks"]
    assert set(strong) == set(block["order"][:20])


def test_the_plan_and_the_order_are_stored_before_the_first_request(monkeypatch):
    seen = []

    def look(count):
        if count == 1:
            seen.extend(_stored_tests(ExperimentManager("experiments")))

    monkeypatch.setattr(Fake, "on_ask", staticmethod(look))
    assert _pick("--yes") == 0
    (first,) = seen
    assert first.test == _stored_tests(ExperimentManager("experiments"))[0].test
    assert first.state == "open" and first.looks_taken == 0


def test_a_dry_run_shows_the_plan_and_stores_nothing(capsys):
    assert _pick("--dry-run") == 0
    shown = capsys.readouterr().out
    assert "May stop early: 3 looks, after 20, 40 and 60 tasks" in shown
    assert "The amounts below are for all tasks." in shown
    assert not Path("experiments", "look_tests").exists()
    assert _pick("--dry-run", "--format", "json") == 0
    data = json.loads(capsys.readouterr().out)["looks"]
    assert data == {
        "test_id": None, "state": "new", "looks": 3, "after_tasks": [20, 40, 60], "looks_taken": 0, "earlier_tests": 0,
        "earlier_comparisons": 0, "known_tasks": 0,
    }


def test_equal_models_can_end_as_tied_before_all_tasks_are_asked(capsys):
    assert _pick("--yes", models=("strong", "twin")) == 0
    shown = capsys.readouterr()
    assert "are tied on these tasks" in shown.out
    assert "Look 1 of 3: not settled yet, so the test goes on." in shown.err
    assert len(Fake.asked) == 80
    assert "look 2 of 3 settled it, and 20 of its 60 tasks were never asked" in shown.out


def test_no_score_is_shown_while_the_test_goes_on(capsys):
    assert _pick("--yes", models=("strong", "twin")) == 0
    progress = capsys.readouterr().err.split("Look 1 of 3")[1].split("Look 2 of 3")[0]
    assert not re.search(r"solved|better|ahead|score|%", progress)


def test_the_runs_hold_only_the_tasks_that_were_asked_and_stay_valid(capsys):
    assert _pick("--yes", models=("strong", "twin")) == 0
    for run_id in _runs():
        record = _record(run_id)
        assert (record.completed_items, record.total_items) == (40, 40)
        assert main(["runs", "verify", run_id]) == 0
        log = Path("experiments", run_id, "logs.jsonl").read_text(encoding="utf-8")
        assert len([line for line in log.splitlines() if '"completed"' in line]) == 40


@pytest.mark.parametrize("looks", ["2", "6"])
def test_other_numbers_of_looks_are_refused(capsys, looks):
    assert _pick("--yes", "--looks", looks) == 2
    assert f"--looks {looks}" in capsys.readouterr().err and Fake.asked == []


def test_what_doesnt_go_with_looks_says_why(capsys):
    assert _pick("--yes", models=("strong", "weak", "half")) == 2
    assert "two models only, and there are 3" in capsys.readouterr().err
    assert main(["pick", "--tasks", "tasks.jsonl", "--provider", "fake", "--models", *MODELS, "--looks", "3", "--dry-run"]) == 2
    assert "--looks needs the gap" in capsys.readouterr().err
    lines = Path("tasks.jsonl").read_text(encoding="utf-8").splitlines()
    Path("few.jsonl").write_text("\n".join(lines[:39]), encoding="utf-8")
    assert _pick("--yes", "--tasks", "few.jsonl") == 2
    assert "40" in capsys.readouterr().err
    assert main(["pick", "--tasks", "tasks.jsonl", "--provider", "fake", "--models", *MODELS, "--gap", "0.2", "--go-on", "--yes"]) == 2
    assert "--go-on finishes a test with --looks" in capsys.readouterr().err
    assert _pick("--yes", "--go-on") == 2
    assert "no test with these settings" in capsys.readouterr().err
    assert Fake.asked == []


# ---------------------------------------------------------------------------
# Again, on, and anew
# ---------------------------------------------------------------------------


def test_the_same_command_again_asks_nothing_and_says_the_same(capsys):
    assert _pick("--yes") == 0
    first = capsys.readouterr().out
    Fake.asked.clear()
    assert _pick("--yes") == 0
    shown = capsys.readouterr()
    assert Fake.asked == [] and shown.out == first
    assert "This test is finished, after look 1 of 3" in shown.err


def test_fresh_starts_another_test_and_counts_the_one_before(capsys):
    assert _pick("--yes") == 0
    capsys.readouterr()
    assert _pick("--yes", "--fresh") == 0
    shown = capsys.readouterr()
    assert "already asked 20 of these 60 tasks in 1 test with early looks" in shown.err
    first, second = _stored_tests(ExperimentManager("experiments"))
    assert first.test.order != second.test.order and second.test.earlier_tests == 1
    assert _verdict() == 0
    assert "already asked 20 of these 60 tasks in 1 test with early looks" in capsys.readouterr().out


def test_a_test_that_was_stopped_before_its_first_look_counts_too(capsys, monkeypatch):
    """Its answers can be read with runs show, and the order could be drawn anew until it suits."""
    for stop, before in ((3, 0), (25, 1), (2, 2)):
        Fake.asked.clear()
        monkeypatch.setattr(Fake, "on_ask", staticmethod(_stop_after(stop)))
        assert _pick("--yes", "--fresh") == 130
        assert _stored_tests(ExperimentManager("experiments"))[-1].test.earlier_tests == before
    assert "in 2 tests with early looks" in capsys.readouterr().err
    # Runs that were deleted since could be read too.
    shutil.rmtree(Path("experiments", _runs()[0]))
    assert _pick("--dry-run", "--fresh") == 0
    assert "in 3 tests with early looks" in capsys.readouterr().out


def test_deleted_runs_dont_start_the_same_test_over(capsys, monkeypatch):
    """New answers under the same name would be a second chance that nobody hears about."""
    monkeypatch.setattr(Fake, "on_ask", staticmethod(_stop_after(45)))
    assert _pick("--yes", models=("strong", "twin")) == 130
    first = _runs()[0]
    assert main(["runs", "delete", first, "--yes"]) == 0
    asked = len(Fake.asked)
    capsys.readouterr()
    assert _pick("--yes", models=("strong", "twin")) == 2
    shown = capsys.readouterr().err
    assert "Runs of this test are gone" in shown and "--fresh" in shown
    assert len(Fake.asked) == asked
    assert _pick("--yes", "--fresh", models=("strong", "twin")) == 0
    assert "in 1 test with early looks" in capsys.readouterr().out


def test_a_deleted_repetition_doesnt_get_new_answers_either(capsys, monkeypatch):
    monkeypatch.setattr(Fake, "on_ask", staticmethod(_stop_after(130)))
    assert _pick("--yes", "--repetitions", "3", models=("strong", "twin")) == 130
    manager = ExperimentManager("experiments")
    member = manager.list_runs(repeat_group_id=_runs()[1])[0]
    shutil.rmtree(Path("experiments", member.run_id))
    asked = len(Fake.asked)
    assert _pick("--yes", "--repetitions", "3", models=("strong", "twin")) == 2
    assert "Runs of this test are gone" in capsys.readouterr().err and len(Fake.asked) == asked


@pytest.mark.parametrize("models", [MODELS, ("strong", "twin")])
def test_the_result_of_a_repeated_test_says_so_itself(capsys, models):
    assert _pick("--yes", models=models) == 0
    assert "In a first test" not in capsys.readouterr().out
    for times in ("1 test", "2 tests"):
        assert _pick("--yes", "--fresh", models=models) == 0
        shown = capsys.readouterr().out
        assert f"of these 60 tasks in {times} with early looks" in shown
        assert "That is more than luck would explain." not in shown
        assert ("In a first test, that would be more than luck would explain." in shown) == (models == MODELS)


def test_the_plan_says_that_earlier_answers_are_paid_for_again(capsys):
    assert _pick("--dry-run") == 0
    line = "Answers from earlier runs aren't used, because you may already know their result."
    assert line in capsys.readouterr().out
    assert _pick("--yes") == 0
    capsys.readouterr()
    assert _pick("--dry-run") == 0
    assert line not in capsys.readouterr().out, "a finished test asks nothing"


def test_only_tests_that_got_an_answer_on_the_same_questions_count():
    manager = ExperimentManager("experiments")
    _plan(manager).looks.store(manager)  # stored, and then nothing was asked
    assert _plan(manager, fresh=True).looks.test.earlier_tests == 0
    Fake.fails = {("strong", f"t{i}") for i in range(TASKS)}
    assert not run_pick(_plan(manager, fresh=True), manager).is_complete
    assert _plan(manager, fresh=True).looks.test.earlier_tests == 0, "every request failed"
    Fake.fails = set()
    assert run_pick(_plan(manager, fresh=True), manager).is_complete
    assert _plan(manager, fresh=True).looks.test.earlier_tests == 1
    text = Path("tasks.jsonl").read_text(encoding="utf-8")
    Path("tasks.jsonl").write_text(text.replace("Paris", "Paris, France"), encoding="utf-8")
    assert _plan(manager).looks.test.earlier_tests == 1, "the same questions with other answers"
    Path("tasks.jsonl").write_text(text.replace("Question", "Other question"), encoding="utf-8")
    assert _plan(manager).looks.test.earlier_tests == 0, "other questions with the same IDs"


def _usual(*options, models=MODELS, tasks="tasks.jsonl"):
    return main([
        "pick", "--tasks", tasks, "--provider", "fake", "--models", *models, "--gap", "0.2", "--yes", *options,
    ])


def _plan_of_a_new_test(**options):
    """The plan's block about the looks, for a new test of the two models."""
    command = ["pick", "--tasks", options.pop("tasks", "tasks.jsonl"), "--provider", "fake", "--models",
               *options.pop("models", MODELS), "--gap", "0.2", "--looks", "3", "--fresh", "--dry-run", "--format", "json"]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert main([*command, *options.pop("more", ())]) == 0
    return json.loads(out.getvalue())["looks"]


def _before(**options):
    """What a new test of the two models would say about earlier ones: with looks, and usual ones."""
    looks = _plan_of_a_new_test(**options)
    assert (looks["known_tasks"] > 0) == (looks["earlier_tests"] + looks["earlier_comparisons"] > 0)
    return looks["earlier_tests"], looks["earlier_comparisons"]


def test_a_usual_comparison_before_counts(capsys):
    """Its result is known, and a model at temperature 0 mostly gives the same answers again."""
    assert _before() == (0, 0)
    assert _usual() == 0
    assert _before() == (0, 1)
    capsys.readouterr()
    assert _pick("--yes") == 0
    shown = capsys.readouterr()
    words = "These two models were already asked all of these 60 tasks in 1 usual comparison."
    assert words in shown.err and words in shown.out
    assert "In a first test, that would be more than luck would explain." in shown.out
    assert _verdict() == 0
    assert words in capsys.readouterr().out
    assert _before() == (1, 1)
    assert _pick("--yes", "--fresh") == 0
    assert "in 1 test with early looks and 1 usual comparison." in capsys.readouterr().out


def test_the_same_answers_again_count_once(monkeypatch):
    assert _usual() == 0
    assert _usual("--fresh") == 0
    assert _before() == (0, 1)
    monkeypatch.setattr(Fake, "words", " Again.")
    assert _usual("--fresh") == 0
    assert _before() == (0, 2)


def test_trying_a_part_first_is_no_second_comparison(monkeypatch):
    few, half = _file("few.jsonl", 0, 10), _file("half.jsonl", 0, 30)
    assert _usual(tasks=few) == 0
    assert _before() == (0, 1)
    monkeypatch.setattr(Fake, "fails", {(model, "t50") for model in MODELS})
    _usual()
    assert _before() == (0, 1), "all the tasks, but for a request that failed"
    monkeypatch.setattr(Fake, "fails", set())
    assert _usual() == 0
    assert _before() == (0, 1), "and the same command again, which finishes them"
    assert _usual("--fresh", tasks=half) == 0
    assert _before() == (0, 1), "a part afterwards"
    monkeypatch.setattr(Fake, "words", " Again.")
    assert _usual("--fresh", tasks=few) == 0
    assert _before() == (0, 2), "other answers to a part are a new try"


def test_one_model_alone_shows_nothing_about_who_leads():
    assert _usual(models=("strong", "half")) == 0
    assert _before() == (0, 0)
    assert main(["run", "--dataset", "tasks.jsonl", "--provider", "fake", "--model", "weak", "--metrics", "accuracy",
                 "--max-tokens", "2048"]) == 0
    assert _before() == (0, 1), "run and pick make the same kind of run"


def test_other_settings_are_other_models_but_another_name_is_not():
    assert _usual("--temperature", "0.7") == 0
    assert _before() == (0, 0)
    assert _before(more=["--temperature", "0.7"]) == (0, 1)
    named = ["--variant", "brief", "max-tokens=100", "--variant", "long", "max-tokens=200"]
    assert _usual(*named, models=("strong",)) == 0
    named[1], named[4] = "a", "b"
    assert _before(models=("strong",), more=named) == (0, 1)


def _file(name, first, last):
    """Tasks whose IDs start at t0 in every file, with the questions ``first`` to ``last``."""
    rows = [
        {"id": f"t{i}", "category": "geo", "prompt": f"Question {n}?", "expected_answer": "Paris"}
        for i, n in enumerate(range(first, last))
    ]
    Path(name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return name


@pytest.mark.parametrize("tasks", [60, 200])
@pytest.mark.parametrize("shared", [0, 1, 5])
def test_every_known_task_is_mentioned_and_a_test_on_new_ones_is_a_first_test(capsys, tasks, shared):
    """The IDs are the same in all files, and don't count. The verdict stays, whatever was known."""
    assert _usual(tasks=_file("earlier.jsonl", tasks - shared, tasks - shared + TASKS)) == 0
    new = _file("new.jsonl", 0, tasks)
    assert _plan_of_a_new_test(tasks=new)["known_tasks"] == shared
    capsys.readouterr()
    assert _pick("--yes", "--tasks", new, "--output", "verdict.md") == 0
    out, err = capsys.readouterr()
    assert (f"already asked {shared} of these {tasks} tasks" in err) == (shared > 0), "the plan says it before the first request"
    page = Path("verdict.md").read_text(encoding="utf-8")
    assert ("In a first test, all looks together share one error rate" in page) == (shared > 0)
    assert "ll looks together share one error rate of 0.05" in page
    assert "strong solved more of these tasks: " in out
    assert ("already asked" in out) == (shared > 0)
    assert ("That is more than luck would explain." in out) == (shared == 0)
    if shared:
        assert f"already asked {shared} of these {tasks} tasks in 1 usual comparison." in out
        assert "A task that is shared by accident does no harm." in out
    assert _verdict() == 0
    assert ("already asked" in capsys.readouterr().out) == (shared > 0)


def test_a_few_known_questions_from_each_of_several_tests_add_up():
    for start in (-58, 58):  # each shares 2 of the 60 questions, and not the same ones
        assert _usual(tasks=_file("other.jsonl", start, start + TASKS)) == 0
    looks = _plan_of_a_new_test()
    assert (looks["known_tasks"], looks["earlier_comparisons"]) == (4, 2)


def test_tasks_that_a_stopped_test_never_asked_are_not_known(monkeypatch):
    monkeypatch.setattr(Fake, "on_ask", staticmethod(_stop_after(5)))
    assert _pick("--yes") == 130
    known = _plan_of_a_new_test()["known_tasks"]
    assert 0 < known < 20
    shutil.rmtree(Path("experiments", "look_tests"))
    assert _plan_of_a_new_test()["known_tasks"] == known, "the same without the file of the test"


@pytest.mark.parametrize("damage", ["deleted", "damaged"])
def test_a_run_that_is_gone_or_damaged_hides_no_task(monkeypatch, damage):
    """Its answers could be read before. Which ones it had can't be told, so all tasks of the test count."""
    monkeypatch.setattr(Fake, "on_ask", staticmethod(_stop_after(45)))
    assert _pick("--yes", models=("strong", "twin")) == 130
    assert _plan_of_a_new_test(models=("strong", "twin"))["known_tasks"] == 25, "20 at the first look, and 5 more of one model"
    run = Path("experiments", _runs()[0])
    if damage == "deleted":
        shutil.rmtree(run)
    else:
        (run / "evaluation.json").write_text("{", encoding="utf-8")
    looks = _plan_of_a_new_test(models=("strong", "twin"))
    assert (looks["known_tasks"], looks["earlier_tests"]) == (TASKS, 1)


def test_questions_with_something_like_a_key_are_known_and_the_key_is_stored_nowhere(capsys, monkeypatch):
    rows = [{"id": f"t{i}", "category": "geo", "prompt": f"Question {i}? api_key=sk-abcdefghijklmnopqrstuvwx{i:04}", "expected_answer": "Paris"}
            for i in range(TASKS)]
    Path("tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(Fake, "on_ask", staticmethod(_stop_after(45)))
    models = ("strong", "twin")
    assert _pick("--yes", models=models) == 130
    monkeypatch.setattr(Fake, "on_ask", staticmethod(lambda count: None))
    assert _pick("--yes", models=models) == 0
    assert _usual(models=models) == 0
    looks = _plan_of_a_new_test(models=models)
    assert (looks["known_tasks"], looks["earlier_tests"], looks["earlier_comparisons"]) == (TASKS, 1, 1)
    assert _pick("--yes", "--fresh", "--output", "verdict.html", models=models) == 0
    shown = "".join(capsys.readouterr())
    assert f"all of these {TASKS} tasks" in shown and "sk-abcdef" not in shown
    files = [path for path in Path().rglob("*") if path.is_file() and path.name != "tasks.jsonl"]
    assert len(files) > 10
    assert not [path for path in files if b"sk-abcdef" in path.read_bytes()]


def test_a_known_question_counts_for_every_task_that_has_it():
    assert _usual(tasks=_file("once.jsonl", 0, 50)) == 0
    row = {"category": "geo", "prompt": "Question 0?", "expected_answer": "Paris"}
    new = [{"id": f"t{i}", **row, **({} if i < 3 else {"prompt": f"New {i}?"})} for i in range(TASKS)]
    Path("again.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new), encoding="utf-8")
    assert _plan_of_a_new_test(tasks="again.jsonl")["known_tasks"] == 3


def test_the_runs_still_count_when_the_file_of_the_test_is_deleted(capsys, monkeypatch):
    assert _pick("--yes") == 0
    shutil.rmtree(Path("experiments", "look_tests"))
    assert _before() == (1, 0)
    capsys.readouterr()
    assert _pick("--yes") == 0, "the same command starts a new test, and says so"
    assert "in 1 test with early looks" in capsys.readouterr().out
    assert _before() == (2, 0), "one by its runs, one by both"
    # Stopped in its first model's part, and only that model's run is left.
    monkeypatch.setattr(Fake, "on_ask", staticmethod(_stop_after(len(Fake.asked) + 5)))
    assert _pick("--yes", "--fresh") == 130
    shutil.rmtree(Path("experiments", "look_tests"))
    assert _before() == (3, 0)
    assert _before(models=("strong", "half")) == (0, 0), "its run says which two models the test was about"


def test_only_questions_that_both_models_answered_are_known(monkeypatch):
    half = TASKS // 2
    assert _usual(tasks=_file("first.jsonl", 0, half), models=("strong", "half")) == 0
    assert _usual(tasks=_file("second.jsonl", half, TASKS), models=("weak", "half")) == 0
    assert _before() == (0, 0), "each was asked the other half"
    monkeypatch.setattr(Fake, "fails", {("weak", f"t{i}") for i in range(1, half)})
    _usual(tasks="first.jsonl", models=("weak", "half"))
    assert _plan_of_a_new_test()["known_tasks"] == 1, "a request that failed gave no answer"
    monkeypatch.setattr(Fake, "fails", set())
    assert _usual("--fresh", tasks="first.jsonl", models=("weak", "half")) == 0
    assert _before() == (0, 1), "strong has answered these only once"
    assert _plan_of_a_new_test()["known_tasks"] == half


def test_marks_of_another_judge_are_no_second_test(_checklists):
    judge = ["--judge-model", "fake=judge"]
    assert _usual(*judge) == 0
    for record in ExperimentManager("experiments").list_runs():
        assert main(["runs", "resume", record.run_id, "--judge-model", "fake=judge-strict"]) == 0
    assert _before(more=judge) == (0, 1)


@pytest.mark.parametrize("name", ["config.json", "evaluation.json"])
@pytest.mark.parametrize("content", [b"{", b"\xff\xfe{"], ids=["cut off", "not text"])
def test_a_run_that_cant_be_read_doesnt_stop_a_new_test(name, content):
    assert _usual() == 0
    Path("experiments", ExperimentManager("experiments").list_runs()[0].run_id, name).write_bytes(content)
    assert _before() == (0, 0)
    assert _pick("--yes") == 0


def test_answers_of_other_runs_and_of_the_cache_are_not_used(capsys):
    """Their results may be known, and then the order could be drawn until it gives the winner wanted."""
    assert main(["pick", "--tasks", "tasks.jsonl", "--provider", "fake", "--models", *MODELS, "--gap", "0.2", "--yes"]) == 0
    Fake.asked.clear()
    assert _pick("--yes") == 0
    assert len(Fake.asked) == 40


def test_a_usual_comparison_doesnt_use_the_answers_of_a_test_with_looks(capsys):
    assert _pick("--yes", models=("strong", "twin")) == 0
    Fake.asked.clear()
    plain = ["pick", "--tasks", "tasks.jsonl", "--provider", "fake", "--models", "strong", "twin", "--gap", "0.2", "--yes"]
    assert main(plain) == 0
    assert len(Fake.asked) == 120
    assert "early looks" in capsys.readouterr().err


def _stop_after(count):
    def on_ask(asked):
        if asked == count:
            interrupt.active_event().set()
    return on_ask


@pytest.mark.parametrize("stop", [5, 20, 33, 45, 70])
def test_a_test_that_was_stopped_goes_on_and_ends_like_one_that_was_not(capsys, monkeypatch, stop):
    """Whenever Ctrl+C comes, no look is taken in between, no answer is paid for twice, and the result is the same."""
    monkeypatch.setattr(Fake, "on_ask", staticmethod(_stop_after(stop)))
    models = ("strong", "twin")
    assert _pick("--yes", models=models) == 130
    shown = capsys.readouterr()
    assert "use the same command." in shown.err and "tied" not in shown.out
    (test,) = _stored_tests(ExperimentManager("experiments"))
    assert test.state == STOPPED and test.looks_taken == (stop > 40)
    asked = list(Fake.asked)
    if test.runs[1]:
        assert _verdict() == 0
        assert "isn't finished yet" in capsys.readouterr().out
    assert _pick("--yes", models=models) == 0
    shown = capsys.readouterr()
    assert "Going on with a test that was stopped" in shown.err
    assert "look 2 of 3 settled it" in shown.out
    assert len(Fake.asked) == 80 and len(set(Fake.asked)) == 80 and Fake.asked[: len(asked)] == asked
    assert len(_stored_tests(ExperimentManager("experiments"))) == 1


def test_the_cost_limit_stops_between_looks_and_counts_on(capsys):
    """One answer costs 0.12, and one more has to fit at its longest."""
    models = ("strong", "twin")
    assert _pick("--yes", "--max-cost", "5", "--max-tokens", "10", models=models) == 1
    shown = capsys.readouterr()
    asked = len(Fake.asked)
    assert 20 < asked < 45 and "isn't finished yet" in shown.out + shown.err or "No verdict" in shown.err
    (test,) = _stored_tests(ExperimentManager("experiments"))
    assert test.state == STOPPED and test.spent == pytest.approx(asked * 0.12)
    assert _pick("--yes", "--max-cost", "5", "--max-tokens", "10", models=models) != 0, "the first part counts too"
    assert len(Fake.asked) <= asked + 1
    capsys.readouterr()
    assert _pick("--yes", "--max-cost", "50", "--max-tokens", "10", models=models) == 0
    assert "look 2 of 3 settled it" in capsys.readouterr().out
    assert len(set(Fake.asked)) == 80
    assert _stored_tests(ExperimentManager("experiments"))[0].spent == pytest.approx(80 * 0.12)


def test_a_test_that_never_said_how_it_ended_needs_go_on(capsys, monkeypatch):
    note = {}

    def keep(count):
        if count == 25:
            path, = Path("experiments", "look_tests").glob("*.json")
            note["path"], note["text"] = path, path.read_text(encoding="utf-8")
            interrupt.active_event().set()

    monkeypatch.setattr(Fake, "on_ask", staticmethod(keep))
    assert _pick("--yes") == 130
    note["path"].write_text(note["text"], encoding="utf-8")  # as it was while the test ran
    capsys.readouterr()
    asked = len(Fake.asked)
    assert _pick("--yes") == 2
    shown = capsys.readouterr().err
    assert "may still be running in another window" in shown and "--go-on" in shown and "--fresh" in shown
    assert len(Fake.asked) == asked
    assert _pick("--yes", "--go-on") == 0
    assert "strong solved more" in capsys.readouterr().out
    assert len(set(Fake.asked)) == 40


def test_failed_requests_are_asked_again_with_the_next_part(capsys):
    models = ("strong", "twin")
    Fake.fails = {("strong", f"t{i}") for i in range(TASKS)}
    assert _pick("--yes", models=models) == 1
    assert "answered none of these tasks" in capsys.readouterr().err
    Fake.fails = {("twin", f"t{i}") for i in range(0, TASKS, 15)}
    assert _pick("--yes", models=models) in (0, 1)
    capsys.readouterr()
    Fake.fails = set()
    assert _pick("--yes", models=models) == 0
    assert "are tied on these tasks" in capsys.readouterr().out


def test_an_open_result_because_of_gaps_can_be_finished_with_runs_resume(capsys):
    Fake.fails = {("strong", f"t{i}") for i in range(0, TASKS, 4)}
    assert _pick("--yes", models=("strong", "twin")) == 1
    shown = capsys.readouterr()
    assert "Not settled" in shown.out and "could change the result" in shown.out
    assert "Look 3 of 3: not settled, but results that are still missing could change that." in shown.err
    Fake.fails = set()
    first = _runs()[0]
    asked = len(Fake.asked)
    assert main(["runs", "resume", first]) == 0
    assert "Still to ask: 15 request(s) to fake/strong." in capsys.readouterr().err
    assert len(Fake.asked) == asked + 15
    assert _record(first).lineage["looks"]["tasks"] == TASKS
    capsys.readouterr()
    assert _verdict() == 0
    assert "are tied on these tasks" in capsys.readouterr().out


def test_with_repetitions_a_look_waits_for_all_of_them(capsys, monkeypatch):
    monkeypatch.setattr(Fake, "on_ask", staticmethod(_stop_after(95)))
    assert _pick("--yes", "--repetitions", "3") == 130
    (test,) = _stored_tests(ExperimentManager("experiments"))
    assert test.looks_taken == 0 and test.runs[1] and test.runs[1].startswith("grp_")
    capsys.readouterr()
    assert _verdict() == 0
    assert "The first of its 3 planned looks hasn't come yet." in capsys.readouterr().out
    assert _pick("--yes", "--repetitions", "3") == 0
    assert "strong solved more of these tasks: 20 of 20" in capsys.readouterr().out
    assert len(Fake.asked) == 120


def test_a_computer_that_goes_off_loses_no_answer(capsys):
    """The program ends in the middle of a part, without a word. Nothing is asked twice after that."""
    script = f"""
import os, sys
sys.path[:0] = {[str(Path(__file__).parent), str(Path(interrupt.__file__).parents[1])]!r}
import test_pick_looks as t
t.PROVIDER_REGISTRY["fake"] = t.Fake
def on_ask(count):
    print("ASKED", *t.Fake.asked[-1], flush=True)
    if count == 50:
        os._exit(1)
t.Fake.on_ask = staticmethod(on_ask)
t._pick("--yes", models=("strong", "twin"))
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    before = [tuple(line.split()[1:]) for line in done.stdout.splitlines() if line.startswith("ASKED")]
    assert done.returncode == 1 and len(before) == 50, done.stderr
    assert _pick("--yes", models=("strong", "twin")) == 2
    assert "--go-on" in capsys.readouterr().err
    # Its last answers are only in the test's own folder. They can be read there, so all tasks of the test count.
    assert _pick("--dry-run", "--fresh", models=("strong", "twin")) == 0
    assert f"asked all of these {TASKS} tasks in 1 test with early looks" in capsys.readouterr().out
    assert _pick("--yes", "--go-on", "--max-cost", "100", models=("strong", "twin")) == 0
    shown = capsys.readouterr()
    assert "isn't counted in the cost limit" in shown.err and "look 2 of 3 settled it" in shown.out
    # The request that was on its way has no answer, so it is the only one that is sent again.
    assert sorted(before[:-1] + Fake.asked) == sorted(set(before + Fake.asked)) and len(Fake.asked) == 31
    assert not list(Path("experiments", "look_tests").glob("*-answers"))


# ---------------------------------------------------------------------------
# Folders from other people
# ---------------------------------------------------------------------------


def _link(path: Path, target: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.symlink_to(target.absolute(), target_is_directory=True)
    except OSError:
        pytest.skip("this system doesn't let us make links")


def test_a_folder_of_tests_that_is_a_link_is_refused(capsys):
    elsewhere = Path("elsewhere")
    elsewhere.mkdir()
    _link(Path("experiments", "look_tests"), elsewhere)
    assert _pick("--yes") == 2
    assert "is a link to another place" in capsys.readouterr().err
    assert Fake.asked == [] and list(elsewhere.iterdir()) == []


def test_the_folder_for_answers_is_not_followed_out_either(capsys, monkeypatch):
    monkeypatch.setattr(Fake, "on_ask", staticmethod(_stop_after(5)))
    assert _pick("--yes") == 130
    folder = next(Path("experiments", "look_tests").glob("*-answers"))
    elsewhere = Path("elsewhere")
    shutil.move(str(folder), str(elsewhere))
    before = sorted(path.name for path in elsewhere.rglob("*"))
    _link(folder, elsewhere)
    asked = len(Fake.asked)
    assert _pick("--yes") == 2
    assert "is a link to another place" in capsys.readouterr().err
    assert len(Fake.asked) == asked and sorted(path.name for path in elsewhere.rglob("*")) == before


def test_a_test_with_a_path_as_its_name_is_not_read(capsys):
    """Its name is part of what is written, and of the folder that is deleted at the end."""
    assert _pick("--yes") == 0
    (path,) = Path("experiments", "look_tests").glob("*.json")
    keep = Path("experiments", "keep-answers")
    keep.mkdir()
    data = json.loads(path.read_text(encoding="utf-8"))
    data["state"], data["test"]["test_id"] = STOPPED, "../keep"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert _pick("--yes") == 0
    assert keep.is_dir() and not Path("experiments", "keep.json").exists()


# ---------------------------------------------------------------------------
# With a judge
# ---------------------------------------------------------------------------


@pytest.fixture
def _checklists():
    rows = [
        {"id": f"t{i}", "category": "geo", "prompt": f"Question {i}?", "metadata": {"checklist": [{"id": "1", "text": "Names Paris"}]}}
        for i in range(TASKS)
    ]
    Path("tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _judged(*options, judge="judge", **more):
    return _pick("--judge-model", f"fake={judge}", *options, **more)


def _judge_calls():
    return [task for model, task in Fake.asked if model.startswith("judge")]


@pytest.mark.usefixtures("_checklists")
def test_a_judge_marks_every_answer_once_also_when_its_replies_are_deleted(capsys, monkeypatch):
    """A second opinion on an answer that a look has counted would change what that look saw."""
    monkeypatch.setattr(Fake, "on_ask", staticmethod(_stop_after(130)))
    models = ("strong", "twin")
    assert _judged("--yes", models=models) == 130
    before = len(_judge_calls())
    assert before > 40
    shutil.rmtree(".openbench_judge_cache")
    assert _judged("--yes", models=models) == 0
    assert "are tied on these tasks" in capsys.readouterr().out
    assert len(_judge_calls()) == 80
    for run_id in _runs():
        details = ExperimentManager("experiments").load_evaluation(run_id).aggregate_results["checklist_solved"].details
        assert details["judge_calls"] == 40 and details["judge_prompt_tokens"] == 4000


@pytest.mark.usefixtures("_checklists")
def test_a_test_goes_on_only_under_the_instructions_that_its_judge_had(capsys, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr("openbench.metrics.checklist_judge.NO_QUOTE_LABEL", "(older words)")
        patch.setattr(Fake, "on_ask", staticmethod(_stop_after(130)))
        assert _judged("--yes", models=("strong", "twin")) == 130
    asked = list(Fake.asked)
    capsys.readouterr()
    assert _judged("--yes", models=("strong", "twin")) != 0
    assert "The instructions for the judge of 'checklist_solved' have changed" in "".join(capsys.readouterr())
    assert Fake.asked == asked
    assert _judged("--yes", "--fresh", models=("strong", "twin")) == 0


@pytest.mark.usefixtures("_checklists")
def test_a_judge_that_never_answers_stops_the_test_and_the_answers_are_kept(capsys):
    Fake.fails = {("judge", f"t{i}") for i in range(TASKS)}
    assert _judged("--yes") == 1
    err = capsys.readouterr().err
    assert "Stopped at fake/strong: the judge wasn't asked any further, because its first 8 requests failed." in err
    assert "First error: not reachable." in err
    assert len([a for a in Fake.asked if a[0] == "strong"]) == 20 and "weak" not in dict(Fake.asked)
    Fake.fails = set()
    assert _judged("--yes") == 0
    assert "strong solved more of these tasks: 20 of 20" in capsys.readouterr().out
    assert len([a for a in Fake.asked if a[0] == "strong"]) == 20


@pytest.mark.usefixtures("_checklists")
def test_a_resume_counts_only_the_judge_calls_that_it_makes(capsys):
    """Marks that a test with early looks has are kept, so they cost nothing, also without the judge's cache."""
    Fake.fails = {("strong", f"t{i}") for i in range(0, TASKS, 4)} | {("judge", f"t{i}") for i in range(1, TASKS, 20)}
    assert _judged("--yes", models=("strong", "twin")) in (0, 1)
    Fake.fails = set()
    for folder in Path.cwd().rglob("cache_entries.jsonl"):
        folder.unlink()
    capsys.readouterr()
    before = len(Fake.asked)
    assert main(["runs", "resume", _runs()[0]]) == 0
    sent = [model for model, _ in Fake.asked[before:]]
    first = capsys.readouterr().err.splitlines()[0]
    assert (sent.count("strong"), sent.count("judge")) == (15, 18)
    assert first.startswith("Still to ask: 15 request(s) to fake/strong, and up to 18 judge call(s).")


@pytest.mark.usefixtures("_checklists")
def test_missing_marks_leave_a_look_open_until_they_are_there(capsys, monkeypatch):
    # The first comparison can stop after one look, before a random order hits a failure.
    monkeypatch.setattr("openbench.pick_looks.secrets", SimpleNamespace(randbits=lambda bits: 1))
    Fake.fails = {("judge", f"t{i}") for i in range(0, TASKS, 5)}
    assert _judged("--yes") == 0
    (run,) = _stored_tests(ExperimentManager("experiments"))
    assert any(("judge", task) in Fake.fails for task in run.test.tasks_at(1))
    shown = capsys.readouterr().out
    assert "strong solved more" in shown and "That can't change the result." in shown
    assert _judged("--yes", "--fresh", models=("strong", "twin")) == 0
    shown = capsys.readouterr().out
    assert "Not settled" in shown and "could change the result" in shown
    Fake.fails = set()
    for run_id in _runs():
        assert main(["runs", "resume", run_id, "--missing-marks"]) == 0
    capsys.readouterr()
    assert _verdict("--metric", "checklist_solved") == 0
    assert "are tied on these tasks" in capsys.readouterr().out


@pytest.mark.usefixtures("_checklists")
def test_marks_of_another_judge_follow_the_same_looks(capsys):
    assert _judged("--yes") == 0
    new = []
    for run_id in _runs():
        known = {r.run_id for r in ExperimentManager("experiments").list_runs()}
        assert main(["runs", "resume", run_id, "--judge-model", "fake=judge-strict"]) == 0
        new += [r.run_id for r in ExperimentManager("experiments").list_runs() if r.run_id not in known]
    capsys.readouterr()
    assert _verdict("--metric", "checklist_solved", runs=new) == 0
    shown = capsys.readouterr().out
    assert "Not settled with the marks of this judge." in shown and "can't go on with those of another" in shown
    assert main(["runs", "show", new[0]]) == 0
    assert "Another judge marked it later." in capsys.readouterr().out


# ---------------------------------------------------------------------------
# What else reads these runs
# ---------------------------------------------------------------------------


def test_a_later_verdict_uses_the_looks_and_only_with_the_same_plan(capsys):
    assert _pick("--yes") == 0
    capsys.readouterr()
    assert _verdict() == 0
    shown = capsys.readouterr().out
    assert "The test stopped early, as planned: look 1 of 3 settled it" in shown
    assert "The planned looks" in shown and "p-value" in shown
    for options, name in ((("--alpha", "0.01"), "error rate 0.05"), ((), "gap 0.2")):
        assert _verdict(*options, gap="0.2" if options else "0.1") == 1
        assert f"planned with the {name}" in capsys.readouterr().err
    assert _verdict("--format", "json") == 0
    looks = json.loads(capsys.readouterr().out)["looks"]
    assert (looks["looks_taken"], looks["tasks_asked"], looks["tasks_not_asked"], looks["stopped_early"]) == (1, 20, 40, True)


def test_runs_of_two_tests_or_a_plain_run_cannot_be_mixed(capsys):
    assert _pick("--yes") == 0
    first = _runs()
    assert _pick("--yes", "--fresh") == 0
    second = _runs()
    main(["run", "--dataset", "tasks.jsonl", "--provider", "fake", "--model", "weak", "--metrics", "accuracy"])
    plain = next(r.run_id for r in ExperimentManager("experiments").list_runs() if r.run_id not in first + second)
    capsys.readouterr()
    for runs in ([first[0], second[1]], [first[0], plain], [*first, plain]):
        assert _verdict(runs=runs) == 1
        assert "only be compared with those of the one other model in the same test" in capsys.readouterr().err


def test_every_other_comparison_refuses_these_runs(capsys):
    assert _pick("--yes") == 0
    runs = _runs()
    capsys.readouterr()
    files = [f"experiments/{run}/evaluation.json" for run in runs]
    for which in (["--runs", *runs], ["--results", *files]):
        assert main(["analyze", *which]) != 0
        assert "planned early looks" in capsys.readouterr().err
    assert main(["rank", "--runs", *runs, "--metric", "accuracy"]) != 0
    assert "planned early looks" in capsys.readouterr().err
    assert main(["review", "create", "--runs", *runs, "--output", "review"]) != 0
    assert "planned early looks" in capsys.readouterr().err
    assert main(["plan", "--pilot-runs", *runs, "--metric", "accuracy"]) != 0
    assert "too few tasks" in capsys.readouterr().err


def test_every_page_about_a_run_says_that_it_isnt_a_full_one(capsys):
    assert _pick("--yes") == 0
    runs = _runs()
    capsys.readouterr()
    assert main(["runs", "show", runs[0]]) == 0
    assert "This isn't a full run. It is one half of a test with 3 planned looks, and 20 of its 60 tasks were asked." in (
        capsys.readouterr().out
    )
    assert main(["runs", "list"]) == 0
    shown = capsys.readouterr().out
    assert "20/20 of 60" in shown and "planned early looks" in shown
    for form in ("markdown", "json", "html"):
        assert main(["runs", "compare", *runs, "--format", form]) == 0
        assert "planned early looks" in capsys.readouterr().out
    assert main(["results-page", "--runs", *runs, "--output", "page"]) == 0
    text = " ".join(path.read_text(encoding="utf-8") for path in Path("page").rglob("*.html"))
    assert "planned early looks" in text


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_the_dashboard_says_it_too(lang):
    from openbench.dashboard_messages import MESSAGES
    from openbench.serve import Dashboard

    assert _pick("--yes") == 0
    first, second = _runs()
    dashboard = Dashboard("experiments")
    planned = MESSAGES[lang]["items_of_planned"].format(items="20/20", planned=60)
    assert planned in dashboard.index(lang=lang) and planned in dashboard.run(first, lang=lang)
    assert MESSAGES[lang]["early_looks"] in dashboard.compare(first, second, lang=lang)


def test_blind_marks_and_a_pairwise_judge_warn(capsys):
    assert _pick("--yes") == 0
    runs = _runs()
    capsys.readouterr()
    assert main(["preferences", "create", "--runs", *runs, "--output", "blind.jsonl", "--key-output", "key.json"]) == 0
    assert "planned early looks" in capsys.readouterr().err
    assert main(["judge", "--runs", *runs, "--judge-provider", "mock", "--judge-model", "mock", "--format", "json"]) == 0
    assert "planned_early_looks" in capsys.readouterr().out


def test_a_plan_that_was_changed_afterwards_is_found(capsys):
    assert _pick("--yes") == 0
    path = Path("experiments", _runs()[0], "config.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    config["lineage"]["looks"]["gap"] = 0.3
    path.write_text(json.dumps(config), encoding="utf-8")
    assert main(["runs", "verify", _runs()[0]]) == 1
    capsys.readouterr()
    assert _verdict() == 1
    assert "don't have the same plan" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# From Python
# ---------------------------------------------------------------------------


def _plan(manager, models=MODELS, **options):
    def picked(name):
        provider = Fake(name, generation_config=GenerationConfig(temperature=0.0, max_tokens=50))
        return PickModel(provider, PricingConfig(1.0, 2.0))

    return plan_with_looks(
        DatasetLoader.load("tasks.jsonl"), [picked(name) for name in models], EvaluationConfig(metric_names=["accuracy"]),
        metric="accuracy", looks=3, manager=manager, gap=0.2, execution=ExecutionConfig(concurrency=1), **options,
    )


def test_a_test_started_elsewhere_after_the_plan_is_not_run_twice():
    manager = ExperimentManager("experiments")
    first, second = _plan(manager), _plan(manager)
    run_pick(first, manager)
    asked = len(Fake.asked)
    with pytest.raises(ConfigurationError, match="another window"):
        run_pick(second, manager)
    assert len(Fake.asked) == asked


def test_open_tests_have_their_own_error():
    manager = ExperimentManager("experiments")
    plan = _plan(manager)
    plan.looks.store(manager)
    with pytest.raises(LookTestStillOpenError):
        _plan(manager)
    assert _plan(manager, go_on=True).looks.test == plan.looks.test


def test_two_orders_of_the_models_are_the_same_pair_but_not_the_same_test():
    manager = ExperimentManager("experiments")
    run_pick(_plan(manager), manager)
    other = _plan(manager, models=MODELS[::-1])
    assert not other.looks.stored and other.looks.test.earlier_tests == 1


def test_the_newest_test_is_the_newest_also_if_the_clock_is_set_back(monkeypatch):
    from datetime import datetime, timezone

    import openbench.pick_looks as module

    class Back(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2020, 1, 1, tzinfo=timezone.utc)

    manager = ExperimentManager("experiments")
    run_pick(_plan(manager), manager)
    monkeypatch.setattr(module, "datetime", Back)
    plan = _plan(manager, fresh=True)
    run_pick(plan, manager)
    assert _stored_tests(manager)[-1].test == plan.looks.test == _plan(manager).looks.test


def test_a_fixed_seed_fixes_the_order():
    manager = ExperimentManager("experiments")
    assert _plan(manager, order_seed=4).looks.test.order == _plan(manager, order_seed=4).looks.test.order
    assert _plan(manager).looks.test.order != _plan(manager).looks.test.order


def test_the_report_from_python_is_the_same_as_that_of_the_run():
    from openbench.paired import ComparisonArm

    manager = ExperimentManager("experiments")
    result = run_pick(_plan(manager), manager)
    arms = [ComparisonArm.from_experiments(manager, run.identifier) for run in result.runs]
    again = verdict_report(arms, manager, gap=0.2, metric="accuracy")
    assert again["sentences"] == result.report["sentences"]
