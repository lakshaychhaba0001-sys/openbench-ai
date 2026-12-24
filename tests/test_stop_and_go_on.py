"""Ctrl+C during a run, and going on afterwards without paying twice (v0.6.0).

The models are fake ones from the provider registry. They press Ctrl+C themselves, by sending the
signal to the test's own process, and count what they are asked. Nothing uses the network.
"""

from __future__ import annotations

import json
import math
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from openbench import interrupt, suite
from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.evaluator import ResponseItem
from openbench.experiments import ExperimentManager
from openbench.interrupt import finish_on_ctrl_c, stop_requested
from openbench.spend_guard import SpendGuard
from openbench.suite import open_suite, plan_suite, stopped_suite

TASKS = 12
PRICE = {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 1.0}  # 0.1 USD for each request


def press_ctrl_c() -> None:
    if hasattr(signal, "pthread_kill"):  # as from the keyboard: it wakes the main thread
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    else:
        signal.raise_signal(signal.SIGINT)


class Shop:
    """What the fake models were asked, and when somebody presses Ctrl+C."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.press_at: dict[int, int] = {}  # number of the request -> how often
        self.prompt_tokens = 50
        self.hold = False
        self.lock = threading.Lock()

    def request(self, name: str) -> None:
        with self.lock:
            self.asked.append(name)
            number = len(self.asked)
        times = self.press_at.get(number, 0)
        if times and interrupt.active_event() is not None:
            self.hold = True
        for press in range(times):
            if press:
                self.hold = False  # the second one ends this call
            press_ctrl_c()
        # A busy machine could answer any number of requests before the main thread looks. So this one
        # and the later ones wait until it has.
        until = time.monotonic() + 30
        while self.hold and not stop_requested() and time.monotonic() < until:
            time.sleep(0.005)
        self.hold = False

    def count(self) -> dict[str, int]:
        found = {name: self.asked.count(name) for name in dict.fromkeys(self.asked)}
        self.asked.clear()
        self.press_at.clear()
        return found


@pytest.fixture
def shop(monkeypatch, tmp_path) -> Shop:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("openbench.execution.time.sleep", lambda seconds: None)
    shop = Shop()

    class Model(BaseModelAdapter):
        provider_name = "shop"

        def generate_one(self, record) -> ResponseItem:
            shop.request(self.model_name)
            usage = {"prompt_tokens": shop.prompt_tokens, "completion_tokens": 50, "total_tokens": shop.prompt_tokens + 50}
            if self.model_name == "judge":
                return ResponseItem(record.id, "1 | YES | right", 1.0, token_usage=usage)
            return ResponseItem(record.id, f"right, says {self.model_name}", 1.0, token_usage=usage)

    monkeypatch.setitem(PROVIDER_REGISTRY, "shop", Model)
    lines = [
        json.dumps({"id": f"t{i:02d}", "category": "math", "prompt": f"This is task {i}",
                    "expected_answer": "right", "metadata": {"checklist": [{"id": "p1", "text": "It is right", "marks": 1}]}})
        for i in range(TASKS)
    ]
    Path("tasks.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path("prices.json").write_text(json.dumps({name: PRICE for name in ("a", "b", "judge")}), encoding="utf-8")
    return shop


def suite_file(**changes) -> str:
    data = {
        "suite_version": 1, "name": "slow", "tasks": "tasks.jsonl", "gap": 0.2, "baseline": "now",
        "models": [{"id": "now", "provider": "shop", "model": "a"}, {"id": "new", "provider": "shop", "model": "b"}],
        "judge": {"provider": "shop", "model": "judge", "cache_dir": "judged"}, "pricing_file": "prices.json", **changes,
    }
    Path("s.json").write_text(json.dumps({k: v for k, v in data.items() if v is not None}), encoding="utf-8")
    return "s.json"


def run_suite(capsys, *options: str) -> tuple[int, str]:
    code = main(["suite", "run", "s.json", *options])
    return code, capsys.readouterr().err


# --- the suite --------------------------------------------------------------------------------


def test_a_stopped_suite_run_goes_on_and_asks_only_for_the_rest(shop, capsys):
    suite_file()
    shop.press_at = {2 * TASKS + 7: 1}  # the seventh request of the second model
    code, err = run_suite(capsys)
    assert code == interrupt.EXIT_CODE == 130
    assert "Stopped. What is stored: now (12 of 12 answered), new (7 of 12 answered, 0 marked)." in err
    assert "To go on without paying for them again: openbench suite run s.json" in err
    assert "Traceback" not in err and "cost about 3.1 USD." in err
    assert shop.count() == {"a": TASKS, "judge": TASKS, "b": 7}

    code, err = run_suite(capsys)
    assert code == 0 and "19 of its 24 answers are stored" in err and "add --restart" in err
    assert shop.count() == {"b": 5, "judge": TASKS}
    assert "cost about 4.8 USD, 3.1 of it before the stop." in err
    manager = ExperimentManager()
    assert sorted((r.model_name, r.status, r.completed_items) for r in manager.list_runs()) == [
        ("a", "completed", 12), ("b", "completed", 12)
    ]
    assert len({r.lineage["experiment_id"] for r in manager.list_runs()}) == 1

    # It ran to its end, so the next one is a new test of the same models.
    assert run_suite(capsys)[0] == 0
    asked = shop.count()
    assert asked["a"] == asked["b"] == TASKS and len(manager.list_runs()) == 4


def test_a_run_that_is_still_going_is_never_taken_for_a_stopped_one(shop, capsys, monkeypatch):
    """A second start, while the first one is at its second model, must not pay for that model too."""
    path, second = suite_file(), []
    asked = shop.request

    def request(model: str) -> None:
        if model == "b" and not second:
            second.append(None)
            for options in ([], ["--yes"], ["--dry-run"]):
                second.append(main(["suite", "run", path, *options]))
            second.append(main(["suite", "check", path]))
        asked(model)

    monkeypatch.setattr(shop, "request", request)
    code, err = run_suite(capsys)
    assert code == 0 and second[1:] == [2, 2, 2, 2]
    assert "it may still be running in another window, or the computer went off" in err
    assert "If it isn't running any more, finish it with: openbench suite run s.json --go-on" in err
    assert "To ask every model everything again: openbench suite run s.json --restart" in err
    assert "Going on" not in err
    assert shop.count() == {"a": TASKS, "b": TASKS, "judge": 2 * TASKS}
    assert len(ExperimentManager().list_runs()) == 2


@pytest.mark.parametrize("option, asked", [("--go-on", {"b"}), ("--restart", {"a", "b"})])
def test_after_a_power_cut_the_user_says_what_to_do(shop, capsys, monkeypatch, option, asked):
    suite_file()
    with monkeypatch.context() as patch:  # nothing more is written once the power is gone
        patch.setattr("openbench.suite.STOPPED", "open")
        shop.press_at = {2 * TASKS + 4: 1}
        run_suite(capsys)
    shutil.rmtree(next(r for r in ExperimentManager().list_runs() if r.model_name == "b").run_dir)
    shop.count()
    code, err = run_suite(capsys)
    assert code == 2 and "didn't say how it ended" in err and shop.count() == {}
    code, err = run_suite(capsys, option)
    assert code == 0 and {m: n for m, n in shop.count().items() if m != "judge"} == dict.fromkeys(asked, TASKS)
    assert ("Going on" in err) == (option == "--go-on")
    code, err = run_suite(capsys, "--go-on")
    assert code == 2 and "No run of the test 'slow' is waiting to be finished" in err and shop.count() == {}


def test_a_start_in_another_window_during_the_question_stops_this_one(shop, capsys, monkeypatch):
    path, codes = suite_file(), []

    def question(plan, *, yes: bool) -> bool:
        if not codes:
            shop.press_at = {TASKS + 1: 1}
            codes.append(None)
            codes.append(main(["suite", "run", path]))
        return True

    monkeypatch.setattr("openbench.confirm.go_on", question)
    code, err = run_suite(capsys)
    assert (code, codes[1]) == (2, 130) and "was started in another window in the meantime" in err


def test_printed_commands_work_for_a_folder_with_a_space(shop, capsys, monkeypatch):
    path = suite_file()
    folder = Path("my tests")
    folder.mkdir()
    for name in (path, "tasks.jsonl", "prices.json"):
        shutil.copy(name, folder / name)
    path = str(folder / path)

    def commands() -> list[list[str]]:
        said = "".join(capsys.readouterr())
        return [shlex.split(line)[1:] for line in re.findall(r"openbench suite [^\n]*?$", said, re.M)]

    main(["suite", "report", path])
    assert commands() == [["suite", "run", path]]
    shop.press_at = {2 * TASKS + 7: 1}
    assert main(["suite", "run", path]) == 130
    again, = commands()
    assert again == ["suite", "run", path]
    assert main(["suite", "check", path]) == 2
    assert commands() == [again]
    assert main(again) == 0
    page, = commands()
    assert page[:3] == ["suite", "report", path] and main(page) == 0


def test_an_error_during_a_run_leaves_one_to_finish(shop, monkeypatch):
    test, manager = open_suite(suite_file()), ExperimentManager()

    def fails(*args, **options):
        raise OSError("disk full")

    monkeypatch.setattr("openbench.pick.run_pick", fails)
    with pytest.raises(OSError):
        suite.run_suite(test, plan_suite(test), manager)
    assert stopped_suite(test, manager) is None  # it is over, and there is nothing to keep


def test_restart_asks_everything_again(shop, capsys):
    suite_file()
    shop.press_at = {3: 1}
    assert run_suite(capsys)[0] == 130 and shop.count() == {"a": 3}
    code, err = run_suite(capsys, "--restart")
    assert code == 0 and "Going on" not in err
    asked = shop.count()
    assert asked["a"] == asked["b"] == TASKS


def test_repetitions_are_finished_too_even_after_two_stops(shop, capsys):
    suite_file(repetitions=3)
    shop.press_at = {3 * TASKS + TASKS + 5: 1}  # the first model, its marks, and five of the second
    assert run_suite(capsys)[0] == 130 and shop.count() == {"a": 36, "judge": 12, "b": 5}
    shop.press_at = {7 + TASKS + 4: 1}  # the rest of its first repetition, the marks, four of the next one
    code, err = run_suite(capsys)
    assert code == 130 and "new (16 of 36 answered, 12 marked)" in err
    assert shop.count() == {"b": 11, "judge": 12}
    assert run_suite(capsys)[0] == 0 and shop.count() == {"b": 20}
    runs = ExperimentManager().list_runs()
    assert len(runs) == 6 and {r.status for r in runs} == {"completed"}
    assert len({r.repeat_group_id for r in runs}) == 2


def test_a_stop_during_the_marking_keeps_the_marks(shop, capsys):
    suite_file()
    shop.press_at = {TASKS + 4: 1}
    code, err = run_suite(capsys)
    assert code == 130 and "now (12 of 12 answered, 4 marked), new (0 of 12 answered)" in err
    assert shop.count() == {"a": TASKS, "judge": 4}
    assert run_suite(capsys)[0] == 0 and shop.count() == {"judge": 8 + TASKS, "b": TASKS}


def test_the_check_tells_how_to_finish_a_stopped_run(shop, capsys):
    suite_file()
    shop.press_at = {2 * TASKS + 7: 1}
    run_suite(capsys)
    assert main(["suite", "check", "s.json", "--not-settled", "ok"]) == 2
    out = capsys.readouterr().out
    assert "new is missing 5 answers, because the run was stopped" in out
    assert "Finish it with: openbench suite run s.json" in out


def test_a_run_that_was_finished_by_hand_counts_as_finished(shop, capsys):
    suite_file()
    shop.press_at = {2 * TASKS + 7: 1}
    run_suite(capsys)
    unfinished = next(r for r in ExperimentManager().list_runs() if r.status == "partial")
    assert main(["runs", "resume", unfinished.run_id]) == 0
    shop.count()
    assert stopped_suite(open_suite("s.json"), ExperimentManager()) is None
    code, err = run_suite(capsys)
    assert code == 0 and "Going on" not in err and shop.count()["a"] == TASKS


def test_a_changed_test_never_goes_on_with_old_answers(shop, capsys):
    suite_file()
    shop.press_at = {2 * TASKS + 7: 1}
    run_suite(capsys)
    suite_file(max_tokens=300)
    shop.count()
    code, err = run_suite(capsys)
    assert code == 0 and "Going on" not in err and shop.count()["a"] == TASKS


def test_a_run_stopped_by_its_limit_goes_on_with_a_higher_one(shop, capsys):
    suite_file(max_cost=math.ceil(plan_suite(open_suite(suite_file())).total or 0))
    shop.prompt_tokens = 5000  # far more than expected, so the limit is reached on the way
    code, err = run_suite(capsys)
    assert code == 1 and "Stopped by the cost limit" in err
    assert "raise max_cost in s.json, which counts what was used" in err
    before = shop.count()
    suite_file(max_cost=500)
    code, err = run_suite(capsys)
    assert code == 0 and "Going on with the run of" in err
    after = shop.count()
    assert before.get("a", 0) + after.get("a", 0) == TASKS and before.get("b", 0) + after.get("b", 0) == TASKS
    used = float(re.search(r"cost about ([\d.]+) USD of your limit of 500", err)[1])
    assert used == pytest.approx(5.05 * (sum(before.values()) + sum(after.values())))


def test_a_judge_that_is_away_leaves_a_run_to_finish(shop, capsys, monkeypatch):
    """The first model is complete. The judge fails on every answer of the second one."""
    suite_file()
    usual = PROVIDER_REGISTRY["shop"].generate_one

    def away(self, record):
        if self.model_name == "judge" and "says b" in record.prompt:
            raise RuntimeError("the judge is away")
        return usual(self, record)

    monkeypatch.setattr(PROVIDER_REGISTRY["shop"], "generate_one", away)
    code, err = run_suite(capsys)
    assert code == 1 and "To go on without paying for these answers again: openbench suite run s.json" in err
    monkeypatch.setattr(PROVIDER_REGISTRY["shop"], "generate_one", usual)
    shop.count()
    assert run_suite(capsys)[0] == 0 and "a" not in shop.count()


# --- run, pick and runs resume ----------------------------------------------------------------

RUN = ["run", "--dataset", "tasks.jsonl", "--provider", "shop", "--model", "a", "--metrics", "checklist_solved",
       "--judge-model", "shop=judge", "--pricing-file", "prices.json"]
PICK = ["pick", "--tasks", "tasks.jsonl", "--models", "shop=a", "shop=b", "--judge-model", "shop=judge", "--gap", "0.2",
        "--pricing-file", "prices.json"]


@pytest.mark.parametrize("concurrency", ["1", "3"])
def test_run_stores_what_it_has_and_names_the_command(shop, capsys, concurrency):
    if concurrency != "1" and not hasattr(signal, "pthread_kill"):
        pytest.skip("a test can't wake a waiting main thread here")
    shop.press_at = {5: 1}
    assert main([*RUN, "--no-cache", "--concurrency", concurrency]) == 130
    err = capsys.readouterr().err
    (record,) = ExperimentManager().list_runs()
    assert record.status == "partial" and record.completed_items == len(shop.asked) < TASKS
    assert f"Stopped. {record.completed_items} of 12 answers are stored in {record.run_id}." in err
    assert f"To go on without paying for them again: openbench runs resume {record.run_id}" in err
    asked = shop.count()["a"]
    assert main(["runs", "resume", record.run_id]) == 0
    assert shop.count() == {"a": TASKS - asked, "judge": TASKS}


def test_a_second_ctrl_c_doesnt_wait_for_the_answer(shop, capsys):
    shop.press_at = {5: 2}
    assert main([*RUN, "--no-cache"]) == 130
    err = capsys.readouterr().err
    assert "Stopped. 4 of 12 answers are stored" in err
    # Nobody knows whether the fifth is billed, so it is counted at the most it can cost.
    assert "is counted at the most it can be" in err


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill ends a program there instead of pressing Ctrl+C")
def test_the_program_ends_after_a_second_ctrl_c_although_requests_are_open(shop, tmp_path):
    """Two requests at once hang for a minute. The first answers are stored, and nobody waits."""
    program = '''
import os, signal, sys, threading, time
from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.cli import main
from openbench.evaluator import ResponseItem
from openbench.interrupt import stop_requested

numbers, lock = iter(range(100)), threading.Lock()

class Slow(BaseModelAdapter):
    provider_name = "slow"

    def generate_one(self, record):
        with lock:
            number = next(numbers)
        if number < 4:
            return ResponseItem(record.id, "right", 1.0)
        if number == 5:
            time.sleep(0.5)
            os.kill(os.getpid(), signal.SIGINT)  # to the program, as a terminal does
            while not stop_requested():
                time.sleep(0.01)
            os.kill(os.getpid(), signal.SIGINT)
        time.sleep(60)

PROVIDER_REGISTRY["slow"] = Slow
sys.exit(main())
'''
    command = [sys.executable, "-c", program, "run", "--dataset", "tasks.jsonl", "--provider", "slow", "--model", "a",
               "--metrics", "exact_match", "--no-cache", "--concurrency", "2"]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=45)
    assert done.returncode == 130 and "Stopped. 4 of 12 answers are stored" in done.stderr
    assert "Traceback" not in done.stderr


def test_a_run_without_any_answer_can_be_resumed(shop, capsys):
    shop.press_at = {1: 2}
    assert main([*RUN, "--no-cache"]) == 130
    (record,) = ExperimentManager().list_runs()
    assert "0 of 12 answers" in capsys.readouterr().err and record.completed_items == 0
    shop.count()
    assert main(["runs", "resume", record.run_id]) == 0 and shop.count() == {"a": TASKS, "judge": TASKS}


def test_resuming_can_be_stopped_too(shop, capsys):
    for number in (4, 3):
        shop.press_at = {number: 1}
        if number == 4:
            assert main([*RUN, "--no-cache"]) == 130
            (record,) = ExperimentManager().list_runs()
        else:
            assert main(["runs", "resume", record.run_id]) == 130
        shop.count()
    assert "Stopped. 7 of 12 answers are stored" in capsys.readouterr().err


def test_pick_goes_on_with_the_same_command(shop, capsys):
    shop.press_at = {2 * TASKS + 7: 1}
    assert main(PICK) == 130
    err = capsys.readouterr().err
    assert "What is stored: shop/a (12 of 12 answered), shop/b (7 of 12 answered, 0 marked)." in err
    assert err.rstrip().endswith("use the same command.")
    shop.count()
    assert main(PICK) == 0 and shop.count() == {"b": 5, "judge": TASKS}


def test_pick_with_repetitions_names_the_run_to_finish(shop, capsys):
    shop.press_at = {3 * TASKS + TASKS + 5: 1}
    assert main([*PICK, "--repetitions", "3"]) == 130
    group = next(r.repeat_group_id for r in ExperimentManager().list_runs() if r.model_name == "b")
    assert f"openbench runs resume {group}, and then the same command" in capsys.readouterr().err
    shop.count()
    assert main(["runs", "resume", group]) == 0 and shop.count()["b"] == 31
    assert main([*PICK, "--repetitions", "3"]) == 0 and shop.count() == {}


# --- nothing left behind ----------------------------------------------------------------------


def test_no_empty_run_folder_after_an_error_or_a_stop(shop, monkeypatch):
    def fails(self, record):
        raise KeyboardInterrupt

    monkeypatch.setattr(PROVIDER_REGISTRY["shop"], "generate_one", fails)
    Path("sums.jsonl").write_text(
        json.dumps({"id": "t1", "category": "math", "prompt": "1 + 1?", "expected_answer": "2"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(KeyboardInterrupt):  # from Python, Ctrl+C works as it always did
        ExperimentManager().execute_and_record(DatasetLoader.load("sums.jsonl"), PROVIDER_REGISTRY["shop"]("a"))
    assert list(Path("experiments").glob("run_*")) == []


def test_ctrl_c_in_any_other_command_ends_without_python_errors(shop, monkeypatch, capsys):
    def pressed(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("openbench.cli._handle_list_datasets", pressed)
    assert main(["list-datasets"]) == 130
    assert capsys.readouterr().err == "\nStopped.\n"


def test_the_signal_handler_is_put_back(shop):
    before = signal.getsignal(signal.SIGINT)
    with finish_on_ctrl_c() as stop:
        with finish_on_ctrl_c() as inner:
            assert inner is stop
        signal.raise_signal(signal.SIGINT)
        assert stop.requested and stop_requested()
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGINT)
    assert signal.getsignal(signal.SIGINT) is before and not stop_requested()


def test_a_program_with_its_own_handler_keeps_it(shop):
    pressed = []
    usual = signal.signal(signal.SIGINT, lambda number, frame: pressed.append(number))
    try:
        with finish_on_ctrl_c() as stop:
            signal.raise_signal(signal.SIGINT)
        assert pressed == [signal.SIGINT] and not stop.requested
    finally:
        signal.signal(signal.SIGINT, usual)


# --- what a run cost --------------------------------------------------------------------------


def test_a_guard_without_a_limit_only_counts():
    from openbench.performance import PricingConfig

    guard = SpendGuard(None)
    pricing = PricingConfig(1.0, 1.0)
    ticket = guard.reserve(pricing, prompt_tokens=10, max_tokens=10)
    ticket.answered({"prompt_tokens": 1000, "completion_tokens": 9000})  # far past max_tokens
    assert guard.spent == 10.0 and not guard.stopped
    assert guard.cost_line() == "This run cost about 10.0 USD."
    assert guard.cost_line(without=["x", "y"]) == "This run cost about 10.0 USD, without x and y (no price given)."


def test_marks_from_the_cache_are_not_money_spent(shop, capsys):
    suite_file()
    run_suite(capsys)
    main(["suite", "report", "s.json"])
    assert "stored before" not in capsys.readouterr().out
    code, err = run_suite(capsys)  # the same answers, so every mark is in the judge's cache
    assert code == 0 and "cost about 2.4 USD." in err
    main(["suite", "report", "s.json"])
    out = capsys.readouterr().out
    assert "these replies of the judge were stored before, in the folder judged: all of the 12 replies for" in out


def test_a_run_says_what_it_cost(shop, capsys):
    assert main(RUN) == 0
    assert "This run cost about 2.4 USD." in capsys.readouterr().err
    assert main([*RUN, "--max-cost", "50"]) == 0
    assert "This run cost about 0.0 USD of your limit of 50.0 USD." in capsys.readouterr().err
    limit = json.loads((Path(ExperimentManager().list_runs()[0].run_dir) / "performance.json").read_text(encoding="utf-8"))
    assert ("cost_limit" in limit) == (limit.get("cost_limit") is not None)


# --- the other points of the new-user test ----------------------------------------------------


def test_the_file_without_an_action_gets_a_suggestion(shop, capsys):
    suite_file()
    with pytest.raises(SystemExit) as stop:
        main(["suite", "s.json"])
    err = capsys.readouterr().err
    assert stop.value.code == 2 and "run, report or check" in err and "openbench suite run s.json" in err
    with pytest.raises(SystemExit):
        main(["suite", "rum"])
    assert "invalid choice: 'rum'" in capsys.readouterr().err


def test_the_report_never_replaces_the_test(shop, capsys):
    suite_file()
    run_suite(capsys)
    text = Path("s.json").read_text(encoding="utf-8")
    for options in ([], ["--overwrite"]):
        assert main(["suite", "report", "s.json", "--output", "s.json", *options]) != 0
    assert Path("s.json").read_text(encoding="utf-8") == text
    Path("mine.html").write_text("mine", encoding="utf-8")
    assert main(["suite", "report", "s.json", "--output", "mine.html"]) != 0
    assert main(["suite", "report", "s.json", "--output", "report.html"]) == 0
    assert main(["suite", "report", "s.json", "--output", "report.html"]) == 0  # its own page


def test_an_unknown_cost_is_asked_about_only_at_a_terminal(shop, capsys, monkeypatch):
    suite_file(pricing_file=None)
    asked = []
    monkeypatch.setattr("openbench.confirm.go_on", lambda plan, *, yes: asked.append((plan.unknown_costs, yes)) or False)
    assert run_suite(capsys)[0] == 2 and shop.count() == {}
    assert run_suite(capsys, "--yes")[0] == 2
    assert asked[0] == (["shop/a", "shop/b", "shop/judge (judge)"], False) and asked[1][1] is True


def test_openai_without_an_endpoint_is_openai(shop):
    test = open_suite(suite_file(
        models=[{"id": "x", "provider": "openai", "model": "m"},
                {"id": "y", "provider": "openai_compatible", "model": "m2"},
                {"id": "z", "provider": "openai", "model": "m3", "endpoint": "http://localhost:1/v1"}],
        judge={"provider": "openai", "model": "j"}, baseline=None, pricing_file=None,
    ))
    assert [m.endpoint for m in test.models] == ["https://api.openai.com/v1", None, "http://localhost:1/v1"]
    assert test.suite.judge["endpoint"] == "https://api.openai.com/v1"
    assert "openai_compatible/m: the tasks, at https://api.openai.com/v1" in "\n".join(plan_suite(test).lines())


def test_no_key_goes_to_another_service(shop, monkeypatch, capsys):
    """Every model has its own key. OpenAI's usual key is only for OpenAI, or a server on this computer."""
    from openbench.suite import make_provider

    monkeypatch.setenv("OPENAI_API_KEY", "for-openai")
    models = [
        {"id": "o", "provider": "openai", "model": "m"},
        {"id": "own", "provider": "openai_compatible", "model": "m2", "endpoint": "https://two.example/v1",
         "api_key_env": "SECOND_KEY"},
        {"id": "none", "provider": "openai_compatible", "model": "m3", "endpoint": "https://three.example/v1"},
        {"id": "here", "provider": "openai_compatible", "model": "m4", "endpoint": "http://localhost:1234/v1"},
    ]
    judge = {"provider": "openai_compatible", "model": "j", "endpoint": "https://judge.example/v1"}
    named = open_suite(suite_file(models=models, judge={**judge, "api_key_env": "JUDGE_KEY"}, baseline=None, pricing_file=None))
    assert {m.id: getattr(make_provider(named, m), "_api_key_env") for m in named.models} == {  # noqa: B009
        "o": "OPENAI_API_KEY", "own": "SECOND_KEY", "none": None, "here": "OPENAI_API_KEY",
    }
    assert named.suite.judge["api_key_env"] == "JUDGE_KEY"

    def notes(**changes) -> list[str]:
        test = open_suite(suite_file(models=models, baseline=None, pricing_file=None, **changes))
        return [line for line in plan_suite(test).warnings if "gets no API key. If it needs one" in line]

    note, = notes(judge={**judge, "api_key_env": "JUDGE_KEY"})
    assert "three.example" in note and "api_key_env in a test file" in note
    assert ["judge.example" in line for line in notes(judge=judge)] == [False, True]


def test_the_first_lines_name_the_test_and_no_fingerprint(shop, capsys):
    suite_file()
    _, err = run_suite(capsys)
    assert err.startswith("Test: slow\n") and "ingerprint" not in err
