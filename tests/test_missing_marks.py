"""``runs resume --missing-marks``: ask a judge only about the answers without a mark (offline)."""

from __future__ import annotations

import json
import shlex
import shutil
import signal
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from _ctrl_c import main_thread_can_be_woken, press_ctrl_c, wait_until
from openbench import ExperimentManager
from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.evaluator import EvaluationConfig, ResponseItem
from openbench.execution import ExecutionConfig
from openbench.interrupt import stop_requested
from openbench.metrics.checklist_judge import ChecklistMetric
from openbench.missing_marks import answers_without_mark
from openbench.performance import PricingConfig
from openbench.reuse import answer_days
from openbench.shell import command_line
from openbench.spend_guard import SpendGuard

POINTS = [
    {"id": "money", "text": "Says that the money comes back", "marks": 6, "must_pass": True},
    {"id": "time", "text": "Says when", "marks": 4},
]
GOOD, BAD = "the money comes back on Friday", "please wait"


class Fakes:
    """A model and a judge that keep a bill and fail as told. A judge call costs 0.12 at most, and 0.11 really."""

    def __init__(self) -> None:
        self.asked: list[str] = []  # the model's tasks
        self.told: list[tuple[str, str]] = []  # the same, with the model
        self.judged: list[str] = []  # the judge's calls
        self.trouble: dict[str, object] = {}  # by call ID: an exception or a reply
        self.wrong: set[str] = set()  # tasks that model "weak" gets wrong
        self.sent: dict[str, dict] = {}  # what the provider sends in place of an answer, by task
        self.press_at: int | None = None  # the judge's call in which Ctrl+C is pressed
        self.presses = 1
        self.seen, self.release = threading.Event(), threading.Event()
        self.vary = False  # whether another repetition gives another answer
        self.lock = threading.Lock()

    def stop(self, *, press: bool) -> None:
        """Press Ctrl+C, and hold this call and the later ones until the program has seen it.

        Without that, a busy machine sends any number of requests before the main thread looks.
        """
        if press:
            press_ctrl_c()
        wait_until(lambda: stop_requested() or self.seen.is_set())
        self.seen.set()
        if self.presses == 2:
            if press and not self.release.is_set():
                press_ctrl_c()  # in the main thread, this call ends here
            wait_until(self.release.is_set, look_every=0.05)  # nobody waits for this reply any more


@pytest.fixture
def fakes(monkeypatch, tmp_path) -> Iterator[Fakes]:
    state = Fakes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_KEY", "k")

    class Model(BaseModelAdapter):
        provider_name = "fake_model"

        def generate_one(self, record) -> ResponseItem:
            with state.lock:
                again = state.told.count((self.model_name, record.id))
                state.told.append((self.model_name, record.id))
                state.asked.append(record.id)
            if record.id in state.sent:
                return ResponseItem(record.id, latency_ms=1.0, asked_once=True, **state.sent[record.id])
            text = BAD if self.model_name == "weak" and record.id in state.wrong else GOOD
            text += "!" * again if state.vary else ""  # the judge is only asked once about the same words
            return ResponseItem(record.id, text, 1.0, {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})

    class Judge(BaseModelAdapter):
        provider_name = "fake_judge"

        def __init__(self, api_key_env=None, endpoint=None, **kwargs) -> None:
            super().__init__(**kwargs)
            self.endpoint = endpoint or "http://localhost:1/v1"

        def generate_one(self, record) -> ResponseItem:
            with state.lock:
                state.judged.append(record.id)
                number = len(state.judged)
            if state.press_at is not None and number >= state.press_at:
                state.stop(press=number == state.press_at)
            trouble = state.trouble.get(record.id) if self.model_name == "judge-x" else None
            if isinstance(trouble, Exception):
                raise trouble
            if self.model_name == "judge-y":  # reads what judge-x can't, and never finds a time
                return ResponseItem(record.id, "1 | YES | the money comes back\n2 | NO |" if GOOD in record.prompt else
                                    "1 | NO |\n2 | NO |", 1.0, {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110})
            good = GOOD in record.prompt
            if "Points:" in record.prompt:
                reply = "1 | YES | the money comes back\n2 | YES | on Friday" if good else "1 | NO |\n2 | NO |"
                if "::" in record.id:
                    words = "the money comes back" if record.id.endswith("money") else "on Friday"
                    reply = f"1 | YES | {words}" if good else "1 | NO |"
            else:
                reply = "5" if good else "1"
            return ResponseItem(record.id, str(trouble or reply), 1.0,
                                {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110})

    monkeypatch.setitem(PROVIDER_REGISTRY, "fake_model", Model)
    monkeypatch.setitem(PROVIDER_REGISTRY, "fake_judge", Judge)
    with main_thread_can_be_woken():
        try:
            yield state
        finally:
            state.release.set()


def _tasks(count: int, category=lambda i: f"c{i % 2}") -> str:
    rows = [{"id": f"t{i:02}", "category": category(i), "prompt": f"Question {i}?", "expected_answer": "money comes back",
             "metadata": {"difficulty": "easy" if i % 3 else "hard", "checklist": POINTS}} for i in range(count)]
    Path("tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return "tasks.jsonl"


def _run(model: str, *extra: str, metrics=("checklist_solved", "checklist"), root: str = "experiments", judge=None) -> str:
    """Run a model and return the ID of the run or group that was stored."""
    manager = ExperimentManager(root)
    before = {r.repeat_group_id or r.run_id for r in manager.list_runs()} if Path(root).exists() else set()
    options = {"provider": "fake_judge", "model": "judge-x", "cache_dir": f"cache-{root}", **(judge or {})}
    names = {m.partition("_solved")[0] for m in metrics if m.startswith(("checklist", "llm"))}
    Path("profile.json").write_text(json.dumps({"name": "p", "metric_options": {n: options for n in names}}), encoding="utf-8")
    main(["run", "--dataset", "tasks.jsonl", "--provider", "fake_model", "--model", model, "--config", "profile.json",
          "--metrics", *metrics, "--experiments-dir", root, "--cache-dir", f"answers-{root}", *extra])
    (new,) = {r.repeat_group_id or r.run_id for r in manager.list_runs()} - before
    return new


def _again(run: str, *extra: str) -> int:
    return main(["runs", "resume", run, "--missing-marks", *extra])


def _evaluation(run: str, root: str = "experiments") -> dict:
    return ExperimentManager(root).load_evaluation(run).to_dict()


TROUBLE = {
    "t01": RuntimeError("judge is down"),
    "t04": "No idea, sorry.",
    "t05": "1 | YES | words that are nowhere\n2 | YES | on Friday",
    "t08": "1 | YES | the money comes back",
}
PRICES = {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 1.0, "max_tokens": 20}


@pytest.mark.parametrize(
    "metrics, judge, trouble",
    [
        pytest.param(("checklist_solved", "checklist"), {}, TROUBLE, id="both-checklist-metrics"),
        pytest.param(("checklist_solved", "checklist"), {"per_point": True},
                     {"t01::money": RuntimeError("down"), "t04::time": "what?", "t04::money": "what?"}, id="one-call-per-point"),
        pytest.param(("llm_judge", "keyword_coverage"), PRICES, {"t01": RuntimeError("down"), "t04": "4 or 5"}, id="score"),
        pytest.param(("checklist_solved",), PRICES, dict.fromkeys((f"t{i:02}" for i in range(0, 10, 2)), "?"), id="a-whole-category"),
    ],
)
def test_the_run_ends_as_if_the_judge_had_worked_at_once(fakes, metrics, judge, trouble, capsys) -> None:
    _tasks(10)
    fakes.wrong = {"t02", "t04", "t05"}
    whole = _evaluation(_run("weak", metrics=metrics, judge=judge, root="whole"), "whole")
    calls_in_all = len(fakes.judged)
    fakes.trouble = dict(trouble)
    run = _run("weak", metrics=metrics, judge=judge)
    gaps = _evaluation(run)
    assert gaps["aggregate_results"] != whole["aggregate_results"]
    asked, fakes.trouble, fakes.judged = len(fakes.asked), {}, []
    capsys.readouterr()

    assert _again(run) == 0
    open_tasks = {call.partition("::")[0] for call in trouble}
    assert f"{len(open_tasks)} answers had no mark. {len(open_tasks)} have one now." in capsys.readouterr().out
    assert sorted(fakes.judged) == sorted(trouble) and len(fakes.asked) == asked
    now = _evaluation(run)
    for result in (now, whole):
        for name in metrics:
            details = result["aggregate_results"][name]["details"]
            for key in ("judge_calls", "judge_prompt_tokens", "judge_completion_tokens", "judge_estimated_cost",
                        "judge_failed_calls", "cached_judge_calls", "judge_used", "judge_used_at_most"):
                details.pop(key, None)
        for key in ("evaluation_id", "evaluation_timestamp", "configuration"):  # with the name of the cache folder
            result.pop(key, None)
    assert now == whole
    stored = ExperimentManager("experiments").load_evaluation(run).aggregate_results[metrics[0]].details
    failed = sum(isinstance(t, Exception) for t in trouble.values())
    assert stored["judge_calls"] == calls_in_all + len(trouble)
    assert stored["judge_prompt_tokens"] == 100 * (stored["judge_calls"] - failed)
    # What a first limit counts later: every call by its tokens, and a failed one at the most.
    if "judge_estimated_cost" in stored:
        by_tokens = stored["judge_estimated_cost"]["estimated_total_cost"]
        assert stored["judge_used"] == pytest.approx(by_tokens + stored["judge_used_at_most"])
        assert bool(stored["judge_used_at_most"]) == bool(failed)
    assert main(["runs", "verify", run]) == 0


@pytest.mark.parametrize("metric", ["checklist_solved", "llm_judge"])
def test_refusals_that_are_right_and_answers_cut_off_halfway_keep_their_result(fakes, metric, capsys) -> None:
    """A judge that marks later isn't asked about them either, and another judge gives them the same result."""
    path = Path(_tasks(6))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows[:3]:
        row["metadata"]["refusal_is_right"] = True
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    halfway = {"response": GOOD, "blocked_reason": "the provider's safety check stopped the answer (refusal)"}
    refused = {"response": "", "empty_reason": "the model refused"}
    fakes.sent = {"t00": refused, "t01": halfway, "t03": refused, "t04": halfway}
    fakes.trouble = {"t05": "No idea, sorry."}
    run = _run("strong", metrics=(metric,))
    assert sorted(set(fakes.judged)) == ["t02", "t05"]
    fakes.trouble, fakes.judged = {}, []
    assert _again(run) == 0
    assert fakes.judged == ["t05"]
    capsys.readouterr()
    assert main(["runs", "resume", run, "--judge-model", "fake_judge=judge-y"]) == 0
    assert set(fakes.judged) == {"t02", "t05"} and len(fakes.asked) == 6
    for one in (run, capsys.readouterr().out.split("stored as ")[1].split(".")[0]):
        found = ExperimentManager("experiments").load_evaluation(one)
        scores = {item.id: item.metrics[metric].score for item in found.individual_results}
        assert {name: scores[name] for name in fakes.sent} == {"t00": 1.0, "t01": 0.0, "t03": 0.0, "t04": 0.0}
        assert found.aggregate_results[metric].score == pytest.approx(sum(scores.values()) / 6, abs=1e-6)
        assert found.aggregate_results[metric].metric_version.endswith("+refusals")
        assert main(["runs", "verify", one]) == 0


def test_the_page_about_a_few_tasks_shows_a_refusal_that_is_right(fakes, capsys) -> None:
    path = Path(_tasks(2))
    path.write_text(path.read_text(encoding="utf-8").replace('"metadata": {', '"metadata": {"refusal_is_right": true, '), encoding="utf-8")
    fakes.sent = {"t00": {"response": "", "empty_reason": "the model refused"}}
    refuses = _run("strong", metrics=("checklist_solved",))
    fakes.sent = {}
    answers = _run("weak", metrics=("checklist_solved",))
    capsys.readouterr()
    assert main(["verdict", "--runs", refuses, answers, "--gap", "0.2"]) == 0
    page = capsys.readouterr().out
    assert page.count("refused, which is right") == 2 and "no usable reply" not in page and "not marked" not in page


def test_marks_that_are_there_stay_and_only_open_answers_are_asked(fakes) -> None:
    _tasks(4)
    # The first point of t00 is decided, the second isn't. t01 is solved whatever the open point says.
    fakes.trouble = {"t00": "1 | YES | the money comes back", "t01": "1 | NO |"}
    run = _run("strong", metrics=("checklist_solved",))
    assert answers_without_mark(ExperimentManager("experiments").load_evaluation(run)) == {"checklist_solved": ["t00"]}
    fakes.trouble, fakes.judged = {"t00": "1 | NO |\n2 | YES | on Friday"}, []
    assert _again(run) == 0
    assert fakes.judged == ["t00"]
    items = {i["id"]: i for i in _evaluation(run)["individual_results"]}
    points = items["t00"]["metrics"]["checklist_solved"]["details"]["points"]
    assert [p["found"] for p in points] == [True, True]


def test_the_page_prints_the_command_and_it_settles_the_verdict(fakes, capsys) -> None:
    _tasks(60)
    fakes.vary = True
    fakes.wrong = {f"t{i:02}" for i in range(20)}
    strong = _run("strong")
    fakes.trouble = dict.fromkeys(fakes.wrong, "No idea, sorry.")  # none of the weak model's wrong answers has a mark
    weak = _run("weak", "--repetitions", "2")
    fakes.trouble = {}
    verdict = ["verdict", "--runs", strong, weak, "--gap", "0.1"]
    capsys.readouterr()
    assert main(verdict) == 0
    page = capsys.readouterr().out
    assert "**Not settled yet.** 40 of weak's 120 answers have no mark" in page
    assert "What helps: ask the judge for the missing marks again, or get them from another judge or from people." in page
    (command,) = [line for line in page.splitlines() if line.startswith("openbench runs")]
    assert command == f"openbench runs resume {weak} --missing-marks"

    fakes.judged, asked = [], len(fakes.asked)
    assert main(shlex.split(command)[1:]) == 0
    assert len(fakes.judged) == 40 and len(fakes.asked) == asked
    capsys.readouterr()
    assert main(verdict) == 0
    page = capsys.readouterr().out
    assert "**strong solved more of these tasks" in page and "openbench runs resume" not in page
    assert main(["runs", "verify", weak]) == 0


def test_the_page_names_what_to_fill_in_and_sends_failed_requests_again(fakes, capsys, monkeypatch) -> None:
    _tasks(60)
    away = {"api_key_env": "JUDGE_KEY", "endpoint": "https://judge.example"}
    strong = _run("strong", judge=away, root="my runs")
    fakes.trouble = dict.fromkeys((f"t{i:02}" for i in range(20)), "No idea, sorry.")
    model = PROVIDER_REGISTRY["fake_model"]
    answer = model.generate_one

    def sometimes(self, record):
        if record.id in {"t30", "t31"}:
            raise RuntimeError("model is down")
        return answer(self, record)

    monkeypatch.setattr(model, "generate_one", sometimes)
    fakes.wrong = set(fakes.trouble)
    weak = _run("weak", "--no-cache", judge=away, root="my runs")
    capsys.readouterr()
    assert main(["verdict", "--runs", strong, weak, "--gap", "0.1", "--experiments-dir", "my runs"]) == 0
    page = capsys.readouterr().out
    commands = [line for line in page.splitlines() if line.startswith("openbench runs")]
    assert commands == [
        command_line(["openbench", "runs", "resume", weak, *extra, "--judge-api-key-env", "NAME", "--experiments-dir", "my runs"])
        for extra in ([], ["--missing-marks"])
    ]
    assert "write the variable that holds the judge's key. Then make this report again." in page
    monkeypatch.setattr(model, "generate_one", answer)
    fakes.trouble = {}
    codes = [main(shlex.split(command.replace("NAME", "JUDGE_KEY"))[1:]) for command in commands]
    assert codes == [0, 0]  # the first one asks the judge again too, because unreadable replies are not kept
    capsys.readouterr()
    full = str(Path("my runs").absolute())
    assert main(["verdict", "--runs", strong, weak, "--gap", "0.1", "--experiments-dir", full]) == 0
    assert "openbench runs resume" not in capsys.readouterr().out


def test_a_second_failure_loses_nothing_and_a_cached_reply_is_not_served(fakes, capsys) -> None:
    _tasks(5)
    fakes.trouble = {"t01": "No idea, sorry.", "t02": RuntimeError("down")}
    run = _run("strong", judge=PRICES)
    before = _evaluation(run)
    assert _again(run) == 1
    captured = capsys.readouterr()
    assert "2 answers had no mark. 0 have one now, and 2 still have none." in captured.out
    assert command_line(["openbench", "runs", "resume", run, "--judge-model", "PROVIDER=NAME"]) in captured.out
    assert "failed on all 2 call(s)" in captured.err and "First error" in captured.err
    after = _evaluation(run)
    assert after["individual_results"] == before["individual_results"] and after["warnings"] == before["warnings"]
    assert after["aggregate_results"]["checklist_solved"]["details"]["judge_calls"] == 7
    fakes.trouble = {}
    assert _again(run) == 0
    fakes.judged = []
    assert _again(run) == 0 and fakes.judged == []
    assert "has its marks, so the judge wasn't asked" in capsys.readouterr().out
    _run("strong", judge=PRICES)  # the new replies are in the judge's cache, so another run is free
    assert fakes.judged == []


def test_the_cost_limit_holds_over_a_group(fakes, capsys) -> None:
    _tasks(5)
    fakes.vary = True
    fakes.trouble = {f"t{i:02}": "No idea, sorry." for i in range(4)}
    prices = ("--prompt-cost-per-1k", "0", "--completion-cost-per-1k", "0")
    group = _run("strong", "--repetitions", "2", *prices, judge=PRICES)
    manager = ExperimentManager("experiments")
    runs = [r.run_id for r in manager.list_runs()]
    used = manager._used_without_limit(runs[0])[0]
    assert used == pytest.approx(1.1)  # 10 calls, both repetitions
    fakes.trouble, fakes.judged = {}, []
    limit = used + 1.2  # a call takes 0.11, and up to about 0.6 is set aside for it
    assert _again(group, "--max-cost", str(limit)) == 1
    err = capsys.readouterr().err
    assert "Stopped by the cost limit" in err and "--missing-marks --max-cost LIMIT" in err
    sent = len(fakes.judged)
    assert 4 <= sent < 8 and used + sent * 0.11 <= limit
    assert _again(group) == 1  # the limit stays with the runs, and what was used still counts
    assert len(fakes.judged) == sent
    assert _again(group, "--max-cost", "5") == 0
    assert len(fakes.judged) == 8
    limits = [manager.load_performance(run)["cost_limit"] for run in runs]
    assert max(c["used_in_all"] for c in limits) == pytest.approx(used + 0.88)
    assert len({c["budget_id"] for c in limits}) == 1
    assert main(["runs", "verify", group]) == 0


def test_a_run_that_its_limit_stopped_before_the_last_mark_becomes_complete(fakes) -> None:
    _tasks(6)
    manager = ExperimentManager("experiments")
    judge = {**PRICES, "completion_cost_per_1k_tokens": 0.0}
    model = PROVIDER_REGISTRY["fake_model"](model_name="strong", model_version="1")
    config = EvaluationConfig(
        metric_names=["checklist_solved"],
        metric_options={"checklist_solved": {"provider": "fake_judge", "model": "judge-x", "cache_dir": "other", **judge}},
    )
    record, _, _ = manager.execute_and_record(
        DatasetLoader.load("tasks.jsonl"), model, config, ExecutionConfig(pricing=PricingConfig(0.0, 0.0)),
        spend_guard=SpendGuard(0.8),
    )
    assert record.status == "partial" and record.completed_items == 6
    assert 0 < len(fakes.judged) < 6
    assert _again(record.run_id, "--max-cost", "5") == 0
    assert len(fakes.judged) == 6
    assert manager.load_run_record(record.run_id).status == "completed"


def test_a_limit_that_cannot_count_the_judge_is_refused(fakes, capsys) -> None:
    _tasks(3)
    fakes.trouble = {"t01": "?"}
    run = _run("strong")
    fakes.judged = []
    assert _again(run, "--max-cost", "1") == 2
    assert "it has no prices" in capsys.readouterr().err and fakes.judged == []
    assert _again(run, "--api-key-env", "X") == 2
    assert "the model isn't asked here" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["import", "judge-key"])
def test_answers_that_openbench_did_not_request(fakes, capsys, command) -> None:
    _tasks(6)
    rows = [{"id": f"t{i:02}", "model": "elsewhere", "answer": GOOD} for i in range(6)]
    Path("answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    fakes.trouble = {"t02": RuntimeError("down"), "t03": "?"}
    key = ["--judge-api-key-env", "JUDGE_KEY", "--judge-endpoint", "https://judge.example"] if command == "judge-key" else []
    assert main(["import-answers", "answers.jsonl", "--format", "jsonl", "--tasks", "tasks.jsonl", "--judge-model",
                 "fake_judge=judge-x", *key]) == 1  # two answers have no mark
    (run,) = ExperimentManager("experiments").list_runs()
    fakes.trouble, fakes.judged = {}, []
    if key:
        assert _again(run.run_id) == 2
        assert "--judge-api-key-env NAME" in capsys.readouterr().err and fakes.judged == []
    assert _again(run.run_id, *key[:2]) == 0
    assert fakes.judged == ["t02", "t03"] and fakes.asked == []
    assert main(["runs", "verify", run.run_id]) == 0
    assert ExperimentManager("experiments").load_run_record(run.run_id).execution_origin == "manually_imported"


def test_changed_tasks_and_missing_judges_are_refused_before_any_request(fakes, capsys, monkeypatch) -> None:
    _tasks(4)
    fakes.trouble = {"t01": "?"}
    run = _run("strong")
    text = Path("tasks.jsonl").read_text(encoding="utf-8")
    fakes.trouble, fakes.judged = {}, []
    Path("tasks.jsonl").write_text(text.replace("Says when", "Says why"), encoding="utf-8")
    assert _again(run) == 2 and "have changed since" in capsys.readouterr().err
    Path("tasks.jsonl").unlink()
    assert _again(run) == 2 and "from the folder in which you made the run" in capsys.readouterr().err
    Path("tasks.jsonl").write_text(text, encoding="utf-8")
    monkeypatch.setattr("openbench.metrics.checklist_judge.NO_QUOTE_LABEL", "(other words)")
    assert _again(run) == 2 and "instructions for the judge" in capsys.readouterr().err
    monkeypatch.undo()
    assert fakes.judged == []


def test_a_run_without_a_judge_and_an_unknown_run(fakes, capsys) -> None:
    _tasks(3)
    Path("tasks.jsonl").write_text('{"id": "a", "category": "c", "prompt": "p", "expected_answer": "x", "metadata": {"difficulty": "easy"}}\n')
    run = _run("strong", metrics=("exact_match",))
    assert _again(run) == 2 and "was not marked by a judge" in capsys.readouterr().err
    assert _again("run_nowhere") == 1 and "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize("repetitions", [1, 2])
def test_another_judge_marks_everything_and_never_mixes_with_the_first(fakes, capsys, repetitions) -> None:
    _tasks(30)
    fakes.wrong = {f"t{i:02}" for i in range(15)}
    strong = _run("strong")
    fakes.trouble = dict.fromkeys(fakes.wrong, "No idea, sorry.")
    weak = _run("weak", *(["--repetitions", "2"] if repetitions == 2 else []))
    before = _evaluation(weak) if repetitions == 1 else None
    fakes.judged, asked, new = [], len(fakes.asked), {}
    capsys.readouterr()
    for run in (strong, weak):
        assert main(["runs", "resume", run, "--judge-model", "fake_judge=judge-y"]) == 0
        out = capsys.readouterr().out
        new[run] = out.split("stored as ")[1].split(".")[0]
        assert f"{run} stays as it is." in out
        assert main(["runs", "verify", new[run]]) == 0
    # Each different answer once: the same words to the same task have the same marks, from the judge's cache.
    assert len(fakes.judged) == 45 and len(fakes.asked) == asked
    assert before is None or _evaluation(weak) == before

    # Two judges in one report are refused, and the new runs together give a verdict.
    assert main(["verdict", "--runs", new[strong], weak, "--gap", "0.1"]) == 1
    assert "metric_options_differ" in capsys.readouterr().err
    assert main(["verdict", "--runs", new[strong], new[weak], "--gap", "0.1"]) == 0
    page = capsys.readouterr().out
    assert "**not settled" not in page.lower() and "have no mark" not in page
    assert "judge-y" in page and "judge-x" not in page


def test_another_judge_has_its_own_limit_and_its_own_key(fakes, capsys) -> None:
    _tasks(6)
    away = {"api_key_env": "JUDGE_KEY", "endpoint": "https://judge.example"}
    group = _run("strong", "--repetitions", "2", judge=away)
    resume = ["runs", "resume", group, "--judge-model", "fake_judge=judge-y"]
    fakes.judged = []
    assert main(resume) == 2  # the same provider, so its key is still needed
    assert "--judge-api-key-env" in capsys.readouterr().err
    resume += ["--judge-api-key-env", "JUDGE_KEY"]
    assert main([*resume, "--max-cost", "1"]) == 2
    assert "--pricing-file" in capsys.readouterr().err
    assert main([*resume, "--missing-marks"]) == 2
    assert "never mixed" in capsys.readouterr().err and fakes.judged == []
    Path("prices.json").write_text(json.dumps({"judge-y": {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 0.0}}))
    assert main([*resume, "--pricing-file", "prices.json", "--max-cost", "1"]) == 1
    captured = capsys.readouterr()
    new = captured.out.split("stored as ")[1].split(",")[0]
    assert "Stopped by the cost limit" in captured.err and f"openbench runs resume {new} --missing-marks" in captured.err
    sent = len(fakes.judged)
    assert 0 < sent < 6
    manager = ExperimentManager("experiments")
    assert len(manager.load_group(new)["members"]) == 2
    assert _again(new, "--max-cost", "9", "--judge-api-key-env", "JUDGE_KEY") == 0
    assert len(fakes.judged) == 6  # both repetitions gave the same answer
    limits = [manager.load_performance(r.run_id)["cost_limit"] for r in manager.load_group(new)["members"]]
    assert max(limit["used_in_all"] for limit in limits) == pytest.approx(0.1 * 6)
    assert main(["runs", "verify", new]) == 0


def test_pick_prints_the_command_too(fakes, capsys) -> None:
    _tasks(30)
    fakes.wrong = {f"t{i:02}" for i in range(15)}
    fakes.trouble = dict.fromkeys(fakes.wrong, "No idea, sorry.")
    pick = ["pick", "--tasks", "tasks.jsonl", "--models", "fake_model=strong", "fake_model=weak", "--judge-model",
            "fake_judge=judge-x", "--gap", "0.1", "--format", "markdown"]
    main(pick)
    page = capsys.readouterr().out
    commands = [line for line in page.splitlines() if line.startswith("openbench runs resume")]
    assert len(commands) == 2  # the judge failed on the same tasks for both models
    fakes.trouble, asked = {}, len(fakes.asked)
    assert [main(shlex.split(command)[1:]) for command in commands] == [0, 0]
    assert len(fakes.asked) == asked


def test_a_suite_report_uses_the_new_marks(fakes, capsys) -> None:
    _tasks(30)
    fakes.wrong = {f"t{i:02}" for i in range(15)}
    fakes.trouble = dict.fromkeys(fakes.wrong, "No idea, sorry.")
    Path("suite.json").write_text(json.dumps({
        "suite_version": 1, "name": "bot", "tasks": "tasks.jsonl", "gap": 0.1,
        "models": [{"id": m, "provider": "fake_model", "model": m} for m in ("strong", "weak")],
        "judge": {"provider": "fake_judge", "model": "judge-x"}, "metrics": ["checklist_solved"],
    }))
    main(["suite", "run", "suite.json"])
    capsys.readouterr()
    main(["suite", "report", "suite.json"])
    page = capsys.readouterr().out
    commands = [line for line in page.splitlines() if line.startswith("openbench runs resume")]
    assert "**Not settled yet.**" in page and len(commands) == 2
    fakes.trouble, asked = {}, len(fakes.asked)
    assert [main(shlex.split(command)[1:]) for command in commands] == [0, 0]
    capsys.readouterr()
    assert main(["suite", "report", "suite.json"]) == 0
    assert "strong solved more of these tasks" in capsys.readouterr().out
    assert len(fakes.asked) == asked


GAPS = {f"t{i:02}": "No idea, sorry." for i in range(9)}


def _press(fakes, number: int, times: int = 1) -> None:
    fakes.judged, fakes.press_at, fakes.presses = [], number, times
    fakes.seen.clear()
    fakes.release.clear()


@pytest.mark.parametrize("concurrency", [1, 3])
def test_a_stop_keeps_what_was_paid_for(fakes, capsys, concurrency) -> None:
    if concurrency > 1 and not hasattr(signal, "pthread_kill"):
        pytest.skip("a test can't wake a waiting main thread here")
    _tasks(10)
    fakes.trouble = dict(GAPS)
    run = _run("strong", judge={**PRICES, "concurrency": concurrency})
    manager = ExperimentManager("experiments")
    used = manager._used_without_limit(run)[0]
    fakes.trouble = {}
    _press(fakes, 4)
    capsys.readouterr()
    assert _again(run, "--max-cost", "9") == 130
    first = list(fakes.judged)
    assert 4 <= len(first) <= 3 + concurrency  # those on their way came in
    captured = capsys.readouterr()
    assert "Stopping. Waiting for answers that are on their way (Ctrl+C again: don't wait)." in captured.err
    assert f"Stopped. {len(first)} of 9 missing marks are stored in {run}.\nTo go on without paying for them again: " \
        f"openbench runs resume {run} --missing-marks\n" in captured.err
    assert len(answers_without_mark(manager.load_evaluation(run))["checklist"]) == 9 - len(first)
    limit = manager.load_performance(run)["cost_limit"]
    assert limit["used_in_all"] == pytest.approx(used + 0.11 * len(first)) and limit["counted_at_most"] == 0
    assert main(["runs", "verify", run]) == 0

    assert _again(run) == 0
    assert sorted(fakes.judged) == sorted(GAPS)  # each answer once, over both tries
    assert manager.load_performance(run)["cost_limit"]["used_in_all"] == pytest.approx(used + 0.99)
    assert manager.load_run_record(run).status == "completed"


@pytest.mark.parametrize("concurrency", [1, 3])
def test_pressing_twice_counts_the_open_requests_at_the_most_they_can_cost(fakes, capsys, concurrency) -> None:
    if concurrency > 1 and not hasattr(signal, "pthread_kill"):
        pytest.skip("a test can't wake a waiting main thread here")
    _tasks(10)
    fakes.trouble = dict(GAPS)
    run = _run("strong", judge={**PRICES, "concurrency": concurrency})
    manager = ExperimentManager("experiments")
    used = manager._used_without_limit(run)[0]
    fakes.trouble = {}
    _press(fakes, 6, times=2)
    assert _again(run, "--max-cost", "9") == 130
    first = list(fakes.judged)
    marked = 9 - len(answers_without_mark(manager.load_evaluation(run))["checklist"])
    assert marked < len(first)
    limit = manager.load_performance(run)["cost_limit"]
    assert limit["counted_at_most"] > 0
    assert limit["used_in_all"] >= used + 0.11 * len(first)
    fakes.release.set()
    assert _again(run) == 0
    assert len(fakes.judged) <= 9 + concurrency  # only a request that nobody waited for is sent again
    assert main(["runs", "verify", run]) == 0


def test_a_stop_in_a_group_leaves_the_rest_for_the_next_time(fakes, capsys) -> None:
    _tasks(5)
    fakes.vary, fakes.trouble = True, {f"t{i:02}": RuntimeError("down") for i in range(4)}
    group = _run("strong", "--repetitions", "2")
    fakes.trouble = {}
    _press(fakes, 2)
    capsys.readouterr()
    assert _again(group) == 130
    assert f"Stopped. 2 of 8 missing marks are stored in {group}." in capsys.readouterr().err
    assert len(fakes.judged) == 2
    assert _again(group) == 0
    assert sorted(fakes.judged) == sorted(2 * [f"t{i:02}" for i in range(4)])
    _press(fakes, 1)
    assert _again(group) == 0 and fakes.judged == []


def test_a_failure_halfway_keeps_what_was_paid_for(fakes, capsys, monkeypatch) -> None:
    _tasks(6)
    fakes.trouble = {"t01": "No idea, sorry.", "t02": "No idea, sorry."}
    options = {"provider": "fake_judge", "model": "judge-x", "cache_dir": "cache", **PRICES}
    run = _run("strong", metrics=("llm_judge", "checklist_solved"), judge=options)
    manager = ExperimentManager("experiments")
    used = manager._used_without_limit(run)[0]
    fakes.trouble, fakes.judged = {}, []
    prepare = ChecklistMetric.prepare_items
    monkeypatch.setattr(ChecklistMetric, "prepare_items", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    assert _again(run, "--max-cost", "9") == 1
    assert len(fakes.judged) == 2
    assert "llm_judge" not in answers_without_mark(manager.load_evaluation(run))
    assert manager.load_performance(run)["cost_limit"]["used_in_all"] == pytest.approx(used + 0.22)
    monkeypatch.setattr(ChecklistMetric, "prepare_items", prepare)
    assert _again(run) == 0 and len(fakes.judged) == 4
    assert manager.load_performance(run)["cost_limit"]["used_in_all"] == pytest.approx(used + 0.44)


@pytest.mark.parametrize("times", [1, 2])
@pytest.mark.parametrize("repetitions", [1, 2])
def test_a_stop_while_another_judge_marks(fakes, capsys, times, repetitions) -> None:
    _tasks(5)
    fakes.vary = True
    run = _run("strong", "--repetitions", str(repetitions))
    Path("prices.json").write_text(json.dumps({"judge-y": {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 0.0}}))
    _press(fakes, 3, times)
    capsys.readouterr()
    assert main(["runs", "resume", run, "--judge-model", "fake_judge=judge-y", "--pricing-file", "prices.json",
                 "--max-cost", "9"]) == 130
    fakes.release.set()
    err = capsys.readouterr().err
    marked = 4 - times  # with a second Ctrl+C, the third reply is lost
    new = err.split(" answers are marked and stored in ")[1].split(".")[0]
    assert new != run and f"Stopped. {marked} of {5 * repetitions} answers" in err
    assert "partial" in {r.status for r in ExperimentManager("experiments").list_runs()}
    assert f"To go on without paying for them again: openbench runs resume {new} --missing-marks\n" in err
    assert len(fakes.judged) == 3
    assert _again(new) == 0
    assert len(fakes.judged) == 5 * repetitions + times - 1
    manager = ExperimentManager("experiments")
    stored = [r for r in manager.list_runs() if new in (r.run_id, r.repeat_group_id)]
    assert len(stored) == repetitions
    assert {r.status for r in stored} == {"completed"}
    days = answer_days([r.to_dict() for r in stored])  # when the model answered, not when it was marked
    assert days == answer_days([r.to_dict() for r in manager.list_runs() if run in (r.run_id, r.repeat_group_id)])
    assert days.days and not days.undated
    limits = [manager.load_performance(r.run_id)["cost_limit"] for r in stored]
    lost = max(limit["counted_at_most"] for limit in limits)
    assert (lost > 0) == (times == 2)
    assert max(limit["used_in_all"] for limit in limits) == pytest.approx(0.5 * repetitions + lost)
    assert main(["runs", "verify", new]) == 0


def test_it_says_where_the_answers_go_before_the_first_request(fakes, capsys, monkeypatch) -> None:
    _tasks(5)
    prices = ("--prompt-cost-per-1k", "0", "--completion-cost-per-1k", "0")
    run = _run("strong", "--max-cost", "9", *prices, judge=PRICES)
    Path("prices.json").write_text(json.dumps({"judge-y": {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 0.0}}))
    seen: list[str] = []
    judge = PROVIDER_REGISTRY["fake_judge"]
    reply = judge.generate_one

    def look(self, record):
        seen.append(capsys.readouterr().err)
        return reply(self, record)

    monkeypatch.setattr(judge, "generate_one", look)
    other = ["runs", "resume", run, "--judge-model", "fake_judge=judge-y"]
    assert main(other) == 0
    assert f"This sends all answers of {run}, with their tasks, to fake_judge/judge-y. The model isn't asked.\n" in seen[0]
    assert "5 with fake_judge/judge-y, at http://localhost:1/v1 (this computer). The cost isn't known" in seen[0]
    assert f"The cost limit of {run}, 9.0 USD, doesn't count for this judge. Set one with --max-cost." in seen[0]
    capsys.readouterr()
    assert main([*other, "--pricing-file", "prices.json", "--max-cost", "9"]) == 0
    err = capsys.readouterr().err if len(seen) == 5 else seen[5]
    assert "with fake_judge/judge-y, at http://localhost:1/v1 (this computer), at most about " in err and "USD at your prices" in err
    assert "isn't known" not in err and "doesn't count" not in err


def test_a_judge_that_never_answers_stores_no_new_run(fakes, capsys, monkeypatch) -> None:
    _tasks(5)
    group = _run("strong", "--repetitions", "2")
    count = len(ExperimentManager("experiments").list_runs())

    def down(self, record):
        raise RuntimeError("down")

    monkeypatch.setattr(PROVIDER_REGISTRY["fake_judge"], "generate_one", down)
    assert main(["runs", "resume", group, "--judge-model", "fake_judge=judge-y"]) == 2
    assert "down" in capsys.readouterr().err
    assert len(ExperimentManager("experiments").list_runs()) == count


def test_it_says_when_a_judge_gets_no_key(fakes, capsys, monkeypatch) -> None:
    _tasks(5)
    run = _run("strong", judge={"model": "judge-y"})
    monkeypatch.setitem(PROVIDER_REGISTRY, "openai_compatible", PROVIDER_REGISTRY["fake_judge"])
    other = ["runs", "resume", run, "--judge-model", "openai_compatible=judge-x", "--judge-endpoint", "https://judge.example/v1"]
    fakes.trouble = {"t01": "No idea, sorry."}
    note = "Note: the judge judge-x at judge.example gets no API key."
    capsys.readouterr()
    assert main(other) == 1
    captured = capsys.readouterr()
    assert note in captured.err and "/judge-x, at https://judge.example/v1. The cost" in captured.err
    new = captured.out.split("stored as ")[1].split(",")[0]
    fakes.trouble = {}
    assert _again(new) == 0 and note in capsys.readouterr().err
    assert main([*other, "--judge-api-key-env", "JUDGE_KEY"]) == 0
    assert "gets no API key" not in capsys.readouterr().err


# When the judge would only say the same again, the advice names another judge or people.

NOWHERE = "1 | YES | words that are nowhere\n2 | YES | on Friday"
SAME_AGAIN = "Asked again, it would most likely say the same."


@pytest.mark.parametrize("reply, helps", [
    pytest.param(NOWHERE, False, id="quote-not-found"),
    pytest.param("1 | YES | a\n2 | NO |", False, id="quote-too-short"),
    pytest.param("1 | YES | the money comes back", False, id="a-point-without-a-line"),
    pytest.param("No idea, sorry.", True, id="unreadable"),
    pytest.param(RuntimeError("down"), True, id="failed-request"),
])
@pytest.mark.parametrize("repetitions", [1, 2])
def test_a_run_says_what_can_get_its_missing_marks(fakes, capsys, reply, helps, repetitions) -> None:
    _tasks(5)
    fakes.trouble = {"t01": reply}
    folder = ["--experiments-dir", "my runs"]
    run = _run("strong", "--repetitions", str(repetitions), root="my runs")
    again = command_line(["openbench", "runs", "resume", run, "--missing-marks", *folder])
    another = command_line(["openbench", "runs", "resume", run, "--judge-model", "PROVIDER=NAME", *folder])
    people = command_line(["openbench", "review", "create", "--runs", run, "--output", "review", *folder])
    err = capsys.readouterr().err
    assert (again in err) == helps
    assert (SAME_AGAIN in err and another in err and people in err) != helps
    assert main(["runs", "resume", run, "--missing-marks", *folder]) == 1
    out = capsys.readouterr().out
    assert another in out and (SAME_AGAIN in out and people in out) != helps


def test_one_failed_request_is_enough_to_ask_the_judge_again(fakes, capsys) -> None:
    _tasks(5)
    fakes.trouble = {"t01": NOWHERE, "t02": RuntimeError("down")}
    run = _run("strong")
    err = capsys.readouterr().err
    assert f"openbench runs resume {run} --missing-marks" in err and SAME_AGAIN not in err


def test_the_printed_commands_get_marks_from_another_judge_and_from_people(fakes, capsys) -> None:
    _tasks(5)
    fakes.trouble = {"t01": NOWHERE}
    _run("strong", root="my runs")
    lines = [line.partition(": ")[2] for line in capsys.readouterr().err.splitlines() if ": openbench " in line]
    another, people = lines
    assert main(shlex.split(another.replace("PROVIDER=NAME", "fake_judge=judge-y"))[1:]) == 0
    assert main(shlex.split(people)[1:]) == 0
    assert Path("review").is_dir()


def test_pick_names_another_judge_when_the_same_one_would_repeat_itself(fakes, capsys) -> None:
    _tasks(30)
    fakes.trouble = dict.fromkeys((f"t{i:02}" for i in range(15)), NOWHERE)
    pick = ["pick", "--tasks", "tasks.jsonl", "--models", "fake_model=strong", "fake_model=weak", "--judge-model",
            "fake_judge=judge-x", "--gap", "0.1", "--experiments-dir", "my runs", "--format", "markdown"]
    main([*pick, "--output", "page.md"])
    said = "".join(capsys.readouterr())
    runs = {run.run_id for run in ExperimentManager("my runs").list_runs()}
    assert "--missing-marks" not in said and said.count(SAME_AGAIN) == 1
    assert "To let another judge mark all answers, use the same command with another --judge-model." in said
    (people,) = [line.partition(": ")[2] for line in said.splitlines() if line.startswith("To mark the answers yourself: ")]
    words = shlex.split(people)
    assert runs < set(words) and words[-2:] == ["--experiments-dir", "my runs"]
    asked = len(fakes.asked)
    main([word if word != "fake_judge=judge-x" else "fake_judge=judge-y" for word in pick])
    assert len(fakes.asked) == asked  # the models aren't asked again
    assert "have no mark" not in capsys.readouterr().out


@pytest.mark.parametrize("option", [["--fresh"], ["--repetitions", "2"]], ids=["fresh", "repetitions"])
def test_pick_names_another_command_when_the_answers_arent_in_the_cache(fakes, capsys, option) -> None:
    _tasks(10)
    fakes.trouble = dict.fromkeys((f"t{i:02}" for i in range(5)), NOWHERE)
    main(["pick", "--tasks", "tasks.jsonl", "--models", "fake_model=strong", "fake_model=weak", "--judge-model",
          "fake_judge=judge-x", "--gap", "0.1", "--format", "markdown", *option])
    said = "".join(capsys.readouterr())
    assert SAME_AGAIN in said and "use the same command with another" not in said
    (another,) = [line.partition("compare: ")[2] for line in said.splitlines() if "for every run you compare: " in line]
    asked = len(fakes.asked)
    assert main(shlex.split(another.replace("PROVIDER=NAME", "fake_judge=judge-y"))[1:]) == 0
    assert len(fakes.asked) == asked


@pytest.mark.parametrize("folder", ["experiments", "my runs"])
def test_the_page_names_another_judge_and_people_when_the_same_one_would_repeat_itself(fakes, capsys, folder) -> None:
    _tasks(60)
    fakes.trouble = dict.fromkeys((f"t{i:02}" for i in range(20)), NOWHERE)
    fakes.vary = True
    strong = _run("strong", root=folder)
    fakes.trouble = {}
    fakes.wrong = {f"t{i:02}" for i in range(20)}
    weak = _run("weak", root=folder)
    verdict = ["verdict", "--gap", "0.1", "--experiments-dir", folder, "--runs"]
    capsys.readouterr()
    assert main([*verdict, strong, weak]) == 0
    page = capsys.readouterr().out
    assert "**Not settled yet.**" in page and "--missing-marks" not in page
    assert "What helps: get the missing marks from another judge or from people. The same judge would most likely say" in page
    assert SAME_AGAIN in page
    commands = [line for line in page.splitlines() if line.startswith("openbench runs resume")]
    option = [] if folder == "experiments" else ["--experiments-dir", folder]
    assert sorted(commands) == sorted(
        command_line(["openbench", "runs", "resume", run, "--judge-model", "PROVIDER=NAME", *option]) for run in (strong, weak)
    )
    new = []
    for command in commands:
        assert main(shlex.split(command.replace("PROVIDER=NAME", "fake_judge=judge-y"))[1:]) == 0
        new.append(capsys.readouterr().out.split("stored as ")[1].split(".")[0])
    assert main([*verdict, *new]) == 0
    assert "have no mark" not in capsys.readouterr().out
    people = next(line for line in page.splitlines() if line.startswith("openbench review create"))
    assert main(shlex.split(people)[1:]) == 0


def test_failed_requests_and_useless_quotes_get_their_own_advice(fakes, capsys) -> None:
    _tasks(60)
    fakes.trouble = dict.fromkeys((f"t{i:02}" for i in range(20)), RuntimeError("down"))
    weak = _run("weak")
    fakes.trouble = dict.fromkeys((f"t{i:02}" for i in range(20)), NOWHERE)
    fakes.vary = True
    group = _run("strong", "--repetitions", "2", "--no-cache", judge={"cache_dir": "another"})
    capsys.readouterr()
    main(["verdict", "--runs", weak, group, "--gap", "0.1"])
    page = capsys.readouterr().out
    commands = [line for line in page.splitlines() if line.startswith("openbench runs resume")]
    assert f"openbench runs resume {weak} --missing-marks" in commands
    assert f"openbench runs resume {group} --missing-marks" not in commands and SAME_AGAIN in page
    assert "What helps: ask the judge for the missing marks again" in page


def test_a_suite_names_another_judge_when_the_same_one_would_repeat_itself(fakes, capsys) -> None:
    _tasks(30)
    fakes.trouble = dict.fromkeys((f"t{i:02}" for i in range(15)), NOWHERE)
    suite = {
        "suite_version": 1, "name": "bot", "tasks": "tasks.jsonl", "gap": 0.1,
        "models": [{"id": m, "provider": "fake_model", "model": m} for m in ("strong", "weak")],
        "judge": {"provider": "fake_judge", "model": "judge-x"}, "metrics": ["checklist_solved"], "baseline": "strong",
    }
    Path("suite.json").write_text(json.dumps(suite))
    main(["suite", "run", "suite.json"])
    said = "".join(capsys.readouterr())
    assert "--missing-marks" not in said and said.count(SAME_AGAIN) == 1
    assert "name it in suite.json and run the test again. That asks the models again too." in said and "openbench review create --runs " in said
    assert main(["suite", "check", "suite.json"]) == 2
    said = capsys.readouterr().out
    assert "--missing-marks" not in said and "Name another judge in the test file and run the test again" in said
    asked = len(fakes.asked)
    Path("suite.json").write_text(json.dumps({**suite, "judge": {"provider": "fake_judge", "model": "judge-y"}}))
    main(["suite", "run", "suite.json"])
    assert len(fakes.asked) == asked + 60
    capsys.readouterr()
    main(["suite", "check", "suite.json"])
    assert "no mark" not in capsys.readouterr().out


# A run that was marked with other instructions for the judge.


@pytest.fixture
def old_judge(monkeypatch):
    """The checklist judge as it was before its instructions changed. ``undo()`` brings today's back."""
    from openbench.metrics import checklist_judge

    with monkeypatch.context() as patch:
        new = "from between the two ANSWER lines, never from the task, even where both say the same thing, on one line"
        assert new in checklist_judge.JUDGE_TEMPLATE
        patch.setattr(checklist_judge, "JUDGE_TEMPLATE", checklist_judge.JUDGE_TEMPLATE.replace(new, "from the answer, on one line"))
        patch.setattr(checklist_judge, "JUDGE_PROMPT_VERSION", "checklist-v2")
        patch.setattr(ChecklistMetric, "version", "0.1.0")
        yield patch


def test_marks_under_the_old_and_the_new_instructions_never_mix(fakes, capsys, old_judge) -> None:
    _tasks(6)
    fakes.trouble = {"t01": RuntimeError("down")}
    old = _run("strong")
    old_group = _run("strong", "--repetitions", "2", "--no-cache")
    before = {r.run_id: _evaluation(r.run_id) for r in ExperimentManager("experiments").list_runs()}
    old_judge.undo()

    # The judge's cache holds the old replies to the same answers. None of them is used.
    fakes.trouble, fakes.judged = {}, []
    new = _run("weak")
    assert sorted(fakes.judged) == [f"t{i:02}" for i in range(6)]
    versions = [_evaluation(run)["metrics_used"][0] for run in (old, new)]
    assert [v["version"] for v in versions] == ["0.1.0", "0.2.0"]
    assert [v["judge"]["prompt_version"] for v in versions] == ["checklist-v2", "checklist-v3"]

    # The two runs are not one comparison.
    capsys.readouterr()
    assert main(["verdict", "--runs", old, new, "--gap", "0.1"]) == 1
    assert "metric_version_differs" in capsys.readouterr().err

    # The old runs get no new marks, neither one by one nor with their missing answers.
    fakes.judged = []
    for run in (old, old_group):
        assert _again(run) == 2
        assert "The instructions for the judge of 'checklist_solved' have changed" in capsys.readouterr().err
    assert fakes.judged == []
    assert before == {run: _evaluation(run) for run in before}


def test_a_group_gets_no_repetition_under_other_instructions(fakes, capsys, old_judge) -> None:
    _tasks(6)
    group = _run("strong", "--repetitions", "2", "--no-cache")
    _, second = sorted(ExperimentManager("experiments").list_runs(), key=lambda r: r.repetition_index)
    shutil.rmtree(second.run_dir)
    old_judge.undo()
    fakes.asked, fakes.judged = [], []
    capsys.readouterr()
    assert main(["runs", "resume", group]) != 0
    assert "The instructions for the judge of 'checklist_solved' have changed" in capsys.readouterr().err
    assert fakes.asked == fakes.judged == []


def test_a_run_that_was_cut_short_is_marked_anew_as_a_whole(fakes, capsys, old_judge, monkeypatch) -> None:
    _tasks(6)
    model = PROVIDER_REGISTRY["fake_model"]
    answer = model.generate_one
    with monkeypatch.context() as patch:
        patch.setattr(model, "generate_one", lambda self, record: answer(self, record) if record.id != "t03" else 1 / 0)
        run = _run("strong", "--no-cache")
    old_judge.undo()
    fakes.judged = []
    assert main(["runs", "resume", run]) == 0
    assert sorted(fakes.judged) == [f"t{i:02}" for i in range(6)]
    now = _evaluation(run)["metrics_used"][0]
    assert (now["version"], now["judge"]["prompt_version"]) == ("0.2.0", "checklist-v3")


@pytest.mark.parametrize("repetitions, stop_at", [(1, 8), (2, 9)], ids=["the-first-model-is-finished", "one-of-two-repetitions-is"])
def test_a_stopped_suite_doesnt_go_on_under_other_instructions(fakes, capsys, old_judge, repetitions, stop_at) -> None:
    _tasks(6)
    fakes.vary = True
    fakes.wrong = {f"t{i:02}" for i in range(6)}  # so the second model's answers are new to the judge
    Path("suite.json").write_text(json.dumps({
        "suite_version": 1, "name": "bot", "tasks": "tasks.jsonl", "gap": 0.1, "repetitions": repetitions,
        "models": [{"id": m, "provider": "fake_model", "model": m} for m in ("strong", "weak")],
        "judge": {"provider": "fake_judge", "model": "judge-x"}, "metrics": ["checklist_solved"],
    }))
    _press(fakes, stop_at)
    assert main(["suite", "run", "suite.json"]) == 130
    fakes.press_at = None
    assert any(run.status == "completed" for run in ExperimentManager("experiments").list_runs())
    old_judge.undo()

    fakes.asked, fakes.judged = [], []
    capsys.readouterr()
    for command in (["suite", "run", "suite.json"], ["suite", "run", "suite.json", "--dry-run"]):
        assert main(command) == 2
        said = "".join(capsys.readouterr())
        assert "The instructions for the judge of 'checklist_solved' have changed since run" in said
        assert "To ask every model everything again, use --restart." in said and "Start a new run" not in said
    assert fakes.asked == fakes.judged == []
    assert main(["suite", "run", "suite.json", "--restart"]) == 0
    assert len(fakes.asked) == 12 * repetitions
