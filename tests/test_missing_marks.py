"""``runs resume --missing-marks``: ask a judge only about the answers without a mark (offline)."""

from __future__ import annotations

import json
import shlex
import threading
from pathlib import Path

import pytest

from openbench import ExperimentManager
from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.evaluator import EvaluationConfig, ResponseItem
from openbench.execution import ExecutionConfig
from openbench.missing_marks import answers_without_mark
from openbench.performance import PricingConfig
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
        self.judged: list[str] = []  # the judge's calls
        self.trouble: dict[str, object] = {}  # by call ID: an exception or a reply
        self.wrong: set[str] = set()  # tasks that model "weak" gets wrong
        self.lock = threading.Lock()


@pytest.fixture
def fakes(monkeypatch, tmp_path) -> Fakes:
    state = Fakes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_KEY", "k")

    class Model(BaseModelAdapter):
        provider_name = "fake_model"

        def generate_one(self, record) -> ResponseItem:
            with state.lock:
                state.asked.append(record.id)
            text = BAD if self.model_name == "weak" and record.id in state.wrong else GOOD
            return ResponseItem(record.id, text, 1.0, {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})

    class Judge(BaseModelAdapter):
        provider_name = "fake_judge"

        def __init__(self, api_key_env=None, endpoint=None, **kwargs) -> None:
            super().__init__(**kwargs)

        def generate_one(self, record) -> ResponseItem:
            with state.lock:
                state.judged.append(record.id)
            trouble = state.trouble.get(record.id)
            if isinstance(trouble, Exception):
                raise trouble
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
    return state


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
                        "judge_failed_calls", "cached_judge_calls"):
                details.pop(key, None)
        for key in ("evaluation_id", "evaluation_timestamp", "configuration"):  # with the name of the cache folder
            result.pop(key, None)
    assert now == whole
    stored = ExperimentManager("experiments").load_evaluation(run).aggregate_results[metrics[0]].details
    failed = sum(isinstance(t, Exception) for t in trouble.values())
    assert stored["judge_calls"] == calls_in_all + len(trouble)
    assert stored["judge_prompt_tokens"] == 100 * (stored["judge_calls"] - failed)
    assert main(["runs", "verify", run]) == 0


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
    assert "What helps: ask the judge for those marks again, or have another judge or people mark those answers." in page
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
        f"openbench runs resume {weak} --judge-api-key-env NAME --experiments-dir 'my runs'",
        f"openbench runs resume {weak} --missing-marks --judge-api-key-env NAME --experiments-dir 'my runs'",
    ]
    assert "write the variable that holds the judge's key. Then make this report again." in page
    monkeypatch.setattr(model, "generate_one", answer)
    fakes.trouble = {}
    codes = [main(shlex.split(command.replace("NAME", "JUDGE_KEY"))[1:]) for command in commands]
    assert codes == [0, 0]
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
    assert "have another judge or people mark the answers" in captured.out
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
    fakes.trouble = {f"t{i:02}": "No idea, sorry." for i in range(4)}
    prices = ("--prompt-cost-per-1k", "0", "--completion-cost-per-1k", "0")
    group = _run("strong", "--repetitions", "2", *prices, judge=PRICES)
    manager = ExperimentManager("experiments")
    runs = [r.run_id for r in manager.list_runs()]
    used = manager._reported_cost(runs[0])
    assert used == pytest.approx(1.1)  # 10 calls, both repetitions
    fakes.trouble, fakes.judged = {}, []
    limit = used + 1.2  # a call takes 0.11, and up to about 0.6 is set aside for it
    assert _again(group, "--max-cost", str(limit)) == 1
    err = capsys.readouterr().err
    assert "Stopped by the cost limit" in err and "higher --max-cost" in err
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
    assert "doesn't ask the model" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["import", "judge-key"])
def test_answers_that_openbench_did_not_request(fakes, capsys, command) -> None:
    _tasks(6)
    rows = [{"id": f"t{i:02}", "model": "elsewhere", "answer": GOOD} for i in range(6)]
    Path("answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    fakes.trouble = {"t02": RuntimeError("down"), "t03": "?"}
    key = ["--judge-api-key-env", "JUDGE_KEY", "--judge-endpoint", "https://judge.example"] if command == "judge-key" else []
    assert main(["import-answers", "answers.jsonl", "--format", "jsonl", "--tasks", "tasks.jsonl", "--judge-model",
                 "fake_judge=judge-x", *key]) == 0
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
