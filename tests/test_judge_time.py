"""How long a judge has for a reply, and what a plan says about Ollama's cloud models (offline).

The judge here needs a number of seconds and gives up when it isn't given that many. Nobody waits.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.cli import main
from openbench.evaluator import EvaluationConfig, ResponseItem
from openbench.experiments import ExperimentManager
from openbench.judging import comparable_options, is_ollama_cloud, with_judge_pace
from openbench.pick import place_of

TASKS = 6
OLLAMA = "http://localhost:11434"


class Slow:
    """``needs`` is how long each one takes. ``given`` is the time that each request was given."""

    def __init__(self) -> None:
        self.needs = {"slow_model": 1.0, "slow_judge": 100.0}
        self.given: dict[str, list[float]] = {"slow_model": [], "slow_judge": []}

    def last(self) -> dict[str, set[float]]:
        """The times given since the last look."""
        found = {name: set(times) for name, times in self.given.items() if times}
        self.given = {name: [] for name in self.given}
        return found


@pytest.fixture
def slow(monkeypatch, tmp_path) -> Slow:
    state = Slow()
    monkeypatch.chdir(tmp_path)

    def adapter(name: str, reply: str) -> type[BaseModelAdapter]:
        class Adapter(BaseModelAdapter):
            provider_name = name

            def __init__(self, model_name, model_version="1.0", generation_config=None, timeout_seconds=30.0, **_) -> None:
                super().__init__(
                    model_name, model_version, generation_config=generation_config, timeout_seconds=timeout_seconds
                )

            def generate_one(self, record) -> ResponseItem:
                state.given[name].append(self.timeout_seconds)
                if self.timeout_seconds < state.needs[name]:
                    raise TimeoutError(f"timed out after {self.timeout_seconds}s")
                return ResponseItem(record.id, reply.format(self.model_name), 1.0, {})

        return Adapter

    monkeypatch.setitem(PROVIDER_REGISTRY, "slow_model", adapter("slow_model", "right, says {}"))
    monkeypatch.setitem(PROVIDER_REGISTRY, "slow_judge", adapter("slow_judge", "1 | YES | right"))
    Path("tasks").mkdir()
    for i in range(TASKS):
        Path(f"tasks/t{i}.md").write_text(f"Task {i}", encoding="utf-8")
    Path("tasks/ALL.checklist.md").write_text("- It is right\n", encoding="utf-8")
    return state


JUDGE = ["--judge-model", "slow_judge=j"]
PICK = ["pick", "--tasks", "tasks", "--provider", "slow_model", "--models", "a", "b", "--gap", "0.2", *JUDGE]
RUN = ["run", "--dataset", "tasks", "--provider", "slow_model", "--model", "a", *JUDGE]


def write_suite(**judge) -> str:
    Path("suite.json").write_text(json.dumps({
        "suite_version": 1, "name": "slow", "tasks": "tasks", "gap": 0.2,
        "models": [{"id": m, "provider": "slow_model", "model": m} for m in "ab"],
        "judge": {"provider": "slow_judge", "model": "j", **judge},
    }), encoding="utf-8")
    return "suite.json"


def only_run() -> str:
    (record,) = ExperimentManager().list_runs()
    return record.run_id


# --- the time of a command counts for its judge ---------------------------------------------------


@pytest.mark.parametrize("command", [PICK, RUN, ["suite", "run", "suite.json"]], ids=["pick", "run", "suite"])
def test_the_time_for_a_reply_counts_for_the_judge_too(slow, capsys, command):
    write_suite()
    assert main([*command, "--timeout", "300"]) == 0, capsys.readouterr().err
    assert slow.last() == {"slow_model": {300.0}, "slow_judge": {300.0}}


@pytest.mark.parametrize("command", [PICK, RUN, ["suite", "run", "suite.json"]], ids=["pick", "run", "suite"])
@pytest.mark.parametrize("extra", [[], ["--timeout", "5"]], ids=str)
def test_a_judge_never_gets_less_than_the_usual_time_that_way(slow, command, extra):
    write_suite()
    slow.needs["slow_judge"] = 20.0
    assert main([*command, *extra]) == 0
    assert slow.last()["slow_judge"] == {30.0}


def test_a_time_written_for_the_judge_stays(slow):
    assert main(["suite", "run", write_suite(timeout_seconds=600), "--timeout", "40"]) == 0
    assert slow.last() == {"slow_model": {40.0}, "slow_judge": {600.0}}


@pytest.mark.parametrize(("own", "expected"), [({}, 200.0), ({"timeout_seconds": 150}, 150.0)], ids=str)
def test_the_time_in_a_profile_counts_for_the_judge_unless_it_has_its_own(slow, own, expected):
    Path("p.json").write_text(json.dumps({
        "name": "p", "dataset": {"path": "tasks"}, "provider": {"name": "slow_model", "model": "a"},
        "metrics": ["checklist_solved"], "execution": {"timeout_seconds": 200},
        "metric_options": {"checklist_solved": {"provider": "slow_judge", "model": "j", **own}},
    }), encoding="utf-8")
    assert main(["run", "--config", "p.json"]) == 0
    assert slow.last() == {"slow_model": {200.0}, "slow_judge": {expected}}


# --- commands that ask only a judge ---------------------------------------------------------------


def answers() -> None:
    rows = [{"id": f"t{i}", "response": f"right {i}"} for i in range(TASKS)]
    Path("answers.json").write_text(json.dumps({"model_name": "m", "model_version": "1", "responses": rows}), encoding="utf-8")
    Path("answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


EVALUATE = ["evaluate", "--dataset", "tasks", "--responses", "answers.json", "--output", "out.json"]
IMPORT = ["import-answers", "answers.jsonl", "--format", "jsonl", "--tasks", "tasks", "--id-field", "id", "--answer-field", "response",
          "--model-name", "m"]


@pytest.mark.parametrize("command", [EVALUATE, IMPORT], ids=["evaluate", "import-answers"])
def test_commands_that_only_ask_a_judge_take_a_time_for_it(slow, capsys, command):
    answers()
    assert main([*command, *JUDGE, "--timeout", "120"]) == 0, capsys.readouterr().err
    assert slow.last() == {"slow_judge": {120.0}}


def test_paste_takes_a_time_for_the_judge(slow):
    from openbench.cli import build_parser
    from openbench.commands.paste import _scoring
    from openbench.dataset import DatasetLoader

    args = build_parser().parse_args(["paste", "--tasks", "tasks", "--model-name", "m", *JUDGE, "--timeout", "90"])
    config = _scoring(args, DatasetLoader.load("tasks"))
    assert {o["timeout_seconds"] for o in config.metric_options.values()} == {90.0}


@pytest.mark.parametrize("command", [EVALUATE, IMPORT], ids=["evaluate", "import-answers"])
def test_a_time_without_a_judge_or_no_time_at_all_is_refused(slow, capsys, command):
    answers()
    assert main([*command, "--metrics", "json_valid", "--timeout", "120"]) == 2
    assert "no selected metric uses one" in capsys.readouterr().err
    for wrong in ("0", "-1", "nan", "inf"):
        assert main([*command, *JUDGE, "--timeout", wrong]) == 2
        assert "--timeout must be a number of seconds above 0" in capsys.readouterr().err
    assert slow.last() == {}


# --- going on with more time ----------------------------------------------------------------------


def test_suite_run_goes_on_with_the_time_that_the_file_says_now(slow, capsys):
    assert main(["suite", "run", write_suite(timeout_seconds=50)]) == 1
    assert slow.last()["slow_judge"] == {50.0}
    write_suite(timeout_seconds=500)
    assert main(["suite", "run", "suite.json"]) == 0, capsys.readouterr().err
    given = slow.last()
    assert given["slow_judge"] == {500.0}
    assert len(ExperimentManager().list_runs()) == 2  # the stopped run was finished, not started again
    assert main(["suite", "report", "suite.json"]) == 0


def test_suite_run_goes_on_with_the_time_of_the_command_and_says_it_again(slow, capsys):
    write_suite()
    assert main(["suite", "run", "suite.json", "--timeout", "60"]) == 1
    assert "openbench suite run suite.json --timeout 60" in capsys.readouterr().err
    assert main(["suite", "run", "suite.json", "--timeout", "500"]) == 0
    assert slow.last()["slow_judge"] == {60.0, 500.0}


def test_suite_run_goes_on_with_the_other_settings_of_the_judges_pace(slow, monkeypatch):
    from openbench.metrics.checklist_judge import ChecklistJudge

    assert main(["suite", "run", write_suite(concurrency=3, max_requests_per_minute=60_000)]) == 1
    seen = []
    usual = ChecklistJudge.prepare

    def prepare(self, *args, **options) -> None:
        seen.append((self._execution_config.concurrency, self._execution_config.max_requests_per_minute))
        usual(self, *args, **options)

    monkeypatch.setattr(ChecklistJudge, "prepare", prepare)
    assert main(["suite", "run", write_suite(timeout_seconds=500)]) == 0
    assert set(seen) == {(1, None)}


@pytest.mark.parametrize("repetitions", ["1", "3"])
def test_pick_goes_on_with_the_time_of_the_command(slow, capsys, repetitions):
    assert main([*PICK, "--repetitions", repetitions]) == 1
    slow.last()
    assert main([*PICK, "--repetitions", repetitions, "--timeout", "300"]) == 0, capsys.readouterr().err
    given = slow.last()
    assert given["slow_judge"] == {300.0}


@pytest.mark.parametrize(("repetitions", "option"), [("1", []), ("1", ["--missing-marks"]), ("2", [])], ids=str)
def test_runs_resume_takes_another_time_and_says_it_again(slow, capsys, repetitions, option):
    assert main([*RUN, "--repetitions", repetitions]) == 1
    record = ExperimentManager().list_runs()[0]
    resume = ["runs", "resume", record.repeat_group_id or record.run_id, *option, "--timeout"]
    slow.last()
    capsys.readouterr()
    assert main([*resume, "40"]) == 1
    assert "--timeout 40" in "".join(capsys.readouterr())
    assert slow.last()["slow_judge"] == {40.0}
    assert main([*resume, "400"]) == 0, capsys.readouterr().err
    given = slow.last()
    assert given["slow_judge"] == {400.0}
    assert given.get("slow_model", {400.0}) == {400.0}  # asked only for the second repetition


def test_runs_resume_without_a_time_keeps_the_stored_one(slow):
    assert main([*RUN, "--timeout", "70"]) == 1
    slow.last()
    assert main(["runs", "resume", only_run(), "--missing-marks"]) == 1
    assert slow.last() == {"slow_judge": {70.0}}


def test_another_judge_gets_the_time_too(slow):
    assert main([*RUN, "--timeout", "150"]) == 0
    first = only_run()
    slow.last()
    slow.needs["slow_judge"] = 200.0
    assert main(["runs", "resume", first, "--judge-model", "slow_judge=k", "--timeout", "250"]) == 0
    assert slow.last() == {"slow_judge": {250.0}}


def test_runs_resume_refuses_a_time_that_is_none(slow, capsys):
    for wrong in ("0", "nan"):
        assert main(["runs", "resume", "run_000000000000", "--timeout", wrong]) == 2
        assert "--timeout" in capsys.readouterr().err


# --- a run with more time is still the same test ---------------------------------------------------


def test_runs_stay_comparable_and_are_used_again_when_only_the_time_differs(slow, capsys):
    slow.needs["slow_judge"] = 1.0
    assert main(PICK) == 0
    slow.last()
    assert main([*PICK, "--timeout", "300"]) == 0
    assert slow.last() == {}  # complete stored answers and marks to the same test
    judged = {"provider": "p", "model": "m"}
    paced = {**judged, "timeout_seconds": 9, "concurrency": 2, "max_requests_per_minute": 5}
    assert comparable_options(paced) == comparable_options(judged)
    assert comparable_options({**paced, "per_point": True}) != comparable_options(judged)


def test_the_pace_reaches_options_that_two_metrics_share():
    config = EvaluationConfig(
        metric_names=["checklist_solved", "f1"], metric_options={"checklist": {"model": "m"}, "f1": {"model": "x"}}
    )
    assert with_judge_pace(config, {"timeout_seconds": 90.0}).metric_options == {
        "checklist": {"model": "m", "timeout_seconds": 90.0}, "f1": {"model": "x"},
    }
    assert config.metric_options["checklist"] == {"model": "m"}  # a copy


# --- Ollama's cloud models ------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "cloud"), [
    ("gpt-oss:120b-cloud", True), ("minimax-m2:cloud", True), ("someone/model:Cloud", True),
    ("llama3.2:3b", False), ("llama3.2", False), ("my-cloud", False), ("cloud", False), ("cloudy:3b", False),
    ("model:3b-cloudy", False),
])
def test_an_ollama_cloud_model_is_told_by_its_name(name, cloud):
    assert is_ollama_cloud(name) is cloud
    assert ("this computer" not in place_of("ollama", OLLAMA, name)) is cloud
    assert ("Ollama's servers" in place_of("ollama", OLLAMA, name)) is cloud


def test_the_address_of_another_computer_is_shown_as_it_is():
    assert place_of("ollama", "https://ollama.example.com", "m:cloud") == "https://ollama.example.com"


CLOUD = "ollama/gpt-oss:120b-cloud"


def test_the_plan_of_pick_says_that_a_cloud_model_isnt_here(slow, capsys):
    assert main(["pick", "--tasks", "tasks", "--provider", "ollama", "--models", "llama3.2:3b", "gpt-oss:120b-cloud",
                 "--judge-model", "ollama=minimax-m2:cloud", "--dry-run"]) == 0
    lines = {line.split(": the tasks")[0].strip(): line for line in capsys.readouterr().out.splitlines() if ": the tasks" in line}
    assert "(this computer)" in lines["ollama/llama3.2:3b"]
    for who in (CLOUD, "ollama/minimax-m2:cloud (judge)"):
        assert "this computer" not in lines[who] and "passed on to Ollama's servers" in lines[who]


def test_run_evaluate_and_import_say_it_too(slow, capsys):
    answers()
    judge = ["--judge-model", "ollama=minimax-m2:cloud"]
    assert main(["run", "--dataset", "tasks", "--provider", "ollama", "--model", "gpt-oss:120b-cloud", *judge, "--dry-run"]) == 0
    assert capsys.readouterr().out.count("passed on to Ollama's servers") == 2
    assert main([*IMPORT, *judge, "--dry-run"]) == 0
    out = "".join(capsys.readouterr())
    assert "passed on to Ollama's servers" in out and "this computer" not in out


def test_a_cloud_model_without_a_price_is_named_before_the_run(slow):
    """At a terminal, `pick` asks before a model that isn't on this computer and has no price."""
    from openbench.pick import Destination, PickPlan

    here = Destination("ollama/m:3b", place_of("ollama", OLLAMA, "m:3b"), "the tasks", "ollama", None)
    away = Destination(CLOUD, place_of("ollama", OLLAMA, CLOUD), "the tasks", "ollama", None)

    class Plan:
        destinations = (here, away)
        unpriced = [here.who, away.who]

    assert PickPlan.unknown_costs.fget(Plan()) == [CLOUD]


def test_a_draft_of_a_checklist_says_where_the_task_goes(slow, capsys):
    assert main(["checklist", "draft", "tasks/t0.md", "--provider", "ollama", "--model", "gpt-oss:120b-cloud", "--dry-run"]) == 0
    assert "passed on to Ollama's servers" in "".join(capsys.readouterr())
