"""``openbench pick`` for someone who tries it for the first time: money, keys and clear words."""

from __future__ import annotations

import io
import json
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest

from openbench.adapters.openai_compatible import (
    DEFAULT_OPENAI_COMPATIBLE_ENDPOINT,
    OpenAICompatibleAdapter,
)
from openbench.cli import build_parser, main
from openbench.dataset import DatasetRecord

ELSEWHERE = "https://api.example.com/v1"
KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY")


class _Service(BaseHTTPRequestHandler):
    """A stand-in for a hosted service: it answers "Paris", and marks what it gets as a judge."""

    good_key = "right"
    lists_need_key = True
    refuses: tuple[str, ...] = ()
    seen: list[tuple[str, str]] = []

    def log_message(self, *args) -> None:
        pass

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _refused(self) -> bool:
        if self.headers.get("Authorization") == f"Bearer {self.good_key}":
            return False
        self._send(401, {"error": {"message": "Incorrect API key"}})
        return True

    def do_GET(self) -> None:
        self.seen.append(("GET", self.path))
        if not (self.lists_need_key and self._refused()):
            self._send(200, {"data": [{"id": "a"}]})

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(("POST", request["model"]))
        if self._refused():
            return
        if request["model"] in self.refuses:
            self._send(401, {"error": {"message": "Incorrect API key"}})
            return
        self._send(200, {
            "choices": [{"message": {"content": "Paris"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        })


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(_Service, "seen", [])
    monkeypatch.setattr(_Service, "lists_need_key", True)
    monkeypatch.setattr(_Service, "refuses", ())
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def _folder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    for name in KEYS:
        monkeypatch.delenv(name, raising=False)
    Path("tasks").mkdir()
    for i in range(6):
        Path(f"tasks/t{i}.md").write_text(f"What is the capital of France? Version {i}", encoding="utf-8")
        Path(f"tasks/t{i}.answer.md").write_text("Paris", encoding="utf-8")


def pick(*words: str, models=("a", "b"), provider: str = "openai_compatible") -> int:
    return main(["pick", "--tasks", "tasks", "--gap", "0.3", "--resamples", "100", "--models", *models,
                 "--provider", provider, *words])


def at(service: str) -> tuple[str, ...]:
    return "--endpoint", service, "--api-key-env", "OPENAI_API_KEY"


def asked() -> list[str]:
    return [model for kind, model in _Service.seen if kind == "POST"]


# --- a key that isn't accepted -----------------------------------------------------------------


def test_a_wrong_key_is_told_before_any_task_is_sent(service, capsys, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    assert pick(*at(service)) == 2
    err = capsys.readouterr().err
    assert "Error: openai_compatible/a: Request to" in err and "was rejected (HTTP 401): Incorrect API key" in err
    assert "OPENAI_API_KEY" in err and "No task was sent." in err
    assert _Service.seen == [("GET", "/v1/models")]  # both models use one key, so one look is enough
    assert not Path("experiments").exists()


def test_a_right_key_changes_nothing(service, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "right")
    assert pick(*at(service)) == 0
    assert asked() == ["a"] * 6 + ["b"] * 6


def test_a_key_that_shows_as_wrong_only_later_is_tried_once(service, capsys, monkeypatch):
    monkeypatch.setattr(_Service, "lists_need_key", False)
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    assert pick(*at(service)) == 1
    err = capsys.readouterr().err
    assert "Stopped, because the API key for openai_compatible/a wasn't accepted. Not asked: openai_compatible/b." in err
    assert "Not complete: openai_compatible/a (0 of 6 answered)" in err
    assert asked() == ["a"]


def test_a_refusal_in_the_middle_stops_there(service, capsys, monkeypatch):
    monkeypatch.setattr(_Service, "refuses", ("b",))
    monkeypatch.setenv("OPENAI_API_KEY", "right")
    assert pick(*at(service), "--max-cost", "5", "--pricing-file", prices(), models=("a", "b", "c")) == 1
    assert asked() == ["a"] * 6 + ["b"]
    assert "the API key for openai_compatible/b wasn't accepted. Not asked: openai_compatible/c." in capsys.readouterr().err


def test_run_doesnt_repeat_a_refused_key_either(service, capsys, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    assert main(["run", "--dataset", "tasks", "--provider", "openai_compatible", "--model", "a", "--endpoint", service,
                 "--metrics", "accuracy"]) == 1
    assert asked() == ["a"]
    assert "6 item(s) failed" in capsys.readouterr().err


# --- which service -----------------------------------------------------------------------------


def models_of(*words: str) -> list[tuple[str, str, str]]:
    from openbench.commands.pick import _models

    args = build_parser().parse_args(["pick", "--tasks", "tasks", "--models", *words])
    return [(m.label, m.provider.endpoint, m.provider._api_key_env) for m in _models(args)]


def test_openai_means_openai():
    assert models_of("openai=x", "openai_compatible=y") == [
        ("openai_compatible/x", "https://api.openai.com/v1", "OPENAI_API_KEY"),
        ("openai_compatible/y", DEFAULT_OPENAI_COMPATIBLE_ENDPOINT, "OPENAI_API_KEY"),  # a gateway here may ask for it
    ]
    assert [m[1] for m in models_of("openai=x", "openai=y", "--endpoint", "https://api.example.com/v1")] == [
        "https://api.example.com/v1"
    ] * 2


def test_one_key_never_goes_to_two_places(capsys, monkeypatch):
    monkeypatch.setenv("MY_KEY", "k")
    assert pick("--api-key-env", "MY_KEY", models=("openai=x", "openai_compatible=y")) == 2
    err = capsys.readouterr().err
    assert "--api-key-env names one key, and these models are not all in one place" in err
    assert "with an api_key_env for each" in err
    # In one place, one key is right.
    assert {m[1:] for m in models_of("openai=x", "openai=y", "--api-key-env", "MY_KEY")} == {
        ("https://api.openai.com/v1", "MY_KEY")
    }
    assert {m[1:] for m in models_of("openai=x", "openai_compatible=y", "--endpoint", ELSEWHERE,
                                     "--api-key-env", "MY_KEY")} == {(ELSEWHERE, "MY_KEY")}


def keys_of(*words: str) -> tuple[set[str | None], str | None]:
    """The key variables of the models and of the judge."""
    from openbench.cache import ResponseCache
    from openbench.commands.pick import _plan
    from openbench.evaluator import Evaluator
    from openbench.experiments import ExperimentManager
    from openbench.pick import _judge_adapters

    args = build_parser().parse_args(["pick", "--tasks", "tasks", *words])
    plan = _plan(args, ExperimentManager(), ResponseCache(enabled=False))
    [judge] = _judge_adapters(Evaluator(config=plan.evaluation)).values()
    return {m.model.provider._api_key_env for m in plan.models}, judge._api_key_env


@pytest.mark.parametrize(("words", "models", "judge"), [
    # OpenAI's key goes to OpenAI and to servers on this computer, whoever is there.
    (["--models", "openai=x", "openai=y", "--judge-model", "j"], "OPENAI_API_KEY", "OPENAI_API_KEY"),
    (["--models", "openai=x", "openai=y", "--judge-model", "openai=j"], "OPENAI_API_KEY", "OPENAI_API_KEY"),
    (["--models", "openai_compatible=x", "openai_compatible=y", "--judge-model", "openai=j"], "OPENAI_API_KEY",
     "OPENAI_API_KEY"),
    (["--models", "openai=x", "openai=y", "--endpoint", ELSEWHERE, "--judge-model", "openai=j"], None, "OPENAI_API_KEY"),
    (["--models", "openai=x", "openai=y", "--judge-model", "j", "--judge-endpoint", ELSEWHERE], "OPENAI_API_KEY", None),
    # A key named for one of them stays there, unless both are in one place.
    (["--models", "openai=x", "openai=y", "--api-key-env", "MINE", "--judge-model", "j"], "MINE", "OPENAI_API_KEY"),
    (["--models", "openai=x", "openai=y", "--api-key-env", "MINE", "--judge-model", "openai=j"], "MINE", "MINE"),
    (["--models", "openai=x", "openai=y", "--endpoint", ELSEWHERE, "--api-key-env", "MINE", "--judge-model", "j",
      "--judge-endpoint", ELSEWHERE + "/v2"], "MINE", "MINE"),
    (["--models", "openai=x", "openai=y", "--endpoint", ELSEWHERE, "--judge-model", "openai=j",
      "--judge-api-key-env", "HERS"], None, "HERS"),
])
def test_each_key_goes_only_where_it_belongs(words, models, judge, monkeypatch):
    checklists()
    assert keys_of(*words) == ({models}, judge)


def test_the_plan_says_who_gets_no_key(capsys):
    checklists()
    words = ("--endpoint", ELSEWHERE, "--judge-model", "j", "--judge-endpoint", ELSEWHERE, "--dry-run")
    assert pick(*words) == 0
    out = capsys.readouterr().out
    assert ("Note: openai_compatible/a at api.example.com gets no API key. If it needs one, name its variable with "
            "--api-key-env, or with api_key_env in a test file.") in out
    assert "Note: openai_compatible/j (judge) at api.example.com gets no API key." in out and "--judge-api-key-env" in out
    assert pick(*words, "--api-key-env", "MINE") == 0
    assert "gets no API key. If" not in capsys.readouterr().out
    assert pick("--dry-run", "--judge-model", "j") == 0  # on this computer
    assert "gets no API key" not in capsys.readouterr().out


def test_a_service_that_asks_for_a_key_and_got_none(service, capsys, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "right")  # but nobody said that it is for this address
    monkeypatch.setattr("openbench.judging._THIS_COMPUTER", frozenset())  # as if it were somewhere else
    assert pick("--endpoint", service) == 2
    err = capsys.readouterr().err
    assert "No key was sent, because none is named for this address. Name its variable with --api-key-env" in err
    monkeypatch.setattr(_Service, "lists_need_key", False)
    assert pick("--endpoint", service) == 1
    assert "Stopped, because openai_compatible/a asks for an API key. No key was sent" in capsys.readouterr().err
    assert asked() == ["a"]


def test_a_server_on_this_computer_gets_the_usual_key(service, capsys, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert pick("--endpoint", service) == 2
    assert "No key was sent, because the environment variable OPENAI_API_KEY isn't set." in capsys.readouterr().err
    assert asked() == []
    monkeypatch.setenv("OPENAI_API_KEY", "right")
    assert pick("--endpoint", service) == 0


def test_openai_without_a_key_stops_before_anything_is_sent(capsys):
    assert pick(models=("openai=x", "mock=y")) == 2
    err = capsys.readouterr().err
    assert "the tasks, at https://api.openai.com/v1" in err
    assert "openai_compatible/x needs an API key, and the environment variable OPENAI_API_KEY isn't set." in err


def test_a_judge_at_openai(capsys):
    checklists()
    assert pick("--dry-run", "--judge-model", "openai=j", models=("mock=x", "mock=y")) == 0
    assert "openai_compatible/j (judge): the tasks and every answer, at https://api.openai.com/v1" in capsys.readouterr().out


def test_a_server_that_isnt_there_mentions_hosted_services_only_without_an_endpoint():
    def error(**options) -> str:
        def nobody(*args, **kwargs):
            raise urllib.error.URLError("refused")

        adapter = OpenAICompatibleAdapter("m", **options)
        try:
            with mock.patch("urllib.request.urlopen", nobody):
                adapter.generate_one(DatasetRecord("r", "c", "word", "yes", {}))
        except Exception as exc:
            return str(exc)
        raise AssertionError("no error")

    assert "for OpenAI or another hosted service, give its address with --endpoint." in error()
    assert "hosted service" not in error(endpoint="http://localhost:9/v1")


def _nobody(*args, **kwargs):
    raise urllib.error.URLError("refused")


@pytest.mark.parametrize("provider", ["openai_compatible", "ollama"])
@pytest.mark.parametrize("metric", ["checklist_solved", "llm_judge"])
def test_a_judge_that_isnt_there_names_the_judges_own_option(provider, metric):
    from openbench.metrics import ChecklistSolvedMetric, LLMJudgeMetric

    options = {"provider": provider, "model": "j"}
    judge = (
        ChecklistSolvedMetric(**options).checklist_judge.model if metric == "checklist_solved"
        else LLMJudgeMetric(**options).judge
    )
    with mock.patch("urllib.request.urlopen", _nobody), pytest.raises(Exception, match="refused") as found:
        judge.generate_one(DatasetRecord("r", "c", "word", "yes", {}))
    message = str(found.value)
    assert "--judge-endpoint" in message and " --endpoint" not in message
    assert ("In a test file, that is the endpoint under judge." in message) == (provider == "openai_compatible")


# --- go on? ------------------------------------------------------------------------------------


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def prices(*names: str) -> str:
    rows = {name: {"prompt_cost_per_1k_tokens": 0.001, "completion_cost_per_1k_tokens": 0.001} for name in names or "abc"}
    Path("prices.json").write_text(json.dumps(rows), encoding="utf-8")
    return "prices.json"


@pytest.fixture
def hosted(monkeypatch):
    """Make the stand-in service look like one on the internet, where the plan says where it is."""
    monkeypatch.setattr("openbench.pick._LOCAL_HOSTS", ())
    monkeypatch.setenv("OPENAI_API_KEY", "right")


@pytest.mark.parametrize(("typed", "goes_on"), [
    ("y\n", True), (" YES \n", True), ("n\n", False), ("\n", False), ("", False), ("sure\n", False),
])
def test_an_unknown_cost_is_asked_about_at_a_terminal(typed, goes_on, service, hosted, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", Terminal(typed))
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    assert pick(*at(service)) == (0 if goes_on else 2)
    err = capsys.readouterr().err
    assert "There is no price for openai_compatible/a, openai_compatible/b, so nobody can say what this will cost." in err
    assert "Go on? (y/n)" in err
    assert bool(_Service.seen) == goes_on and ("Nothing was sent." in err) != goes_on


@pytest.mark.parametrize("words", [["--yes"], ["--pricing-file", "prices.json"],
                                   ["--pricing-file", "prices.json", "--max-cost", "5"]])
def test_no_question_when_there_is_nothing_to_ask(words, service, hosted, monkeypatch, capsys):
    prices()
    monkeypatch.setattr(sys, "stdin", Terminal("n\n"))
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    assert pick(*at(service), *words) == 0
    assert "Go on?" not in capsys.readouterr().err


def test_no_question_in_a_script_or_for_a_model_on_this_computer(service, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "right")
    monkeypatch.setattr(sys, "stdin", Terminal("n\n"))
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    assert pick(*at(service)) == 0  # on this computer
    monkeypatch.setattr("openbench.pick._LOCAL_HOSTS", ())
    monkeypatch.setattr(sys, "stdin", io.StringIO("n\n"))  # not a terminal
    assert pick(*at(service), "--fresh") == 0
    assert "Go on?" not in capsys.readouterr().err


# --- words -------------------------------------------------------------------------------------


def checklists() -> None:
    for i in range(6):
        Path(f"tasks/t{i}.checklist.md").write_text("- Says Paris\n", encoding="utf-8")


def test_a_judge_that_fails_isnt_blamed_on_the_model(service, capsys, monkeypatch):
    checklists()
    monkeypatch.setenv("OPENAI_API_KEY", "right")
    assert pick(*at(service), "--judge-model", "judge", "--judge-endpoint", service) == 1
    err = capsys.readouterr().err  # this judge only ever says "Paris"
    assert "Not complete: openai_compatible/a (6 of 6 answered, 0 marked)" in err


def test_a_metric_that_needs_answers_names_an_option_that_exists(capsys):
    checklists()
    for file in Path("tasks").glob("*.answer.md"):
        file.unlink()
    assert pick("--metric", "accuracy", provider="mock") == 2
    err = capsys.readouterr().err
    assert "6 of 6 tasks have only a checklist (for example 't0'). Leave the metric out" in err
    assert "--metrics" not in err


def test_a_judge_isnt_the_only_way_when_there_are_sample_answers(capsys):
    checklists()
    assert pick(provider="mock") == 2
    assert "Or use --metric accuracy, which looks for the sample answers and needs no judge." in capsys.readouterr().err
    Path("tasks/t0.answer.md").unlink()
    assert pick(provider="mock") == 2
    assert "Or use --metric accuracy" not in capsys.readouterr().err


def test_names_with_a_comma(capsys):
    assert pick(models=("small,big",), provider="mock") == 2
    assert "a comparison needs at least two models. Separate the names with a space" in capsys.readouterr().err


def test_the_terminal_gets_the_result_and_the_command_for_the_page(capsys):
    assert pick(provider="mock") == 0
    out, err = capsys.readouterr()
    assert out.startswith("Not settled yet.") and len(out.splitlines()) == 2
    assert "This is test data: the mock provider isn't a real model" in out
    assert "Smallest difference that matters to you: 30 percentage points" in err
    assert "The whole report, without asking a model again:" in err
    command = next(line for line in err.splitlines() if line.startswith("  openbench verdict"))
    assert main(command.split()[1:]) == 0
    assert "<html" in Path("verdict.html").read_text(encoding="utf-8")


# --- the file for the report ---------------------------------------------------------------------


def test_the_report_never_replaces_a_file_it_didnt_make(capsys):
    Path("notes.md").write_text("mine", encoding="utf-8")
    assert pick("--output", "notes.md", provider="mock") == 2
    assert "'openbench pick' didn't make it" in capsys.readouterr().err
    assert not Path("experiments").exists() and Path("notes.md").read_text(encoding="utf-8") == "mine"
    assert pick("--output", "notes.md", "--overwrite", provider="mock") == 0
    assert pick("--output", "notes.md", provider="mock") == 0  # its own page now
    prices()
    Path("prompt.txt").write_text("Be brief.", encoding="utf-8")
    for output, words in (
        ("prices.json", ["--pricing-file", "prices.json"]), ("tasks/t0.md", []),
        ("prompt.txt", ["--variant", "x", "system-prompt-file=prompt.txt"]),
    ):
        assert pick("--output", output, "--overwrite", *words, provider="mock") == 2
        assert "this command reads" in capsys.readouterr().err
