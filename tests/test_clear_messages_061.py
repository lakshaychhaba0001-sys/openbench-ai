"""Clear messages where there was an unclear error, and complete commands to go on with (v0.6.1)."""

from __future__ import annotations

import errno
import io
import json
import shlex
import sys
from pathlib import Path

import pytest

from openbench import cli, interrupt, reporting
from openbench.adapters import MockModelProvider, OllamaAdapter, OpenAICompatibleAdapter
from openbench.adapters.ollama import OllamaConnectionError
from openbench.dataset import DatasetRecord
from openbench.exceptions import ConfigurationError, RunNotWholeError
from openbench.execution import ExecutionConfig
from openbench.experiments import ExperimentManager
from openbench.fileread import read_text
from openbench.terminal import write_every_character


@pytest.fixture(autouse=True)
def _folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("MY_KEY", "k")


def _tasks(count: int = 3) -> str:
    Path("t.jsonl").write_text("".join(
        json.dumps({"id": f"t{i}", "category": "c", "prompt": f"task-{i}", "expected_answer": "yes"}) + "\n" for i in range(count)
    ), encoding="utf-8")
    return "t.jsonl"


def _reply(text: str) -> dict:
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}


def _said(capsys) -> str:
    out, err = capsys.readouterr()
    assert "Unexpected Error" not in out + err and "Traceback" not in out + err
    return out + err


def test_the_command_to_go_on_after_ctrl_c_is_complete(monkeypatch, capsys):
    def request(self, *_, **__):
        event = interrupt.active_event()
        assert event is not None
        event.set()
        return _reply("yes")

    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", request)
    code = cli.main([
        "run", "--dataset", _tasks(), "--provider", "openai_compatible", "--model", "m", "--concurrency", "1",
        "--api-key-env", "MY_KEY", "--cache-dir", "my cache", "--experiments-dir", "my runs",
    ])
    said = _said(capsys)
    assert code == interrupt.EXIT_CODE
    [line] = [line for line in said.splitlines() if "openbench runs resume" in line]
    if sys.platform != "win32":
        words = shlex.split(line[line.index("openbench"):])
        assert words[4:] == ["--api-key-env", "MY_KEY", "--cache-dir", "my cache", "--experiments-dir", "my runs"]
        monkeypatch.setattr(OpenAICompatibleAdapter, "_request", lambda *_, **__: _reply("yes"))
        assert cli.main(words[1:]) == 0


def test_the_command_to_go_on_stays_short_when_nothing_was_given():
    assert cli._resume_options(key=None, judge_key=None, cache_dir=None, experiments_dir=None) == []


def _suite() -> str:
    Path("suite.json").write_text(json.dumps({
        "suite_version": 1, "name": "s", "tasks": _tasks(), "metrics": ["accuracy"], "gap": 0.2,
        "models": [{"id": name, "provider": "mock", "model": name} for name in ("first", "second")],
    }), encoding="utf-8")
    return "suite.json"


@pytest.fixture
def full_disk(monkeypatch):
    """The disk is full when the second run's scores are written."""
    write, left = reporting.write_text, [2]

    def full(path, text, **options):
        if Path(path).name == "evaluation.json":
            left[:] = [count - 1 for count in left]
            if left == [0]:
                raise OSError(errno.ENOSPC, "No space left on device")
        return write(path, text, **options)

    monkeypatch.setattr(reporting, "write_text", full)
    return left


def test_after_a_full_disk_the_suite_says_what_helps(full_disk, monkeypatch, capsys):
    suite = _suite()
    assert cli.main(["suite", "run", suite]) != 0
    said = _said(capsys)
    assert "wasn't stored whole" in said and "--restart" not in said
    assert f"To go on without paying for these answers again: openbench suite run {suite}\n" in said
    full_disk.clear()
    monkeypatch.setattr(MockModelProvider, "generate_one", None)  # nothing is asked again
    assert cli.main(["suite", "run", suite]) in (0, 1)
    said = _said(capsys)
    assert "wasn't stored whole" not in said
    assert "6 of its 6 answers are stored" in said
    assert [record.status for record in ExperimentManager().list_runs()] == ["completed"] * len(ExperimentManager().list_runs())


@pytest.mark.parametrize("content", [None, "", "{", "[]", b"\xe9"])
def test_a_run_without_scores_is_named_in_every_command(content, capsys):
    assert cli.main(["run", "--dataset", _tasks(), "--provider", "mock", "--model", "m"]) == 0
    manager = ExperimentManager()
    [record] = manager.list_runs()
    path = Path("experiments") / record.run_id / "evaluation.json"
    path.unlink()
    if content is not None:
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
    with pytest.raises(RunNotWholeError, match="wasn't stored whole") as caught:
        manager.load_evaluation(record.run_id)
    assert isinstance(caught.value, KeyError) and str(caught.value).startswith("The run '")
    capsys.readouterr()
    assert cli.main(["judge", "--runs", record.run_id, record.run_id, "--judge-provider", "mock", "--judge-model", "j"]) != 0
    said = _said(capsys)
    assert f"The run '{record.run_id}' wasn't stored whole" in said and f"openbench runs resume {record.run_id} scores them" in said
    assert cli.main(["runs", "resume", record.run_id]) == 0
    assert manager.load_evaluation(record.run_id).evaluated_items_count == record.total_items


def test_a_file_in_another_encoding_is_named_with_its_line(capsys):
    Path("bad.txt").write_bytes(b"one\ntwo\ncaf\xe9\n")
    with pytest.raises(ConfigurationError, match=r"^bad\.txt, line 3: not UTF-8 text\. Save the file again as UTF-8\.$"):
        read_text("bad.txt", ConfigurationError)
    for name in ("bad.jsonl", "bad.json", "bad.yaml"):
        Path(name).write_bytes(b"caf\xe9")
    for command in (
        ["run", "--dataset", "bad.jsonl", "--provider", "mock", "--model", "m"], ["validate-dataset", "bad.jsonl"],
        ["inspect-dataset", "bad.jsonl"], ["dataset-stats", "bad.jsonl"], ["dataset-card", "bad.jsonl"],
        ["compare", "--results", "bad.json", "bad.json", "--output", "o.json"],
        ["export", "--input", "bad.json", "--format", "csv", "--output", "o.csv"],
        ["evaluate", "--dataset", _tasks(), "--responses", "bad.json", "--output", "o"],
    ):
        assert cli.main(command) == 1, command
        assert ", line 1: not UTF-8 text" in _said(capsys), command


def test_a_profile_in_another_encoding_is_named(capsys):
    pytest.importorskip("yaml")
    Path("bad.yaml").write_bytes(b"# caf\xe9")
    assert cli.main(["run", "--config", "bad.yaml"]) == 1
    assert "bad.yaml, line 1: not UTF-8 text" in _said(capsys)


def test_files_and_numbers_that_cant_be_right(capsys):
    Path("null.json").write_text("null", encoding="utf-8")
    assert cli.main(["compare", "--results", "null.json", "null.json", "--output", "o.json"]) == 1
    assert "null.json holds no evaluation result" in _said(capsys)
    assert cli.main(["export", "--input", "null.json", "--format", "csv", "--output", "o.csv"]) == 1
    assert "null.json holds no evaluation or comparison result" in _said(capsys)
    assert cli.main(["runs", "list", "--experiments-dir", "null.json"]) == 1
    assert "null.json is a file" in _said(capsys)
    for port in ("65536", "-1", "x"):
        with pytest.raises(SystemExit):
            cli.main(["serve", f"--port={port}"])
        assert "is not a port from 0 to 65535" in _said(capsys)


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), 1e30, 0.0, -1.0])
def test_a_time_that_nobody_can_wait_is_refused(seconds):
    with pytest.raises(ConfigurationError, match="must be positive|is too long"):
        ExecutionConfig(timeout_seconds=seconds)
    with pytest.raises(ConfigurationError, match="must be positive|is too long"):
        OllamaAdapter("m", timeout_seconds=seconds)


def test_a_rate_that_isnt_a_number_is_refused():
    with pytest.raises(ConfigurationError, match="must be positive"):
        ExecutionConfig(max_requests_per_minute=float("nan"))
    assert ExecutionConfig(max_requests_per_minute=float("inf"), timeout_seconds=86400).timeout_seconds == 86400


def test_a_terminal_with_few_characters_gets_codes(monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="ascii"))
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    write_every_character()
    print(json.dumps({"model": "modèle 😀"}, ensure_ascii=False))
    sys.stdout.flush()
    assert json.loads(raw.getvalue().decode("ascii")) == {"model": "modèle 😀"}


def test_an_unknown_provider_is_said_before_where_the_tasks_go(capsys):
    assert cli.main(["run", "--dataset", _tasks(), "--provider", "nope", "--model", "m"]) == 1
    said = _said(capsys)
    assert "Unknown model provider 'nope'" in said and "Who gets your tasks" not in said


def _down(monkeypatch) -> None:
    def request(*_, **__):
        raise ConnectionError("down")

    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", request)


def test_judge_ends_with_1_if_every_request_failed(monkeypatch, capsys):
    for model in ("a", "b"):
        assert cli.main(["run", "--dataset", _tasks(), "--provider", "mock", "--model", model]) == 0
    runs = [record.run_id for record in ExperimentManager().list_runs()]
    judge = ["judge", "--runs", *runs, "--judge-provider", "openai_compatible", "--judge-model", "j", "--resamples", "100",
             "--output", "j.json", "--judge-endpoint"]
    capsys.readouterr()
    _down(monkeypatch)
    assert cli.main([*judge, "https://api.openai.com/v1"]) == 1
    said = _said(capsys)
    assert "First error: down." in said and ".." not in said.split("First error")[1]
    assert "every request to the judge failed" in said and Path("j.json").exists()
    assert "The cost isn't known, because no prices were given (--pricing-file)." in said
    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", lambda *_, **__: _reply("tie"))
    assert cli.main([*judge, "http://localhost:1/v1"]) == 0
    assert "isn't known" not in _said(capsys)


def test_run_says_that_the_cost_isnt_known_only_for_a_model_elsewhere(monkeypatch, capsys):
    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", lambda *_, **__: _reply("yes"))
    unknown = "The cost isn't known, because no prices were given (--pricing-file)."
    run = ["run", "--dataset", _tasks(), "--provider", "openai_compatible", "--model", "m", "--endpoint", "https://api.openai.com/v1"]
    assert cli.main(run) == 0 and unknown in _said(capsys)
    assert cli.main([*run, "--prompt-cost-per-1k", "1", "--completion-cost-per-1k", "1"]) == 0 and unknown not in _said(capsys)
    assert cli.main([*run, "--endpoint", "http://localhost:1/v1"]) == 0 and unknown not in _said(capsys)


def test_pick_doesnt_speak_of_kept_answers_if_there_are_none(monkeypatch, capsys):
    _down(monkeypatch)
    cli.main(["pick", "--tasks", _tasks(), "--provider", "openai_compatible", "--models", "a", "b", "--gap", "0.2", "--yes"])
    said = _said(capsys)
    assert "No model gave an answer. The same command asks for all of them again." in said and "kept in the cache" not in said


def test_plan_takes_the_format_from_the_ending(capsys):
    plan = ["plan", "--baseline-accuracy", "0.7", "--difference", "0.05"]
    for name, start in (("p.html", "<!doctype html>"), ("p.json", "{"), ("p.md", "# OpenBench"), ("p.txt", "# OpenBench")):
        assert cli.main([*plan, "--output", name]) == 0
        assert Path(name).read_text(encoding="utf-8").startswith(start)
    assert cli.main([*plan, "--output", "q.html", "--format", "markdown"]) == 0
    assert Path("q.html").read_text(encoding="utf-8").startswith("# OpenBench")


def test_an_address_that_isnt_ollama_is_said(monkeypatch):
    class Page(io.BytesIO):
        status, headers = 200, {}

    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **__: Page(b"<html>Sign in</html>"))
    with pytest.raises(OllamaConnectionError, match="not valid JSON.*Is this the address of an Ollama server"):
        OllamaAdapter("m").generate_one(DatasetRecord(id="t", category="c", prompt="p", expected_answer="x"))
