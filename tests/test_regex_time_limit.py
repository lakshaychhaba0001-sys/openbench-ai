"""A pattern that takes too long on an answer doesn't hang a run (v0.6.1)."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from openbench import timed_match
from openbench.cli import main
from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import EvaluationConfig, Evaluator, ModelResponseSet, ResponseItem
from openbench.exceptions import MetricError
from openbench.metrics.regex_match import MAX_TIMEOUTS, TIME_LIMIT_SECONDS, RegexMatchMetric
from openbench.timed_match import PatternTimeoutError, match_span

SLOW = r"^a*a*a*a*a*a*a*a*$"  # each a* tries every length, so 500 letters take longer than anyone can wait
ENDLESS = "a" * 500 + "!"


def _record(pattern, number=0):
    return DatasetRecord(id=f"t{number}", category="c", prompt=f"p{number}", expected_answer="yes", metadata={"answer_pattern": pattern})


@pytest.fixture(autouse=True)
def fresh_helper():
    timed_match._close()
    yield
    timed_match._close()


@pytest.mark.parametrize(("pattern", "flags"), [
    ("b+", 0), ("^b", re.MULTILINE), ("(?i)B(b|$)", 0), (r"\bß|é\b", re.IGNORECASE), ("a|", 0), (r"(?P<x>.)(?P=x)", 0), (".*", re.DOTALL),
    ("\ud83d\ude00", 0), ("x(?=\n)", 0), (r"\d{2,}", re.ASCII),
])
@pytest.mark.parametrize("fullmatch", [False, True])
@pytest.mark.parametrize("text", ["abb\nbb", "É ß", "x\n", "\ud83d\ude00", "😀 ١٢ 12", "\x00\r\n", pytest.param("b" * 100_000, id="long")])
def test_the_same_result_as_re(pattern, flags, fullmatch, text):
    compiled = re.compile(pattern, flags)
    found = (compiled.fullmatch if fullmatch else compiled.search)(text)
    assert match_span(compiled, text, fullmatch=fullmatch, seconds=30) == (found.span() if found else None)
    assert timed_match._helper is not None  # the second Python did it


def test_the_details_are_as_before():
    result = RegexMatchMetric(ignore_case=True).compute_item(_record("WORLD|x"), "Hello world")
    assert (result.score, result.passed) == (1.0, True)
    assert result.details == {"pattern": "WORLD|x", "fullmatch": False, "ignore_case": True, "matched_text": "world"}
    assert RegexMatchMetric().compute_item(_record("WORLD"), "Hello world").details["matched_text"] is None


def test_a_slow_pattern_ends_and_the_next_one_works():
    start = time.monotonic()
    with pytest.raises(PatternTimeoutError):
        match_span(re.compile(SLOW), ENDLESS, fullmatch=False, seconds=0.3)
    assert time.monotonic() - start < 20
    assert match_span(re.compile("b"), "ab", fullmatch=False, seconds=30) == (1, 2)


def test_one_process_for_all_and_a_new_one_if_it_ended():
    compiled = re.compile("b")
    match_span(compiled, "b", fullmatch=False, seconds=30)
    first = timed_match._helper.process
    match_span(compiled, "b", fullmatch=False, seconds=30)
    assert timed_match._helper.process is first
    first.kill()
    first.wait()
    assert match_span(compiled, "ab", fullmatch=False, seconds=30) == (1, 2)
    assert timed_match._helper.process is not first
    timed_match._close()
    assert timed_match._helper is None


def test_what_it_starts_is_fixed_and_no_text_gets_into_it(monkeypatch):
    started = []
    real = subprocess.Popen
    monkeypatch.setattr(timed_match.subprocess, "Popen", lambda command, **options: started.append((command, options)) or real(command, **options))
    for text in ("x\n0 0 4 4\n", "'; import os", "\x00"):
        assert match_span(re.compile(re.escape(text)), text, fullmatch=True, seconds=30) == (0, len(text))
    (command, options), = started
    assert command == [sys.executable, "-I", "-S", "-c", timed_match._HELPER]
    assert set(options) == {"stdin", "stdout", "stderr", "creationflags"}  # no shell


def test_answers_from_several_threads_arent_mixed_up():
    wrong = []

    def ask(number):
        for _ in range(30):
            if match_span(re.compile("b"), "a" * number + "b", fullmatch=False, seconds=30) != (number, number + 1):
                wrong.append(number)

    threads = [threading.Thread(target=ask, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not wrong


@pytest.mark.parametrize("why", ["frozen", "no_python", "another_program", "cant_start", "ends_at_once"])
def test_without_a_second_python_the_match_is_done_here(monkeypatch, why):
    monkeypatch.setattr(timed_match, "_none_here", False)
    started = []
    real = subprocess.Popen

    def popen(command, **options):
        started.append(command)
        if why == "cant_start":
            raise PermissionError("no")
        return real([command[0], "-I", "-S", "-c", "pass"], **options)

    monkeypatch.setattr(timed_match.subprocess, "Popen", popen)
    if why == "frozen":
        monkeypatch.setattr(sys, "frozen", True, raising=False)
    elif why == "no_python":
        monkeypatch.setattr(sys, "executable", None)
    elif why == "another_program":
        monkeypatch.setattr(sys, "executable", "/usr/bin/uwsgi")
    for _ in range(3):
        assert match_span(re.compile("b"), "ab", fullmatch=False, seconds=5) == (1, 2)
    assert len(started) == (1 if why in ("cant_start", "ends_at_once") else 0)  # not tried for every answer


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
def test_a_copy_of_the_process_starts_its_own():
    code = (
        "import os, re, sys\n"
        "from openbench.timed_match import match_span\n"
        "ask = lambda n: match_span(re.compile('b'), 'a' * n + 'b', fullmatch=False, seconds=30) == (n, n + 1)\n"
        "assert ask(1)\n"
        "child = os.fork()\n"
        "if child == 0:\n"
        "    os._exit(0 if all(map(ask, range(50))) else 1)\n"
        "assert all(map(ask, range(50)))\n"
        "sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))\n"
    )
    assert subprocess.run([sys.executable, "-c", code], timeout=120).returncode == 0


def test_the_program_ends_by_itself_and_writes_nothing_else():
    code = (
        "import re\n"
        "from openbench.timed_match import match_span\n"
        "print(match_span(re.compile('b'), 'ab', fullmatch=False, seconds=30))\n"
    )
    done = subprocess.run([sys.executable, "-X", "dev", "-c", code], capture_output=True, text=True, timeout=120)
    assert (done.returncode, done.stdout.split("\n")[0], done.stderr) == (0, "(1, 2)", "")


def _evaluate(metric_options, answers, patterns):
    dataset = Dataset(name="d", source_path="memory://d", version="1", records=[_record(p, i) for i, p in enumerate(patterns)])
    config = EvaluationConfig(metric_names=["regex_match"], metric_options={"regex_match": metric_options})
    return Evaluator(config=config).evaluate(dataset, ModelResponseSet("m", "1", [ResponseItem(f"t{i}", a) for i, a in enumerate(answers)]))


def test_a_run_has_no_result_there_and_says_so():
    result = _evaluate({"time_limit": 0.3}, ["yes", ENDLESS, "no"], ["yes", SLOW, "yes"])
    aggregate = result.aggregate_results["regex_match"]
    assert (aggregate.score, aggregate.total_items, aggregate.evaluated_items) == (0.5, 2, 2)  # not counted as wrong
    assert "regex_match" not in result.individual_results[1].metrics
    said = [w for w in result.warnings if "longer than 0.3 seconds" in w]
    assert len(said) == 1 and "1 task(s)" in said[0] and "t1" in said[0]


def test_a_pattern_for_every_task_is_given_up_after_a_few(monkeypatch):
    asked = []

    def slow(compiled, text, **_options):
        asked.append(text)
        raise PatternTimeoutError

    monkeypatch.setattr("openbench.metrics.regex_match.match_span", slow)
    result = _evaluate({}, [ENDLESS] * 9 + [""], [SLOW] * 10)
    assert len([text for text in asked if text.strip()]) == MAX_TIMEOUTS
    # An answer without text still counts as not solved.
    assert result.aggregate_results["regex_match"].evaluated_items == 1
    assert any("9 task(s) took longer than 10 seconds" in w and "and 4 more" in w for w in result.warnings)


def test_many_slow_patterns_together_have_an_end(monkeypatch):
    given = []

    def slow(compiled, text, *, fullmatch, seconds):
        given.append(seconds)
        clock[0] += seconds
        raise PatternTimeoutError

    clock = [0.0]
    monkeypatch.setattr("openbench.metrics.regex_match.match_span", slow)
    monkeypatch.setattr("openbench.metrics.regex_match.time.monotonic", lambda: clock[0])
    metric = RegexMatchMetric()
    for i in range(15):
        assert metric.compute_item(_record(f"{SLOW}|{i}"), ENDLESS) is None
    assert given == [10.0] * 10 + [1.0] * 5
    assert "longer than 10 seconds, or than 1 second after many slow ones, or too much memory" in metric.evaluation_warnings("m")[0]


#: Takes gigabytes within a second, also for a text of one letter.
HUNGRY = r"(?:(?:(?:(?:a?){999}){999}){999}){999}x"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="only Linux keeps to a memory limit for one process")
def test_a_pattern_that_fills_the_memory_ends_only_the_second_python():
    with pytest.raises(PatternTimeoutError):
        match_span(re.compile(HUNGRY), "y", fullmatch=False, seconds=60)
    assert match_span(re.compile("b"), "ab", fullmatch=False, seconds=30) == (1, 2)


def test_a_match_that_ends_the_second_python_isnt_done_here(monkeypatch):
    monkeypatch.setattr(timed_match, "_HELPER", timed_match._HELPER.replace("found = ", "sys.exit() if text == 'end' else None; found = "))
    with pytest.raises(PatternTimeoutError):
        match_span(re.compile("e"), "end", fullmatch=False, seconds=30)
    assert match_span(re.compile("b"), "ab", fullmatch=False, seconds=30) == (1, 2)


@pytest.mark.skipif(os.name == "nt", reason="needs a signal")
def test_the_second_python_ends_by_itself_if_this_program_was_ended():
    code = (
        "import re, sys, threading, time\n"
        "from openbench import timed_match as t\n"
        "def tell():\n"
        "    while t._helper is None: time.sleep(0.05)\n"
        "    print(t._helper.process.pid, flush=True)\n"
        "threading.Thread(target=tell, daemon=True).start()\n"
        f"t.match_span(re.compile({SLOW!r}), {ENDLESS!r}, fullmatch=False, seconds=2)\n"
    )
    program = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    pid = int(program.stdout.readline())
    program.kill()
    program.communicate()
    end = time.monotonic() + 30
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
            state = Path(f"/proc/{pid}/stat")
            if state.exists() and state.read_text().split()[2] == "Z":
                return  # ended, and nobody collects it here
        except ProcessLookupError:
            return
        time.sleep(0.2)
    os.kill(pid, signal.SIGKILL)
    pytest.fail("the second Python went on")


def test_checking_the_tasks_has_the_limit_too():
    """Each pattern is tried on a text without letters first, to choose the version."""
    start = time.monotonic()
    metric = RegexMatchMetric(time_limit=0.3)
    metric.check_records([_record(r"(?:(?:|\s|a)(?:|\s|b)){40}x(?:){9}|(?:(?:(?:(?:){9999}){9999}){9999}){9999}y")])
    assert metric.version == "0.1.0" and time.monotonic() - start < 60


def test_every_model_starts_anew():
    metric = RegexMatchMetric()
    metric._timeouts[SLOW] = MAX_TIMEOUTS
    metric._without_result.append("t0")
    metric.prepare_items([])
    assert metric.evaluation_warnings("m") == []
    assert metric.compute_item(_record(SLOW), "aaa").passed


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf"), True, "5", None, 3601])
def test_a_time_limit_that_is_none(limit):
    with pytest.raises(MetricError, match="time_limit"):
        RegexMatchMetric(time_limit=limit)


def test_the_limit_is_far_above_what_a_pattern_needs():
    assert TIME_LIMIT_SECONDS == 10.0
    assert "time_limit" not in RegexMatchMetric().config_summary()  # runs stay comparable with older ones
    assert RegexMatchMetric.version == "0.1.0"


def test_the_verdict_names_what_helps_and_no_judge(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tasks.jsonl").write_text("".join(
        f'{{"id": "t{i}", "category": "c", "prompt": "Say {i}", "expected_answer": "x", "metadata": {{"answer_pattern": "yes"}}}}\n'
        for i in range(8)
    ), encoding="utf-8")

    def slow_on_one(compiled, text, **_options):
        if "slow" in text:
            raise PatternTimeoutError
        return (0, 1)

    monkeypatch.setattr("openbench.metrics.regex_match.match_span", slow_on_one)
    for name in ("one", "two"):
        (tmp_path / f"{name}.jsonl").write_text("".join(
            f'{{"q": "Say {i}", "a": "{"slow" if name == "one" and i == 3 else "yes"}"}}\n' for i in range(8)
        ), encoding="utf-8")
        assert main(["import-answers", f"{name}.jsonl", "--format", "jsonl", "--tasks", "tasks.jsonl", "--question-field", "q",
                     "--answer-field", "a", "--model-name", name, "--metrics", "regex_match"]) == 0
    runs = [path.name for path in (tmp_path / "experiments").iterdir() if path.name.startswith("run_")]
    capsys.readouterr()
    main(["verdict", "--runs", *runs, "--gap", "0.1", "--metric", "regex_match"])
    page = capsys.readouterr().out
    assert "1 of one's 8 answers has no mark" in page and "write the answer_pattern of these tasks in a simpler way" in page
    assert "--judge-model" not in page and "The judge did reply" not in page
