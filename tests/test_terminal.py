"""Control characters in names, answers and messages never reach a terminal."""

import io
import json
import os
import select
import subprocess
import sys
import time

import pytest

from openbench.cli import main
from openbench.suite import SuiteError, parse_suite
from openbench.terminal import has_controls, library_output, safe_terminal, without_controls

NASTY = "a\x1b[8mb\x9b2Jc\x07d\u202ee\rf"


class Terminal(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


def _terminal(monkeypatch):
    """Call this in the test itself: pytest puts its own streams in place after the fixtures."""
    out = Terminal()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", out)
    return out


def test_a_terminal_gets_codes_and_a_file_gets_the_text_itself(monkeypatch):
    terminal = _terminal(monkeypatch)
    with safe_terminal():
        print("tab\tis fine", NASTY, "end\r\nnext line")
        sys.stdout.writelines(["x\x1b", "y\n"])
    assert terminal.getvalue() == (
        "tab\tis fine a\\u001b[8mb\\u009b2Jc\\u0007d\\u202ee\\u000df end\r\nnext line\nx\\u001by\n"
    )
    assert sys.stdout is terminal
    file = io.StringIO()
    monkeypatch.setattr(sys, "stdout", file)
    with safe_terminal():
        assert sys.stdout is file
        print(NASTY)
    assert file.getvalue() == NASTY + "\n"


def test_json_on_a_terminal_stays_json(monkeypatch):
    terminal = _terminal(monkeypatch)
    with safe_terminal():
        print(json.dumps({"name": NASTY}, ensure_ascii=False))
    assert json.loads(terminal.getvalue())["name"] == NASTY


def test_text_in_any_language_stays_as_it_is(monkeypatch):
    terminal = _terminal(monkeypatch)
    text = "Grüße, 你好, नमस्ते, می‌خواهم, 👩‍💻 … “quotes”"
    with safe_terminal():
        print(text)
    assert terminal.getvalue() == text + "\n"
    assert not has_controls(text) and without_controls(text) == text


def test_the_progress_bar_of_a_library_is_left_alone(monkeypatch):
    terminal = _terminal(monkeypatch)
    with safe_terminal():
        with library_output():
            sys.stderr.write("\r 50%\x1b[A")
        sys.stderr.write("\r")
    assert terminal.getvalue() == "\r 50%\x1b[A\\u000d"


@pytest.mark.parametrize("stream", [None, io.StringIO()], ids=["no-stream", "closed"])
def test_a_program_without_a_terminal_still_works(monkeypatch, stream):
    if stream is not None:
        stream.close()
    monkeypatch.setattr(sys, "stdout", stream)
    with safe_terminal():
        assert sys.stdout is stream


def test_the_streams_come_back_after_an_error(monkeypatch):
    terminal = _terminal(monkeypatch)
    with pytest.raises(KeyError), safe_terminal():
        raise KeyError
    assert sys.stdout is terminal and sys.stderr is terminal


def test_a_command_shows_a_datasets_names_as_codes(monkeypatch, tmp_path):
    terminal = _terminal(monkeypatch)
    record = {"id": NASTY, "category": NASTY, "prompt": NASTY, "expected_answer": "x"}
    (tmp_path / "d.jsonl").write_text(json.dumps(record), encoding="utf-8")
    assert main(["inspect-dataset", str(tmp_path / "d.jsonl")]) == 0
    assert "\\u001b[8m" in terminal.getvalue()
    assert not has_controls(terminal.getvalue())


def test_an_error_message_shows_codes(monkeypatch, tmp_path):
    terminal = _terminal(monkeypatch)
    assert main(["validate-dataset", str(tmp_path / "no\x1b[8m.jsonl")]) == 1
    assert "\\u001b[8m" in terminal.getvalue() and not has_controls(terminal.getvalue())


def _suite(**changes):
    models = [{"id": "a", "provider": "mock", "model": "x"}, {"id": "b", "provider": "mock", "model": "y"}]
    return {"suite_version": 1, "name": "t", "tasks": "tasks/", "gap": 0.2, "models": models, **changes}


@pytest.mark.parametrize("bad", ["m\x1b[8m", "m\u202e", "m\nn"], ids=["escape", "direction", "line-break"])
def test_a_test_file_with_control_characters_in_a_name_is_refused(bad):
    data = _suite()
    data["models"][0]["model"] = bad
    if bad == "m\nn":  # a line break can't hide anything
        assert parse_suite(data, "t.json").models[0].model == bad
        return
    with pytest.raises(SuiteError, match="model 1: model has a control character"):
        parse_suite(data, "t.json")
    data = _suite(judge={"provider": "mock", "model": bad})
    with pytest.raises(SuiteError, match="judge: model has a control character"):
        parse_suite(data, "t.json")


# -- in a real terminal ------------------------------------------------------------------------

pty = pytest.importorskip("pty", reason="needs a pseudo-terminal", exc_type=ImportError)


def _talk(command, talk, cwd):
    """Run a command in a pseudo-terminal. Type each answer when its question is there."""
    parent, child = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, "-m", "openbench.cli", *command], stdin=child, stdout=child, stderr=child, cwd=cwd,
        env={**os.environ, "TERM": "xterm", "COLUMNS": "200"}, close_fds=True,
    )
    os.close(child)
    talk, seen, typing, until = list(talk), b"", b"", time.monotonic() + 60
    try:
        while time.monotonic() < until:
            if talk and not typing and talk[0][0].encode() in seen:
                seen, typing = seen.replace(talk[0][0].encode(), b"(asked)"), talk.pop(0)[1].encode()
            # Both ways at once: a terminal takes no more input while its output waits to be read.
            can_read, can_write, _ = select.select([parent], [parent] if typing else [], [], 1)
            if can_write:
                typing = typing[os.write(parent, typing[:512]):]
            if can_read:
                try:
                    more = os.read(parent, 65536)
                except OSError:  # Linux says it like this when the command has ended
                    more = b""
                if not more:
                    return seen.decode("utf-8", "replace")
                seen += more
        pytest.fail(f"no end after a minute: {seen[-2000:]!r}")
    finally:
        os.close(parent)
        process.kill()
        process.wait()


@pytest.fixture
def one_task(tmp_path):
    record = {"id": "id\x1b[8m", "category": "c", "prompt": "Say it\x1b[2J", "expected_answer": "x"}
    (tmp_path / "d.jsonl").write_text(json.dumps(record), encoding="utf-8")
    return tmp_path


def test_paste_still_reads_a_long_line_and_edits_it(one_task):
    pytest.importorskip("readline", exc_type=ImportError)
    long = "x" * 6000
    shown = _talk(
        ["paste", "--tasks", "d.jsonl", "--model-name", "M", "--answers", "a.json", "--metrics", "accuracy", "--note", "n"],
        # The backspace key takes a slip back.
        [("Paste the answer", f"{long}yz\x7f\n/end\n")], one_task,
    )
    stored = json.loads((one_task / "a.json").read_text(encoding="utf-8"))
    assert stored["responses"][0]["response"] == long + "y"
    assert "id\\u001b[8m" in shown
    assert "\x1b[8m" not in shown and "\x1b[2J" not in shown


def test_review_mark_still_takes_what_is_typed(tmp_path):
    task = {
        "schema_version": "0.6.0", "kind": "checklist_review_task", "task_id": "t1", "prompt": "p\x1b[8m",
        "answer": "a\u202e", "points": [{"id": "p1", "text": "one"}, {"id": "p2", "text": "two"}],
    }
    (tmp_path / "tasks.jsonl").write_text(json.dumps(task) + "\n", encoding="utf-8")
    shown = _talk(
        ["review", "mark", ".", "--reviewer", "me"], [("one", "x\x7fy\n"), ("two", "/note fine\nn\n")], tmp_path
    )
    row = json.loads((tmp_path / "marks-me.jsonl").read_text(encoding="utf-8"))
    assert row["points"] == {"p1": "yes", "p2": "no"} and row["note"] == "fine"
    assert "p\ufffd[8m" in shown and "a\ufffd" in shown
