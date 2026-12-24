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
from openbench.performance import PricingConfig
from openbench.suite import SuiteError, parse_suite
from openbench.terminal import is_one_line, library_output, safe_terminal, without_controls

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
    assert is_one_line(text) and without_controls(text) == text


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
    assert all(map(is_one_line, terminal.getvalue().splitlines()))


def test_an_error_message_shows_codes(monkeypatch, tmp_path):
    terminal = _terminal(monkeypatch)
    assert main(["validate-dataset", str(tmp_path / "no\x1b[8m.jsonl")]) == 1
    assert "\\u001b[8m" in terminal.getvalue() and is_one_line(terminal.getvalue().strip())


def _suite(**changes):
    models = [{"id": "a", "provider": "mock", "model": "x"}, {"id": "b", "provider": "mock", "model": "y"}]
    return {"suite_version": 1, "name": "t", "tasks": "tasks/", "gap": 0.2, "models": models, **changes}


#: Names that don't stay on their line.
NOT_ONE_LINE = ["m\nx", "m\r\nx", "m\u2028x", "m\tx", "m\x1b[8m", "m\u202e"]
NOT_ONE_LINE_IDS = ["line-break", "windows-line-break", "line-separator", "tab", "escape", "direction"]


@pytest.mark.parametrize("bad", NOT_ONE_LINE, ids=NOT_ONE_LINE_IDS)
@pytest.mark.parametrize("field", ["id", "provider", "model", "model_version", "endpoint", "api_key_env"])
def test_every_field_of_a_model_in_a_test_file_is_one_line(field, bad):
    data = _suite()
    data["models"][0][field] = bad
    with pytest.raises(SuiteError, match=f"model 1: {field} "):
        parse_suite(data, "t.json")


@pytest.mark.parametrize("bad", NOT_ONE_LINE, ids=NOT_ONE_LINE_IDS)
@pytest.mark.parametrize("field", ["provider", "model", "model_version", "endpoint", "api_key_env", "cache_dir", "currency"])
def test_every_field_of_the_judge_in_a_test_file_is_one_line(field, bad):
    with pytest.raises(SuiteError, match=f"judge: {field} "):
        parse_suite(_suite(judge={"provider": "mock", "model": "j", field: bad}), "t.json")


@pytest.mark.parametrize("bad", NOT_ONE_LINE, ids=NOT_ONE_LINE_IDS)
@pytest.mark.parametrize("field", ["name", "tasks", "system_prompt_file", "pricing_file", "baseline"])
def test_every_name_in_a_test_file_is_one_line(field, bad):
    with pytest.raises(SuiteError, match=f"t.json: {field} "):
        parse_suite(_suite(**{field: bad}), "t.json")


@pytest.fixture
def small(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    record = {"id": "a\nb", "category": "c\nDataset valid: 'other'", "prompt": "p", "expected_answer": "x"}
    (tmp_path / "d.jsonl").write_text(json.dumps(record), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("bad", NOT_ONE_LINE, ids=NOT_ONE_LINE_IDS)
def test_a_model_name_is_one_line_on_the_command_line_too(small, capsys, bad):
    run = ["run", "--dataset", "d.jsonl", "--provider", "mock", "--metrics", "exact_match"]
    for command in (
        [*run, "--model", bad, "--dry-run"], [*run, "--model", bad], [*run, "--model", "m", "--model-version", bad, "--dry-run"],
        ["pick", "--tasks", "d.jsonl", "--models", f"mock={bad}", "mock=y", "--metric", "accuracy", "--dry-run"],
        ["init", "--model", f"mock={bad}", "mock=y"],
    ):
        assert main(command) != 0, command
        shown = capsys.readouterr()
        assert "one line" in shown.err and "Model:" not in shown.out and "Plan" not in shown.out
    assert sorted(path.name for path in small.iterdir()) == ["d.jsonl"]


def test_a_model_name_and_a_currency_in_a_profile_are_one_line(small, capsys):
    pytest.importorskip("yaml")
    profile = {
        "name": "p", "dataset": {"path": "d.jsonl"}, "provider": {"name": "mock", "model": "m"}, "metrics": ["exact_match"],
        "performance": {"pricing": {"prompt_cost_per_1k_tokens": 1, "completion_cost_per_1k_tokens": 1, "currency": "USD"}},
    }
    command = ["run", "--config", "p.yaml", "--dry-run"]
    (small / "p.yaml").write_text(json.dumps(profile), encoding="utf-8")
    assert main(command) == 0
    capsys.readouterr()
    for section, key in ((profile["provider"], "model"), (profile["performance"]["pricing"], "currency")):
        good, section[key] = section[key], "x\nTotal requests: 0"
        (small / "p.yaml").write_text(json.dumps(profile), encoding="utf-8")
        assert main(command) != 0
        shown = capsys.readouterr()
        assert "one line" in shown.err and "Total requests: 0" not in shown.out
        section[key] = good


def test_prices_without_a_currency_still_work():
    assert PricingConfig(1, 1, currency=None).estimate_cost(1000, 0)["estimated_total_cost"] == 1


def test_a_name_from_a_dataset_stays_on_its_line(small, capsys):
    assert main(["validate-dataset", "d.jsonl"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Dataset valid: 'd' (1 records; categories: c\\u000aDataset valid: 'other': 1)"
    ]
    assert main(["inspect-dataset", "d.jsonl"]) == 0
    assert "    * [a\\u000ab] (c\\u000aDataset valid: 'other'): p\n" in capsys.readouterr().out


# -- in a real terminal ------------------------------------------------------------------------

def _reads_keys_itself(terminal):
    """Whether the command edits the line itself. Before that, the system does, and cuts a line at 4,096 bytes."""
    import termios

    return not termios.tcgetattr(terminal)[3] & termios.ICANON


def _talk(command, talk, cwd, *, edits=False):
    """Run a command in a pseudo-terminal. Type each answer when its question is there.

    With ``edits``, the first answer also waits until the command edits the line itself.
    """
    try:
        import pty
    except ImportError:  # Windows
        pytest.skip("needs a pseudo-terminal")
    parent, child = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, "-m", "openbench.cli", *command], stdin=child, stdout=child, stderr=child, cwd=cwd,
        env={**os.environ, "TERM": "xterm", "COLUMNS": "200"}, close_fds=True,
    )
    os.close(child)
    # On a Mac a write waits when the terminal has no room for all of it, while the command waits for its output to be read.
    os.set_blocking(parent, False)
    talk, seen, typing, until = list(talk), b"", b"", time.monotonic() + 60
    try:
        while time.monotonic() < until:
            if talk and not typing and talk[0][0].encode() in seen and (not edits or _reads_keys_itself(parent)):
                seen, typing = seen.replace(talk[0][0].encode(), b"(asked)"), talk.pop(0)[1].encode()
            # Both ways at once: a terminal takes no more input while its output waits to be read.
            can_read, can_write, _ = select.select([parent], [parent] if typing else [], [], 0.1)
            if can_write:
                try:
                    typing = typing[os.write(parent, typing[:512]):]
                except BlockingIOError:  # full: read first, then go on typing
                    pass
            if can_read:
                try:
                    more = os.read(parent, 65536)
                except BlockingIOError:
                    continue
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
    pytest.importorskip("readline")
    long = "x" * 6000
    shown = _talk(
        ["paste", "--tasks", "d.jsonl", "--model-name", "M", "--answers", "a.json", "--metrics", "accuracy", "--note", "n"],
        # The backspace key takes a slip back.
        [("Paste the answer", f"{long}yz\x7f\n/end\n")], one_task, edits=True,
    )
    stored = json.loads((one_task / "a.json").read_text(encoding="utf-8"))
    assert stored["responses"][0]["response"] == long + "y"
    assert "id\\u001b[8m" in shown
    # Only the task's own text: readline itself clears the screen when a long line no longer fits.
    assert "id\x1b" not in shown and "Say it\x1b" not in shown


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
