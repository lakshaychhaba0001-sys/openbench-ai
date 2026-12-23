"""Commands that are printed for people to paste."""

import ast
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

import openbench
from openbench.exceptions import ConfigurationError, DatasetValidationError
from openbench.questions import explain_text_file, read_questions
from openbench.shell import PUT_IT_HERE, command_line


def test_a_windows_path_is_not_put_in_single_quotes():
    words = ["openbench", "verdict", "--people", r"C:\tests\review\report.json"]
    assert command_line(words, windows=True) == r"openbench verdict --people C:\tests\review\report.json"
    words[-1] = r"C:\my tests\report.json"
    assert command_line(words, windows=True) == r'openbench verdict --people "C:\my tests\report.json"'


@pytest.mark.parametrize("word", ["", "a b", "a b\\", "a\\b c\\\\", "review", "übung"])
def test_windows_quotes_are_those_of_the_standard_library(word):
    assert command_line(["x", word], windows=True) == subprocess.list2cmdline(["x", word])


@pytest.mark.parametrize("word", ["a&b", "a|b", "a>b", "(a)", "a^b"])
def test_signs_that_the_command_prompt_acts_on_are_quoted(word):
    assert command_line(["x", word], windows=True) == f'x "{word}"'


def test_other_systems_get_shell_quotes():
    words = ["openbench", "verdict", "--people", "my tests/r.json"]
    assert command_line(words, windows=False) == "openbench verdict --people 'my tests/r.json'"
    assert shlex.split(command_line(words, windows=False)) == words


@pytest.mark.parametrize(
    "word", ["a$(b)", "$env:X", "a`b", "%PATH%", 'say "hi" now', "a\u201d;b", "a\nb", "a\x1bb"],
    ids=["dollar", "variable", "backtick", "percent", "quote", "curly-quote", "line-break", "control"],
)
def test_a_word_that_quotes_cannot_hold_on_windows_is_left_out(word):
    assert command_line(["openbench", "init", "--from", word], windows=True) == f"openbench init --from {PUT_IT_HERE}"


def test_a_word_that_starts_with_an_at_sign_is_quoted_on_windows():
    assert command_line(["x", "@y", "a@b"], windows=True) == 'x "@y" a@b'


def test_one_percent_sign_is_only_a_sign():
    assert command_line(["x", "50% off.txt"], windows=True) == 'x "50% off.txt"'


@pytest.mark.parametrize("windows", [False, True])
def test_a_path_that_starts_with_a_dash_is_not_read_as_an_option(windows):
    assert command_line(["x", "--from", Path("-q.txt")], windows=windows) == "x --from ./-q.txt"
    assert command_line(["x", Path("a/-q.txt")], windows=windows).endswith("-q.txt")
    assert command_line(["x", "--flag"], windows=windows) == "x --flag"


@pytest.mark.parametrize("name", ["q$(echo x).txt", "q; echo x.txt", "q 'x'.txt"])
def test_what_to_do_with_a_text_file_can_be_copied(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    file = Path(name)
    file.write_text("What?\nWhy?\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError) as shown:
        explain_text_file(file)
    command = str(shown.value).partition("with: ")[2]
    assert command == command_line(["openbench", "init", "--from", file])
    if os.name != "nt":
        assert shlex.split(command) == ["openbench", "init", "--from", name]
    file.write_text('{"id": 1}\n', encoding="utf-8")
    with pytest.raises(ConfigurationError) as shown:
        read_questions(file)
    assert str(shown.value).partition("with: ")[2] == command_line(["openbench", "validate-dataset", file])


#: What may stand in a printed command without ``command_line``: IDs that are checked when they are
#: made and read, numbers, names that OpenBench chose, and words that went through it already.
_CHECKED = {
    "' '.join(names)", "group_id or records[-1].run_id", "rec.run_id", "repeat_group_id",
    "SUITE_NAME", "TASKS_NAME", "folder", "numbers", "test_file", "_shown(tasks)",
    # Replaced by command_line in the change that makes a test go on after a stop.
    "test.suite.path", "args.suite_file", "place",
}
_COMMAND = re.compile(r"openbench (?:[a-z]+(?:-[a-z]+)*\b)(?!:)")


def _unchecked(source: str) -> list[tuple[int, str]]:
    """Every value in an f-string that stands behind ``openbench COMMAND`` and isn't known to be safe."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.JoinedStr):
            continue
        before = ""
        for part in node.values:
            if isinstance(part, ast.Constant):
                before += str(part.value)
                continue
            assert isinstance(part, ast.FormattedValue)
            # The command ends with its line, or with the quotes around it.
            line = re.split(r"[\n]|(?<=\w)[`'<](?=\W|$)", before)[-1]
            value = ast.unparse(part.value)
            if _COMMAND.search(line) and value not in _CHECKED and "command_line(" not in value:
                found.append((part.lineno, value))
            before += "\0"
    return found


def test_the_search_for_unquoted_commands_finds_one():
    assert _unchecked('f"Try: openbench init --from {path}"') == [(1, "path")]
    assert _unchecked('f"{path}: see `openbench init` for {path}"') == []
    assert _unchecked("f\"with: {command_line(['openbench', 'init', path])}\"") == []


def test_no_printed_command_is_put_together_by_hand():
    root = Path(openbench.__file__).parent
    found = [
        f"{file.relative_to(root).as_posix()}:{line}: {{{value}}}"
        for file in sorted(root.rglob("*.py"))
        for line, value in _unchecked(file.read_text(encoding="utf-8"))
    ]
    assert not found, "A file name can hold signs that a terminal acts on. Use openbench.shell.command_line."
