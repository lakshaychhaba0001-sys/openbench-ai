"""Commands that are printed for people to paste."""

import shlex
import subprocess

import pytest

from openbench.shell import command_line


def test_a_windows_path_is_not_put_in_single_quotes():
    words = ["openbench", "verdict", "--people", r"C:\tests\review\report.json"]
    assert command_line(words, windows=True) == r"openbench verdict --people C:\tests\review\report.json"
    words[-1] = r"C:\my tests\report.json"
    assert command_line(words, windows=True) == r'openbench verdict --people "C:\my tests\report.json"'


@pytest.mark.parametrize("word", ["", "a b", "a b\\", "a\\b c\\\\", 'say "hi" now', 'a b\\"c', "tab\there", "review", "übung"])
def test_windows_quotes_are_those_of_the_standard_library(word):
    assert command_line(["x", word], windows=True) == subprocess.list2cmdline(["x", word])


@pytest.mark.parametrize("word", ["a&b", "a|b", "a>b", "(a)", "a^b"])
def test_signs_that_the_command_prompt_acts_on_are_quoted(word):
    assert command_line(["x", word], windows=True) == f'x "{word}"'


def test_other_systems_get_shell_quotes():
    words = ["openbench", "verdict", "--people", "my tests/r.json"]
    assert command_line(words, windows=False) == "openbench verdict --people 'my tests/r.json'"
    assert shlex.split(command_line(words, windows=False)) == words
