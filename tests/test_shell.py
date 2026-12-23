"""Commands that are printed for people to paste."""

from openbench.shell import command_line


def test_a_windows_path_is_not_put_in_single_quotes():
    words = ["openbench", "verdict", "--people", r"C:\tests\review\report.json"]
    assert command_line(words, windows=True) == r"openbench verdict --people C:\tests\review\report.json"
    words[-1] = r"C:\my tests\report.json"
    assert command_line(words, windows=True) == r'openbench verdict --people "C:\my tests\report.json"'


def test_other_systems_get_shell_quotes():
    assert command_line(["openbench", "verdict", "--people", "my tests/r.json"], windows=False) == (
        "openbench verdict --people 'my tests/r.json'"
    )
