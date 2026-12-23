"""The groups of commands in ``openbench --help`` (v0.6.0)."""

from __future__ import annotations

import argparse
import re

import pytest

from openbench.cli import build_parser, main
from openbench.commands._overview import GROUPS, OTHER_TITLE, OverviewFormatter, group_commands

START = ["init", "pick", "paste", "suite"]


def _parser(*names: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tool", formatter_class=OverviewFormatter)
    subparsers = parser.add_subparsers(dest="command", metavar="command")
    for name in names:
        subparsers.add_parser(name, help=f"Own help of {name}, 100%% its own.")
    group_commands(parser, subparsers)
    return parser


def _groups(text: str) -> dict[str, list[str]]:
    """Read the help text back: the title of each group and the commands under it."""
    found: dict[str, list[str]] = {}
    title = ""
    for line in text.splitlines():
        if re.fullmatch(r"\S.*:", line):
            title = line[:-1]
        elif match := re.match(r"  ([a-z][a-z-]*)(  |$)", line):
            found.setdefault(title, []).append(match.group(1))
    return found


def test_every_command_is_listed_once_and_keeps_its_name() -> None:
    parser = build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices  # noqa: SLF001
    listed = [name for names in _groups(parser.format_help()).values() for name in names]
    assert sorted(listed) == sorted(commands)
    # Everything that 0.5.1 had is still there.
    assert {
        "analyze", "audit-contamination", "cache", "compare", "dataset-card", "dataset-stats", "doctor", "evaluate",
        "export", "history", "import-dataset", "inspect-dataset", "judge", "list-datasets", "metrics", "plan",
        "plugins", "preferences", "providers", "rank", "run", "runs", "serve", "validate-dataset",
    } <= set(commands)


def test_the_starting_points_come_first_once_they_exist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    text = _parser("run", *reversed(START), "doctor").format_help()
    assert list(_groups(text).items()) == [
        ("start here", START), ("answers and scores", ["run"]), ("setup", ["doctor"]),
    ]
    assert re.search(r"\n  init +Try it: a small example test, free and without a key\n", text)

    # A command that doesn't exist yet leaves no trace, and neither does an empty group.
    assert list(_groups(_parser("paste").format_help()).items()) == [("start here", ["paste"])]


def test_a_command_without_a_line_is_listed_last_with_its_own_help() -> None:
    text = _parser("hello", "run").format_help()
    assert list(_groups(text)) == ["answers and scores", OTHER_TITLE]
    assert "Own help of hello, 100% its own." in text
    assert "Own help of run" not in text


def test_every_line_fits_an_80_column_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    names = [name for _, lines in GROUPS for name in lines]
    assert len(names) == len(set(names))
    text = _parser(*names).format_help()
    for _, lines in GROUPS:
        for name, line in lines.items():
            assert f"  {name:<21}{line}\n" in text


def test_an_unknown_command_is_refused_as_before(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["nope"])
    assert stop.value.code == 2
    error = capsys.readouterr().err
    assert "argument command: invalid choice: 'nope'" in error
    assert "usage: openbench [-h] [--version] command ..." in error


def test_the_help_of_a_single_command_is_unchanged(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["runs", "--help"])
    text = capsys.readouterr().out
    assert text.startswith("usage: openbench runs [-h]")
    assert "positional arguments:" in text and "start here" not in text
