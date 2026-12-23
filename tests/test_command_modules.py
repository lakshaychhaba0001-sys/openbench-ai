"""Commands added as one file in openbench/commands/ (v0.6.0)."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import pytest

from _cli_inventory import cli_inventory
from openbench import commands
from openbench.cli import build_parser, main

ROOT = Path(__file__).resolve().parents[1]

HELLO = """
NAME = "hello"
def register(subparsers):
    subparsers.add_parser(NAME, help="v0.6.0: Say hello.").add_argument("--code", type=int, default=0)
def handle(args):
    print("hello"); return args.code
"""


@pytest.fixture
def add_module(tmp_path, monkeypatch):
    """Return a function that writes a module into a folder which counts as part of the package."""
    before = set(sys.modules)
    monkeypatch.setattr(commands, "__path__", [*commands.__path__, str(tmp_path)])

    def add(filename: str, source: str) -> None:
        (tmp_path / f"{filename}.py").write_text(source, encoding="utf-8")
        importlib.invalidate_caches()

    yield add
    for name in set(sys.modules) - before:
        if name.startswith("openbench.commands."):
            del sys.modules[name]
            vars(commands).pop(name.rpartition(".")[2], None)


def _subparsers(parser: argparse.ArgumentParser) -> argparse._SubParsersAction:
    return next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))  # noqa: SLF001


def _parser_without_modules() -> argparse.ArgumentParser:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(commands, "discover", list)
        return build_parser()


def check_command_modules() -> None:
    """Raise ValueError if a command module clashes with another command or breaks the rules."""
    subparsers = _subparsers(_parser_without_modules())
    owners = dict.fromkeys(subparsers.choices, "openbench.cli")
    for module in commands.discover():
        if module.NAME in owners:
            raise ValueError(
                f"{module.__name__}: the command '{module.NAME}' already exists in {owners[module.NAME]}."
            )
        before = set(subparsers.choices)
        module.register(subparsers)
        added = set(subparsers.choices) - before
        if not callable(getattr(module, "handle", None)):
            raise ValueError(f"{module.__name__}: handle(args) is missing.")
        if added != {module.NAME}:
            raise ValueError(f"{module.__name__}: register must add only '{module.NAME}', not {sorted(added)}.")
        owners[module.NAME] = module.__name__


def test_the_commands_we_ship_have_names_of_their_own() -> None:
    check_command_modules()


def test_existing_commands_are_unchanged() -> None:
    current = cli_inventory(build_parser())
    for path, actions in cli_inventory(_parser_without_modules()).items():
        assert current[path] == actions, path


def test_new_module_shows_in_help_and_runs(add_module, capsys) -> None:
    add_module("hello", HELLO)
    check_command_modules()

    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    assert stop.value.code == 0
    assert "v0.6.0: Say hello." in capsys.readouterr().out

    assert main(["hello"]) == 0
    assert main(["hello", "--code", "3"]) == 3
    assert capsys.readouterr().out == "hello\nhello\n"


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("ConfigurationError('bad gap')", "Validation/Evaluation Error: bad gap\n"),
        ("FileNotFoundError('no such file')", "Error: no such file\n"),
        ("RuntimeError('broken')", "Unexpected Error: broken\n"),
    ],
)
def test_errors_print_as_for_other_commands(add_module, capsys, error, expected) -> None:
    add_module(
        "hello",
        "from openbench.exceptions import ConfigurationError\n"
        + HELLO.replace('print("hello"); return args.code', f"raise {error}"),
    )
    assert main(["hello"]) == 1
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", expected)


def test_modules_are_sorted_and_helpers_are_skipped(add_module) -> None:
    add_module("zz_last", HELLO.replace('"hello"', '"last"', 1))
    add_module("aa_first", HELLO.replace('"hello"', '"first"', 1))
    add_module("_helper", "raise RuntimeError('a helper is not imported')")
    names = [module.__name__.rpartition(".")[2] for module in commands.discover()]
    assert names == sorted(names)
    assert {"aa_first", "zz_last"} <= set(names)
    assert "_helper" not in names


def test_name_of_an_existing_command_is_an_error_here_only(add_module, capsys) -> None:
    add_module("clash", HELLO.replace('"hello"', '"list-datasets"', 1))
    with pytest.raises(ValueError, match="clash: the command 'list-datasets' already exists in openbench.cli"):
        check_command_modules()
    # Someone using OpenBench still gets the command they know.
    assert main(["list-datasets"]) == 0
    assert "hello" not in capsys.readouterr().out.splitlines()


def test_two_modules_with_one_name_are_an_error(add_module) -> None:
    add_module("hello", HELLO)
    add_module("hello_again", HELLO)
    with pytest.raises(ValueError, match="hello_again: .*'hello' already exists in openbench.commands.hello"):
        check_command_modules()


def test_alias_is_an_error(add_module) -> None:
    add_module("hello", HELLO.replace("add_parser(NAME,", "add_parser(NAME, aliases=['hi'],"))
    with pytest.raises(ValueError, match="must add only 'hello'"):
        check_command_modules()


def test_missing_handle_is_an_error(add_module) -> None:
    add_module("hello", HELLO.partition("def handle")[0])
    with pytest.raises(ValueError, match="hello: handle.* is missing"):
        check_command_modules()


def test_package_goes_into_the_wheel() -> None:
    setuptools = pytest.importorskip("setuptools")
    assert "openbench.commands" in setuptools.find_packages(str(ROOT / "src"))
