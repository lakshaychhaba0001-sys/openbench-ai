"""One word for one thing in the commands added in v0.6.0."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from openbench.cli import build_parser, main
from openbench.report_results import _interval, _score_format

NEW_COMMANDS = ("init", "pick", "paste", "suite", "checklist", "import-answers", "verdict", "review", "results-page")
OLD_WORDS = {
    r"\b\d+ points\b": "a gap is in percentage points; points are the lines of a checklist",
    r"\bsuite file\b": "test file",
    r"(?i)\b(expected|reference) answer\b": "sample answer",
    r"(?i)\bn/a\b": "no price given, not measured or not known",
}


def _parsers(parser: argparse.ArgumentParser, name: str) -> Iterator[tuple[str, argparse.ArgumentParser]]:
    yield name, parser
    for action in parser._actions:  # noqa: SLF001
        if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
            for word, child in action.choices.items():
                yield from _parsers(child, f"{name} {word}".strip())


def test_the_help_of_the_new_commands_keeps_to_the_words() -> None:
    seen = set()
    for name, parser in _parsers(build_parser(), ""):
        if name.split(" ")[0] not in NEW_COMMANDS:
            continue
        seen.add(name.split(" ")[0])
        text = " ".join(parser.format_help().split())
        for pattern, better in OLD_WORDS.items():
            assert not re.search(pattern, text), f"{name}: {better}"
    assert seen == set(NEW_COMMANDS)


def test_judge_says_which_judge_it_is(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["judge", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "which one is better. To have a judge mark each answer against a checklist instead" in text


def test_validate_dataset_counts_tasks_in_a_folder_and_records_in_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "my_tasks"
    folder.mkdir()
    (folder / "capital.md").write_text("What is the capital of France?", encoding="utf-8")
    (folder / "capital.answer.md").write_text("Paris", encoding="utf-8")
    assert main(["validate-dataset", str(folder)]) == 0
    assert capsys.readouterr().out.startswith("Valid: 'my_tasks' (1 task)\n")

    file = tmp_path / "one.jsonl"
    file.write_text(json.dumps({"id": "a", "category": "c", "prompt": "p", "expected_answer": "x"}), encoding="utf-8")
    assert main(["validate-dataset", str(file)]) == 0
    assert capsys.readouterr().out.endswith("one' (1 records; categories: c: 1)\n")


def test_a_results_page_says_why_a_number_is_missing() -> None:
    assert _score_format({"score_kind": "unknown"})(None) == "not measured"
    assert _interval({"score_kind": "binary"}, {"interval": None}) == "not known"
