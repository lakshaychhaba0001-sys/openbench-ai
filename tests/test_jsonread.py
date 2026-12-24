"""Files that are too large, nested too deeply or hold a giant number: one plain message, with the file's name (v0.6.0)."""

from __future__ import annotations

import json
import sys

import pytest

from openbench import jsonread, paste, questions
from openbench.cli import main
from openbench.jsonread import read_json, read_limited

DEEP = "[" * 100_000
#: Python 3.10.6 and older have no limit, and read such a number.
GIANT = "9" * 5_000
has_digit_limit = pytest.mark.skipif(not hasattr(sys, "get_int_max_str_digits"), reason="reads every number")


def test_read_json_reads_what_json_loads_reads():
    for text in ('{"a": [1, 2.5, "x", null, true]}', "3", '"[[["'):
        assert read_json(text) == json.loads(text)
    assert read_json('{"a": 1}', lambda pairs: pairs) == [("a", 1)]


def test_read_json_says_where_the_nesting_is():
    with pytest.raises(json.JSONDecodeError, match="nested too deeply") as caught:
        read_json('{"text": "[[[",\n "x": ' + DEEP + "}")
    assert caught.value.lineno == 2


@has_digit_limit
def test_read_json_says_where_the_giant_number_is():
    with pytest.raises(json.JSONDecodeError, match="a number with more than 4300 digits") as caught:
        read_json('{"a": 1,\n\n "x": ' + GIANT + "}")
    assert caught.value.lineno == 3


def test_read_json_leaves_an_error_of_the_hook_as_it_is():
    def hook(pairs):
        raise ValueError("twice")

    with pytest.raises(ValueError, match="^twice$"):
        read_json("{}", hook)


def test_read_limited(tmp_path, monkeypatch):
    path = tmp_path / "a"
    path.write_bytes(b"12345")
    monkeypatch.setattr(jsonread, "MAX_IMPORT_BYTES", 5)
    assert read_limited(path) == b"12345"
    monkeypatch.setattr(jsonread, "MAX_IMPORT_BYTES", 4)
    assert read_limited(path) is None


@pytest.mark.parametrize(
    ("name", "text", "why"),
    [
        ("s.json", '{"suite_version": ' + DEEP, "is not valid JSON: nested too deeply (line 1"),
        pytest.param("s.json", '{"suite_version": ' + GIANT + "}", "a number with more than 4300 digits", marks=has_digit_limit),
        ("s.yaml", "suite_version: " + DEEP, "is not valid YAML: nested too deeply"),
        pytest.param("s.yaml", "suite_version: " + GIANT, "has a value that can't be read", marks=has_digit_limit),
        ("s.yaml", "suite_version: 2026-13-45", "has a value that can't be read"),
    ],
    ids=["nested-json", "giant-json", "nested-yaml", "giant-yaml", "date-yaml"],
)
def test_a_suite_file_that_cannot_be_read(tmp_path, capsys, name, text, why):
    if name.endswith("yaml"):
        pytest.importorskip("yaml")
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    assert main(["suite", "run", str(path), "--dry-run"]) == 2
    error = capsys.readouterr().err
    assert name in error and why in error
    assert len(error) < 600


def test_a_suite_file_that_is_too_large(tmp_path, capsys, monkeypatch):
    path = tmp_path / "s.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(jsonread, "MAX_IMPORT_BYTES", 1)
    assert main(["suite", "run", str(path), "--dry-run"]) == 2
    assert "s.json is larger than 50 MB, too much for a test file" in capsys.readouterr().err


def test_a_file_in_a_task_folder_that_is_too_large(tmp_path, capsys, monkeypatch):
    folder = tmp_path / "tasks"
    folder.mkdir()
    (folder / "refund.md").write_text("Write a reply.", encoding="utf-8")
    (folder / "refund.answer.md").write_text("Dear customer, " * 5, encoding="utf-8")
    monkeypatch.setattr(jsonread, "MAX_IMPORT_BYTES", 20)
    assert main(["validate-dataset", str(folder)]) == 1
    assert "refund.answer.md is larger than 50 MB, too much for one task" in capsys.readouterr().err


def test_an_answer_file_that_cannot_be_read(tmp_path, capsys, monkeypatch):
    folder = tmp_path / "tasks"
    folder.mkdir()
    (folder / "refund.md").write_text("Write a reply.", encoding="utf-8")
    (folder / "refund.answer.md").write_text("Dear customer", encoding="utf-8")
    answers = tmp_path / "answers.json"
    answers.write_text('{"paste": ' + DEEP, encoding="utf-8")
    command = ["paste", "--tasks", str(folder), "--model-name", "m", "--answers", str(answers)]
    assert main(command) != 0
    error = capsys.readouterr().err
    assert "nested too deeply" in error and "answers.json" in error
    monkeypatch.setattr(paste, "MAX_IMPORT_BYTES", 1)
    assert main(command) != 0
    assert "answers.json is larger than 50 MB, too much for a file of pasted answers" in capsys.readouterr().err


def test_a_dataset_line_that_is_nested_too_deeply(tmp_path, capsys):
    path = tmp_path / "d.jsonl"
    path.write_text('{"id": ' + DEEP + "\n", encoding="utf-8")
    assert main(["validate-dataset", str(path)]) == 1
    error = capsys.readouterr().err
    assert "Malformed JSON on line 1: nested too deeply" in error and "d.jsonl" in error


def test_init_takes_a_limited_number_of_questions(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(questions, "MAX_QUESTIONS", 2)
    path = tmp_path / "q.txt"
    path.write_text("One?\nTwo?\nThree?\n", encoding="utf-8")
    assert main(["init", "--dir", str(tmp_path / "new"), "--from", str(path), "--yes"]) != 0
    assert "q.txt has 3 questions, and a test can have 2." in capsys.readouterr().err
    assert not (tmp_path / "new").exists()
