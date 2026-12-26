"""One text with a line such as "Task 3" before each answer (v0.6.0). All tasks and answers are invented."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from openbench.answer_import import read_answers
from openbench.answer_text import split_at_tasks, tasks_by_number
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.exceptions import ConfigurationError, ResponseValidationError
from openbench.experiments import ExperimentManager

THREE = "Task 1\n\nThe first.\n\nWith two parts.\n\nTask 2\nThe second.\nTask 3\nThe third.\n"


def _tasks(*names: str, jsonl: bool = True) -> str:
    """Tasks in this order, or in a folder."""
    if not jsonl:
        Path("tasks").mkdir()
        for name in names:
            Path("tasks", f"{name}.md").write_text(f"The invented question {name}.", encoding="utf-8")
            Path("tasks", f"{name}.answer.md").write_text("yes", encoding="utf-8")
        return "tasks"
    Path("tasks.jsonl").write_text("".join(json.dumps(
        {"id": name, "category": "c", "prompt": f"The invented question called {name}, which is a little longer.",
         "expected_answer": "first"}) + "\n" for name in names), encoding="utf-8")
    return "tasks.jsonl"


@pytest.fixture(autouse=True)
def _folder(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)


def _read(text: str, tasks: str, **options):
    Path("chat.txt").write_bytes(text.encode())
    return read_answers("chat.txt", "text", DatasetLoader.load(tasks), **{"model_names": ["Model A"], **options})


def _problem(text: str, tasks: str) -> str:
    with pytest.raises(ResponseValidationError) as caught:
        _read(text, tasks)
    return str(caught.value)


@pytest.mark.parametrize("line", [
    "Task 1", "task 1", "TASK 1:", "Task 1.", "Task 1)", "  Task 1  ", "## Task 1", "### **Task 1**", "**Task 1:**", "**Task 1**:",
    "__Task 1__", "> Task 1", "Task 1 -", "Task 1 \u2014", "Task one", "**Task one:**",
])
def test_a_line_that_starts_an_answer(line) -> None:
    split = split_at_tasks(f"{line}\nHello.\n\nTask 2\nBye.", ["one", "two"])
    assert [part.text for part in split.parts] == ["Hello.", "Bye."]
    assert split.before == "" and split.passed_over == []


@pytest.mark.parametrize("line", [
    "Task 1 is done.", "My task 1", "Tasks 1", "Task", "Task 1.5", "Task 1-3 are easy", "Task1", "Multitask 1", "Task force", "Task: 1",
    "Task 1/2",
])
def test_a_line_that_is_part_of_an_answer(line) -> None:
    split = split_at_tasks(f"Task 1\nHello.\n{line}\nTask 2\nBye.")
    assert [part.text for part in split.parts] == [f"Hello.\n{line}", "Bye."]


def test_the_rest_of_a_longer_line_stays_with_the_answer() -> None:
    split = split_at_tasks("Task 1: $3.95\n\n**Task 2:** We are sorry.\nReally.\n### Task 3 Returns\nYes.")
    assert [(part.line, part.name, part.text) for part in split.parts] == [
        (1, "1", "$3.95"), (3, "2", "We are sorry.\nReally."), (5, "3", "Returns\nYes.")]


def test_longer_lines_dont_cut_a_text_that_has_the_short_ones() -> None:
    """An answer can be a plan with tasks of its own."""
    split = split_at_tasks("Task 1\nMy plan:\nTask 1: call them\nTask 2: write\n\nTask 2\nDone.\nTask three")
    assert [part.text for part in split.parts] == ["My plan:\nTask 1: call them\nTask 2: write", "Done.\nTask three"]
    assert split.passed_over == [(3, "Task 1: call them"), (4, "Task 2: write"), (8, "Task three")]


@pytest.mark.parametrize("numbers, ids, expected", [
    pytest.param([1, 3], ["s_001", "s_002", "s_003"], [{1: "s_001", 3: "s_003"}], id="both-readings-agree"),
    pytest.param([1, 2], ["apple", "pear"], [{1: "apple", 2: "pear"}], id="no-numbers-in-the-ids"),
    pytest.param([10, 20], ["q10", "q20"], [{10: "q10", 20: "q20"}], id="only-in-the-ids"),
    pytest.param([1, 2], ["q10", "q20"], [{1: "q10", 2: "q20"}], id="only-as-a-place"),
    pytest.param([1], ["q0", "q1"], [{1: "q1"}, {1: "q0"}], id="two-readings"),
    pytest.param([1, 2], ["q1", "q1b2"], [{1: "q1", 2: "q1b2"}], id="an-id-with-two-numbers"),
    pytest.param([3], ["apple", "pear"], [], id="no-such-task"),
    pytest.param([1, 4], ["0", "1", "2", "3", "4"], [{1: "1", 4: "4"}], id="the-number-is-the-id"),
    pytest.param([1, 2], ["10", "20"], [{1: "10", 2: "20"}], id="ids-that-no-number-names"),
    pytest.param([1, 2], ["2", "3", "4"], [], id="an-id-and-a-place-in-one-text"),
    pytest.param([1, 2], ["1", "2", "apple"], [{1: "1", 2: "2"}], id="some-ids-are-numbers"),
])
def test_what_a_number_can_mean(numbers, ids, expected) -> None:
    assert [tasks for _, tasks in tasks_by_number(numbers, ids)] == expected


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_a_text_gives_each_task_its_answer(newline) -> None:
    imported = _read("\ufeff" + THREE.replace("\n", newline), _tasks("apple", "pear", "plum"))
    (answers,) = imported.response_sets
    assert answers.model_name == "Model A"
    assert answers.response_map == {"apple": "The first.\n\nWith two parts.", "pear": "The second.", "plum": "The third."}
    assert imported.task_lines == [("Task 1", "apple"), ("Task 2", "pear"), ("Task 3", "plum")]
    assert imported.notes == [] and "the task's place in the list" in imported.matched_by


def test_tasks_from_a_folder_are_numbered_as_paste_numbers_them() -> None:
    imported = _read("".join(f"Task {i}\nAnswer {i}\n" for i in range(1, 12)), _tasks("x", *(f"q{n}" for n in range(11, 21)), jsonl=False))
    assert [task for _, task in imported.task_lines] == [*(f"q{n}" for n in range(11, 21)), "x"]


def test_a_number_with_two_meanings_is_never_guessed() -> None:
    tasks = _tasks("q0", "q1", "q2", "q3")
    message = _problem("Task 1\nHello.\nTask 2\nBye.", tasks)
    assert "\"Task 1\" can mean 'q1' (the number in the task's ID) or 'q0' (the task's place in the list)" in message
    assert 'for example "Task q1"' in message
    assert _read("Task q1\nHello.\nTask q2\nBye.", tasks).response_sets[0].response_map == {"q1": "Hello.", "q2": "Bye."}


def test_ids_that_are_only_a_number(capsys) -> None:
    tasks = _tasks("0", "1", "2")
    imported = _read("Task 1\nHello.\nTask 2\nBye.", tasks)
    assert imported.response_sets[0].response_map == {"1": "Hello.", "2": "Bye."}
    assert imported.matched_by == "the line before each answer (the task's ID)"
    message = _problem("Task 1\na\nTask 2\nb\nTask 3\nc", _tasks("2", "3", "4"))
    assert "some of the numbers" in message and "a CSV or JSONL file with the IDs" in message


@pytest.mark.parametrize("line", [
    "Task 3 (refund)", "Task 3 of 20", "Task #3", "- Task 3", "1. Task 3", "* 2) **Task 3**", "Task3", "Task 3 is this:",
    "Task 3: Refund",
])
def test_a_task_line_in_another_form_is_named(line) -> None:
    text = f"Task 1\nHello.\n{line}\nBye.\nTask 2\nYes."
    split = split_at_tasks(text)
    assert [part.name for part in split.parts] == ["1", "2"] and split.passed_over == [(3, line)]
    (note,) = [note for note in _read(text, _tasks("a", "b", "c")).notes if "not as the start of one" in note]
    assert "line 3 (" in note


def test_a_text_with_only_odd_task_lines_names_them() -> None:
    message = _problem("Task 1 (refund)\nHello.\nTask #2\nBye.", _tasks("a", "b"))
    assert "line 1 ('Task 1 (refund)'), line 3 ('Task #2')" in message


@pytest.mark.parametrize("filler", ["*", " ", "_ ", ": ", "#", "1"])
@pytest.mark.parametrize("start", ["task a", "Task 1", "1. ", "- task ", ""])
def test_a_long_line_takes_no_time(start, filler) -> None:
    began = time.perf_counter()
    split_at_tasks(f"{start}{filler * 200_000}x\nTask 2\nHello.", ["a"])
    assert time.perf_counter() - began < 2  # a pattern that tries every length would take minutes


@pytest.mark.parametrize("text, expected", [
    pytest.param("Only an answer.", 'has no line such as "Task 1"', id="no-task-line"),
    pytest.param("Task 1\na\nTask 7\nb", "your 3 tasks have no task 7.", id="too-many"),
    pytest.param("Task 1\na\nTask 1\nb", "chat.txt, line 3: a second answer from 'Model A' to task 'apple' (the first is at line 1)", id="twice"),
    pytest.param("Task 1\na\nTask apple\nb", "line 3: a second answer from 'Model A' to task 'apple'", id="by-number-and-id"),
    pytest.param("Task 1\n\nTask 2\n", "has no answer to any of your tasks", id="nothing-between-the-lines"),
])
def test_problems_stop_the_import(text, expected) -> None:
    assert expected in _problem(text, _tasks("apple", "pear", "plum"))


def test_what_looks_odd_is_said() -> None:
    tasks = _tasks("apple", "pear", "plum")
    question = DatasetLoader.load(tasks).records[1].prompt
    imported = _read(f"Here you are:\n\nTask 3\nThe third.\nTask 2\n{question.upper()}\n\nIt is.\nTask 1\nTask peer\nThe first.", tasks)
    notes = "\n".join(imported.notes)
    assert "The text before the first task line was left out: 'Here you are:'" in notes
    assert "Read as part of an answer, and not as the start of one: line 10 ('Task peer')" in notes
    assert "don't go up from line to line" in notes and "1 answer(s) have the task itself in them: 'pear'" in notes
    empty = _read("Task 1\nHello.\nTask 2\n\nTask 3\nBye.", tasks)
    assert "1 task(s) without an answer in the file: 'pear'" in empty.notes[0]
    assert set(empty.response_sets[0].response_map) == {"apple", "plum"}


def test_options_that_dont_fit_a_text() -> None:
    tasks = _tasks("apple", "pear", "plum")
    with pytest.raises(ConfigurationError, match="Give the name with --model-name"):
        _read(THREE, tasks, model_names=[])
    for option in ({"id_field": "id"}, {"question_field": "q"}, {"model_field": "m", "model_names": []}, {"answer_fields": ["a"]}):
        with pytest.raises(ConfigurationError, match="has no columns"):
            _read(THREE, tasks, **option)
    with pytest.raises(ConfigurationError, match="only applies to a Promptfoo file"):
        _read(THREE, tasks, prompt_label="p")


def test_the_command_shows_every_match_before_it_stores_anything(capsys) -> None:
    tasks = _tasks("apple", "pear", "plum")
    Path("chat.txt").write_text(THREE.replace("The second.", "\x1b[2JThe second."), encoding="utf-8")
    command = ["import-answers", "chat.txt", "--format", "text", "--tasks", tasks, "--model-name", "Model A"]
    assert main([*command, "--dry-run"]) == 0
    out = capsys.readouterr().out
    for number, task, start in ((1, "apple", "'The first. With two parts.'"), (2, "pear", "The second."), (3, "plum", "'The third.'")):
        lines = out.splitlines()
        (at,) = [i for i, line in enumerate(lines) if line.startswith(f"    Task {number} is {task}: ")]
        assert f"question called {task}" in lines[at] and start in lines[at + 1]
    assert "\x1b" not in out and not Path("experiments").exists()
    assert main(command) == 0
    (run,) = ExperimentManager("experiments").list_runs()
    assert run.model_name == "Model A" and run.aggregate_scores["accuracy"] == pytest.approx(1 / 3)
    assert run.generation_configuration["import"]["format"] == "text"
