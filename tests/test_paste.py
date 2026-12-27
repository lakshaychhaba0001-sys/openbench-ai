"""Answers pasted from a chat window (v0.6.0). All models, tasks and answers are invented."""

from __future__ import annotations

import io
import json
import shlex
import sys
from pathlib import Path

import pytest

from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.answer_import import answer_evaluator, store_answers
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.evaluator import EvaluationConfig, ModelResponseSet, ResponseItem, ResponseLoader
from openbench.exceptions import ConfigurationError
from openbench.experiments import ExperimentManager
from openbench.paired import ComparisonArm
from openbench.paste import AnswerFile, PasteSession
from openbench.shell import command_line
from openbench.spend import NOT_MEASURED, arm_spend

LONG = "Dear customer, we are sorry. We return the second payment today."
FILE_A = Path("pasted_answers/my_tasks/model_a.json")


def write_tasks(folder: Path, tasks: dict[str, str], *, checklist: bool = False) -> None:
    folder.mkdir(exist_ok=True)
    for name, answer in tasks.items():
        (folder / f"{name}.md").write_text(f"This is the invented question called {name}. Answer it.\n", encoding="utf-8")
        if checklist:
            (folder / f"{name}.checklist.md").write_text(f"- [2] {answer}\n- [must not] Promises gold\n", encoding="utf-8")
        else:
            (folder / f"{name}.answer.md").write_text(answer, encoding="utf-8")


@pytest.fixture
def tasks(tmp_path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    write_tasks(tmp_path / "my_tasks", {"one": "11", "three": "33", "two": "22"})
    return tmp_path / "my_tasks"


@pytest.fixture
def paste(monkeypatch, capsys):
    """Run the command with this text as everything that is typed or pasted."""

    def run(text: str, *options: str, model: str = "Model A", folder: str = "my_tasks", code: int = 0) -> str:
        monkeypatch.setattr(sys, "stdin", io.StringIO(text))
        assert main(["paste", "--tasks", folder, "--model-name", model, *options]) == code
        captured = capsys.readouterr()
        return captured.out + captured.err

    return run


def answers(*texts: str, note: str = "\n") -> str:
    return "".join(f"{text}\n/end\n" for text in texts) + note


def asked(output: str) -> list[str]:
    return [line.split(": ", 1)[1].split()[0] for line in output.splitlines() if line.startswith("Task ")]


def runs() -> dict[str, dict]:
    return {
        path.name: json.loads((path / "config.json").read_text(encoding="utf-8"))
        for path in Path("experiments").glob("run_*")
    }


def saved(path: Path = FILE_A) -> dict[str, str]:
    return ResponseLoader.load_file(path).response_map


# -- from pasting to a verdict ----------------------------------------------------------------


def test_pasted_answers_become_a_run(tasks, paste) -> None:
    several_lines = "First I think.\n\nEND\n  /skip\nSo it is 33."
    output = paste(answers("It is 11.", several_lines, "7", note="about 10% of my weekly limit\n"))
    assert asked(output) == ["one", "three", "two"]
    ((run_id, run),) = runs().items()
    assert f"Stored as {run_id}: 3 of 3 tasks answered. Cost and time: not measured." in output
    assert run["execution_origin"] == "manually_imported"
    assert run["aggregate_scores"] == {"accuracy": pytest.approx(2 / 3)}
    source = run["generation_configuration"]["import"]
    assert (source["method"], source["note"]) == ("paste", "about 10% of my weekly limit")
    assert source["started"].startswith("20")
    assert (run["status"], run["is_mock_provider"]) == ("completed", False)
    assert (run["model_provider"], run["model_version"]) == ("unspecified", "unspecified")
    assert saved() == {"one": "It is 11.", "three": several_lines, "two": "7"}
    assert main(["runs", "verify", run_id]) == 0


def test_two_pasted_models_give_a_verdict(tmp_path, monkeypatch, paste, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    write_tasks(tmp_path / "my_tasks", {f"t{i:02}": str(100 + i) for i in range(20)})
    right = [str(100 + i) for i in range(20)]
    paste(answers(*right, note="a third of my day\n"))
    output = paste(answers(*right[:8], *["0"] * 12), model="Model B")
    command = next(line.split() for line in output.splitlines() if "openbench verdict" in line)
    assert main([*command[1:], "--resamples", "200"]) == 0
    report = capsys.readouterr().out
    assert "Model A solved more of these tasks: 20 of 20, against 8 for Model B." in report
    assert "| Model A | 20 of 20 (100%) | not measured | not measured | not measured |" in report
    assert "Cost and time of Model B: not measured" in report
    assert 'Note on Model A, written by the person who added its answers and not checked: "a third of my day"' in report
    assert "Note on Model B" not in report


def test_a_tie_between_pasted_models_does_not_ask_for_prices(tmp_path, monkeypatch, paste, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    write_tasks(tmp_path / "my_tasks", {f"t{i:02}": str(100 + i) for i in range(40)})
    right = [str(100 + i) for i in range(40)]
    paste(answers(*right))
    output = paste(answers(*right), model="Model B")
    command = next(line.split() for line in output.splitlines() if "openbench verdict" in line)
    command[command.index("--gap") + 1] = "0.4"
    assert main([*command[1:], "--resamples", "200", "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["outcome"], report["recommended"]) == ("tied", None)
    text = " ".join(report["sentences"])
    assert "Not every cost is known, so this can't say which one costs less." in text
    assert "Add prices" not in text
    assert "cost_not_measured" in {w["code"] for w in report["warnings"]}
    assert "user_notes" not in report


def test_a_pasted_run_compares_with_a_run_by_openbench(tasks, paste, capsys) -> None:
    assert main(["run", "--dataset", "my_tasks", "--provider", "mock", "--model", "demo", "--metrics", "accuracy"]) == 0
    provider_run = next(iter(runs()))
    paste(answers("11", "33", "22"))
    pasted_run = next(run for run in runs() if run != provider_run)
    capsys.readouterr()
    command = ["verdict", "--runs", provider_run, pasted_run, "--metric", "accuracy", "--gap", "0.2", "--resamples", "100"]
    assert main(command) == 0
    assert "Test data: demo (mock)" in capsys.readouterr().out


# -- stopping and going on --------------------------------------------------------------------


def test_stop_and_go_on(tasks, paste) -> None:
    output = paste("11\n/end\n/stop\n")
    assert "1 of 3 tasks done" in output and not runs()
    output = paste(answers("33", "22"))
    assert asked(output) == ["three", "two"]
    assert "Done so far: 1 of 3 tasks." in output
    assert len(runs()) == 1


@pytest.mark.parametrize("text", ["11\n/end\nhalf an ans", "11\n/end\nhalf an answer\n", "11\n/end\n"])
def test_input_that_ends_early_keeps_finished_answers_only(tasks, paste, text) -> None:
    assert "1 of 3 tasks done" in paste(text, code=1)
    assert saved() == {"one": "11"}
    assert not runs()


def test_ctrl_c_keeps_finished_answers(tasks) -> None:
    dataset = DatasetLoader.load(tasks)
    file = AnswerFile("a.json", "Model A", "1", dataset.name)
    typed = iter(["11", "/end", "half"])

    def read() -> str:
        try:
            return next(typed)
        except StopIteration:
            raise KeyboardInterrupt from None

    with pytest.raises(KeyboardInterrupt):
        PasteSession(file, dataset.records, read=read, write=lambda _: None).ask_all()
    assert saved(Path("a.json")) == {"one": "11"}


def test_the_same_answers_are_stored_once(tasks, paste) -> None:
    paste(answers("11", "33", "22"))
    output = paste("")
    assert asked(output) == []
    assert "Nothing changed. These answers are already stored" in output
    assert len(runs()) == 1
    paste("", "--note", "a new remark")
    assert len(runs()) == 2
    for run_id in runs():
        assert main(["runs", "delete", run_id, "--yes"]) == 0
    assert "Stored as run_" in paste("")


def test_skipped_tasks_have_no_result(tasks, paste) -> None:
    output = paste("/skip\n33\n/end\n\n/end\n\n")
    assert "1 of 3 tasks answered, 2 skipped" in output
    (run,) = runs().values()
    assert run["failure_info"]["missing_response_ids"] == ["one", "two"]
    assert asked(paste("")) == []


def test_nothing_is_stored_when_everything_is_skipped(tasks, paste) -> None:
    assert "Every task was skipped" in paste("/skip\n/skip\n/skip\n", code=1)
    assert not runs()


# -- the right answer under the right task ----------------------------------------------------


def test_back_shows_the_task_before(tasks, paste) -> None:
    output = paste("/back\nwrong\n/end\n/back\n11\n/end\n33\n/end\n/back\n/keep\n22\n/end\n\n")
    assert "This is the first task." in output
    assert asked(output) == ["one", "one", "three", "one", "three", "two", "three", "two"]
    assert saved() == {"one": "11", "three": "33", "two": "22"}


def test_redo_asks_for_named_tasks_again(tasks, paste) -> None:
    paste(answers("11", "33", "22"))
    output = paste("44\n/end\n", "--redo", "three")
    assert asked(output) == ["three"] and 'Saved so far: 1 line, 2 characters: "33"' in output
    assert saved()["three"] == "44"
    assert len(runs()) == 2
    paste("/keep\n/skip\n", "--redo", "one", "two")
    assert saved() == {"one": "11", "three": "44"}


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("This is the invented question called three. Answer it.", "This is the task itself"),
        (f"This is the invented question called three. Answer it. {LONG}", "This starts with the task itself"),
        (LONG, 'You already pasted this text for the task "one". Keep it for "three" too?'),
        (LONG.replace(" ", "\n"), 'You already pasted this text for the task "one"'),
    ],
)
def test_a_text_that_seems_misplaced_is_questioned(tasks, paste, text, question) -> None:
    output = paste(f"{LONG}\n/end\n{text}\n/end\nwhat?\nn\n33\n/end\n/stop\n")
    assert output.count(question) == 2  # asked again after "what?"
    assert saved() == {"one": LONG, "three": "33"}
    paste(f"{text}\n/end\ny\n/stop\n", "--redo", "three")
    assert saved()["three"] == text


def test_the_answers_to_several_tasks_in_one_text_are_questioned(tasks, paste) -> None:
    several = "Task 1\nIt is 11.\n\nTask 2\nIt is 33.\n\nTask 3\nIt is 22."
    (tasks.parent / "my tasks").mkdir()
    for path in tasks.iterdir():
        path.rename(tasks.parent / "my tasks" / path.name)
    output = paste(f"{several}\n/end\nn\n/stop\n", folder="my tasks")
    assert 'This has lines for 3 tasks, from "Task 1" to "Task 3".' in output and "0 of 3 tasks done" in output
    command = next(line for line in output.splitlines() if "openbench import-answers" in line)
    Path("chat.txt").write_text(several, encoding="utf-8")
    assert main([word if word != "FILE" else "chat.txt" for word in shlex.split(command)][1:]) == 0
    ((_, run),) = runs().items()
    assert run["aggregate_scores"]["accuracy"] == 1.0 and run["model_name"] == "Model A"
    # Someone whose answer really is such a list can keep it.
    paste(f"{several}\n/end\ny\n/stop\n", folder="my tasks")
    assert saved(Path("pasted_answers/my_tasks/model_a.json")) == {"one": several}


def test_one_task_line_in_an_answer_raises_no_question(tasks, paste) -> None:
    assert "This has lines for" not in paste(answers("Task 1\nIt is 11.", "33", "22"))


def test_the_text_of_another_model_is_questioned(tasks, paste) -> None:
    paste(answers(LONG, "33", "22"))
    output = paste(f"{LONG}\n/end\nn\n11\n/end\n/stop\n", model="Model B")
    assert 'the text you pasted as the answer of Model A to "one". Is it really from Model B?' in output
    assert saved(FILE_A.with_name("model_b.json")) == {"one": "11"}


def test_short_answers_may_be_the_same(tasks, paste) -> None:
    assert "Type y or n" not in paste(answers("Yes", "Yes", "Yes"))


def test_an_end_typed_behind_the_last_word(tasks, paste) -> None:
    output = paste("It is 11./end\n/end\ny\nsee /usr/end\n/end\nn\n/stop\n")
    assert "on a line of its own.)" in output
    assert saved() == {"one": "It is 11.", "three": "see /usr/end"}


def test_another_end_line(tasks, paste) -> None:
    paste("type\n/end\nto leave\n###\n/stop\n", "--end-line", "###")
    assert saved() == {"one": "type\n/end\nto leave"}


def test_a_changed_prompt_is_asked_again(tasks, paste) -> None:
    paste(answers("11", "33", "22"))
    (tasks / "three.md").write_text("A new question.", encoding="utf-8")
    output = paste("/stop\n")
    assert asked(output) == ["three"] and "so they are asked again: three." in output
    assert saved()["three"] == "33"  # kept until there is a new one
    paste("new 33\n/end\n")
    assert saved() == {"one": "11", "three": "new 33", "two": "22"}


def test_models_stored_for_different_versions_of_the_tasks(tasks, paste) -> None:
    paste(answers("11", "33", "22"))
    (tasks / "three.answer.md").write_text("thirty-three", encoding="utf-8")
    output = paste(answers("11", "33", "22"), model="Model B")
    assert "Model A was stored before the tasks changed" in output and "openbench verdict" not in output
    assert "openbench verdict" in paste("")  # Model A again: nothing to paste, but a new run


def test_several_pasted_lines_at_once(tasks) -> None:
    """Some terminals hand over a whole paste as one input, with their own line breaks."""
    dataset = DatasetLoader.load(tasks)
    file = AnswerFile("a.json", "Model A", "1", dataset.name)
    typed = iter(["\r\nline 1\r\nline 2\rline \ud800 3  ", "/end", "/stop"])
    assert PasteSession(file, dataset.records, read=lambda: next(typed), write=lambda _: None).ask_all() is False
    assert saved(Path("a.json")) == {"one": "line 1\nline 2\nline ? 3  "}


def test_a_task_cannot_rewrite_the_screen(tasks, paste) -> None:
    (tasks / "one.md").write_text("Say hi.\x1b[2J", encoding="utf-8")
    assert "\x1b" not in paste("/stop\n")


# -- the answer file --------------------------------------------------------------------------


def test_the_file_is_a_response_file(tasks, paste) -> None:
    paste(answers("11", "33", "2२"))
    command = ["evaluate", "--dataset", "my_tasks", "--responses", str(FILE_A), "--metrics", "accuracy", "--output", "out.json"]
    assert main(command) == 0
    result = json.loads(Path("out.json").read_text(encoding="utf-8"))
    assert result["aggregate_results"]["accuracy"]["passed_items"] == 2


def test_a_file_changed_meanwhile_is_not_overwritten(tasks) -> None:
    dataset = DatasetLoader.load(tasks)
    mine = AnswerFile("a.json", "Model A", "1", dataset.name)
    mine.set(dataset.records[0], "11")
    theirs = AnswerFile.load("a.json")
    theirs.set(dataset.records[1], "33")
    with pytest.raises(ConfigurationError, match="changed by something else"):
        mine.set(dataset.records[2], "22")
    assert not mine.is_done(dataset.records[2])
    assert saved(Path("a.json")) == {"one": "11", "three": "33"}


@pytest.mark.parametrize(
    "content",
    ['{"model_name": "Model A", "model_version": "1", "responses": []}', "not json", "[]",
     '{"model_name": "Model A", "model_version": "1", "responses": [], "paste": {"schema_version": "9"}}'],
)
def test_other_files_are_refused_and_left_alone(tasks, paste, content) -> None:
    Path("other.json").write_text(content, encoding="utf-8")
    paste(answers("11"), "--answers", "other.json", code=1)
    assert Path("other.json").read_text(encoding="utf-8") == content


def test_files_of_another_model_or_other_tasks_are_refused(tasks, paste) -> None:
    paste("/skip\n/stop\n")
    assert "holds the answers of 'Model A'" in paste("", "--answers", str(FILE_A), model="Model B", code=2)
    assert "holds the answers of 'Model A'" in paste("", model="model a", code=2)  # the same file name
    write_tasks(Path("more"), {"one": "1"})
    assert "holds answers to other tasks, from the test 'my_tasks'" in paste("", "--answers", str(FILE_A), folder="more", code=2)


# -- two tests in folders of the same name -------------------------------------------------------


def two_tests(first: dict[str, str], second: dict[str, str]) -> None:
    """``one/my_tasks`` and ``two/my_tasks``, with these prompts. ``init`` gives every folder this name."""
    for place, prompts in (("one", first), ("two", second)):
        write_tasks(Path(place, "my_tasks"), dict.fromkeys(prompts, "1"))
        for name, prompt in prompts.items():
            Path(place, "my_tasks", f"{name}.md").write_text(prompt, encoding="utf-8")


def without_the_test(path: Path) -> None:
    """Make the file look as it did before it knew its test."""
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["paste"]["test"]
    path.write_text(json.dumps(data), encoding="utf-8")


GARDEN = {"q1": "When do I plant tulips?", "q2": "When do I cut roses?"}
WORK = {"q1": "Write a mail to a late supplier.", "q2": "Sum up the meeting."}
FILE_2 = Path("pasted_answers/my_tasks_2/model_a.json")


@pytest.fixture
def folder(tmp_path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    for place in ("one", "two"):
        Path(place).mkdir()
    return tmp_path


@pytest.mark.parametrize("old_file", [False, True])
def test_two_tests_with_the_same_folder_name_keep_their_answers(folder, paste, old_file) -> None:
    two_tests(GARDEN, WORK)
    paste("in autumn\n/end\n/stop\n", folder="one/my_tasks")
    if old_file:
        without_the_test(FILE_A)
    before = FILE_A.read_bytes()
    output = paste("Dear supplier\n/end\n/stop\n", folder="two/my_tasks")
    assert "Another test has a folder with the name 'my_tasks'. Its answers stay as they are" in output
    assert "asked again" not in output and FILE_A.read_bytes() == before
    assert (saved(), saved(FILE_2)) == ({"q1": "in autumn"}, {"q1": "Dear supplier"})
    # Both go on where they stopped, and another model lands beside the first one.
    assert asked(paste("/stop\n", folder="one/my_tasks")) == ["q2"]
    assert asked(paste("in spring\n/end\n\n", folder="one/my_tasks")) == ["q2"]
    assert asked(paste("Summary\n/end\n\n", folder="two/my_tasks")) == ["q2"]
    assert saved() == {"q1": "in autumn", "q2": "in spring"}
    output = paste(answers("a", "b"), folder="two/my_tasks", model="Model B")
    assert FILE_2.with_name("model_b.json").exists() and not FILE_A.with_name("model_b.json").exists()
    command = next(line.split() for line in output.splitlines() if "openbench verdict" in line)
    stored = {path: json.loads(path.read_text(encoding="utf-8"))["paste"]["stored"]["run_id"]
              for path in (FILE_2, FILE_2.with_name("model_b.json"))}
    assert command[command.index("--runs") + 1 : command.index("--metric")] == list(stored.values())


def test_the_same_tasks_in_two_folders(folder, paste) -> None:
    """A copied test starts with the answers there are. After that, each folder has its own."""
    two_tests(GARDEN, GARDEN)
    paste("in autumn\n/end\n/stop\n", folder="one/my_tasks")
    output = paste("/stop\n", folder="two/my_tasks")
    assert "These answers are copied to" in output and asked(output) == ["q2"]
    assert saved(FILE_2) == saved() == {"q1": "in autumn"}
    before = FILE_A.read_bytes()
    Path("two/my_tasks/q1.md").write_text("When do I plant garlic?", encoding="utf-8")
    assert "asked again: q1." in paste("in October\n/end\n/stop\n", folder="two/my_tasks")
    assert FILE_A.read_bytes() == before and saved(FILE_2) == {"q1": "in October"}


def test_a_finished_copy_is_written_at_once(folder, paste) -> None:
    two_tests(GARDEN, GARDEN)
    paste(answers("a", "b"), folder="one/my_tasks")
    assert "already stored" in paste("", folder="two/my_tasks") and saved(FILE_2) == saved()


def test_a_copied_and_changed_test_is_another_test(folder, paste) -> None:
    two_tests(GARDEN, {**GARDEN, "q2": "When do I cut the hedge?"})
    paste("in autumn\n/end\n/stop\n", folder="one/my_tasks")  # only a task that both have
    before = FILE_A.read_bytes()
    assert asked(paste("in May\n/end\nin June\n/end\n\n", folder="two/my_tasks")) == ["q1", "q2"]
    assert FILE_A.read_bytes() == before


def test_a_test_stays_the_same_when_everything_moves(folder, paste, monkeypatch) -> None:
    two_tests(GARDEN, WORK)
    monkeypatch.chdir(folder / "one")
    paste("in autumn\n/end\n/stop\n")
    monkeypatch.chdir(folder)
    (folder / "one").rename(folder / "moved")
    monkeypatch.chdir(folder / "moved")
    Path("my_tasks/q2.md").write_text("When do I prune roses?", encoding="utf-8")
    assert asked(paste("/stop\n", folder=str(folder / "moved" / "my_tasks"))) == ["q2"]
    assert not FILE_2.parent.exists()


def test_an_old_file_goes_on_after_a_change(tasks, paste) -> None:
    paste("11\n/end\n33\n/end\n/stop\n")
    without_the_test(FILE_A)
    (tasks / "three.md").write_text("A new question.", encoding="utf-8")
    assert asked(paste("new 33\n/end\n/stop\n")) == ["three", "two"]
    assert saved() == {"one": "11", "three": "new 33"}


def test_a_new_test_in_the_same_folder_gets_its_own_file(folder, paste) -> None:
    two_tests(GARDEN, WORK)
    paste("in autumn\n/end\n/stop\n", folder="one/my_tasks")
    for name, prompt in WORK.items():
        Path("one/my_tasks", f"{name}.md").write_text(prompt, encoding="utf-8")
    paste("Dear supplier\n/end\n/stop\n", folder="one/my_tasks")
    assert (saved(), saved(FILE_2)) == ({"q1": "in autumn"}, {"q1": "Dear supplier"})


def test_a_named_file_of_another_test_is_refused(folder, paste) -> None:
    two_tests(GARDEN, WORK)
    paste("in autumn\n/end\n/stop\n", "--answers", "mine.json", folder="one/my_tasks")
    assert "from the test 'my_tasks'. Name another" in paste("", "--answers", "mine.json", folder="two/my_tasks", code=2)
    assert "one" not in Path("mine.json").read_text(encoding="utf-8")  # no path, which can hold a person's name


# -- scoring ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--redo", "four"], "--redo names a task that isn't in my_tasks: four"),
        (["--end-line", " "], "--end-line must be one line"),
        (["--judge-model", "x"], "need a metric that uses a judge model"),
        (["--metrics", "checklist_solved"], "needs a judge model"),
        (["--pricing-file", "p.json"], "no selected metric uses a judge"),
        (["--max-cost", "1"], "none is used here"),
        (["--max-cost", "-1"], "--max-cost must be a number of 0 or more"),
    ],
)
def test_wrong_options_stop_before_the_first_task(tasks, paste, options, message) -> None:
    output = paste("", *options, code=2)
    assert message in output and not asked(output)


def test_a_metric_that_cannot_score_stops_before_the_first_task(tmp_path, monkeypatch, paste) -> None:
    monkeypatch.chdir(tmp_path)
    write_tasks(tmp_path / "my_tasks", {"one": "Says sorry"}, checklist=True)
    output = paste("", "--metrics", "exact_match", code=1)
    assert "needs a sample answer" in output and not asked(output)


def test_mixed_tasks_are_refused(tasks, paste) -> None:
    write_tasks(tasks, {"four": "Says sorry"}, checklist=True)
    assert "1 of 4 tasks have a checklist and 3 have a sample answer" in paste("", code=2)


@pytest.fixture
def checklist_tasks(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    write_tasks(tmp_path / "my_tasks", {name: "Says sorry" for name in ("a", "b", "c")}, checklist=True)


def test_people_can_mark_pasted_answers_and_get_a_verdict(checklist_tasks, paste, capsys, monkeypatch) -> None:
    """Only with the commands that ``paste`` prints."""
    first = paste(answers("Sorry 1", "Sorry 2", "No"))
    assert "Next: run the same command" in first
    output = paste(answers("No", "Sorry 4", "Never"), model="Model B")
    assert all(run["aggregate_scores"] == {} for run in runs().values())
    # Someone who asks for the verdict too early is sent to the same step.
    assert main(["verdict", "--runs", *runs(), "--gap", "0.1"]) == 1
    err = capsys.readouterr().err
    assert "Nobody has marked these answers yet" in err
    advice = next(line.split() for line in err.splitlines() if "openbench review create" in line)
    assert advice[:4] == ["openbench", "review", "create", "--runs"] and set(advice[4:6]) == set(runs())

    def follow(text: str, start: str) -> None:
        command = next(line.split() for line in text.splitlines() if start in line)
        assert main(command[1:]) == 0

    follow(output, "openbench review create")
    shown = [json.loads(line)["answer"] for line in Path("review/tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    typed = iter([mark for answer in shown for mark in ("y" if "Sorry" in answer else "n", "n")])
    with monkeypatch.context() as patch:
        patch.setattr("builtins.input", lambda *_: next(typed))
        follow(output, "openbench review mark")
    follow(output, "openbench review report")
    report = json.loads(Path("review/report.json").read_text(encoding="utf-8"))
    names = {m["arm_id"]: m["label"] for m in report["models"]}
    rates = {names[row["arm_id"]]: row["solved_rate"] for row in report["people_rates"]}
    assert rates == {"Model A": pytest.approx(2 / 3), "Model B": pytest.approx(1 / 3)}
    capsys.readouterr()
    command = next(line.split() for line in output.splitlines() if "openbench verdict" in line)
    assert main([*command[1:], "--resamples", "100"]) == 0
    page = capsys.readouterr().out
    assert "Model A solved 1 more of 3 tasks" in page and "Marked by 1 person, without a judge" in page

    # A second round with a new task: a new folder, and the marks that still fit are taken over.
    write_tasks(Path("my_tasks"), {"d": "Says sorry"}, checklist=True)
    paste(answers("Sorry 9"))
    output = paste(answers("No 9"), model="Model B")
    assert "--output review_2/ --marks-from review/" in output
    follow(output, "openbench review create")
    assert "6 of 8 answers are the same" in capsys.readouterr().out


# -- what these tasks can show ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("count", "text"),
    [
        (1, "1 task is too few to show that a model is better: with 2 models it takes at least 6"),
        (5, "5 tasks are too few to show that a model is better: with 2 models it takes at least 6"),
        (6, "With 6 tasks, only a large difference between two models can show."),
        (30, None),
    ],
)
def test_too_few_tasks_are_said_before_the_first_one(tmp_path, monkeypatch, paste, count, text) -> None:
    monkeypatch.chdir(tmp_path)
    write_tasks(tmp_path / "my_tasks", {f"q{n}": str(n) for n in range(count)})
    output = paste("/stop\n")
    before = output[: output.index("Task 1 of")]
    if text is None:
        assert "too few" not in before and "large difference" not in before
    else:
        assert text in before and "The answers you have pasted are kept." in before


def test_a_third_model_needs_more_tasks(tasks, paste) -> None:
    paste(answers("11", "33", "22"))
    paste(answers("11", "33", "22"), model="Model B")
    assert "with 3 models it takes at least 7" in paste("/stop\n", model="Model C")


def test_printed_commands_work_with_a_folder_that_has_a_space(tasks, paste) -> None:
    paste(answers("11", "33", "22"), "--experiments-dir", "my runs")
    output = paste(answers("11", "33", "0"), "--experiments-dir", "my runs", model="Model B")
    line = next(line.strip() for line in output.splitlines() if "openbench verdict" in line)
    words = [*line.split()[:-2], "my runs"]
    assert words[-2] == "--experiments-dir" and line == command_line(words)
    assert main([*words[1:], "--resamples", "100"]) == 0


def test_one_task_is_no_failure(tmp_path, monkeypatch, paste) -> None:
    monkeypatch.chdir(tmp_path)
    write_tasks(tmp_path / "my_tasks", {"weekly": "Says sorry"}, checklist=True)
    paste(answers("Sorry"))
    output = paste(answers("No"), model="Model B")
    assert "One task can't show which model is better, but it can show what each one kept and missed." in output


def test_numbered_tasks_from_a_folder_come_in_reading_order(tmp_path, monkeypatch, paste) -> None:
    monkeypatch.chdir(tmp_path)
    names = ["q10", "q1", "q2", "a", "q2b"]
    write_tasks(tmp_path / "my_tasks", {name: "1" for name in names})
    output = paste(answers(*("1" for _ in names)))
    assert asked(output) == ["a", "q1", "q2", "q2b", "q10"]
    assert "5 of 5 tasks answered" in output


def test_capitals_in_commands(tasks, paste) -> None:
    output = paste("11\n/END\n/Skip\n22 /End\n/end\ny\n\n")
    assert saved() == {"one": "11", "two": "22"} and "Skipped \"three\"" in output


@pytest.mark.parametrize("content", ["{", "\xff", '{"model_name": "X", "paste": 5}'])
def test_a_damaged_file_of_another_model_stops_nobody(tasks, paste, content) -> None:
    paste(answers("11", "33", "22"))
    FILE_A.write_bytes(content.encode("latin-1"))
    output = paste(answers("11", "33", "22"), model="Model B")
    assert "model_a.json can't be read, so it is passed over. It belongs to another model" in output
    assert "Stored as run_" in output
    assert FILE_A.read_bytes() == content.encode("latin-1")


def test_a_foreign_file_is_passed_over_without_a_word(tasks, paste) -> None:
    FILE_A.parent.mkdir(parents=True)
    FILE_A.with_name("other.json").write_text("[]", encoding="utf-8")
    assert "can't be read" not in paste("/stop\n")


# -- a judge model ------------------------------------------------------------------------------


def test_who_marks_and_the_cost_are_said_before_the_first_task(checklist_tasks, paste) -> None:
    def before(endpoint: str) -> str:
        output = paste("/stop\n", "--judge-model", "openai=judge-x", "--judge-endpoint", endpoint)
        return output[: output.index("Task 1 of")]

    hosted = before("https://judge.example/v1")
    assert "judge-x at https://judge.example/v1 gets the tasks and the answers to mark them: up to 3 call(s)" in hosted
    assert "The cost isn't known, because no prices were given" in hosted
    assert "Note: " in hosted and "--judge-api-key-env" in hosted  # no key goes to an address nobody named one for
    local = before("http://localhost:9/v1")
    assert "judge-x at http://localhost:9/v1 (this computer) gets the tasks" in local
    assert "cost" not in local and "Note: " not in local


def test_a_cost_limit_for_the_judge(checklist_tasks, paste, monkeypatch) -> None:
    class Judge(BaseModelAdapter):
        provider_name = "fake_judge"

        def generate_one(self, record) -> ResponseItem:
            raise AssertionError("must not be called")

    monkeypatch.setitem(PROVIDER_REGISTRY, "fake_judge", Judge)
    Path("prices.json").write_text(
        json.dumps({"judge-x": {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 1.0}}), encoding="utf-8"
    )
    judge = ("--judge-model", "fake_judge=judge-x", "--max-cost", "0.01")
    assert "needs the judge's prices" in paste("", *judge, code=2)
    output = paste(answers("a", "b", "c"), *judge, "--pricing-file", "prices.json", code=2)
    assert "more than --max-cost" in output and "Your answers stay saved." in output
    assert len(saved()) == 3 and runs() == {}


def test_a_judge_can_mark_pasted_answers_later(checklist_tasks, paste, monkeypatch, capsys) -> None:
    calls: list[str] = []
    Path("prices.json").write_text(
        json.dumps({"judge-x": {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 1.0}}), encoding="utf-8"
    )

    class Judge(BaseModelAdapter):
        provider_name = "fake_judge"
        broken = True

        def generate_one(self, record) -> ResponseItem:
            calls.append(record.id)
            if self.broken:
                raise RuntimeError("the judge is asleep")
            found = "1 | YES | Sorry" if "Sorry" in record.prompt else "1 | NO |"
            return ResponseItem(id=record.id, response=f"{found}\n2 | NO |")

    monkeypatch.setitem(PROVIDER_REGISTRY, "fake_judge", Judge)
    judge = ("--judge-model", "fake_judge=judge-x")
    paste(answers("Sorry 1", "Sorry 2", "No"))
    paste("", *judge, code=1)  # nothing to paste, and the judge fails
    assert len(runs()) == 1 and len(saved()) == 3
    Judge.broken = False
    output = paste("", *judge, "--pricing-file", "prices.json")
    assert "3 with fake_judge/judge-x" in output and "at most about" in output
    assert asked(output) == [] and len(runs()) == 2
    count = len(calls)
    assert "already stored" in paste("", *judge, "--pricing-file", "prices.json") and len(calls) == count
    output = paste(answers("No", "No", "Sorry 4"), model="Model B")
    assert "Model A was scored in another way" in output
    output = paste("", *judge, model="Model B")
    command = next(line.split() for line in output.splitlines() if "openbench verdict" in line)
    assert command[command.index("--metric") + 1] == "checklist_solved"
    assert main([*command[1:], "--resamples", "100", "--format", "json"]) == 0
    models = json.loads(capsys.readouterr().out)["models"]
    assert {m["label"]: m["solved"] for m in models} == {"Model A": 2, "Model B": 1}


@pytest.mark.parametrize("reply", [RuntimeError("the judge is slow"), "1 | YES | words that are nowhere\n2 | NO |"],
                         ids=["failed-request", "quote-not-found"])
def test_missing_marks_are_counted_and_the_way_to_get_them_is_named(checklist_tasks, paste, monkeypatch, reply) -> None:
    class Judge(BaseModelAdapter):
        provider_name = "fake_judge"
        trouble = reply

        def generate_one(self, record) -> ResponseItem:
            if "Sorry 2" in record.prompt and isinstance(self.trouble, Exception):
                raise self.trouble
            usual = "1 | YES | Sorry\n2 | NO |"
            return ResponseItem(record.id, self.trouble if "Sorry 2" in record.prompt and self.trouble else usual)

    monkeypatch.setitem(PROVIDER_REGISTRY, "fake_judge", Judge)
    options = ("--judge-model", "fake_judge=judge-x", "--experiments-dir", "my runs")
    output = paste(answers("Sorry 1", "Sorry 2", "Sorry 3"), *options, code=1)
    assert "1 answered but not scored" in output and "3 of 3 tasks answered." in output
    folder = ["--experiments-dir", "my runs"]
    run_id = ExperimentManager("my runs").list_runs()[0].run_id
    again = command_line(["openbench", "runs", "resume", run_id, "--missing-marks", *folder])
    if isinstance(reply, str):
        assert again not in output
        assert "use the same command with another --judge-model." in output
        assert command_line(["openbench", "review", "create", "--runs", run_id, "--output", "review", *folder]) in output
        return
    assert "First error: the judge is slow" in output and again in output
    assert "1 answered but not scored" in paste("", *options, code=1)  # also when nothing is new
    Judge.trouble = None
    assert main(shlex.split(again)[1:]) == 0
    assert "answered but not scored" not in paste("", *options)


# -- storing answers that OpenBench didn't request ----------------------------------------------


def test_imported_answers_with_tokens_keep_their_cost(tasks) -> None:
    """For importers: only what nobody measured is called "not measured"."""
    dataset = DatasetLoader.load(tasks)
    manager = ExperimentManager(experiments_root="experiments")
    evaluator = answer_evaluator(dataset, EvaluationConfig(metric_names=["accuracy"]))

    def note(**measured) -> str:
        items = [ResponseItem(id=r.id, response="11", **measured) for r in dataset.records]
        responses = ModelResponseSet(model_name="m", model_version="1", responses=items)
        run_id = store_answers(manager, dataset, responses, evaluator.evaluate(dataset, responses)).run_id
        return arm_spend(ComparisonArm.from_experiments(manager, run_id), manager, metric="accuracy")["cost_note"]

    assert note() == NOT_MEASURED
    assert note(latency_ms=5.0) == NOT_MEASURED
    assert note(token_usage={"prompt_tokens": 5, "completion_tokens": 1}) == "no prices"


def test_a_terminal_that_would_cut_long_lines_is_refused(tasks, paste, monkeypatch) -> None:
    if sys.platform == "win32":
        pytest.skip("Windows consoles have no such limit")

    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    from openbench.commands import paste as command

    monkeypatch.setattr(sys, "stdin", Terminal(""))
    with pytest.raises(ValueError, match="its output is redirected"):
        command._reader()  # noqa: SLF001
    monkeypatch.setitem(sys.modules, "readline", None)
    with pytest.raises(ValueError, match="built without 'readline'"):
        command._reader()  # noqa: SLF001
