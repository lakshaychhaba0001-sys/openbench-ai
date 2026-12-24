"""``openbench init --from``: a file of questions becomes a test (v0.6.0)."""

from __future__ import annotations

import json
import re
import threading
from http.server import HTTPServer
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.commands import find
from openbench.dataset import DatasetLoader
from openbench.exceptions import ConfigurationError, DatasetValidationError
from openbench.questions import read_questions
from openbench.shell import command_line
from openbench.starter import SHARED_CHECKLIST, question_ids, questions_readme
from openbench.suite import open_suite, plan_suite
from openbench.taskfolder import parse_checklist_text
from test_init import _Server, _snapshot

THREE = ("How do I reset my password?", "Can I pay by card?", "Do you ship to Nepal?")


@pytest.fixture(autouse=True)
def _in_a_folder_of_its_own(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _file(name: str, content: str | bytes) -> str:
    Path(name).write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return name


# -- reading the file ------------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "\n".join(THREE),
    "\r\n".join(THREE) + "\r\n",
    "\ufeff" + "\n\n".join(THREE) + "\n\n",
    "".join(f"{n}. {q}\n" for n, q in enumerate(THREE, 1)),
    "".join(f"{n}){q}\n\n" for n, q in enumerate(THREE, 1)),
    "".join(f"Q{n}: {q}\n" for n, q in enumerate(THREE, 1)),
    "".join(f"- {q}\n" for q in THREE),
    "".join(f"\u2022 {q}\n\n" for q in THREE),
    "\n---\n".join(THREE),
    "---\n" + "\n-----\n".join(THREE) + "\n---\n",
])
def test_the_usual_ways_to_write_a_list(text) -> None:
    assert read_questions(_file("q.txt", text)).texts == THREE


@pytest.mark.parametrize(("text", "expected"), [
    # Empty lines between questions of several lines.
    ("My order is late.\nWhat now?\n\nDo you ship?\n", ("My order is late.\nWhat now?", "Do you ship?")),
    # A numbered question that goes on, indented, with an empty line in it.
    ("1. My order is late:\n   it was due Monday.\n\n   What now?\n2. Do you ship?",
     ("My order is late:\nit was due Monday.\n\nWhat now?", "Do you ship?")),
    # A deleted number doesn't join two questions.
    ("1. A?\n2. B?\n4. C?", ("A?", "B?", "C?")),
    # Empty lines, numbers and bullets stay when --- says where a question ends.
    ("Do this:\n\n1. sort\n2. count\n---\nB?", ("Do this:\n\n1. sort\n2. count", "B?")),
    # What only looks like a number or a bullet.
    ("1.5 kg of what?\n2 apples and what?", ("1.5 kg of what?", "2 apples and what?")),
    ("1. A list?\nNot one?", ("1. A list?", "Not one?")),
    ("- one\nother", ("- one", "other")),
    ("2024: what happened?\n2025: what will?", ("2024: what happened?", "2025: what will?")),
    ("क्या आप नेपाल भेजते हैं?\nहाँ?", ("क्या आप नेपाल भेजते हैं?", "हाँ?")),
])
def test_less_usual_ones(text, expected) -> None:
    assert read_questions(_file("q.md", text)).texts == expected


def test_a_wrong_guess_can_be_put_right() -> None:
    name = _file("q.txt", "A?\nB?\n\nC?\nD?\n")
    guess = read_questions(name)
    assert guess.texts == ("A?\nB?", "C?\nD?") and "--split line" in guess.notes[0]
    assert read_questions(name, "line").texts == ("A?", "B?", "C?", "D?")
    one = _file("one.txt", "My order is late.\nWhat now?")
    assert len(read_questions(one).texts) == 2 and "empty line" in read_questions(one).notes[0]
    assert read_questions(one, "empty-line").texts == ("My order is late.\nWhat now?",)


@pytest.mark.parametrize(("text", "expected"), [
    ("question\nA, really?\n", None),
    ("question\n\"A, really?\"\nB?\n", ("A, really?", "B?")),
    ("A?\nB?\n", ("A?", "B?")),
    ("ID;Question;Owner\n1;A, really?;Ana\n2;;Bo\n3;\"B\n\nC?\";Cy\n", ("A, really?", "B\n\nC?")),
    ("Prompt\tNote\nA?\tx\n", ("A?",)),
    ("\ufeffQUESTIONS\r\nA?\r\n", ("A?",)),
])
def test_tables(text, expected) -> None:
    name = _file("q.csv", text)
    if expected is None:
        with pytest.raises(ConfigurationError, match="row 2: more columns than in the first row"):
            read_questions(name)
    else:
        assert read_questions(name).texts == expected


def test_a_table_says_what_it_leaves_out() -> None:
    assert read_questions(_file("q.csv", "id,question,owner\n1,A?,x\n1,A?,y\n")).notes == (
        "Other columns are left out: id, owner", "1 question is there more than once.")


@pytest.mark.parametrize(("name", "content", "part"), [
    ("q.txt", "", "has no questions in it"),
    ("q.txt", " \n\n---\n", "has no questions in it"),
    ("q.csv", "question\n", "has no questions in it"),
    ("q.csv", "a,b\n1,2\n", "Give the one with the questions the name 'question'"),
    ("q.csv", "question,prompt\n1,2\n", "2 columns that could be the questions"),
    ("q.csv", 'question\n"A?', "can't be read as a table"),
    ("q.docx", b"PK\x03\x04", "is a Word file, which can't be read here. Save the questions as a plain text file"),
    ("q.xlsx", b"PK\x03\x04", "is an Excel file, which can't be read here. Save the sheet as CSV UTF-8"),
    ("q.txt", "A?".encode("utf-16"), "not UTF-8 text"),
    ("q.txt", b"A\x00B", "not a text file"),
    ("q.txt", '{"id": "a", "prompt": "Q"}\n', "already holds JSON records"),
])
def test_files_that_can_not_be_used(tmp_path, capsys, name, content, part) -> None:
    before = _snapshot(tmp_path).keys() | {name}
    assert main(["init", "--from", _file(name, content)]) == 2
    assert part in capsys.readouterr().err
    assert _snapshot(tmp_path).keys() == before


def test_a_missing_file_and_a_folder(capsys) -> None:
    assert main(["init", "--from", "nope.txt"]) == 2
    assert "file not found: nope.txt" in capsys.readouterr().err
    assert main(["init", "--from", "."]) == 2
    assert "is a folder" in capsys.readouterr().err
    assert main(["init", "--split", "line"]) == 2


# -- what it writes --------------------------------------------------------------------------


def test_the_files_and_the_steps(tmp_path, capsys) -> None:
    text = "\n".join(f"Question number {n}?" for n in range(1, 13))
    assert main(["init", "--from", _file("questions.txt", text)]) == 0
    out = capsys.readouterr().out
    assert out.index("12 questions read from questions.txt, one from each line") < out.index("Written:")
    assert "  q12  Question number 12?" in out and "too few" not in out
    tasks = tmp_path / "my_tasks"
    assert {p.name for p in tasks.iterdir()} == {"README.md", "ALL.checklist.md", *(f"q{n:02}.md" for n in range(1, 13))}
    assert not (tmp_path / "my_test.json").exists()
    dataset = DatasetLoader.load("my_tasks")
    assert [r.prompt for r in dataset] == text.split("\n")  # in the order of the file
    assert {r.checklist for r in dataset} == {parse_checklist_text(SHARED_CHECKLIST)}
    (command,) = [line.split()[1:] for line in out.splitlines() if line.startswith("     openbench ")]
    assert main(command) == 0
    assert "ALL.checklist.md is the checklist of 12 tasks" in capsys.readouterr().out


def test_ids_keep_the_order_of_a_long_file() -> None:
    assert question_ids(3) == ["q01", "q02", "q03"]
    ids = question_ids(120)
    assert ids[0] == "q001" and ids == sorted(ids)


def test_a_long_list_and_long_questions_are_shown_short(capsys) -> None:
    text = "\n\n".join([("word " * 40).strip() + "\nand\nmore", *(f"Q {n}" for n in range(2, 61))])
    assert main(["init", "--from", _file("q.txt", text)]) == 0
    shown = capsys.readouterr().out.partition("Written:")[0]
    assert "...  (and 2 more lines)" in shown and "... 35 more ..." in shown and "  q60  Q 60" in shown
    assert max(map(len, shown.splitlines())) < 120 and len(shown.splitlines()) < 32


RULES = "Turn my notes into a short update for my client, in at most 60 words. Friendly, no jargon."


@pytest.mark.parametrize(("texts", "same", "shown"), [
    pytest.param([f"{RULES}\n\nMy notes:\n{x} done\nno extra cost" for x in ("fence", "gate")],
                 f"{RULES[:77]}...", ["fence done  (and 1 more line)", "gate done  (and 1 more line)"], id="own-lines"),
    pytest.param([f"Make this friendlier, and don't change the facts: {x} is late" for x in ("order", "oven")],
                 "Make this friendlier, and don't change the facts:", ["order is late", "oven is late"], id="one-line"),
    pytest.param(["Sum up:\nfence done", "Sum up:\nfence gone"], "Sum up:", ["fence done", "fence gone"], id="short"),
    pytest.param([RULES, f"{RULES} Fence done."], f"{RULES[:77]}...", ["jargon.", "jargon. Fence done."], id="one-has-no-more"),
    pytest.param(["How do I reset it?", "How do I pay?"], None, ["How do I reset it?", "How do I pay?"], id="questions"),
    pytest.param([RULES, RULES], None, [f"{RULES[:77]}..."] * 2, id="all-the-same"),
    pytest.param([RULES], None, [f"{RULES[:77]}..."], id="only-one"),
])
def test_examples_that_begin_the_same_show_what_differs(capsys, texts, same, shown) -> None:
    assert main(["init", "--from", _file("q.txt", "---\n" + "\n---\n".join(texts) + "\n---\n")]) == 0
    out = capsys.readouterr().out.partition("Written:")[0]
    assert re.findall(r"^  q0\d  (.*)$", out, re.M) == shown
    assert re.findall("^They all begin with: (.*)$", out, re.M) == ([same] if same else [])
    assert [record.prompt for record in DatasetLoader.load("my_tasks")] == texts  # nothing is left out of the tasks


def test_nothing_is_replaced(tmp_path, capsys) -> None:
    name = _file("q.txt", "\n".join(THREE))
    assert main(["init", "--from", name]) == 0
    before = _snapshot(tmp_path)
    capsys.readouterr()
    assert main(["init", "--from", name]) == 2
    said = capsys.readouterr()
    assert "my_tasks already exists" in said.err and "--dir" in said.err and "read from" not in said.out
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize(("typed", "code"), [("y", 0), ("YES", 0), ("n", 1), ("", 1), (None, 1)])
def test_a_person_at_the_terminal_is_asked(tmp_path, monkeypatch, capsys, typed, code) -> None:
    asked = []

    def answer(question: str) -> str:
        asked.append(question)
        if typed is None:
            raise EOFError
        return typed

    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", answer)
    name = _file("q.txt", "\n".join(THREE))
    assert main(["init", "--from", name]) == code
    assert asked == ["Write 3 tasks? (y/n) "]
    assert (tmp_path / "my_tasks").exists() == (code == 0)
    assert ("Nothing was written." in capsys.readouterr().out) == (code == 1)
    assert main(["init", "--dir", "other", "--from", name, "--yes"]) == 0 and len(asked) == 1


# -- with models and a judge -----------------------------------------------------------------


def test_the_printed_commands_work_for_a_folder_with_a_space(capsys) -> None:
    assert main(["init", "--from", _file("q.txt", "\n".join(THREE)), "--dir", "my first"]) == 0
    assert command_line(["openbench", "validate-dataset", str(Path("my first/my_tasks"))]) in capsys.readouterr().out


def test_models_need_a_judge(tmp_path, capsys) -> None:
    name = _file("q.txt", "\n".join(THREE))
    assert main(["init", "--from", name, "--model", "ollama=a", "ollama=b"]) == 2
    assert "--judge-model PROVIDER=NAME" in capsys.readouterr().err
    assert not (tmp_path / "my_tasks").exists()


@pytest.mark.parametrize(("args", "judge"), [
    (["--provider", "ollama", "--model", "a", "b", "--judge-model", "c"], {"provider": "ollama", "model": "c"}),
    # The same provider: the judge is at the address of the models, with their key.
    (["--provider", "openai", "--model", "a", "b", "--endpoint", "https://x.example.com/v1", "--api-key-env", "K",
      "--judge-model", "c"],
     {"provider": "openai_compatible", "model": "c", "endpoint": "https://x.example.com/v1", "api_key_env": "K"}),
    # Another address: the key of the models doesn't go there.
    (["--provider", "openai", "--model", "a", "b", "--api-key-env", "K", "--judge-model", "c",
      "--judge-endpoint", "https://y.example.com/v1"],
     {"provider": "openai_compatible", "model": "c", "endpoint": "https://y.example.com/v1"}),
    (["--provider", "openai", "--model", "a", "b", "--api-key-env", "K", "--judge-model", "gemini=c"],
     {"provider": "gemini", "model": "c"}),
    # The same address, written in another way, or the provider's own.
    (["--model", "openai=a", "openai=b", "--endpoint", "https://x.example.com/v1", "--api-key-env", "K",
      "--judge-model", "openai=c", "--judge-endpoint", "https://X.example.com:443/v1/"],
     {"provider": "openai_compatible", "model": "c", "endpoint": "https://X.example.com:443/v1/", "api_key_env": "K"}),
    (["--provider", "gemini", "--model", "a", "b", "--api-key-env", "K", "--judge-model", "c"],
     {"provider": "gemini", "model": "c", "api_key_env": "K"}),
    # openai=NAME is OpenAI itself, wherever the models are. A key goes along only to the same address.
    (["--model", "openai=a", "ollama=b", "--judge-model", "openai=c", "--judge-api-key-env", "J"],
     {"provider": "openai_compatible", "model": "c", "endpoint": "https://api.openai.com/v1", "api_key_env": "J"}),
    (["--provider", "openai", "--model", "a", "b", "--api-key-env", "K", "--judge-model", "openai=c"],
     {"provider": "openai_compatible", "model": "c", "endpoint": "https://api.openai.com/v1", "api_key_env": "K"}),
    (["--model", "openai_compatible=a", "openai_compatible=b", "--endpoint", "https://x.example.com/v1", "--api-key-env", "K",
      "--judge-model", "openai=c"],
     {"provider": "openai_compatible", "model": "c", "endpoint": "https://api.openai.com/v1"}),
    (["--model", "openai=a", "openai=b", "--api-key-env", "K", "--judge-model", "openai_compatible=c",
      "--judge-endpoint", "http://localhost:1/v1"],
     {"provider": "openai_compatible", "model": "c", "endpoint": "http://localhost:1/v1"}),
    # openai_compatible=NAME stays on this computer, also when the models are at OpenAI.
    (["--model", "openai=a", "openai=b", "--api-key-env", "K", "--judge-model", "openai_compatible=c"],
     {"provider": "openai_compatible", "model": "c"}),
    (["--provider", "openai", "--model", "a", "ollama=b", "--judge-model", "c"],
     {"provider": "openai_compatible", "model": "c", "endpoint": "https://api.openai.com/v1"}),
])
def test_the_judge_in_the_file(monkeypatch, capsys, args, judge) -> None:
    for name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "J", "K"):
        monkeypatch.setenv(name, "not-a-real-key")
    assert main(["init", "--from", _file("q.txt", "\n".join(THREE)), *args]) == 0
    data = json.loads(Path("my_test.json").read_text(encoding="utf-8"))
    assert data["judge"] == judge and data["metrics"] == ["checklist_solved", "checklist"]
    assert plan_suite(open_suite("my_test.json")).blockers() == []
    assert "my_test.json --dry-run" in capsys.readouterr().out


def test_a_judge_without_a_key_is_named(monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    assert main(["init", "--provider", "openai", "--model", "a", "b", "--judge-model", "c",
                 "--judge-endpoint", "https://y.example.com/v1"]) == 0
    out = capsys.readouterr().out
    assert "[ok] API key variable OPENAI_API_KEY: set" in out
    assert "[note] the judge c at y.example.com gets no API key." in out and "--judge-api-key-env" in out


@pytest.mark.parametrize(("extra", "shown"), [
    ([], False), (["--endpoint", "http://127.0.0.1:1234/v1"], False), (["--api-key-env", "K"], True),
    (["--endpoint", "https://api.openai.com/v1"], True),
])
def test_a_server_on_this_computer_is_not_asked_for_a_key(monkeypatch, capsys, extra, shown) -> None:
    """The usual variable goes along to it if it is set, but most of these servers need none."""
    for name in ("OPENAI_API_KEY", "K"):
        monkeypatch.delenv(name, raising=False)
    assert main(["init", "--provider", "openai_compatible", "--model", "a", "b", *extra]) == 0
    assert ("API key variable" in capsys.readouterr().out) is shown


def test_a_judge_works_for_the_examples_too(capsys) -> None:
    assert main(["init", "--provider", "ollama", "--model", "a", "b", "--judge-model", "c"]) == 0
    assert open_suite("my_test.json").metric == "checklist_solved"
    capsys.readouterr()
    for args, part in (
        (["--judge-model", "ollama=c"], "needs the models"),
        (["--model", "ollama=a", "ollama=b", "--judge-endpoint", "http://localhost:1"], "need --judge-model"),
        (["--model", "ollama=a", "ollama=b", "--judge-model", "c"], "which provider has the judge 'c'?"),
        (["--model", "ollama=a", "ollama=b", "--judge-model", "nope=c"], "unknown provider 'nope'"),
        (["--model", "ollama=a", "ollama=b", "--judge-model", "ollama=c", "--judge-api-key-env", "K"],
         "does not accept configuration argument 'api_key_env'"),
    ):
        assert main(["init", "--dir", "d", *args]) == 2
        assert part in capsys.readouterr().err
        assert not Path("d").exists()


class _QuestionServer(_Server):
    @staticmethod
    def _reply(model: str, prompt: str) -> str:
        if model == "JUDGE-MODEL":
            return _Server._reply(model, prompt)
        return "I don't know." if model == "MODEL-B" else "Open Settings and choose Password."


def test_from_a_text_file_to_a_verdict(capsys) -> None:
    """The whole way, and a changed shared checklist makes the earlier results another test."""
    server = HTTPServer(("127.0.0.1", 0), _QuestionServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert main(["init", "--from", _file("q.txt", "\n".join(THREE)), "--provider", "openai_compatible",
                     "--model", "MODEL-A", "MODEL-B", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1",
                     "--judge-model", "JUDGE-MODEL"]) == 0
        checklist = Path("my_tasks/ALL.checklist.md")
        checklist.write_text("- [3] Says where to click\n- [1, overall] Friendly\n", encoding="utf-8")
        assert main(["suite", "run", "my_test.json"]) == 0
        assert "MODEL-A solved 3 more of 3 tasks" in capsys.readouterr().out
        checklist.write_text("- [3] Says where to click\n- [2, overall] Friendly\n", encoding="utf-8")
        assert main(["suite", "report", "my_test.json"]) != 0
        capsys.readouterr()
        assert main(["suite", "run", "my_test.json"]) == 0
    finally:
        server.shutdown()
        server.server_close()


# -- the README ------------------------------------------------------------------------------


def test_the_blocks_of_the_readme_work(capsys) -> None:
    main(["init", "--from", _file("q.txt", "\n".join(THREE))])
    readme = Path("my_tasks/README.md").read_text(encoding="utf-8")
    assert readme == questions_readme(with_paste=find("paste") is not None)
    (block,) = re.findall(r"```json\n(.*?)```", readme, re.DOTALL)
    Path("my_test.json").write_text(block, encoding="utf-8")
    commands = re.findall(r"^openbench (.*)$", readme, re.MULTILINE)
    capsys.readouterr()
    ran = 0
    for command in commands:
        if not command.startswith("paste "):  # it waits for a person
            assert main(command.split()) == 0, command
            ran += 1
    assert ran == 3
    assert "Nothing was sent" in capsys.readouterr().out


def test_the_readme_names_paste_only_when_it_is_there() -> None:
    assert "openbench paste" in questions_readme(with_paste=True)
    assert "paste" not in questions_readme(with_paste=False)


# -- a text file where a folder belongs ------------------------------------------------------


@pytest.mark.parametrize(("name", "content", "part"), [
    ("my questions.txt", "A?\nB?\n", 'is one text file, and a test needs a folder with a file for each task. Make that folder '
                                     "from your questions with: " + command_line(["openbench", "init", "--from", "my questions.txt"])),
    ("q.md", "# My questions\n", "openbench init --from q.md"),
    ("q.csv", "question\nA?\n", "is a table"),
    ("q.docx", b"PK\x03\x04\xff", "is a Word file"),
    ("q.txt", "A?".encode("utf-16"), "is one text file"),
])
def test_a_plain_message_for_a_file_of_questions(capsys, name, content, part) -> None:
    _file(name, content)
    for command in (["validate-dataset", name], ["pick", "--tasks", name, "--models", "mock=a", "mock=b", "--gap", "0.1"]):
        assert main(command) != 0
        error = capsys.readouterr().err
        assert part in error and "JSON" not in error


def test_records_in_a_file_with_another_name_still_load() -> None:
    row = json.dumps({"id": "a", "category": "c", "prompt": "Q", "expected_answer": "A"})
    assert len(DatasetLoader.load(_file("tasks.txt", row + "\n"))) == 1
    with pytest.raises(DatasetValidationError, match="Malformed JSON on line 2"):
        DatasetLoader.load(_file("broken.txt", row + "\n{oops\n"))
    with pytest.raises(DatasetValidationError, match="Malformed JSON on line 1"):
        DatasetLoader.load(_file("broken.jsonl", "A?\n"))
    with pytest.raises(DatasetValidationError, match="empty"):
        DatasetLoader.load(_file("empty.txt", ""))
