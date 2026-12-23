"""Task folders: tasks as plain text files, read by the normal dataset loader."""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import pytest

from openbench.adapters.mock import MockModelProvider
from openbench.cache import ResponseCache
from openbench.catalog import DatasetCatalog
from openbench.checklist import ChecklistError, ChecklistPoint
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.evaluator import EvaluationConfig
from openbench.exceptions import DatasetValidationError, EmptyDatasetError
from openbench.experiments import ExperimentManager
from openbench.lineage import record_content_hashes
from openbench.quality import DatasetAuditor
from openbench.taskfolder import (
    checklist_to_text,
    load_task_folder,
    parse_checklist_text,
    write_task,
)

ROOT = Path(__file__).resolve().parents[1]

CHECKLIST = """\
# One point per line

- [3] Says the extra payment will be returned
- [2] Gives the time as 5 to 7 working days
- Polite and easy to read
- [must] Answers in the customer's language
- [must not] Promises something the policy doesn't allow
- [4, not] Blames the customer
"""
POINTS = (
    ChecklistPoint("p1", "Says the extra payment will be returned", marks=3),
    ChecklistPoint("p2", "Gives the time as 5 to 7 working days", marks=2),
    ChecklistPoint("p3", "Polite and easy to read"),
    ChecklistPoint("p4", "Answers in the customer's language", marks=0, must_pass=True),
    ChecklistPoint("p5", "Promises something the policy doesn't allow", marks=0, must_pass=True, avoid=True),
    ChecklistPoint("p6", "Blames the customer", marks=4, avoid=True),
)
FILES = {
    "refund.md": "Customer: I was charged twice.\n\nWrite the reply.\n",
    "refund.checklist.md": CHECKLIST,
    "capital.txt": "What is the capital of France?\n",
    "capital.answer.md": "Paris\n",
    "both.md": "Say hello to Ana.",
    "both.answer.txt": "Hello Ana!",
    "both.checklist.txt": "- Greets Ana by name",
}


def _folder(path: Path, files: dict[str, str | bytes]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (path / name).write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return path


def _error(folder: Path) -> str:
    with pytest.raises(DatasetValidationError) as caught:
        DatasetLoader.load(folder)
    return str(caught.value)


# -- reading -------------------------------------------------------------------------------


def test_a_folder_loads_with_answers_and_checklists(tmp_path) -> None:
    dataset = DatasetLoader.load(_folder(tmp_path / "my_tasks", FILES))
    assert dataset.name == "my_tasks"
    assert [r.id for r in dataset] == ["both", "capital", "refund"]
    assert dataset.categories == ["tasks"]
    both, capital, refund = dataset.records
    assert (capital.prompt, capital.expected_answer) == ("What is the capital of France?", "Paris")
    assert capital.metadata == {} and capital.checklist == ()
    assert refund.prompt == "Customer: I was charged twice.\n\nWrite the reply."
    assert refund.expected_answer == "" and not refund.has_reference
    assert refund.checklist == POINTS
    assert both.has_reference and both.checklist == (ChecklistPoint("p1", "Greets Ana by name"),)
    assert Path(str(refund.source_file)).name == "refund.md"


def test_the_checksum_is_pinned_and_does_not_depend_on_the_computer(tmp_path) -> None:
    """Order of creation, line breaks, a byte order mark, final line breaks and the ending don't matter."""
    names = list(FILES)
    checksums = set()
    for seed in range(4):
        random.Random(seed).shuffle(names)
        checksums.add(DatasetLoader.load(_folder(tmp_path / f"a{seed}", {n: FILES[n] for n in names})).checksum)
    windows = {n: b"\xef\xbb\xbf" + (t.rstrip("\n") + "\n\n").replace("\n", "\r\n").encode() for n, t in FILES.items()}
    checksums.add(DatasetLoader.load(_folder(tmp_path / "windows", windows)).checksum)
    swapped = {n[:-3] + ".TXT" if n.endswith(".md") else n[:-4] + ".MD": t for n, t in FILES.items()}
    checksums.add(DatasetLoader.load(_folder(tmp_path / "swapped", swapped)).checksum)
    # Stored runs keep this value. If it changes, a run on a task folder can't be matched any more.
    assert checksums == {"8ecd6626d3322415689fc9a060dfa1230fbcc58cd3b27a5349190b722b44be4b"}


def test_ids_come_from_file_names(tmp_path) -> None:
    files = {}
    for name in ("My  refund (v2)", "v1.2", "a_b-c", "10", "2"):
        files |= {f"{name}.md": "Q", f"{name}.answer.md": "A"}
    assert [r.id for r in DatasetLoader.load(_folder(tmp_path / "t", files))] == [
        "10", "2", "My-refund-v2-", "a_b-c", "v1.2"]


def test_names_that_lose_a_letter_get_their_own_stable_id(tmp_path) -> None:
    folder = _folder(tmp_path / "t", {
        "प्रश्न.md": "Q1", "प्रश्न.answer.md": "A", "उत्तर.md": "Q2", "उत्तर.answer.md": "A",
        "प्रश्न 2.md": "Q3", "प्रश्न 2.answer.md": "A", "उत्तर 2.md": "Q4", "उत्तर 2.answer.md": "A",
        "_.md": "Q5", "_.answer.md": "A", "🙂.md": "Q6", "🙂.answer.md": "A", "१.md": "Q7", "१.answer.md": "A"})
    # Pinned: stored runs find their tasks by these IDs.
    assert {r.prompt: r.id for r in DatasetLoader.load(folder)} == {
        "Q1": "task-e973ff27", "Q2": "task-2f1c8a0d", "Q3": "2-5022c870", "Q4": "2-e12e11fd",
        "Q5": "_", "Q6": "task-d06f1525", "Q7": "task-850240c0"}
    with pytest.raises(DatasetValidationError, match="already exists in प्रश्न"):
        write_task(folder, "task-e973ff27", "Q", answer="A")
    (folder / "उत्तर.answer.md").unlink()
    assert "उत्तर.md has no sample answer and no checklist; add उत्तर.answer.md" in _error(folder)


@pytest.mark.parametrize("form", ["NFC", "NFD"])
def test_a_hash_id_does_not_depend_on_how_the_disk_stores_the_name(tmp_path, form) -> None:
    prompt, answer = (unicodedata.normalize(form, n) for n in ("й.md", "й.answer.md"))
    dataset = DatasetLoader.load(_folder(tmp_path / "t", {prompt: "Q", answer: "A"}))
    assert [r.id for r in dataset] == ["task-15f2ccab"]


@pytest.mark.parametrize("form", ["NFC", "NFD"])
def test_an_accented_name_gives_one_id_however_the_disk_stores_it(tmp_path, form) -> None:
    prompt, answer = (unicodedata.normalize(form, n) for n in ("café au lait.md", "café au lait.answer.md"))
    dataset = DatasetLoader.load(_folder(tmp_path / "t", {prompt: "Q", answer: "A"}))
    assert [r.id for r in dataset] == ["caf-au-lait-7c413039"]


def test_files_that_are_not_tasks_are_left_out(tmp_path) -> None:
    folder = _folder(tmp_path / "t", {
        "a.md": "Q", "a.answer.md": "A", "README.md": "About", "readme.txt": "About", ".hidden.md": "x",
        "a.checklist.draft.md": "not [a checklist", "b.checklist.draft.txt": "x", "a.png": b"\x89PNG", "notes": "x",
        "a.md.bak": "old",
    })
    _folder(folder / "older", {"c.md": "Q"})
    (folder / "dir.md").mkdir()
    dataset = DatasetLoader.load(folder)
    assert [(r.id, r.expected_answer, r.checklist) for r in dataset] == [("a", "A", ())]


def test_a_folder_with_jsonl_loads_as_before(tmp_path) -> None:
    row = {"id": "j1", "category": "maths", "prompt": "2+2?", "expected_answer": "4"}
    folder = _folder(tmp_path / "t", {"tasks.jsonl": json.dumps(row) + "\n"})
    before = DatasetLoader.load(folder)
    _folder(folder, {"broken.md": "", "x.answer.md": "no task"})
    after = DatasetLoader.load(folder)
    assert [r.id for r in after] == ["j1"]
    assert (after.checksum, after.version, after.name) == (before.checksum, before.version, before.name)
    nested = _folder(tmp_path / "n", {"broken.md": ""})
    _folder(nested / "deep", {"tasks.jsonl": json.dumps(row) + "\n"})
    assert DatasetLoader.load(nested).checksum == before.checksum


def test_a_folder_without_tasks_is_still_an_empty_dataset(tmp_path) -> None:
    folder = _folder(tmp_path / "t", {"README.md": "x", "data.csv": "a,b"})
    with pytest.raises(EmptyDatasetError, match=r"No \.jsonl dataset files found in directory"):
        DatasetLoader.load(folder)
    with pytest.raises(FileNotFoundError):
        load_task_folder(tmp_path / "missing")
    with pytest.raises(DatasetValidationError, match="received a file"):
        load_task_folder(folder / "README.md")


def test_the_name_of_the_current_folder(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(_folder(tmp_path / "my_tasks", FILES))
    assert DatasetLoader.load(".").name == "my_tasks"
    assert DatasetLoader.load(".", dataset_name="other").name == "other"


# -- errors name the file ------------------------------------------------------------------


@pytest.mark.parametrize(("files", "parts"), [
    ({"a.md": " \n\n", "a.answer.md": "A"}, ["a.md is empty"]),
    ({"a.md": "Q", "a.answer.md": "\n"}, ["a.answer.md is empty"]),
    ({"a.md": "Q", "a.checklist.md": ""}, ["a.checklist.md is empty"]),
    ({"a.md": "Q"}, ["a.md has no sample answer and no checklist", "a.answer.md", "a.checklist.md"]),
    ({"a.answer.md": "A"}, ["a.answer.md is the answer of a task that isn't there", "a.md"]),
    ({"a.checklist.txt": "- x"}, ["a.checklist.txt is the checklist of a task that isn't there"]),
    ({"Refund.md": "Q", "Refund.answer.md": "A", "refunds.answer.md": "A"}, ["refunds.answer.md", "isn't there"]),
    ({"a.md": "Q", "a.txt": "Q", "a.answer.md": "A"}, ["a.md and a.txt are both the prompt"]),
    ({"a.md": "Q", "a.answer.md": "A", "a.answer.txt": "B"}, ["a.answer.md and a.answer.txt are both the answer"]),
    ({"a b.md": "Q", "a b.answer.md": "A", "a-b.md": "Q", "a-b.answer.md": "A"},
     ["a b.md and a-b.md both get the ID 'a-b'"]),
    ({"a.md": b"caf\xe9", "a.answer.md": "A"}, ["a.md is not UTF-8"]),
    ({"a.md": "Q".encode("utf-16"), "a.answer.md": "A"}, ["a.md is not UTF-8"]),
])
def test_folder_errors(tmp_path, files, parts) -> None:
    message = _error(_folder(tmp_path / "t", files))
    for part in parts:
        assert part in message


@pytest.mark.parametrize(("text", "line", "part"), [
    ("- ok\n- [msut] Is polite", 2, "'msut' in [msut] isn't allowed"),
    ("# title\n\n- [ ] A box", 3, "'' in [] isn't allowed"),
    ("- [x] A box", 1, "'x' in [x] isn't allowed"),
    ("- [3, overal] Tone", 1, "'overal' in [3, overal] isn't allowed; a bracket can hold a number of marks, 'must', "
                              "'must not', 'not' and 'overall'"),
    ("- [must, not] Both", 1, "[must, not] isn't clear; write [must] or [must not]"),
    ("- [must, must not] Both", 1, "isn't clear"),
    ("- [2, 3] Both", 1, "says the same thing twice"),
    ("- [2, overall, overall] Both", 1, "says the same thing twice"),
    ("- [overall] Tone", 1, "[overall] needs the marks too, as in [1, overall]"),
    ("- [not] Rude", 1, "needs the marks too, as in [1, not]"),
    ("- [must, 0] Nothing", 1, "marks go from 1 to 100, got [must, 0]"),
    ("- [3,] Comma", 1, "isn't allowed"),
    ("- [-1] Minus", 1, "'-1' in [-1] isn't allowed"),
    ("- [1.5] Half", 1, "'1.5' in [1.5] isn't allowed"),
    ("- [٣] Three", 1, "isn't allowed"),
    ("- [" + "9" * 5000 + "] Many", 1, "isn't allowed"),
    ("- [Policy](https://example.com) is named", 1, "'policy' in [policy] isn't allowed"),
    ("- [0] Nothing", 1, "marks go from 1 to 100, got [0]"),
    ("- [101] Too many", 1, "marks go from 1 to 100, got [101]"),
    ("- [3 Not closed", 1, "isn't closed"),
    ("- [3]", 1, "has no text"),
    ("-", 1, "has no text"),
    ("- A long point\n  that goes on", 2, "starts with '- '"),
    ("Is polite", 1, "starts with '- '"),
    ("-5 degrees is given", 1, "starts with '- '"),
    ("- ok\n# note\n- " + "x" * 1001, 3, "1001 characters"),
    ("- [must] Is polite", None, "at least one point must carry marks"),
    ("# only a note", None, "at least one point"),
    ("- x\n" * 51, None, "51 points"),
])
def test_checklist_errors_name_the_file_and_the_line(tmp_path, text, line, part) -> None:
    folder = _folder(tmp_path / "t", {"a.md": "Q", "a.checklist.md": text})
    with pytest.raises(DatasetValidationError) as caught:
        DatasetLoader.load(folder)
    assert part in str(caught.value)
    assert Path(str(caught.value.file_path)).name == "a.checklist.md"
    assert caught.value.line_number == line


# -- checklist text ------------------------------------------------------------------------


def test_checklist_text_reads_every_kind_of_line() -> None:
    assert parse_checklist_text(CHECKLIST) == POINTS
    assert parse_checklist_text(CHECKLIST.replace("\n", "\r\n")) == POINTS


def test_checklist_text_allows_small_differences_in_typing() -> None:
    points = parse_checklist_text("  * [ 3 ]Three\n-  [MUST  Not] Never\n- [2,NOT] Two\n- [1] [Name] is replaced\n- a [3] b\n- # x")
    assert [(p.text, p.marks, p.must_pass, p.avoid) for p in points] == [
        ("Three", 3, False, False), ("Never", 0, True, True), ("Two", 2, False, True),
        ("[Name] is replaced", 1, False, False), ("a [3] b", 1, False, False), ("# x", 1, False, False)]


@pytest.mark.parametrize(("line", "bracket"), [
    ("- Mentions the reset link [3]", "[3]"),
    ("- Mentions the reset link [3].", "[3]"),
    ("- Is polite [1, overall]", "[1, overall]"),
    ("- Promises a refund (must not)", "(must not)"),
    ("- Gives the price (2 marks)", "(2 marks)"),
    ("- (3) Mentions the reset link", "(3)"),
    ("- (must) Is polite", "(must)"),
])
def test_marks_in_the_wrong_place_are_not_taken_as_text(line, bracket) -> None:
    with pytest.raises(DatasetValidationError, match=re.escape(f"{bracket} looks like marks")) as caught:
        parse_checklist_text(f"- fine\n{line}")
    assert caught.value.line_number == 2
    # The way out that the message names.
    text = line.removeprefix("- ")
    (point,) = parse_checklist_text(f"- [1] {text}")
    assert (point.text, point.marks) == (text, 1)
    assert parse_checklist_text(checklist_to_text([point])) == (point,)


def test_other_brackets_are_text() -> None:
    lines = ["Names the year (2024)", "Names the tool (Excel)", "(Optional) greets", "Quotes [the rule]", "Says f(x) = 3"]
    assert [p.text for p in parse_checklist_text("".join(f"- {line}\n" for line in lines))] == lines


@pytest.mark.parametrize("word", ["must-not", "mustn't", "mustn\u2019t", "Must-Not"])
def test_other_ways_to_write_must_not(word) -> None:
    assert parse_checklist_text(f"- ok\n- [{word}, 2] Lies")[1] == ChecklistPoint(
        "p2", "Lies", marks=2, must_pass=True, avoid=True)


# -- one checklist for all -----------------------------------------------------------------


SHARED = {"a.md": "Q1", "b.txt": "Q2", "c.md": "Q3", "c.checklist.md": "- [2] Own", "d.md": "Q4", "d.answer.md": "A",
          "ALL.checklist.md": "- [3] Shared\n- [1, overall] Polite\n"}


def test_the_shared_checklist_is_for_tasks_with_nothing_of_their_own(tmp_path) -> None:
    records = DatasetLoader.load(_folder(tmp_path / "t", SHARED)).record_map
    shared = (ChecklistPoint("p1", "Shared", marks=3), ChecklistPoint("p2", "Polite", quote=False))
    assert records["a"].checklist == records["b"].checklist == shared
    assert records["c"].checklist == (ChecklistPoint("p1", "Own", marks=2),)
    assert records["d"].checklist == () and records["d"].expected_answer == "A"
    assert set(records) == {"a", "b", "c", "d"}


def test_the_shared_checklist_is_part_of_what_a_task_is(tmp_path) -> None:
    """Results are matched by content, so a changed shared checklist must change those tasks and no others."""
    folder = _folder(tmp_path / "t", SHARED)
    before = record_content_hashes(DatasetLoader.load(folder).records)
    checksum = DatasetLoader.load(folder).checksum
    _folder(folder, {"ALL.checklist.md": "- [2] Shared\n- [1, overall] Polite\n"})
    after = record_content_hashes(DatasetLoader.load(folder).records)
    assert {task for task in before if before[task] != after[task]} == {"a", "b"}
    assert DatasetLoader.load(folder).checksum != checksum
    # The same points in a file of the task's own are the same task.
    _folder(folder, {"a.checklist.md": "- [2] Shared\n- [1, overall] Polite\n"})
    assert record_content_hashes(DatasetLoader.load(folder).records) == after


@pytest.mark.parametrize(("files", "part"), [
    ({"ALL.checklist.md": "- [msut] x"}, "line 1"),
    ({"ALL.checklist.md": "# nothing yet"}, "at least one point"),
    ({"all.checklist.txt": "- x"}, "ALL.checklist.md and all.checklist.txt are both the checklist for all tasks"),
    ({"All.md": "Q"}, "no task can be called 'All'; rename All.md"),
])
def test_errors_of_the_shared_checklist(tmp_path, files, part) -> None:
    message = _error(_folder(tmp_path / "t", {**SHARED, **files}))
    assert part in message.replace("(file=", "(").replace("line=", "line ")


def test_one_message_names_every_task_without_a_checklist(tmp_path) -> None:
    files = {f"q{n:02}.md": "Q" for n in range(1, 16)}
    message = _error(_folder(tmp_path / "t", files))
    assert "15 tasks have no sample answer and no checklist" in message and "ALL.checklist.md" in message
    assert all(name in message for name in files)
    many = _error(_folder(tmp_path / "many", {f"q{n:03}.md": "Q" for n in range(100)}))
    assert "100 tasks" in many and "and 70 more" in many


def test_one_message_names_every_problem(tmp_path) -> None:
    folder = _folder(tmp_path / "t", {
        "a.md": "", "b.md": "Q", "c.md": "Q", "c.checklist.md": "- ok\n- Names it [3]", "d.answer.md": "A", "e.md": "Q", "e.txt": "Q",
        "e.answer.md": "A"})
    message = _error(folder)
    assert "has 5 problems" in message
    for part in ("a.md is empty", "2 tasks have no sample answer", "c.checklist.md, line 2:", "d.answer.md is the answer of",
                 "e.md and e.txt are both the prompt"):
        assert part in message


def test_validate_dataset_shows_what_it_read(tmp_path, capsys) -> None:
    folder = _folder(tmp_path / "t", {**SHARED, "extra.docx": "x", "README.md": "x", ".hidden": "x", "a.checklist.draft.md": "- x",
                                      "c.checklist.md": "- [must not, 2] Lies\n- [1, not] Rambles\n- Ends"})
    (folder / "old").mkdir()
    assert main(["validate-dataset", str(folder)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Valid: 't' (4 tasks)",
        "ALL.checklist.md is the checklist of 2 tasks: a, b",
        "  p1   3 marks          Shared",
        "  p2   1 mark, overall  Polite",
        "Checklist of c:",
        "  p1   must not, 2 marks  Lies",
        "  p2   1 mark, not        Rambles",
        "  p3   1 mark             Ends",
        "Only a sample answer: 1 task: d",
        "Note: a comparison scores all tasks in one way, by checklist or by sample answer, and these tasks don't all have "
        "the same.",
        "Not read: a.checklist.draft.md, extra.docx, old/. Only .md and .txt files directly in the folder are tasks, and a "
        "checklist draft counts once you rename it.",
    ]
    for name in ("a.md", "b.txt", "extra.docx", "a.checklist.draft.md"):
        (folder / name).unlink()
    main(["validate-dataset", str(folder)])
    assert "ALL.checklist.md isn't used" in capsys.readouterr().out
    many = _folder(tmp_path / "many", {f"q{n}{end}": "- x" for n in range(12) for end in (".md", ".checklist.md")})
    main(["validate-dataset", str(many)])
    assert "And 2 more tasks with a checklist of their own." in capsys.readouterr().out


def test_validate_dataset_says_nothing_new_about_jsonl(tmp_path, capsys) -> None:
    row = {"id": "j1", "category": "maths", "prompt": "2+2?", "expected_answer": "4"}
    folder = _folder(tmp_path / "t", {"tasks.jsonl": json.dumps(row) + "\n", "ALL.checklist.md": "- x"})
    for path in (folder, folder / "tasks.jsonl"):
        assert main(["validate-dataset", str(path)]) == 0
        assert len(capsys.readouterr().out.splitlines()) == 1


def test_overall_and_marks_on_a_must_point() -> None:
    points = parse_checklist_text(
        "- [1, overall] a\n- [must, overall] b\n- [must not, overall] c\n- [must, 2] d\n- [must, 2, overall] e\n"
        "- [must not, 3] f\n- [ Overall ,4,NOT ] g\n- [2, must] h")
    assert [(p.marks, p.must_pass, p.avoid, p.quote) for p in points] == [
        (1, False, False, False), (0, True, False, False), (0, True, True, False), (2, True, False, True),
        (2, True, False, False), (3, True, True, True), (4, False, True, False), (2, True, False, True)]


def test_every_kind_of_point_reads_back_the_same(tmp_path) -> None:
    kinds = [
        (marks, must_pass, avoid, quote, text)
        for marks in (0, 1, 2, 100) for must_pass in (False, True) for avoid in (False, True)
        for quote in (False, True) for text in ("Says so", "[2] is quoted")
        if marks or must_pass
    ]
    points = [
        ChecklistPoint(f"p{i % 40 + 1}", text, marks=marks, must_pass=must_pass, avoid=avoid, quote=quote)
        for i, (marks, must_pass, avoid, quote, text) in enumerate(reversed(kinds))
    ]
    for number, part in enumerate((points[:40], points[40:])):
        assert parse_checklist_text(checklist_to_text(part)) == tuple(part)
        write_task(tmp_path / "t", f"t{number}", "Q", checklist=part)
        assert DatasetLoader.load(tmp_path / "t").record_map[f"t{number}"].checklist == tuple(part)


def test_only_line_breaks_split_lines() -> None:
    assert [p.text for p in parse_checklist_text("- one\u2028still one\n- two\x0cstill two")] == [
        "one\u2028still one", "two\x0cstill two"]


def test_checklist_to_text_is_the_reverse() -> None:
    assert checklist_to_text(POINTS) == CHECKLIST.split("\n\n", 1)[1]
    tricky = tuple(
        ChecklistPoint(f"p{i}", text)
        for i, text in enumerate(["[must] in the text", "# hash", "- dash", "a\u2028b", "उत्तर", "[open", "]"], start=1)
    )
    assert parse_checklist_text(checklist_to_text(tricky)) == tricky


@pytest.mark.parametrize(("point", "part"), [
    (ChecklistPoint("refund", "x"), "must be 'p1'"),
    (ChecklistPoint("p1", "one\n- two"), "line break"),
    (ChecklistPoint("p1", "one\r"), "line break"),
    (ChecklistPoint("p1", " x"), "spaces"),
    (ChecklistPoint("p1", "x", marks=0), "marks go from 1"),
    (ChecklistPoint("p1", "x", marks=101), "marks go from 1"),
    (ChecklistPoint("p1", ""), "no text"),
])
def test_checklist_to_text_refuses_what_it_would_change(point, part) -> None:
    with pytest.raises(ChecklistError, match=re.escape(part)):
        checklist_to_text([point])


# -- writing -------------------------------------------------------------------------------


@pytest.mark.parametrize("prompt", ["Q", "  two\n\n\nlines  ", "\n starts with a break", "# रिफंड\u2028é", "a\x00b\x0c"])
def test_reading_gives_back_what_was_written(tmp_path, prompt) -> None:
    folder = tmp_path / "new" / "t"
    written = write_task(folder, "Refund_1.v-2", prompt, answer=prompt, checklist=POINTS)
    assert [p.name for p in written] == ["Refund_1.v-2.md", "Refund_1.v-2.answer.md", "Refund_1.v-2.checklist.md"]
    assert all(b"\r" not in p.read_bytes() for p in written)
    write_task(folder, "only-answer", prompt, answer="A")
    write_task(folder, "only-checklist", prompt, checklist=POINTS[:1])
    full, with_answer, with_checklist = DatasetLoader.load(folder)
    assert (full.id, full.prompt, full.expected_answer, full.checklist) == ("Refund_1.v-2", prompt, prompt, POINTS)
    assert (with_answer.expected_answer, with_answer.checklist) == ("A", ())
    assert (with_checklist.expected_answer, with_checklist.checklist) == ("", POINTS[:1])


@pytest.mark.parametrize("task_id", [
    "", ".hidden", "a b", "a/b", "../a", "a\\b", "a:b", "é", "readme", "README", "x.answer", "x.Checklist",
    "x.checklist.draft", "all", "ALL", "con", "NUL.x", "com1", "a" * 201, "a\n", "a\0",
])
def test_ids_that_would_not_read_back_everywhere_are_refused(tmp_path, task_id) -> None:
    with pytest.raises(DatasetValidationError, match="can't be the name of a task file"):
        write_task(tmp_path / "t", task_id, "Q", answer="A")
    assert not (tmp_path / "t").exists()


@pytest.mark.parametrize("change", [
    {"prompt": ""}, {"prompt": " \n"}, {"prompt": "Q\n"}, {"prompt": "a\r\nb"}, {"prompt": "\ufeffQ"},
    {"prompt": "\ud800"}, {"answer": ""}, {"answer": "A\n"}, {"answer": None}, {"checklist": []},
    {"checklist": [ChecklistPoint("refund", "x")]},
])
def test_what_a_text_file_can_not_keep_is_refused_before_writing(tmp_path, change) -> None:
    values = {"prompt": "Q", "answer": "A", **change}
    with pytest.raises(DatasetValidationError):
        write_task(tmp_path / "t", "a", values.pop("prompt"), **values)
    assert not (tmp_path / "t").exists()


def test_writing_never_replaces_a_task(tmp_path) -> None:
    folder = _folder(tmp_path / "t", {"my task.txt": "Q", "my task.answer.md": "A", "Other.answer.md": "A"})
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    for task_id in ("my-task", "MY-TASK", "other"):
        with pytest.raises(DatasetValidationError, match="already exists"):
            write_task(folder, task_id, "New", answer="New")
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_writing_next_to_jsonl_files_is_refused(tmp_path) -> None:
    folder = _folder(tmp_path / "t", {"tasks.jsonl": "{}\n"})
    with pytest.raises(DatasetValidationError, match="not read as tasks"):
        write_task(folder, "a", "Q", answer="A")
    assert [p.name for p in folder.iterdir()] == ["tasks.jsonl"]


# -- the commands --------------------------------------------------------------------------


def test_run_and_resume_work_on_a_folder(tmp_path) -> None:
    folder = _folder(tmp_path / "my_tasks", {
        "a.md": "2+2?", "a.answer.md": "4", "b.md": "3+3?", "b.answer.md": "6"})
    manager = ExperimentManager(tmp_path / "runs")
    config = EvaluationConfig(metric_names=["exact_match"])
    no_cache = ResponseCache(enabled=False)
    first, _, _ = manager.execute_and_record(
        DatasetLoader.load(folder), MockModelProvider(fail_on_ids=["b"]), config, cache=no_cache)
    assert first.status == "partial"
    provider = MockModelProvider()
    second, evaluation, _ = manager.resume_run(first.run_id, provider, cache=no_cache)
    assert second.status == "completed" and provider.call_counts == {"b": 1}
    assert second.dataset_checksum == first.dataset_checksum
    assert evaluation.aggregate_results["exact_match"].score == 1.0


def test_the_command_line_takes_a_folder(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    _folder(tmp_path / "my_tasks", FILES)
    assert main(["validate-dataset", "my_tasks/"]) == 0
    assert "Valid: 'my_tasks' (3 tasks)" in capsys.readouterr().out
    common = ["run", "--dataset", "my_tasks/", "--provider", "mock", "--model", "demo"]
    assert main([*common, "--metrics", "llm_judge", "--dry-run"]) == 0
    capsys.readouterr()
    for name in ("refund.md", "refund.checklist.md"):
        (tmp_path / "my_tasks" / name).unlink()
    assert main([*common, "--metrics", "exact_match", "--experiments-dir", "runs"]) == 0
    run_id = next(d.name for d in (tmp_path / "runs").iterdir() if d.name.startswith("run_"))
    assert main(["runs", "resume", run_id, "--experiments-dir", "runs"]) == 0
    (tmp_path / "my_tasks" / "both.checklist.txt").write_text("- ok\n- [msut] typo\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["validate-dataset", "my_tasks/"]) != 0
    error = capsys.readouterr().err
    assert "both.checklist.txt" in error and "line=2" in error


def test_quality_checks_read_the_folder(tmp_path) -> None:
    folder = _folder(tmp_path / "t", {**FILES, "again.md": FILES["capital.txt"], "again.answer.md": "todo"})
    report = DatasetAuditor().audit(folder).to_dict()
    assert report["subject"]["record_count"] == 4
    found = {f["check_id"]: f["record_ids"] for f in report["findings"]}
    assert set(found["DQ002"]) == {"again", "capital"} and set(found["DQ006"]) == {"again"}
    assert "DQ005" not in found and "DQ012" not in found
    assert {Path(f["path"]).name: f["sha256"] for f in report["subject"]["files"]} == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    assert DatasetCatalog.compute_stats(folder)["files_count"] == 9

    (folder / "refund.checklist.md").write_text("- [oops] x\n", encoding="utf-8")
    errors = [f for f in DatasetAuditor().audit(folder).to_dict()["findings"] if f["severity"] == "error"]
    assert errors[0]["check_id"] == "DQ012" and "refund.checklist.md" in errors[0]["message"]

    other = _folder(tmp_path / "other", {"data.csv": "a,b"})
    assert DatasetAuditor().audit(other).to_dict()["subject"]["record_count"] == 0


def test_the_examples_in_the_docs_work(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    text = (ROOT / "docs" / "task_folders.md").read_text(encoding="utf-8")
    checklist = next(b for b in re.findall(r"```text\n(.*?)```", text, re.DOTALL) if b.startswith("# One point"))
    assert parse_checklist_text(checklist) == (
        *POINTS[:2], ChecklistPoint("p3", "Polite and easy to read", quote=False), *POINTS[3:5])
    for line in re.findall(r"^\| `(- .*?)` \|", text, re.MULTILINE):
        assert parse_checklist_text(f"{line}\n- one more")[0].text == "Text"
    assert parse_checklist_text("- [1] [Name] is replaced by a real name")[0].text == "[Name] is replaced by a real name"
    exec(compile(text.split("```python\n")[1].split("```")[0], "docs/task_folders.md", "exec"), {})  # noqa: S102
    assert capsys.readouterr().out == "['capital', 'refund']\n"


# -- links in a folder from someone else -----------------------------------------------------------


def _link(path: Path, target: Path) -> None:
    try:
        path.symlink_to(target)
    except OSError:
        pytest.skip("this system doesn't let us make links")


def test_a_link_that_leads_outside_is_not_a_task(tmp_path, capsys) -> None:
    (tmp_path / "private.txt").write_text("my private notes", encoding="utf-8")
    folder = _folder(tmp_path / "t", {"a.md": "Capital of France?", "a.answer.md": "Paris", "x.answer.md": "left alone"})
    _link(folder / "x.md", tmp_path / "private.txt")
    _link(folder / "y.txt", Path("..") / "private.txt")
    dataset = load_task_folder(folder)
    assert [record.id for record in dataset.records] == ["a"]
    assert main(["validate-dataset", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "Not read: x.answer.md. Only .md" in out
    assert "Not read: x.md, y.txt are links to a place outside the folder." in out and "private notes" not in out
    (folder / "a.md").unlink()
    (folder / "a.answer.md").unlink()
    assert "Not read: x.md, y.txt are links" in _error(folder)


@pytest.mark.parametrize("name", ["a.answer.md", "a.checklist.md", "ALL.checklist.md"])
def test_an_answer_or_a_checklist_that_leads_outside_is_an_error(tmp_path, name) -> None:
    (tmp_path / "outside.md").write_text("- Kind", encoding="utf-8")
    files = {"a.md": "Hello", "ALL.checklist.md": "- Short"}
    files.pop(name, None)
    folder = _folder(tmp_path / "t", files)
    _link(folder / name, tmp_path / "outside.md")
    assert f"{name} is a link to a place outside this folder" in _error(folder)


def test_links_inside_the_folder_are_read(tmp_path) -> None:
    folder = _folder(tmp_path / "t", {"a.md": "Hello", "b.md": "Bye", "a.checklist.md": "- Kind"})
    (folder / "more").mkdir()
    (folder / "more" / "c.md").write_text("Third", encoding="utf-8")
    _link(folder / "b.checklist.md", Path("a.checklist.md"))
    _link(folder / "c.md", folder / "more" / "c.md")
    _link(folder / "c.checklist.md", folder / "b.checklist.md")
    assert [record.prompt for record in load_task_folder(folder).records] == ["Hello", "Bye", "Third"]
    # The folder itself may be a link: the person who runs the command chose it.
    _link(tmp_path / "other", folder)
    assert len(load_task_folder(tmp_path / "other").records) == 3
