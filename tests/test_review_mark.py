"""openbench review mark, and marks taken over into a new review (v0.6.0). Everything is invented."""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.exceptions import ConfigurationError
from openbench.marking import MarkingSession, MarkSheet, carry_over, reviewers_of
from openbench.review import build_review, load_key
from openbench.shell import command_line
from test_review_files import (
    BAD,
    CHECKLIST,
    GOOD,
    MODEL_A,
    MODEL_B,
    RUNS,
    arms,
    create,
    fill,
    rows,
    save,
    says_good,
    store_run,
    write_dataset,
)

NEW_RUNS = ["run_cccc55556666", "run_dddd77778888"]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Two models, three tasks with three points each, no judge."""
    dataset = write_dataset(tmp_path / "tasks_in.jsonl", 3)
    store_run(tmp_path / "e", dataset, MODEL_A, "A", RUNS[0])
    store_run(tmp_path / "e", dataset, MODEL_B, "B", RUNS[1])
    return tmp_path / "e"


@pytest.fixture
def folder(root: Path, tmp_path: Path, capsys) -> Path:
    assert create(root, tmp_path / "review", "--reviewers", "me") == 0
    capsys.readouterr()
    return tmp_path / "review"


@pytest.fixture
def mark(folder: Path, monkeypatch, capsys):
    """Run the command. Each item is one line that is typed. Return everything on the screen."""

    def run(*typed: str, options: tuple[str, ...] = (), code: int = 0, at: Path = folder) -> str:
        lines = iter(typed)

        def fake_input(prompt: str = "") -> str:
            print(prompt, end="")
            try:
                line = next(lines)
            except StopIteration:
                raise EOFError from None
            if line == "^C":
                raise KeyboardInterrupt
            print(line)
            return line

        monkeypatch.setattr(builtins, "input", fake_input)
        assert main(["review", "mark", str(at), *options]) == code
        captured = capsys.readouterr()
        assert not list(lines), "not everything that was typed was read"
        return captured.out + captured.err

    return run


def marks(folder: Path, name: str = "me") -> list[list[str]]:
    return [list(row["points"].values()) for row in rows(folder / f"marks-{name}.jsonl")]


def shown(screen: str) -> list[int]:
    return [int(line.split()[1]) for line in screen.splitlines() if line.startswith("Answer ")]


# --- marking ----------------------------------------------------------------------------------


def test_marking_everything_and_the_way_to_the_report(folder: Path, mark, capsys) -> None:
    screen = mark(*["y", "N", " unsure "] * 6)
    assert shown(screen) == [1, 2, 3, 4, 5, 6]
    assert marks(folder) == [["yes", "no", "unsure"]] * 6
    tasks = rows(folder / "tasks.jsonl")
    assert [row["task_id"] for row in rows(folder / "marks-me.jsonl")] == [task["task_id"] for task in tasks]
    for point in CHECKLIST:
        assert screen.count(f". {point['text']}\n") == 6
    assert "All 6 answers are marked" in screen
    assert f"openbench review report {folder}" in screen
    assert main(["review", "validate", str(folder)]) == 0
    assert "me: 6 of 6 answers marked" in capsys.readouterr().out
    assert main(["review", "report", str(folder), "--resamples", "1000"]) == 0
    captured = capsys.readouterr()
    # No talk about a judge or a second person to someone who marks alone, and no warning.
    assert captured.out.startswith("me: 6 of 6 answers marked\nReport: ")
    assert captured.err == ""


def test_an_answer_with_an_open_point_counts_the_same_everywhere(folder: Path, mark, capsys) -> None:
    """It isn't marked yet. The person who gave the other marks counts all the same."""
    assert "Stopped. 1 of 6 answers are marked" in mark("y", "y", "n", "y", "s")
    for command in (["validate"], ["report", "--resamples", "1000"]):
        assert main(["review", command[0], str(folder), *command[1:]]) == 0
        assert "me: 1 of 6 answers marked\n" in capsys.readouterr().out
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert report["reviewers"]["me"] == {
        "answers_started": 2, "answers_marked": 1, "yes": 3, "no": 1, "unsure": 0, "points_left_empty": 2
    }
    assert "Not every answer is marked: me 1 of 6." in [warning["message"] for warning in report["warnings"]]
    assert "| me | 1 of 6 | 3 | 1 | 0 | 2 |" in (folder / "report.md").read_text(encoding="utf-8")


def test_nothing_on_the_screen_names_a_model_and_the_key_isnt_needed(folder: Path, mark) -> None:
    key = (folder / "tasks.key.json").read_text(encoding="utf-8")
    (folder / "tasks.key.json").unlink()
    screen = mark(*["y"] * 18)
    for secret in (MODEL_A, MODEL_B, "run_", "local_lookup", "support_0", "must", str(json.loads(key)["seed"])):
        assert secret not in screen
    # A person without the key can't make the report, so they aren't sent there.
    assert "review report" not in screen and "send marks-me.jsonl to the person who made this review" in screen


@pytest.mark.parametrize(("last", "code"), [("s", 0), ("/stop", 0), ("^C", 1), (None, 1)])
def test_stopping_keeps_every_mark_and_goes_on_there(folder: Path, mark, last, code) -> None:
    screen = mark("y", "y", "n", "u", *([last] if last else []), code=code)
    assert "Stopped. 1 of 6 answers are marked" in screen and f"  openbench review mark {folder}\n" in screen
    assert marks(folder)[:3] == [["yes", "yes", "no"], ["unsure", "", ""], ["", "", ""]]
    screen = mark("n", "n", "s")
    assert "6 answers to mark, 1 done." in screen
    assert shown(screen) == [2, 3]
    assert "1 of 3." not in screen.split("Answer 3")[0]  # the point that has a mark isn't asked again
    assert marks(folder)[1] == ["unsure", "no", "no"]


def test_saved_after_every_single_mark(folder: Path) -> None:
    sheet = MarkSheet(folder, "me")
    seen = []

    def read(_prompt: str) -> str:
        seen.append(sum(bool(mark) for row in marks(folder) for mark in row))
        return "y"

    assert MarkingSession(sheet, read=read, write=lambda _line: None).ask_all()
    assert seen == list(range(18))
    assert [path.name for path in folder.glob("*.tmp")] == []


def test_going_back_and_correcting(folder: Path, mark) -> None:
    # Back over the edge of an answer, change one mark, keep the other with Enter, then go on.
    screen = mark("y", "y", "y", "b", "b", "n", "s")
    assert shown(screen) == [1, 2, 1, 2]
    assert "y, n or u (now yes, Enter keeps it): " in screen
    assert marks(folder)[0] == ["yes", "no", "yes"]
    mark("b", "", "u", "s")
    assert marks(folder)[:2] == [["yes", "no", "yes"], ["unsure", "", ""]]


def test_back_at_the_first_point_and_unknown_words(folder: Path, mark) -> None:
    screen = mark("b", "maybe", "", "?", "yy", "a", "s")
    assert "This is the first point." in screen
    assert screen.count("Type y for yes, n for no or u for unsure.") == 3
    assert "go back one point" in screen
    assert shown(screen) == [1, 1]
    assert not any(any(row) for row in marks(folder))


def test_redo_asks_only_these_answers(folder: Path, mark) -> None:
    mark(*["y"] * 18)
    screen = mark("", "n", "", "n", "", "", options=("--redo", "2", "5"))
    assert shown(screen) == [2, 5]
    assert marks(folder) == [
        ["yes"] * 3, ["yes", "no", "yes"], ["yes"] * 3, ["yes"] * 3, ["no", "yes", "yes"], ["yes"] * 3,
    ]
    assert "from 1 to 6, not 0, 7" in mark(options=("--redo", "0", "7", "1"), code=2)


def test_only_asks_these_answers_and_goes_on_with_them(folder: Path, mark) -> None:
    screen = mark("y", "s", options=("--only", "5", "2"))
    assert shown(screen) == [2] and "--only 5 2\n" in screen
    assert shown(mark("n", "n", "u", "y", "y", options=("--only", "5", "2"))) == [2, 5]
    assert marks(folder) == [[""] * 3, ["yes", "no", "no"], [""] * 3, [""] * 3, ["unsure", "yes", "yes"], [""] * 3]
    assert "These answers are marked" in mark(options=("--only", "2"))
    assert "--only takes numbers from 1 to 6, not 9" in mark(options=("--only", "9"), code=2)


def test_note_stays_through_later_marks(folder: Path, mark) -> None:
    screen = mark("/note", "/NOTE Is a refund a return?", "y", "a", "s")
    assert "Write the remark behind it" in screen and "Your note: Is a refund a return?" in screen
    mark("y", "s")
    assert rows(folder / "marks-me.jsonl")[0]["note"] == "Is a refund a return?"
    assert "A note can have 5000" in mark("/note " + "x" * 5001, "s")


def test_a_file_that_was_begun_by_hand(folder: Path, mark) -> None:
    sheet = rows(folder / "marks-me.jsonl")
    sheet[0]["points"] = {"refund": "Y", "time": "n", "no_promise": "u"}
    sheet[1].update(timestamp="2026-12-24T10:00:00Z", points={"time": "yes"})
    text = "\n\n".join(json.dumps(row) for row in reversed(sheet[:5]))  # turned round, and one line missing
    (folder / "marks-me.jsonl").write_bytes(b"\xef\xbb\xbf" + text.encode())
    assert shown(mark("y", "n", "s")) == [2, 3]
    after = rows(folder / "marks-me.jsonl")
    assert [row["task_id"] for row in after] == [task["task_id"] for task in rows(folder / "tasks.jsonl")]
    assert marks(folder)[:2] == [["yes", "no", "unsure"], ["yes", "yes", "no"]]
    assert after[1]["timestamp"] == "2026-12-24T10:00:00Z"


def test_a_file_with_mistakes_isnt_touched(folder: Path, mark) -> None:
    sheet = rows(folder / "marks-me.jsonl")
    sheet[2]["points"]["refund"] = "perhaps"
    save(folder / "marks-me.jsonl", sheet)
    before = (folder / "marks-me.jsonl").read_bytes()
    assert "line 3: the mark for 'refund'" in mark(code=1)
    sheet[2].update(points={"refund": "yes"}, reviewer_id="somebody_else")
    save(folder / "marks-me.jsonl", sheet)
    assert "somebody_else" in mark(code=1)
    assert before != (folder / "marks-me.jsonl").read_bytes()


def test_a_change_from_outside_isnt_overwritten(folder: Path) -> None:
    sheet = MarkSheet(folder, "me")
    sheet.set_mark(0, 0, "yes")
    save(folder / "marks-me.jsonl", rows(folder / "marks-me.jsonl")[:3])
    before = (folder / "marks-me.jsonl").read_bytes()
    with pytest.raises(ConfigurationError, match="changed by something else"):
        sheet.set_mark(0, 1, "yes")
    assert (folder / "marks-me.jsonl").read_bytes() == before
    assert sheet.mark(0, 1) == ""


def test_whose_marks(root: Path, tmp_path: Path, mark) -> None:
    two = tmp_path / "two"
    create(root, two, "--reviewers", "ana", "ben")
    screen = mark(at=two, code=2)
    assert "There are marks files for ana and ben. Say who you are" in screen and "--reviewer ana" in screen
    mark("y", "s", at=two, options=("--reviewer", "BEN"))  # the same file on some systems, so the same person
    assert reviewers_of(two) == ["ana", "ben"]
    assert marks(two, "ben")[0][0] == "yes" and marks(two, "ana")[0][0] == ""

    # A slip of the keyboard starts no new file, but someone can join.
    assert "Nothing was changed" in mark("n", at=two, options=("--reviewer", "bne"), code=2)
    assert reviewers_of(two) == ["ana", "ben"]
    mark("y", "n", "s", at=two, options=("--reviewer", "carla"))
    assert reviewers_of(two) == ["ana", "ben", "carla"]
    assert marks(two, "carla")[0] == ["no", "", ""]
    assert f"  openbench review mark {two} --reviewer carla" in mark("s", at=two, options=("--reviewer", "carla"))
    assert "email" in mark("y", at=two, options=("--reviewer", "me@example.com"), code=1)


def test_an_answer_cant_play_the_screen(tmp_path: Path, mark) -> None:
    trick = "ok\x1b[2J\n" + "=" * 72 + "\nAnswer 9 of 9\r\n1 of 1. Fake\u2028next"
    dataset = write_dataset(tmp_path / "d.jsonl", 1)
    store_run(tmp_path / "t", dataset, MODEL_A, "A", RUNS[0], replies={1: trick})
    create(tmp_path / "t", tmp_path / "r", "--reviewers", "me", runs=RUNS[:1])
    screen = mark("s", at=tmp_path / "r")
    assert "\x1b" not in screen and shown(screen) == [1]
    assert "  | 1 of 1. Fake\n  | next" in screen


def test_a_terminal_that_cant_show_every_character(monkeypatch) -> None:
    import io
    import sys

    from openbench.commands._ask import show

    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    show("  | price: 5 \u20ac \U0001f600")
    out.flush()
    assert out.buffer.getvalue().decode("cp1252").replace(os.linesep, "\n") == "  | price: 5 \u20ac ?\n"


# --- marks from an earlier review -------------------------------------------------------------


def second_week(root: Path, tmp_path: Path, n: int = 4, **replies) -> None:
    dataset = write_dataset(tmp_path / "second.jsonl", n)
    store_run(root, dataset, MODEL_A, "A", NEW_RUNS[0], replies=replies.get("a"))
    store_run(root, dataset, MODEL_B, "B", NEW_RUNS[1], replies=replies.get("b"))


def test_marks_are_taken_over_and_only_the_rest_is_asked(root, folder, tmp_path, mark, capsys) -> None:
    fill(folder, "me", lambda text, point: "no" if "Reply B" in text else says_good(text, point))
    sheet = rows(folder / "marks-me.jsonl")
    sheet[0]["note"] = "remember this"
    save(folder / "marks-me.jsonl", sheet)
    first_text = rows(folder / "tasks.jsonl")[0]["answer"]
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    second_week(root, tmp_path)

    # The command from last week, once more: it says what to add, and that works as printed.
    assert create(root, folder, "--reviewers", "me", runs=NEW_RUNS) == 1
    error = capsys.readouterr().err
    new = tmp_path / "review_2"
    assert f"--output {new} --marks-from {folder}" in error
    assert create(root, new, "--marks-from", str(folder), runs=NEW_RUNS) == 0
    captured = capsys.readouterr()
    assert f"me: 6 of 8 answers are the same as in {folder}, so their marks are taken over." in captured.out
    assert captured.err == ""
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before

    texts = [task["answer"] for task in rows(new / "tasks.jsonl")]
    for text, row in zip(texts, rows(new / "marks-me.jsonl"), strict=True):
        given = list(row["points"].values())
        if "4:" in text:
            assert given == ["", "", ""]
        else:
            assert given == (["no"] * 3 if "Reply B" in text else ["yes", "yes", "no"])
        assert row["note"] == ("remember this" if text == first_text else "")
    screen = mark(*["y"] * 6, at=new)
    assert "8 answers to mark, 6 done." in screen
    assert shown(screen) == [n for n, text in enumerate(texts, 1) if "4:" in text]
    # And in the third week, the next free name.
    assert create(root, new, "--reviewers", "me", runs=NEW_RUNS) == 1
    assert f"--output {tmp_path / 'review_3'}" in capsys.readouterr().err


@pytest.mark.parametrize("change", ["prompt", "point", "order", "answer"])
def test_any_difference_in_the_text_means_marking_again(root, folder, tmp_path, change) -> None:
    fill(folder, "me", says_good)
    changes = {
        "prompt": {"prompt": "Customer 1: I was charged twice.\nWhat now? "},
        "point": {"metadata": {"checklist": [{**CHECKLIST[0], "text": "Says the extra payment will be returned."}, *CHECKLIST[1:]]}},
        "order": {"metadata": {"checklist": CHECKLIST[::-1]}},
        "answer": {},
    }[change]
    dataset = write_dataset(tmp_path / "n.jsonl", 1, **{"prompt": "Customer 1: I was charged twice.\nWhat now?", **changes})
    replies = {1: "Reply A1: we return it.\n\nBest wishes!"} if change == "answer" else None
    store_run(root, dataset, MODEL_A, "A", NEW_RUNS[0], replies=replies)
    review = build_review(arms(root, NEW_RUNS[:1]), tasks=1)
    assert carry_over(folder, review, ["me"]).rows == {"me": {}}


def test_weights_can_change_because_people_never_saw_them(root, folder, tmp_path) -> None:
    fill(folder, "me", says_good)
    heavier = [{**CHECKLIST[0], "marks": 9}, {**CHECKLIST[1], "must_pass": True}, CHECKLIST[2]]
    dataset = write_dataset(tmp_path / "n.jsonl", 3, metadata={"checklist": heavier})
    store_run(root, dataset, MODEL_A, "A", NEW_RUNS[0])
    review = build_review(arms(root, NEW_RUNS[:1]), tasks=3)
    assert len(carry_over(folder, review, ["me"]).rows["me"]) == 3


def test_half_marked_answers_and_contradictions(root, tmp_path) -> None:
    dataset = write_dataset(tmp_path / "same.jsonl", 2)
    store_run(root, dataset, MODEL_A, "A", NEW_RUNS[0])
    store_run(root, dataset, MODEL_B, "A", NEW_RUNS[1])  # both models wrote exactly the same
    old = tmp_path / "old"
    create(root, old, "--reviewers", "me", runs=NEW_RUNS)
    sheet = rows(old / "marks-me.jsonl")
    texts = [task["answer"] for task in rows(old / "tasks.jsonl")]
    ones, twos = ([n for n, text in enumerate(texts) if f"A{k}:" in text] for k in (1, 2))
    sheet[ones[0]]["points"]["refund"] = "yes"  # its twin is still blank: the mark counts for both
    sheet[twos[0]]["points"]["refund"] = "yes"
    sheet[twos[1]]["points"]["refund"] = "no"
    save(old / "marks-me.jsonl", sheet)
    review = build_review(arms(root, NEW_RUNS), tasks=2)
    carried = carry_over(old, review, ["me"])
    taken = {task["answer"] for task in review.tasks if task["task_id"] in carried.rows["me"]}
    assert len(carried.rows["me"]) == 2 and taken == {texts[ones[0]]}
    assert all(row["points"] == {"refund": "yes"} for row in carried.rows["me"].values())
    assert carried.uneven_tasks == 0  # the rest of the points is open for both models


def test_warns_when_the_rest_comes_from_one_model(root, folder, tmp_path, capsys) -> None:
    fill(folder, "me", says_good)
    second_week(root, tmp_path, n=3, b={1: "new words", 2: "more new words"})
    new = tmp_path / "new"
    assert create(root, new, "--marks-from", str(folder), runs=NEW_RUNS) == 0
    captured = capsys.readouterr()
    assert "me: 4 of 6 answers" in captured.out
    assert "for 2 task(s), only some of the models' answers are left to mark" in captured.err
    assert MODEL_B not in captured.out + captured.err
    assert load_key(new / "tasks.key.json")["carried_over"] == {"answers": {"me": 4}, "uneven_tasks": 2}
    fill(new, "me", says_good)
    assert main(["review", "report", str(new), "--resamples", "1000"]) == 0
    assert "weren't fully blind" in capsys.readouterr().err


def test_people_who_join_or_leave(root, tmp_path, capsys) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    create(root, old, "--reviewers", "ana", "ben")
    for name in ("ana", "ben"):
        fill(old, name, says_good)
    assert create(root, new, "--marks-from", str(old), "--reviewers", "ana", "carla") == 0
    out = capsys.readouterr().out
    assert "ana: 6 of 6" in out and "carla: 0 of 6" in out and "the marks of ben." in out
    assert reviewers_of(new) == ["ana", "carla"]
    assert create(root, tmp_path / "all", "--marks-from", str(old)) == 0
    assert reviewers_of(tmp_path / "all") == ["ana", "ben"]


def test_earlier_marks_with_mistakes_stop_it(root, folder, tmp_path, capsys) -> None:
    fill(folder, "me", lambda *_: "perhaps")
    assert create(root, tmp_path / "new", "--marks-from", str(folder)) == 1
    assert "marks-me.jsonl" in capsys.readouterr().err
    assert create(root, tmp_path / "new", "--marks-from", str(tmp_path / "nowhere")) == 1
    assert "no marks can be taken from it" in capsys.readouterr().err
    assert not (tmp_path / "new").exists()


# --- what create says -------------------------------------------------------------------------


def test_create_sends_everyone_to_their_marks(root, tmp_path, capsys) -> None:
    assert create(root, tmp_path / "two words", "--reviewers", "ana", "ben") == 0
    out = capsys.readouterr().out
    assert f"  {command_line(['openbench', 'review', 'mark', str(tmp_path / 'two words'), '--reviewer', 'ana'])}\n" in out
    assert "--reviewer ben\n" in out


@pytest.mark.parametrize(("tasks", "judged", "warned"), [(5, False, True), (6, False, False), (5, True, False)])
def test_too_few_tasks_are_named_before_the_work(tmp_path, capsys, tasks, judged, warned) -> None:
    dataset = write_dataset(tmp_path / "d.jsonl", tasks)
    judge = {i: GOOD if i % 2 else BAD for i in range(1, tasks + 1)} if judged else None
    store_run(tmp_path / "e", dataset, MODEL_A, "A", RUNS[0], judge)
    store_run(tmp_path / "e", dataset, MODEL_B, "B", RUNS[1], judge)
    assert create(tmp_path / "e", tmp_path / "r") == 0
    assert ("5 tasks are too few to show that a model is better: with 2 models it takes at least 6"
            in capsys.readouterr().out) is warned


def test_the_least_number_of_tasks_is_that_of_the_exact_test() -> None:
    from openbench.commands.review import _too_few
    from openbench.stats.tests import mcnemar_exact

    for models in (2, 3, 4):
        pairs = models * (models - 1) // 2
        fewest = next(n for n in range(1, 50) if pairs * mcnemar_exact(n, 0).p_value <= 0.05)
        assert f"at least {fewest}," in str(_too_few(models, fewest - 1))
        assert _too_few(models, fewest) is None
    assert _too_few(1, 1) is None
