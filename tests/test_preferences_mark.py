"""openbench preferences mark: the better of two answers, blind, one pair at a time (v0.6.0). Everything is invented."""

from __future__ import annotations

import builtins
import json
import random
from pathlib import Path

import pytest

from openbench import preferences as prefs
from openbench.choosing import ChoiceSheet, ChoosingSession, load_pairs
from openbench.cli import main
from openbench.exceptions import ConfigurationError
from openbench.shell import command_line

ALPHA, BETA = "alpha-model-x", "beta-model-y"


def write_eval(path: Path, model: str, word: str, n: int = 4) -> Path:
    """An evaluation file, as ``openbench evaluate`` writes it."""
    responses = path.with_suffix(".in.json")
    data = path.with_suffix(".jsonl")
    data.write_text("".join(
        json.dumps({"id": f"rec_{i}", "category": "c", "prompt": f"Question {i}?\nSay why.", "expected_answer": f"sample {i}",
                    "difficulty": "easy", "source": "original"}) + "\n" for i in range(1, n + 1)
    ), encoding="utf-8")
    responses.write_text(json.dumps({
        "model_name": model, "model_version": "2026.01", "model_provider": "invented",
        "responses": [{"id": f"rec_{i}", "response": f"{word} {i}"} for i in range(1, n + 1)],
    }), encoding="utf-8")
    assert main(["evaluate", "--dataset", str(data), "--responses", str(responses), "--output", str(path)]) == 0
    return path


@pytest.fixture
def evals(tmp_path: Path) -> list[str]:
    return [str(write_eval(tmp_path / "zulu.json", ALPHA, "Red")), str(write_eval(tmp_path / "yankee.json", BETA, "Blue"))]


def create(evals: list[str], folder: Path, *options: str) -> int:
    return main(["preferences", "create", "--results", *evals, "--output", str(folder), *options])


@pytest.fixture
def folder(evals, tmp_path: Path, capsys) -> Path:
    assert create(evals, tmp_path / "prefs", "--seed", "3") == 0
    capsys.readouterr()
    return tmp_path / "prefs"


@pytest.fixture
def mark(folder: Path, monkeypatch, capsys):
    """Run the command. Each item is one line that is typed. Return everything on the screen."""

    def run(*typed: str, options: tuple[str, ...] = ("--annotator", "me"), code: int = 0, at: Path = folder) -> str:
        lines = iter(typed)

        def fake_input(prompt: str = "") -> str:
            print(prompt, end="")
            line = next(lines, None)
            if line is None:
                raise EOFError
            if line == "^C":
                raise KeyboardInterrupt
            print(line)
            return line

        monkeypatch.setattr(builtins, "input", fake_input)
        capsys.readouterr()
        assert main(["preferences", "mark", str(at), *options]) == code
        captured = capsys.readouterr()
        assert not list(lines), "not everything that was typed was read"
        return captured.out + captured.err

    return run


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def chosen(folder: Path, name: str = "me") -> dict[int, str]:
    """``{number of the pair: outcome}``"""
    order = {pair["task_id"]: n for n, pair in enumerate(rows(folder / "tasks.jsonl"), 1)}
    return {order[row["task_id"]]: row["outcome"] for row in rows(folder / f"annotations-{name}.jsonl")}


def shown(screen: str) -> list[int]:
    return [int(line.split()[1]) for line in screen.splitlines() if line.startswith("Pair ")]


# --- choosing ---------------------------------------------------------------------------------


def test_every_choice_reaches_the_right_model(folder: Path, mark, capsys) -> None:
    """Always the red answer, wherever it stands: model A wins every pair."""
    red = ["1" if pair["response_1"].startswith("Red") else "2" for pair in rows(folder / "tasks.jsonl")]
    assert set(red) == {"1", "2"}
    screen = mark(*red)
    assert shown(screen) == [1, 2, 3, 4]
    assert "Saved. 4 of 4 pairs have a choice." in screen and "All 4 pairs have a choice" in screen

    sheet, key = str(folder / "annotations-me.jsonl"), str(folder / "tasks.key.json")
    assert main(["preferences", "validate", "--key", key, "--annotations", sheet]) == 0
    assert "VALID (4 record(s) read)" in capsys.readouterr().out
    command = ["openbench", "preferences", "analyze", "--key", key, "--annotations", sheet, "--format", "markdown"]
    assert f"  {command_line(command)}\n" in screen
    assert main([*command[1:-1], "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["per_annotator"]["me"]["outcome_counts"] == {"A": 4, "B": 0, "tie": 0, "neither": 0}


def test_the_words_that_can_be_typed(folder: Path, mark) -> None:
    mark("L", " right ", "T", "neither")
    assert chosen(folder) == {1: "response_1", 2: "response_2", 3: "tie", 4: "neither"}
    row = rows(folder / "annotations-me.jsonl")[0]
    assert set(row) == set(prefs.REQUIRED_FIELDS) | {"schema_version"}


@pytest.mark.parametrize(("last", "code"), [("s", 0), ("/stop", 0), ("^C", 1), (None, 1)])
def test_stopping_keeps_every_choice_and_goes_on_there(folder: Path, mark, last, code) -> None:
    screen = mark("1", "t", *([last] if last else []), code=code)
    assert f"Stopped. 2 of 4 pairs have a choice, saved in {folder / 'annotations-me.jsonl'}" in screen
    # The name isn't needed again while there is nobody else.
    assert f"  {command_line(['openbench', 'preferences', 'mark', str(folder)])}\n" in screen
    assert shown(mark("2", "n", options=())) == [3, 4]
    assert chosen(folder) == {1: "response_1", 2: "tie", 3: "response_2", 4: "neither"}
    assert "Pair" not in mark(options=()).split("All 4 pairs")[0]


def test_saved_after_every_single_choice(folder: Path) -> None:
    sheet, seen = ChoiceSheet(folder, "me"), []

    def read(_prompt: str) -> str:
        path = folder / "annotations-me.jsonl"
        seen.append(len(rows(path)) if path.exists() else None)
        return "1"

    assert ChoosingSession(sheet, read=read, write=lambda _line: None).ask_all()
    assert seen == [None, 1, 2, 3]
    assert list(folder.glob("*.tmp")) == []


def test_skipped_pairs_stay_open(folder: Path, mark) -> None:
    screen = mark("k", "1", "skip", "2")
    assert shown(screen) == [1, 2, 3, 4]
    assert "2 skipped. 2 of 4 pairs have a choice" in screen and "To go on:" in screen and "All 4" not in screen
    assert chosen(folder) == {2: "response_1", 4: "response_2"}
    screen = mark("k", "b", "t", "1")  # skipped, then answered after all
    assert shown(screen) == [1, 3, 2, 3]
    assert "1 skipped" in screen
    assert chosen(folder) == {2: "tie", 3: "response_1", 4: "response_2"}
    screen = mark("k")
    assert "1 skipped. 3 of 4" in screen


def test_nothing_chosen_makes_no_file(folder: Path, mark) -> None:
    screen = mark("s")
    assert "Stopped. No pair has a choice yet." in screen and "--annotator me" in screen
    assert not (folder / "annotations-me.jsonl").exists()


def test_going_back_keeping_and_redoing(folder: Path, mark) -> None:
    screen = mark("b", "1", "b", "", "2", "b", "t", "s")
    assert "This is the first pair." in screen
    assert "(now answer 1, Enter keeps it)" in screen and "(now answer 2, Enter keeps it)" in screen
    assert chosen(folder) == {1: "response_1", 2: "tie"}
    mark("1", "1")
    assert shown(mark("n", "", options=("--redo", "4", "1"))) == [1, 4]
    assert chosen(folder) == {1: "neither", 2: "tie", 3: "response_1", 4: "response_1"}
    assert "--redo takes numbers from 1 to 4, not 0, 5" in mark(options=("--redo", "0", "5"), code=2)


def test_only_these_pairs(folder: Path, mark) -> None:
    screen = mark("1", "s", options=("--annotator", "me", "--only", "3", "2"))
    assert shown(screen) == [2, 3] and "--only 3 2\n" in screen
    assert "These pairs have a choice" in mark("1", options=("--only", "3"))
    assert sorted(chosen(folder)) == [2, 3]


def test_unknown_words_and_help(folder: Path, mark) -> None:
    screen = mark("", "both", "3", "?", "a", "s")
    assert screen.count("Type 1, 2, t or n.") == 3
    assert "skip this pair for now" in screen
    assert shown(screen) == [1, 1]


def test_a_note_is_the_rationale(folder: Path, mark) -> None:
    screen = mark("/note shorter, and still right", "a", "1", "/note", "s")
    assert "saved together with your choice" in screen and "Your note: shorter, and still right" in screen
    assert rows(folder / "annotations-me.jsonl")[0]["rationale"] == "shorter, and still right"
    mark("/note It names the date", "2", "s", options=("--redo", "1"))
    row = rows(folder / "annotations-me.jsonl")[0]
    assert (row["outcome"], row["rationale"]) == ("response_2", "It names the date")
    assert "A note can have 5000" in mark("/note " + "x" * 5001, "s")


def test_a_sample_answer_a_rubric_and_instructions_are_shown(evals, tmp_path: Path, mark) -> None:
    rubric = tmp_path / "rubric.json"
    rubric.write_text(json.dumps({
        "criteria": [{"name": "clear", "min": 1, "max": 5, "description": "Easy\nto read"}],
        "instructions": "Prefer the kinder answer.",
    }), encoding="utf-8")
    create(evals, tmp_path / "r", "--rubric", str(rubric), "--show-reference")
    screen = mark("s", at=tmp_path / "r")
    assert "  | Prefer the kinder answer.\n" in screen and "  - clear: Easy to read\n" in screen
    assert "The sample answer:\n  | sample 1\n" in screen
    assert "What to look for" not in mark("s")


# --- blind ------------------------------------------------------------------------------------


def test_the_screen_and_the_files_say_nothing_about_the_models(folder: Path, mark, evals) -> None:
    key = json.loads((folder / "tasks.key.json").read_text(encoding="utf-8"))
    (folder / "tasks.key.json").unlink()
    screen = mark("1", "2", "t", "n")
    secrets = (ALPHA, BETA, "invented", "2026.01", "rec_", "zulu", "yankee", "AB", "BA", "seed", "order\"")
    files = "".join(path.name + path.read_text(encoding="utf-8") for path in folder.iterdir())
    own = screen.replace(str(folder), "")
    for secret in secrets:
        assert secret not in own, secret
        assert secret not in files, secret
    assert {row["annotation_id"] for row in rows(folder / "annotations-me.jsonl")} == {
        f"me:{task['task_id']}" for task in key["tasks"]
    }
    # Without the key there is no result, so the file goes to whoever has it.
    assert "analyze" not in screen and "send annotations-me.jsonl to the person who made these pairs" in screen


def _order(folder: Path) -> list[str]:
    return [task["display_order"] for task in load(folder)["tasks"]]


def load(folder: Path) -> dict:
    return prefs.load_key(folder / "tasks.key.json")


def test_the_order_cant_be_worked_out_without_the_key(tmp_path: Path, capsys) -> None:
    """A seed that everyone knows, such as 0, would give the order away. So the usual one is secret."""
    evals = [str(write_eval(tmp_path / "a.json", ALPHA, "Red", 40)), str(write_eval(tmp_path / "b.json", BETA, "Blue", 40))]
    capsys.readouterr()
    for name in ("x", "y"):
        assert create(evals, tmp_path / name) == 0
    out = capsys.readouterr().out
    first, second = load(tmp_path / "x"), load(tmp_path / "y")
    assert first["preference_order_seed"] != second["preference_order_seed"]
    assert _order(tmp_path / "x") != _order(tmp_path / "y")
    known = random.Random(prefs._seed_int("0|preferences"))
    assert _order(tmp_path / "x") != ["AB" if known.random() < 0.5 else "BA" for _ in range(40)]
    assert str(first["preference_order_seed"]) not in out + (tmp_path / "x/tasks.jsonl").read_text(encoding="utf-8")


def test_a_named_seed_gives_the_order_it_always_gave(evals, tmp_path: Path) -> None:
    create(evals, tmp_path / "x", "--seed", "0")
    sources = [prefs.PreferenceSource(name, "m", "1", "p", {
        f"rec_{i}": {"prompt": "p", "response": "r", "reference": None, "category": "c", "difficulty": "easy", "valid": True}
        for i in range(1, 5)
    }) for name in ("zulu", "yankee")]
    built = prefs.PreferenceTaskBuilder().build(*sources).key["tasks"]
    assert [(t["task_id"], t["display_order"]) for t in load(tmp_path / "x")["tasks"]] == [
        (t["task_id"], t["display_order"]) for t in built
    ]


# --- files ------------------------------------------------------------------------------------


def test_making_the_tasks_again_keeps_the_choices(folder: Path, evals, tmp_path: Path, mark, capsys) -> None:
    mark("1", "2", "s")
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    assert create(evals, folder, "--overwrite") == 0  # the seed of the old key, so nothing changes
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    # Other tasks would leave the choices pointing at the wrong model, without a word.
    for options in (("--overwrite", "--seed", "4"), ("--overwrite", "--show-reference")):
        assert create(evals, folder, *options) == 1
        assert "has choices for the tasks that are in" in capsys.readouterr().err
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before


def test_a_damaged_key_is_replaced_with_a_new_seed(folder: Path, evals) -> None:
    (folder / "tasks.key.json").write_text("{", encoding="utf-8")
    assert create(evals, folder, "--overwrite") == 0
    assert load(folder)["preference_order_seed"] != 3


def test_rows_written_by_hand_keep_their_other_fields(folder: Path, mark) -> None:
    pairs = rows(folder / "tasks.jsonl")
    by_hand = [
        {"annotation_id": "r-2", "task_id": pairs[2]["task_id"], "annotator_id": "me", "outcome": "tie", "confidence": 0.5},
        {"annotation_id": f"me:{pairs[1]['task_id']}", "task_id": pairs[0]["task_id"], "annotator_id": "me",
         "outcome": "neither", "rationale": "both wrong", "metadata": {"round": 1}, "timestamp": "2026-12-24T10:00:00Z"},
    ]
    text = "\n\n".join(map(json.dumps, by_hand))
    (folder / "annotations-me.jsonl").write_bytes(b"\xef\xbb\xbf" + text.encode())
    assert shown(mark("1", "s")) == [2, 4]
    mark("2", options=("--redo", "3", "--only", "3"))
    after = rows(folder / "annotations-me.jsonl")
    assert after[0] == by_hand[1]
    assert after[1]["annotation_id"] == f"me:{pairs[1]['task_id']}:2"  # the usual ID was taken
    assert after[2] == {**by_hand[0], "outcome": "response_2"}
    assert main(["preferences", "validate", "--key", str(folder / "tasks.key.json"), "--annotations",
                 str(folder / "annotations-me.jsonl")]) == 0


def test_a_file_with_mistakes_isnt_touched(folder: Path, mark) -> None:
    pair = rows(folder / "tasks.jsonl")[0]["task_id"]
    path = folder / "annotations-me.jsonl"
    good = {"annotation_id": "1", "task_id": pair, "annotator_id": "me", "outcome": "tie"}
    for lines, said in (
        ([{**good, "outcome": "first"}], "line 1: outcome must be one of"),
        ([good, {**good, "annotation_id": "2"}], "annotations-me.jsonl: Annotator 'me' annotated task"),
        ([{**good, "annotator_id": "ana"}], "line 1: this choice isn't by 'me'"),
        ([{**good, "task_id": "gone"}], "is not in the task key"),
    ):
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        before = path.read_bytes()
        assert said in mark(code=1)
        assert path.read_bytes() == before


def test_a_change_from_outside_isnt_overwritten(folder: Path) -> None:
    sheet = ChoiceSheet(folder, "me")
    sheet.choose(0, "tie")
    (folder / "annotations-me.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="changed by something else"):
        sheet.choose(1, "tie")
    assert sheet.choice(1) == "" and (folder / "annotations-me.jsonl").read_bytes() == b""


def test_several_people(folder: Path, mark, capsys) -> None:
    assert "Say who you are with --annotator" in mark(options=(), code=2)
    mark("1", "1", "1", "1", options=("--annotator", "ana"))
    assert "Nothing was changed" in mark("n", options=("--annotator", "bne"), code=2)
    screen = mark("y", "2", "2", "2", "2", options=("--annotator", "ben"))
    assert "annotations-ana.jsonl" in screen and "annotations-ben.jsonl" in screen  # both are in the next command
    assert "There are choices for ana and ben. Say who you are" in mark(options=(), code=2)
    assert "--redo 4" in mark(options=("--annotator", "BEN"))  # one file on some systems, so one person
    assert "email" in mark("y", options=("--annotator", "me@example.com"), code=2)
    files = [str(path) for path in prefs.annotation_files(folder)]
    assert main(["preferences", "validate", "--key", str(folder / "tasks.key.json"), "--annotations", *files]) == 0


@pytest.mark.parametrize("line", [
    "{", "[]", '{"task_id": "x"}', '{"schema_version": "9", "task_id": "x", "prompt": "", "response_1": "", "response_2": ""}',
    '{"schema_version": "0.4.0", "task_id": "x/y", "prompt": "", "response_1": "", "response_2": ""}',
    '{"schema_version": "0.4.0", "task_id": "x", "prompt": "", "response_1": "", "response_2": null}',
    '{"schema_version": "0.4.0", "task_id": "x", "prompt": "", "response_1": "", "response_2": "", "rubric": [3]}',
    '{"schema_version": "0.4.0", "task_id": "x", "prompt": "", "response_1": "", "response_2": "", "rubric": [{"name": "a"}]}',
])
def test_a_file_that_isnt_a_list_of_pairs(tmp_path: Path, line: str) -> None:
    (tmp_path / "tasks.jsonl").write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="line 1: not a pair of answers"):
        load_pairs(tmp_path / "tasks.jsonl")


def test_an_answer_cant_play_the_screen(folder: Path, mark) -> None:
    pairs = rows(folder / "tasks.jsonl")
    pairs[0]["response_1"] = "ok\x1b[2J\n" + "=" * 72 + "\nPair 9 of 9\r\nAnswer 2:\u2028better"
    (folder / "tasks.jsonl").write_text("".join(json.dumps(pair) + "\n" for pair in pairs), encoding="utf-8")
    screen = mark("s")
    assert "\x1b" not in screen and shown(screen) == [1]
    assert screen.splitlines().count("Answer 2:") == 1


def test_create_prints_the_command(evals, tmp_path: Path, capsys, mark) -> None:
    assert create(evals, tmp_path / "two words") == 0
    command = ["openbench", "preferences", "mark", str(tmp_path / "two words"), "--annotator", "me"]
    assert f"  {command_line(command)}\n" in capsys.readouterr().out
    mark("1", "1", "1", "1", at=tmp_path / "two words")
