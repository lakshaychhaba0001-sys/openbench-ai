"""What a test file can reach and send, and what the plan says about it before anything is sent (offline)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest

from openbench.cli import main
from openbench.suite import SuiteError, load_suite

ELSEWHERE = "https://models.example.com/v1"
OPENAI = "https://api.openai.com/v1"


@pytest.fixture(autouse=True)
def place(monkeypatch, tmp_path) -> Path:
    """The folder ``test`` holds the test. ``private`` stands beside it, and isn't part of it."""
    for name in ("test/tasks", "test/more", "private/notes"):
        (tmp_path / name).mkdir(parents=True)
    for i in range(3):
        for folder in ("test/tasks", "private/notes"):
            (tmp_path / folder / f"t{i}.md").write_text(f"Is it {i}?", encoding="utf-8")
            (tmp_path / folder / f"t{i}.checklist.md").write_text("- Says yes", encoding="utf-8")
    (tmp_path / "test" / "prompt.txt").write_text("Be brief.\n", encoding="utf-8")
    (tmp_path / "private" / "prompt.txt").write_text("A diary.\n", encoding="utf-8")
    prices = {name: {"prompt_cost_per_1k_tokens": 0.001, "completion_cost_per_1k_tokens": 0.001} for name in ("a", "b", "j")}
    for folder in ("test", "private"):
        (tmp_path / folder / "prices.json").write_text(json.dumps(prices), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_API_KEY", "MY_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, f"value of {name}")
    monkeypatch.delenv("NOT_SET", raising=False)
    return tmp_path


@pytest.fixture
def sent(monkeypatch) -> list[tuple[str, str | None]]:
    """``(host, key)`` of every request, also those that only check a key."""
    log: list[tuple[str, str | None]] = []

    def request(method, url, headers, payload=None, **_):
        log.append((str(urlparse(url).hostname), (headers.get("Authorization") or "").removeprefix("Bearer ") or None))
        reply = "1 | YES | yes" if "Points:" in json.dumps(payload) else "yes"
        return {"choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5}, "data": []}

    monkeypatch.setattr("openbench.adapters.openai_compatible.request_json", request)
    return log


def write(judge: dict | None = None, model: dict | None = None, **changes) -> Path:
    """A test with two models of which the first is changed by ``model``."""
    data = {
        "suite_version": 1, "name": "x", "tasks": "tasks/", "gap": 0.2,
        "models": [{"id": "m1", "provider": "openai", "model": "a", **(model or {})},
                   {"id": "m2", "provider": "openai_compatible", "model": "b"}],
        "judge": {"provider": "openai_compatible", "model": "j", **(judge or {})}, **changes,
    }
    path = Path("test/test.json")
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def suite(*words: str) -> int:
    return main(["suite", words[0], "test/test.json", *words[1:]])


def link(at: str, to: Path, *, folder: bool = False) -> None:
    try:
        Path(at).symlink_to(to, target_is_directory=folder)
    except OSError:
        pytest.skip("links can't be made here")


# --- paths that lead out of the folder ------------------------------------------------------------


OUTSIDE = {
    "tasks": "private/notes", "system_prompt_file": "private/prompt.txt", "pricing_file": "private/prices.json",
    "cache_dir": "private/kept",
}


def with_path(field: str, value: str) -> dict:
    return {"judge": {"cache_dir": value}} if field == "cache_dir" else {field: value}


@pytest.mark.parametrize("how", ["dots", "dots in between", "absolute", "link"])
@pytest.mark.parametrize("field", list(OUTSIDE))
def test_a_path_out_of_the_folder_stops_with_its_name(field, how, place, sent, capsys):
    target = place / OUTSIDE[field]
    if field == "cache_dir":
        target.mkdir()
    value = {"dots": f"../{OUTSIDE[field]}", "dots in between": f"tasks/../../{OUTSIDE[field]}", "absolute": str(target),
             "link": "more/link"}[how]
    if how == "link":
        link("test/more/link", target, folder=target.is_dir())
    write(**with_path(field, value))
    for action in (["run"], ["run", "--dry-run"], ["report"], ["check"]):
        assert suite(*action) == 2
        err = capsys.readouterr().err
        assert f"{field} leads out of the test file's folder, to {target.resolve()}." in err and "--allow-outside" in err
    assert sent == [] and not Path("experiments").exists()
    assert suite("run", "--dry-run", "--allow-outside") == 0
    if field in ("tasks", "system_prompt_file"):
        assert str(target.resolve()) in capsys.readouterr().out


def test_a_folder_whose_name_only_begins_the_same_is_outside(place):
    (place / "test2").mkdir()
    (place / "test2" / "prompt.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SuiteError, match="leads out of"):
        load_suite(write(system_prompt_file="../test2/prompt.txt"))


@pytest.mark.parametrize("value", ["//other/share/prompt.txt", "\\\\other\\share\\prompt.txt"])
def test_another_computer_isnt_even_looked_up(value, monkeypatch):
    path = write(tasks=value)
    monkeypatch.setattr(Path, "resolve", lambda *_, **__: pytest.fail("it was looked up"))
    with pytest.raises(SuiteError, match="leads out of"):
        load_suite(path)


@pytest.mark.parametrize("name", ["cache_entries.jsonl", "cache_entries.lock"])
def test_the_files_in_the_judges_folder_cant_be_links_to_somewhere_else(name, place, capsys):
    Path("test/kept").mkdir()
    link(f"test/kept/{name}", place / "private" / "new.txt")
    write(judge={"cache_dir": "kept"})
    assert suite("run") == 2 and "cache_dir leads out of" in capsys.readouterr().err
    assert not (place / "private" / "new.txt").exists()


@pytest.mark.parametrize("value", ["prompt.txt", "./tasks/../prompt.txt", "../test/prompt.txt", "more/link"])
def test_paths_that_stay_in_the_folder_work_as_before(value, place):
    if value == "more/link":
        link("test/more/link", place / "test" / "prompt.txt")
    found = load_suite(write(system_prompt_file=value))
    assert found.system_prompt_file == Path("test") / value and not found.outside


def test_the_test_can_stand_in_a_folder_that_is_a_link(place, capsys):
    write(system_prompt_file="prompt.txt")
    link("shortcut", place / "test", folder=True)
    assert main(["suite", "run", "shortcut/test.json", "--dry-run"]) == 0


def test_printed_commands_keep_the_option(sent, capsys):
    write(tasks="../private/notes")
    assert suite("run", "--allow-outside") == 0
    assert "openbench suite report test/test.json --allow-outside --output report.html" in capsys.readouterr().out
    assert suite("report", "--allow-outside") == 0
    write(tasks="../private/notes", name="never run")
    assert suite("report", "--allow-outside") != 0
    assert "openbench suite run test/test.json --allow-outside" in capsys.readouterr().err


# --- what the plan says ---------------------------------------------------------------------------


def test_the_plan_names_the_files_the_addresses_and_the_keys(capsys):
    write(system_prompt_file="prompt.txt", model={"endpoint": ELSEWHERE, "api_key_env": "MY_KEY"},
          judge={"endpoint": "https://judge.example.com/v1"})
    assert suite("run", "--dry-run") == 0
    out = capsys.readouterr().out
    assert f"What is sent:\n  the tasks in {Path('test/tasks')}\n  the system prompt in {Path('test/prompt.txt')} (9 characters)\n" in out
    assert f"  openai_compatible/a: the tasks and the system prompt, at {ELSEWHERE}, with the key in MY_KEY\n" in out
    assert "/v1 (this computer), with the key in OPENAI_API_KEY\n" in out
    assert "  openai_compatible/j (judge): the tasks and every answer, at https://judge.example.com/v1, without a key\n" in out
    assert "value of" not in out


def test_a_key_that_isnt_there_is_said_beside_the_address(capsys):
    write(model={"api_key_env": "NOT_SET"})
    suite("run", "--dry-run")
    assert f"at {OPENAI}, without a key, because NOT_SET isn't set\n" in capsys.readouterr().out


def test_pick_says_the_same(capsys):
    words = ["pick", "--tasks", "test/tasks", "--models", "openai=a", "--judge-model", "mock=j", "--dry-run",
             "--variant", "short", "system-prompt-file=test/prompt.txt", "--variant", "none"]
    assert main(words) == 0
    out = capsys.readouterr().out
    assert "  the system prompt in test/prompt.txt (9 characters)\n" in out
    assert f"openai_compatible/a [short]: the tasks and the system prompt, at {OPENAI}, with the key in OPENAI_API_KEY\n" in out
    assert f"openai_compatible/a [none]: the tasks, at {OPENAI}, with the key" in out
    assert "mock/j (judge): the tasks and every answer, at this computer, without a key\n" in out
    assert main([*words, "--format", "json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["system_prompt_files"] == [{"file": "test/prompt.txt", "characters": 9}]
    assert plan["sent_to"][0]["key_variable"] == "OPENAI_API_KEY" and plan["stored_judge_replies"] == []


def test_stored_replies_of_the_judge_are_counted_in_the_plan_and_in_the_report(sent, capsys):
    write(judge={"cache_dir": "kept"})
    assert suite("run") == 0
    assert "of its replies are stored" not in capsys.readouterr().err
    # Both models gave the same answers, so one reply for each task is all there is.
    assert suite("run", "--dry-run") == 0
    line = f"openai_compatible/j (judge): 3 of its replies are stored in {Path('test/kept')}. Where one fits, it is used"
    assert line in capsys.readouterr().out
    assert suite("run") == 0
    capsys.readouterr()
    assert suite("report") == 0
    out = capsys.readouterr().out
    assert "were stored before, in the folder kept: all of the 3 replies for m" in out and "replies for m1 (a)" in out


def test_replies_of_another_judge_dont_count(sent, capsys):
    write(judge={"cache_dir": "kept"})
    suite("run")
    write(judge={"cache_dir": "kept", "model": "other"})
    capsys.readouterr()
    assert suite("run", "--dry-run") == 0 and "of its replies" not in capsys.readouterr().out


def test_a_broken_file_of_stored_replies_is_told_before_anything_is_paid_for(sent, capsys):
    Path("test/kept").mkdir()
    Path("test/kept/cache_entries.jsonl").write_text("{oops\n", encoding="utf-8")
    write(judge={"cache_dir": "kept"})
    assert suite("run") == 2 and "Corrupted cache file" in capsys.readouterr().err and sent == []


# --- a key at an address that the file chose ------------------------------------------------------


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def terminal(monkeypatch):
    def typed(text: str) -> None:
        monkeypatch.setattr(sys, "stdin", Terminal(text))
        monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    return typed


FILE_SENDS_A_KEY = [
    pytest.param({"model": {"endpoint": ELSEWHERE, "api_key_env": "MY_KEY"}}, "openai_compatible/a", id="a model"),
    pytest.param({"judge": {"endpoint": ELSEWHERE, "api_key_env": "MY_KEY"}}, "openai_compatible/j (judge)", id="the judge"),
    pytest.param({"model": {"endpoint": ELSEWHERE, "api_key_env": "OPENAI_API_KEY"}}, "openai_compatible/a", id="the usual key"),
]


@pytest.mark.parametrize(("changes", "who"), FILE_SENDS_A_KEY)
def test_a_script_needs_yes_before_a_key_goes_there(changes, who, sent, capsys):
    """Prices and a limit don't help: they come from the same file."""
    write(**changes, pricing_file="prices.json", max_cost=5)
    variable = (changes.get("model") or changes.get("judge"))["api_key_env"]
    assert suite("run") == 2
    err = capsys.readouterr().err
    assert f"{who} gets the key in {variable}, at {ELSEWHERE}." in err and "--yes" in err and "Nothing was sent." in err
    assert sent == [] and not Path("experiments").exists()
    assert suite("run", "--dry-run") == 0
    assert "A real run asks first" in (out := capsys.readouterr().out) and f"{who} gets the key in {variable}" in out
    assert suite("run", "--yes") == 0
    assert ("models.example.com", f"value of {variable}") in sent


@pytest.mark.parametrize(("typed", "goes_on"), [("y\n", True), ("n\n", False), ("", False)])
@pytest.mark.parametrize("priced", [True, False])
def test_a_person_is_asked_once(typed, goes_on, priced, sent, terminal, capsys):
    write(model={"endpoint": ELSEWHERE, "api_key_env": "MY_KEY"}, pricing_file="prices.json" if priced else None)
    terminal(typed)
    assert suite("run") == (0 if goes_on else 2)
    err = capsys.readouterr().err
    assert err.count("Go on? (y/n)") == 1 and "gets the key in MY_KEY" in err
    assert ("There is no price for" in err) != priced
    assert bool(sent) == goes_on


@pytest.mark.parametrize("model", [
    {},  # OpenAI itself, with its usual key
    {"api_key_env": "MY_KEY"},
    {"endpoint": OPENAI, "api_key_env": "MY_KEY"},
    {"endpoint": "http://localhost:9/v1", "api_key_env": "MY_KEY"},
    {"endpoint": ELSEWHERE},  # gets no key
    {"endpoint": ELSEWHERE, "api_key_env": "NOT_SET"},
])
def test_nothing_is_asked_when_no_key_goes_to_a_strange_address(model, sent, terminal, capsys):
    write(model=model, pricing_file="prices.json")
    terminal("n\n")
    assert suite("run") == 0 and "Go on?" not in capsys.readouterr().err


def test_pick_doesnt_ask_about_what_the_person_typed(sent, capsys):
    assert main(["pick", "--tasks", "test/tasks", "--gap", "0.2", "--models", "openai_compatible=a", "openai_compatible=b",
                 "--endpoint", ELSEWHERE, "--api-key-env", "MY_KEY", "--judge-model", "j"]) == 0
    assert "with the key in MY_KEY" in capsys.readouterr().err
