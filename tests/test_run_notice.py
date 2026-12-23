"""What `openbench run` says about addresses, keys and files, and what a profile may do with a key (offline)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest

from openbench.cli import main

ELSEWHERE = "https://models.example.com/v1"
OPENAI = "https://api.openai.com/v1"


@pytest.fixture(autouse=True)
def place(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    rows = [{"id": f"t{i}", "category": "c", "prompt": f"Is it {i}?", "expected_answer": "yes"} for i in range(2)]
    Path("d.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    for name in ("OPENAI_API_KEY", "MY_KEY"):
        monkeypatch.setenv(name, f"value of {name}")


@pytest.fixture
def sent(monkeypatch) -> list[tuple[str, str | None]]:
    log: list[tuple[str, str | None]] = []

    def request(method, url, headers, payload=None, **_):
        log.append((str(urlparse(url).hostname), (headers.get("Authorization") or "").removeprefix("Bearer ") or None))
        return {"choices": [{"message": {"content": "4"}, "finish_reason": "stop"}], "usage": {}}

    monkeypatch.setattr("openbench.adapters.openai_compatible.request_json", request)
    return log


def profile(judge: dict | None = None, execution: dict | None = None, **provider) -> list[str]:
    data = {
        "name": "p", "dataset": {"path": "d.jsonl"}, "metrics": ["exact_match"],
        "provider": {"name": "openai_compatible", "model": "m", **provider}, "execution": execution or {},
    }
    if judge:
        data.update(metrics=["llm_judge"], metric_options={"llm_judge": {"model": "j", **judge}})
    Path("p.json").write_text(json.dumps(data), encoding="utf-8")
    return ["run", "--config", "p.json"]


TYPED = ["run", "--dataset", "d.jsonl", "--provider", "openai_compatible", "--model", "m", "--metrics", "exact_match"]


# --- one line for each field of a profile --------------------------------------------------------


@pytest.mark.parametrize("field", ["model", "endpoint", "api_key_env", "model_version"])
@pytest.mark.parametrize("of_the_judge", [False, True])
def test_no_field_of_a_profile_can_add_a_line(sent, capsys, field, of_the_judge):
    changed = {"endpoint": ELSEWHERE, "api_key_env": "MY_KEY", field: "https://a.example.com\n  another line"}
    command = profile(judge=changed) if of_the_judge else profile(**changed)
    for options in (["--dry-run"], ["--yes"]):
        assert main([*command, *options]) == 1
        shown = capsys.readouterr()
        assert f"{field}' in p.json must be one line" in shown.err and "another line" not in shown.out + shown.err
    assert not sent


def test_a_folder_in_a_profile_is_one_line(sent, capsys):
    assert main(profile(execution={"cache_dir": "kept\n  another line"})) == 1
    assert "'execution.cache_dir' in p.json must be one line" in capsys.readouterr().err


def test_a_system_prompt_in_a_profile_can_have_lines(sent):
    assert main(profile(system_prompt="One.\nTwo.", endpoint=ELSEWHERE)) == 0
    assert sent


# --- which key a profile gets ---------------------------------------------------------------------


def test_a_profiles_address_gets_no_key_that_was_meant_for_another(sent, capsys):
    assert main(profile(endpoint=ELSEWHERE)) == 0
    assert set(sent) == {("models.example.com", None)}
    err = capsys.readouterr().err
    assert "Note: the model m at models.example.com gets no API key." in err and "provider.api_key_env in the profile" in err


@pytest.mark.parametrize(("provider", "host", "key"), [
    ({"endpoint": OPENAI}, "api.openai.com", "OPENAI_API_KEY"),
    ({"endpoint": "http://localhost:9/v1"}, "localhost", "OPENAI_API_KEY"),
    ({}, "localhost", "OPENAI_API_KEY"),
    ({"endpoint": ELSEWHERE, "api_key_env": "MY_KEY"}, "models.example.com", "MY_KEY"),
    ({"endpoint": ELSEWHERE, "api_key_env": "OPENAI_API_KEY"}, "models.example.com", "OPENAI_API_KEY"),
])
def test_every_other_profile_sends_what_it_did(provider, host, key, sent, capsys):
    """In a script, also without --yes: released versions did that."""
    assert main(profile(**provider)) == 0
    assert set(sent) == {(host, f"value of {key}")}


def test_a_key_or_an_address_that_was_typed_counts_as_before(sent):
    assert main([*profile(endpoint=ELSEWHERE), "--api-key-env", "MY_KEY"]) == 0
    assert main([*profile(), "--endpoint", ELSEWHERE, "--no-cache"]) == 0
    assert main([*TYPED, "--endpoint", ELSEWHERE, "--no-cache"]) == 0
    assert [key for _, key in sent] == ["value of MY_KEY"] * 2 + ["value of OPENAI_API_KEY"] * 4


# --- what is said ---------------------------------------------------------------------------------


@pytest.mark.parametrize("dry", [True, False])
def test_a_run_says_who_gets_what_before_the_first_request(dry, sent, capsys):
    Path("prompt.txt").write_text("Be brief.\n", encoding="utf-8")
    words = profile(judge={"endpoint": "https://judge.example.com/v1", "api_key_env": "MY_KEY"}, endpoint=OPENAI)
    assert main([*words, "--system-prompt-file", "prompt.txt", *(["--dry-run"] if dry else [])]) == 0
    out, err = capsys.readouterr()
    assert (
        "What is sent:\n  the tasks in d.jsonl\n  the system prompt in prompt.txt (9 characters)\nWho gets your tasks:\n"
        f"  openai_compatible/m: the tasks and the system prompt, at {OPENAI}, with the key in OPENAI_API_KEY\n"
        "  openai_compatible/j (judge): the tasks and every answer, at https://judge.example.com/v1, with the key in MY_KEY\n"
    ) in (out if dry else err)
    assert bool(sent) != dry and "value of" not in out + err


@pytest.mark.parametrize(("more", "where"), [(["--system-prompt", "Be brief."], "from --system-prompt"), ([], "in the profile")])
def test_a_prompt_without_a_file_is_named_too(more, where, capsys):
    assert main([*profile(system_prompt="Be nice.."), *more, "--dry-run"]) == 0
    assert f"  the system prompt {where} (9 characters)\n" in capsys.readouterr().out


def test_a_model_on_this_computer_needs_no_notice(sent, capsys):
    assert main(TYPED) == 0
    assert main(["run", "--dataset", "d.jsonl", "--provider", "mock", "--model", "m", "--metrics", "exact_match"]) == 0
    assert "Who gets" not in capsys.readouterr().err
    assert main(["run", "--dataset", "d.jsonl", "--provider", "mock", "--model", "m", "--metrics", "exact_match", "--dry-run"]) == 0
    assert "Who gets your tasks:\n  mock/m: the tasks, at this computer\n" in capsys.readouterr().out


def test_an_address_with_a_password_isnt_repeated(capsys):
    main([*TYPED, "--endpoint", "https://me:hidden@models.example.com/v1", "--dry-run"])
    assert "hidden" not in "".join(capsys.readouterr())


def test_stored_answers_and_marks_that_a_profile_brings_are_counted(sent, capsys):
    words = profile(name="openai", judge={"cache_dir": "marks"}, execution={"cache_dir": "answers"})
    assert main(words) == 0
    assert "stored in" not in capsys.readouterr().err
    assert main([*words, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "openai/m: 2 of its answers are stored in answers, which the profile names." in out
    assert "openai_compatible/j (judge): 2 of its replies are stored in marks." in out
    before = len(sent)
    assert main(words) == 0 and len(sent) == before
    assert "of its answers are stored in answers" in capsys.readouterr().err  # also when nothing leaves this computer


# --- go on? ---------------------------------------------------------------------------------------


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def terminal(monkeypatch):
    def typed(text: str) -> None:
        monkeypatch.setattr(sys, "stdin", Terminal(text))
        monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    return typed


@pytest.mark.parametrize("settings", [
    {"endpoint": ELSEWHERE, "api_key_env": "MY_KEY"},
    {"judge": {"endpoint": ELSEWHERE, "api_key_env": "MY_KEY"}},
])
def test_a_person_is_asked_before_a_profile_sends_a_key_somewhere(settings, sent, terminal, capsys):
    words = profile(**settings)
    terminal("n\n")
    assert main(words) == 2
    err = capsys.readouterr().err
    assert "The profile sends a key of yours" in err and f"gets the key in MY_KEY, at {ELSEWHERE}" in err
    assert "Nothing was sent." in err and sent == [] and not Path("experiments").exists()
    assert main([*words, "--dry-run"]) == 0
    assert "At a terminal, a real run asks first" in capsys.readouterr().out
    terminal("y\n")
    assert main([*words, "--no-cache"]) == 0
    terminal("")
    assert main([*words, "--no-cache", "--yes"]) == 0
    assert ("models.example.com", "value of MY_KEY") in sent


@pytest.mark.parametrize("words", [
    ["--endpoint", ELSEWHERE], ["--api-key-env", "MY_KEY"], ["--endpoint", ELSEWHERE, "--api-key-env", "MY_KEY"],
])
def test_nobody_is_asked_about_what_they_typed(words, sent, terminal, capsys):
    terminal("n\n")
    assert main([*profile(endpoint=ELSEWHERE, api_key_env="MY_KEY"), *words]) == 0
    assert "Go on?" not in capsys.readouterr().err


# --- evaluate -------------------------------------------------------------------------------------


def evaluate(*more: str, **judge) -> list[str]:
    """Mark stored answers with the judge of a profile."""
    profile(judge=judge or {"provider": "mock"})
    answers = [{"id": f"t{i}", "response": "yes"} for i in range(2)]
    Path("a.json").write_text(
        json.dumps({"model_name": "m", "model_version": "1", "responses": answers}), encoding="utf-8"
    )
    return ["evaluate", "--config", "p.json", "--responses", "a.json", "--output", "out", *more]


def test_evaluate_says_who_gets_the_answers(sent, capsys):
    assert main(evaluate(endpoint=ELSEWHERE, api_key_env="MY_KEY", cache_dir="marks")) == 0
    err = capsys.readouterr().err
    assert (
        "What is sent:\n  the tasks in d.jsonl\n  the answers in a.json\nWho gets your tasks:\n"
        f"  openai_compatible/j (judge): the tasks and every answer, at {ELSEWHERE}, with the key in MY_KEY\n"
    ) in err and "value of" not in err
    assert set(sent) == {("models.example.com", "value of MY_KEY")}  # a script goes on
    main(evaluate(endpoint=ELSEWHERE, api_key_env="MY_KEY", cache_dir="marks"))
    assert "openai_compatible/j (judge): 2 of its replies are stored in marks." in capsys.readouterr().err


def test_evaluate_sends_no_usual_key_to_a_profiles_address(sent, capsys):
    assert main(evaluate(endpoint=ELSEWHERE)) == 0
    assert set(sent) == {("models.example.com", None)}
    assert "gets no API key" in (err := capsys.readouterr().err) and f"at {ELSEWHERE}, without a key\n" in err


def test_evaluate_asks_a_person_before_a_profiles_key_goes_somewhere(sent, terminal, capsys):
    judge = {"endpoint": ELSEWHERE, "api_key_env": "MY_KEY"}
    terminal("n\n")
    assert main(evaluate(**judge)) == 2
    err = capsys.readouterr().err
    assert f"gets the key in MY_KEY, at {ELSEWHERE}" in err and "Nothing was sent." in err
    assert sent == [] and not Path("out").exists()
    assert main(evaluate("--yes", **judge)) == 0
    terminal("n\n")
    assert main(evaluate("--judge-api-key-env", "MY_KEY", **judge)) == 0  # typed
    assert "Go on?" not in capsys.readouterr().err
    terminal("y\n")
    assert main(evaluate(**judge)) == 0


def test_evaluate_without_a_judge_or_with_one_on_this_computer_says_nothing_new(sent, capsys):
    assert main(evaluate(endpoint="http://localhost:9/v1", api_key_env="MY_KEY")) == 0
    assert main(evaluate("--metrics", "exact_match")) == 0
    assert "Who gets" not in capsys.readouterr().err


@pytest.mark.parametrize(("source", "shown"), [
    ("a/b", str(Path("a/b"))), ("plugin:shop/tasks", "plugin:shop/tasks"),
    (Path("a/b"), str(Path("a/b"))), ("", "the dataset"), (None, "the dataset"),
])
def test_the_tasks_are_written_as_this_computer_writes_paths(source, shown):
    from openbench.pick import tasks_as_shown

    assert tasks_as_shown(source) == shown
