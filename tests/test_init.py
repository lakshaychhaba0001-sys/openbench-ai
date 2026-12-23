"""``openbench init``: the files it writes, and the way from there to a verdict (v0.6.0)."""

from __future__ import annotations

import json
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.exceptions import ConfigurationError
from openbench.quality import DatasetAuditor
from openbench.shell import command_line
from openbench.starter import README, TASKS, starter_suite, suite_text, write_starter
from openbench.suite import load_suite, open_suite, plan_suite

ROOT = Path(__file__).resolve().parents[1]
FILES = {"README.md", *(f"{t.id}{ending}" for t in TASKS for ending in (".md", ".answer.md", ".checklist.md"))}


@pytest.fixture(autouse=True)
def _in_a_folder_of_its_own(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "MY_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def _printed_commands(text: str) -> list[list[str]]:
    lines = [line.strip() for line in text.splitlines() if line.startswith("  openbench ")]
    return [[part.strip("\"'") for part in re.findall(r""" "[^"]*"|'[^']*'|\S+""".strip(), line)][1:] for line in lines]


# -- the first run ---------------------------------------------------------------------------


def test_the_first_run_works_without_a_key_or_a_model(tmp_path, capsys) -> None:
    assert main(["init"]) == 0
    out = capsys.readouterr().out
    assert _snapshot(tmp_path).keys() == {"my_test.json", *(f"my_tasks/{name}" for name in FILES)}
    assert "[ok] Python" in out and "needs no key and costs nothing" in out and "means nothing" in out
    assert "[fail]" not in out and "API key" not in out
    # Exactly one command to run next, and it works as printed.
    (command,) = _printed_commands(out)
    assert command == ["suite", "run", "my_test.json"]
    assert main(command) == 0
    said = capsys.readouterr()
    assert "each solved 3 of 3 tasks" in said.out and "at this computer" in said.err
    # The other two commands of the README.
    assert main(["suite", "report", "my_test.json", "--output", "report.html"]) == 0
    assert "mock provider" in (tmp_path / "report.html").read_text(encoding="utf-8")
    assert main(["validate-dataset", "my_tasks"]) == 0


def test_the_printed_command_works_for_a_folder_with_a_space(tmp_path, capsys) -> None:
    assert main(["init", "--dir", "my first/test"]) == 0
    out = capsys.readouterr().out
    assert command_line(["openbench", "suite", "run", str(Path("my first/test/my_test.json"))]) in out
    assert main(_printed_commands(out)[0]) == 0


def test_the_example_tasks_are_sound() -> None:
    main(["init"])
    dataset = DatasetLoader.load("my_tasks")
    assert [r.id for r in dataset] == ["invoice-date", "refund-reply", "sort-message"]
    assert all(r.has_reference and r.checklist for r in dataset)
    findings = DatasetAuditor(metrics=["accuracy"]).audit("my_tasks").to_dict()["findings"]
    assert {f["check_id"] for f in findings} == {"DQ013"}  # three tasks are few, and the README says so
    refund = dataset.record_map["refund-reply"]
    assert refund.expected_answer in refund.prompt  # the rule is in the task, so a model can follow it
    assert any(p.must_pass and p.avoid for p in refund.checklist)


# -- nothing is replaced ---------------------------------------------------------------------


def test_a_second_init_changes_nothing(tmp_path, capsys) -> None:
    assert main(["init"]) == 0
    (tmp_path / "my_tasks" / "refund-reply.md").write_text("my own words", encoding="utf-8")
    before = _snapshot(tmp_path)
    capsys.readouterr()
    assert main(["init", "--provider", "ollama", "--model", "a", "b"]) == 2
    assert _snapshot(tmp_path) == before
    error = capsys.readouterr().err
    assert "my_test.json and my_tasks already exist" in error and "Nothing was written" in error


@pytest.mark.parametrize("there", ["my_test.json", "my_tasks/notes.txt", "my_tasks"])
def test_one_file_in_the_way_is_enough(tmp_path, capsys, there) -> None:
    path = tmp_path / there
    path.parent.mkdir(exist_ok=True)
    path.write_text("mine", encoding="utf-8")
    assert main(["init"]) == 2
    assert _snapshot(tmp_path) == {there: b"mine"}
    assert there.split("/")[0] in capsys.readouterr().err


def test_an_empty_task_folder_is_not_in_the_way(tmp_path) -> None:
    (tmp_path / "my_tasks").mkdir()
    assert main(["init"]) == 0


def test_a_folder_that_is_a_file(tmp_path, capsys) -> None:
    (tmp_path / "f").write_text("x", encoding="utf-8")
    assert main(["init", "--dir", "f"]) == 2
    assert "Error" in capsys.readouterr().err and (tmp_path / "f").read_text(encoding="utf-8") == "x"


# -- naming models ---------------------------------------------------------------------------


def test_real_models_are_written_and_the_next_step_sends_nothing(capsys) -> None:
    assert main(["init", "--dir", "d", "--provider", "ollama", "--model", "llama3.2:3b", "qwen2.5:7b"]) == 0
    out = capsys.readouterr().out
    (command,) = _printed_commands(out)
    assert command[-1] == "--dry-run" and "cost money" in out and "mock" not in out
    models = load_suite("d/my_test.json").models
    assert [(m.id, m.provider, m.model) for m in models] == [
        ("llama3.2-3b", "ollama", "llama3.2:3b"), ("qwen2.5-7b", "ollama", "qwen2.5:7b")]
    assert main(command) == 0
    assert "Nothing was sent" in capsys.readouterr().out


def test_a_missing_key_is_named_with_its_fix_and_never_shown(monkeypatch, capsys) -> None:
    hosted = ["--provider", "openai", "--model", "a", "b", "--endpoint", "https://api.example.com/v1",
              "--api-key-env", "MY_API_KEY"]
    assert main(["init", "--dir", "without", *hosted]) == 0
    out = capsys.readouterr().out
    assert "[fail] API key variable MY_API_KEY: not set" in out and "fix: export MY_API_KEY" in out
    monkeypatch.setenv("MY_API_KEY", "not-a-real-key-123")
    assert main(["init", "--dir", "with", *hosted]) == 0
    out = capsys.readouterr().out
    assert "[ok] API key variable MY_API_KEY: set" in out and "not-a-real-key" not in out
    text = Path("with/my_test.json").read_text(encoding="utf-8")
    assert '"api_key_env": "MY_API_KEY"' in text and "not-a-real-key" not in text


def test_a_server_on_this_computer_is_not_said_to_need_a_key(capsys) -> None:
    args = ["--provider", "openai_compatible", "--model", "a", "b"]
    assert main(["init", "--dir", "one", *args]) == 0
    assert main(["init", "--dir", "two", *args, "--endpoint", "http://127.0.0.1:1234/v1"]) == 0
    assert "API key" not in capsys.readouterr().out
    assert main(["init", "--dir", "three", *args, "--endpoint", "https://api.example.com/v1"]) == 0
    # Another company's address doesn't get the OpenAI key, so its absence is not the problem.
    out = capsys.readouterr().out
    assert "OPENAI_API_KEY" not in out
    assert "[note] the model a at api.example.com gets no API key. If it needs one, name its variable with --api-key-env." in out


def test_openai_is_openai_itself(monkeypatch, capsys) -> None:
    """As in `pick`. openai_compatible stays a server on this computer when no address is given."""
    from openbench import judging
    from openbench.commands import pick

    assert getattr(pick, "_OPENAI", judging.OPENAI_ENDPOINT) == judging.OPENAI_ENDPOINT
    openai = "https://api.openai.com/v1"
    assert main(["init", "--dir", "one", "--provider", "OpenAI", "--model", "a", "b", "--judge-model", "c"]) == 0
    out = capsys.readouterr().out
    assert "[fail] API key variable OPENAI_API_KEY: not set" in out
    suite = load_suite("one/my_test.json")
    assert [(m.provider, m.endpoint) for m in suite.models] == [("openai_compatible", openai)] * 2
    assert suite.judge["endpoint"] == openai
    assert main(_printed_commands(out)[0]) == 0
    assert f"at {openai}" in capsys.readouterr().out
    assert main(["init", "--dir", "two", "--model", "openai=a", "openai_compatible=b", "ollama=c"]) == 0
    assert [m.endpoint for m in load_suite("two/my_test.json").models] == [openai, None, None]
    # An address that is given wins, and the command for one model names the address, because `run` needs it.
    assert main(["init", "--dir", "three", "--provider", "openai", "--model", "a", "b", "--endpoint", "http://localhost:1/v1"]) == 0
    assert {m.endpoint for m in load_suite("three/my_test.json").models} == {"http://localhost:1/v1"}
    capsys.readouterr()
    assert main(["init", "--dir", "four", "--model", "openai=a"]) == 2
    assert f"--provider openai_compatible --model a --endpoint {openai} --metrics" in capsys.readouterr().err


def test_models_of_two_providers_are_both_checked(capsys) -> None:
    assert main(["init", "--model", "gemini=a", "anthropic=team/a"]) == 0
    out = capsys.readouterr().out
    assert "GEMINI_API_KEY: not set" in out and "ANTHROPIC_API_KEY: not set" in out
    assert out.count("[ok] Python") == 1
    assert [m.id for m in load_suite("my_test.json").models] == ["a", "a-2"]


@pytest.mark.parametrize(("args", "part"), [
    (["--provider", "nope"], "unknown provider 'nope'. There are: anthropic"),
    (["--provider", "nope", "--model", "a", "b"], "unknown provider 'nope'. There are: anthropic"),
    (["--model", "nope=a", "nope=b"], "unknown provider 'nope'"),
    (["--provider", "ollama"], "name the models to compare too"),
    (["--model", "a", "b"], "which provider has the model 'a'?"),
    (["--provider", "mock", "--model", "a", "a"], "same model twice"),
    (["--endpoint", "https://api.example.com/v1"], "need real models"),
    (["--model", "ollama=a", "gemini=b", "--api-key-env", "K"], "a key must never go to a provider"),
    (["--model", "openai=a", "openai_compatible=b", "--api-key-env", "K"], "at one address, and a key must never go"),
    (["--provider", "ollama", "--model", "a", "b", "--api-key-env", "K"], "no use for api_key_env"),
    (["--provider", "openai", "--model", "a", "b", "--api-key-env", "sk-not-a-name"], "name of an environment variable"),
    (["--provider", "openai", "--model", "a", "b", "--endpoint", "http://api.example.com"], "https"),
    (["--provider", "local_callable", "--model", "a", "b"], "only be used from Python"),
])
def test_what_would_not_run_is_refused_before_anything_is_written(tmp_path, capsys, args, part) -> None:
    assert main(["init", "--dir", "d", *args]) == 2
    error = capsys.readouterr().err
    assert part in error and "sk-not-a-name" not in error
    assert _snapshot(tmp_path) == {} and not (tmp_path / "d").exists()


def test_one_model_alone_gets_a_command_that_works(capsys) -> None:
    assert main(["init", "--provider", "mock", "--model", "m"]) == 2
    error = capsys.readouterr().err
    assert "two or more models" in error
    command = error.strip().partition("openbench run ")[2].split()
    assert main(["init"]) == 0
    assert main(["run", *command]) == 0


# -- the README, step by step ----------------------------------------------------------------


def _blocks() -> list[str]:
    return [b.rstrip("\n") for b in re.findall(r"```json\n(.*?)```", README, re.DOTALL)]


def _use_models(text: str, block: str) -> str:
    """What the README says: replace everything from "models": [ to the ] that closes it."""
    changed, count = re.subn(r'"models": \[.*?\n  \]', lambda _: block, text, flags=re.DOTALL)
    assert count == 1
    return changed


def _use_judge(text: str, block: str) -> str:
    """What the README says: replace the line that starts with "metrics"."""
    lines = text.splitlines()
    (at,) = [i for i, line in enumerate(lines) if line.strip().startswith('"metrics"')]
    return "\n".join([*lines[:at], block, *lines[at + 1:]]) + "\n"


def test_every_block_of_the_readme_fits_into_the_file() -> None:
    main(["init"])
    path = Path("my_test.json")
    text = path.read_text(encoding="utf-8")
    own, hosted, judge = _blocks()
    for block, providers in ((own, ["ollama", "ollama"]), (hosted, ["openai_compatible"] * 2)):
        for with_judge in (False, True):
            path.write_text(_use_judge(_use_models(text, block), judge) if with_judge else _use_models(text, block),
                            encoding="utf-8")
            test = open_suite(path)
            assert [m.provider for m in test.models] == providers
            assert test.metric == ("checklist_solved" if with_judge else "accuracy")
            assert plan_suite(test).blockers() == []


def test_the_readme_names_only_what_is_there() -> None:
    main(["init"])
    text = Path("my_tasks/README.md").read_text(encoding="utf-8")
    assert text == README
    for name in re.findall(r"`(refund-reply[a-z.]*)`", text):
        assert (Path("my_tasks") / name).is_file()
    for page in re.findall(r"/blob/main/docs/([a-z_]+\.md)", text):
        assert (ROOT / "docs" / page).is_file()
    pulled = re.findall(r"ollama pull (\S+)", text)
    assert pulled == [m["model"] for m in json.loads("{" + _blocks()[0] + "}")["models"]]


class _Server(BaseHTTPRequestHandler):
    """A server in the format that hosted models use. MODEL-A follows the tasks, MODEL-B doesn't."""

    seen: list[tuple[str, str | None]] = []

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][-1]["content"]
        self.seen.append((body["model"], self.headers.get("Authorization")))
        reply = json.dumps({"choices": [{"message": {"content": self._reply(body["model"], prompt)}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    @staticmethod
    def _reply(model: str, prompt: str) -> str:
        if model == "JUDGE-MODEL":
            answer = prompt.partition("=== ANSWER ")[2].partition(" ===\n")[2].partition("\n=== END")[0]
            points = re.findall(r"^\d+\. (.*)$", prompt.partition("Points:\n")[2], re.MULTILINE)
            bad = "don't know" in answer
            return "\n".join(
                f"{n} | {'NO' if bad or point.startswith(('Promises', 'Names')) else 'YES'} | {answer}"
                for n, point in enumerate(points, start=1)
            )
        if model == "MODEL-B":
            return "I don't know."
        task = next(t for t in TASKS if t.prompt == prompt)
        return f"Dear Ana, it takes {task.answer}." if task.id == "refund-reply" else task.answer

    def log_message(self, *args) -> None:
        pass


def test_the_whole_way_to_hosted_models_and_a_judge(monkeypatch, capsys) -> None:
    """From init to a judged verdict, with the README's own blocks and a server on this computer."""
    _Server.seen = []
    server = HTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("MY_API_KEY", "not-a-real-key-123")
    try:
        assert main(["init"]) == 0
        path = Path("my_test.json")
        _, hosted, judge = _blocks()
        text = _use_models(path.read_text(encoding="utf-8"), hosted.replace("https://api.example.com/v1", address))
        path.write_text(text, encoding="utf-8")
        capsys.readouterr()
        assert main(["suite", "run", "my_test.json"]) == 0
        assert "first (MODEL-A) solved 3 more of 3 tasks" in capsys.readouterr().out
        assert _Server.seen == [("MODEL-A", "Bearer not-a-real-key-123")] * 3 + [("MODEL-B", "Bearer not-a-real-key-123")] * 3

        judge = judge.replace('"ollama"', '"openai_compatible"').replace("}", f', "endpoint": "{address}"}}')
        path.write_text(_use_judge(text, judge), encoding="utf-8")
        assert main(["suite", "run", "my_test.json"]) == 0
        assert "first (MODEL-A) solved 3 more of 3 tasks" in capsys.readouterr().out
        assert [model for model, _ in _Server.seen].count("JUDGE-MODEL") == 6
    finally:
        server.shutdown()
        server.server_close()
    assert not any(b"not-a-real-key" in content for content in _snapshot(Path(".")).values())


# -- from Python -----------------------------------------------------------------------------


def test_from_python(tmp_path) -> None:
    data = starter_suite([("mock", "a:b", None), ("mock", "प्रश्न", None)])
    assert [m["id"] for m in data["models"]] == ["a-b", "model"]
    assert json.loads(suite_text(data)) == data
    written = write_starter(tmp_path / "new", data)
    assert {p.name for p in written} == FILES | {"my_test.json"}
    assert b"\r" not in b"".join(p.read_bytes() for p in written)
    assert open_suite(tmp_path / "new" / "my_test.json").metric == "accuracy"
    with pytest.raises(ConfigurationError, match="already exist"):
        write_starter(tmp_path / "new", data)
    shutil.rmtree(tmp_path / "new")
