"""An API key only goes to the address it was meant for (offline).

The tests look at the ``Authorization`` header of every request, and not at what was planned.
"""

from __future__ import annotations

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pytest

from openbench.adapters.anthropic import AnthropicAdapter
from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter, create_provider
from openbench.adapters.gemini import GeminiAdapter
from openbench.adapters.openai_compatible import OpenAICompatibleAdapter
from openbench.cli import main
from openbench.evaluator import EvaluationConfig, ResponseItem
from openbench.experiments import ExperimentManager
from openbench.judging import (
    OPENAI_ENDPOINT,
    endpoint_for,
    judge_options,
    key_variable_for,
    no_key_note,
    same_address,
    with_judge,
)
from openbench.metrics import create_metric

OPENAI, OTHER, OWN = "sk-openai-key", "other-company-key", "judge-key"


@pytest.fixture(autouse=True)
def keys(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "OPENAI_API_KEY": OPENAI, "ANTHROPIC_API_KEY": "anthropic-key", "GEMINI_API_KEY": "gemini-key",
        "OTHER_KEY": OTHER, "JUDGE_KEY": OWN,
    }.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def sent(monkeypatch) -> list[tuple[str, str | None]]:
    """``(host, key)`` of every request that an adapter makes."""
    log: list[tuple[str, str | None]] = []

    def request(method, url, headers, payload=None, **_):
        given = headers.get("Authorization") or headers.get("x-api-key") or headers.get("x-goog-api-key")
        log.append((urlparse(url).netloc, given.removeprefix("Bearer ") if given else None))
        prompt = json.dumps(payload)
        reply = "1 | YES | yes" if "Points:" in prompt else "4"
        return {
            "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
            "content": [{"type": "text", "text": reply}],
            "candidates": [{"content": {"parts": [{"text": reply}]}}],
        }

    for module in ("openai_compatible", "anthropic", "gemini"):
        monkeypatch.setattr(f"openbench.adapters.{module}.request_json", request)
    return log


# -- the rule ---------------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["openai_compatible", "openai", " OpenAI-Compatible "])
@pytest.mark.parametrize(
    "endpoint", ["https://api.openai.com/v1", "https://API.OpenAI.com", "https://api.openai.com:443/v1/", " https://api.openai.com/v1 "]
)
def test_openais_key_goes_to_openai(provider, endpoint) -> None:
    assert key_variable_for(provider, endpoint) == "OPENAI_API_KEY"


@pytest.mark.parametrize("endpoint", [
    "https://router.example.com/v1",
    "https://api.openai.com.example.com/v1",
    "https://api-openai.com/v1",
    "https://xapi.openai.com/v1",
    "https://eu.api.openai.com/v1",
    "https://openai.com/v1",
    "https://api.openai.com@example.com/v1",
    "https://api.openai.com:pass@example.com/v1",
    "https://example.com/api.openai.com/v1",
    "https://example.com/?x=https://api.openai.com/v1",
    "https://example.com#https://api.openai.com/v1",
    "https://api.openai.com\\@example.com/v1",
    "https://api.openai.com:8443/v1",
    "https://api.openai.com:notaport/v1",
    "https://api.openai.com.",
    "https://api.open\u0430i.com/v1",  # a Cyrillic letter
    "http://api.openai.com/v1",
    "http://api.openai.com:443/v1",
    "api.openai.com/v1",
    "https://[broken/v1",
    "http://localhost.example.com/v1",
    "http://127.0.0.1.example.com/v1",
    "http://localhost@example.com/v1",
])
def test_openais_key_goes_nowhere_else(endpoint) -> None:
    assert key_variable_for("openai_compatible", endpoint) is None
    assert key_variable_for("openai_compatible", endpoint, "[REDACTED]") is None
    assert key_variable_for("openai_compatible", endpoint, " OTHER_KEY ") == "OTHER_KEY"


@pytest.mark.parametrize(("provider", "variable"), [
    ("openai_compatible", "OPENAI_API_KEY"), ("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY"), ("gemini", "GEMINI_API_KEY"),
])
def test_a_server_on_this_computer_gets_the_usual_key(provider, variable) -> None:
    """A gateway there may ask for it, as it always could."""
    for endpoint in ("http://localhost:8000/v1", "http://127.0.0.1:4000", "http://[::1]:1/v1", "https://LOCALHOST/v1", None):
        assert key_variable_for(provider, endpoint) == key_variable_for(provider, endpoint, "[REDACTED]") == variable
        assert key_variable_for(provider, endpoint, "MINE") == "MINE"


def test_the_other_providers_follow_the_same_rule() -> None:
    assert key_variable_for("anthropic") == "ANTHROPIC_API_KEY" and key_variable_for("gemini") == "GEMINI_API_KEY"
    for provider in ("anthropic", "gemini"):
        assert key_variable_for(provider, "https://proxy.example.com/v1") is None
        assert key_variable_for(provider, OPENAI_ENDPOINT) is None
    assert key_variable_for("ollama") is None and key_variable_for("my_plugin", OPENAI_ENDPOINT) is None
    assert key_variable_for("my_plugin", None, "MINE") == "MINE" and key_variable_for("openai", None, " ") == "OPENAI_API_KEY"


def test_openai_without_an_address_is_openai_itself() -> None:
    assert endpoint_for("openai") == endpoint_for(" OpenAI ") == OPENAI_ENDPOINT
    assert endpoint_for("openai", "http://localhost:1/v1") == "http://localhost:1/v1"
    assert endpoint_for("openai_compatible") is None and endpoint_for("ollama") is None


def test_same_address() -> None:
    assert same_address("https://a.example.com/v1", "https://A.example.com:443/v2/")
    for other in ("http://a.example.com/v1", "https://a.example.com:8443", "https://b.example.com", None, "", "nonsense"):
        assert not same_address("https://a.example.com/v1", other)
    assert not same_address(None, None) and not same_address("https://[x", "https://[x")


def test_the_note_is_only_for_other_computers_without_a_key() -> None:
    note = no_key_note("the judge j", "openai_compatible", "https://router.example.com/v1", option="--key")
    assert note == "the judge j at router.example.com gets no API key. If it needs one, name its variable with --key."
    for provider, endpoint, given in [
        ("openai_compatible", None, None), ("openai", "http://127.0.0.1:1/v1", None), ("openai", OPENAI_ENDPOINT, None),
        ("openai", "https://router.example.com/v1", "OTHER_KEY"), ("ollama", "https://ollama.example.com", None),
        ("anthropic", None, None),
    ]:
        assert no_key_note("x", provider, endpoint, given, option="--key") is None


# -- judges -----------------------------------------------------------------------------------

JUDGES = [
    # What is written on the command line, the host that gets the requests, and the key there.
    (["--judge-model", "openai=j"], "api.openai.com", OPENAI),
    (["--judge-model", "j", "--judge-endpoint", OPENAI_ENDPOINT], "api.openai.com", OPENAI),
    (["--judge-model", "j"], "localhost:8000", OPENAI),
    (["--judge-model", "openai=j", "--judge-endpoint", "http://localhost:9/v1"], "localhost:9", OPENAI),
    (["--judge-model", "anthropic=j", "--judge-endpoint", "http://localhost:9/v1"], "localhost:9", "anthropic-key"),
    (["--judge-model", "gemini=j", "--judge-endpoint", "http://localhost:9/v1"], "localhost:9", "gemini-key"),
    (["--judge-model", "j", "--judge-endpoint", "http://localhost:9/v1", "--judge-api-key-env", "JUDGE_KEY"], "localhost:9", OWN),
    (["--judge-model", "j", "--judge-endpoint", "https://router.example.com/v1"], "router.example.com", None),
    (["--judge-model", "j", "--judge-endpoint", "https://api.openai.com.example.com/v1"], "api.openai.com.example.com", None),
    (["--judge-model", "j", "--judge-endpoint", "https://router.example.com/v1", "--judge-api-key-env", "JUDGE_KEY"],
     "router.example.com", OWN),
    (["--judge-model", "anthropic=j"], "api.anthropic.com", "anthropic-key"),
    (["--judge-model", "anthropic=j", "--judge-endpoint", "https://proxy.example.com/v1"], "proxy.example.com", None),
    (["--judge-model", "gemini=j"], "generativelanguage.googleapis.com", "gemini-key"),
    (["--judge-model", "gemini=j", "--judge-endpoint", "https://proxy.example.com/v1"], "proxy.example.com", None),
]


def _files(metric: str) -> None:
    row = {"id": "a", "category": "c", "prompt": "Is it?", "expected_answer": "yes"}
    if metric != "llm_judge":
        row["metadata"] = {"checklist": [{"id": "p", "text": "Says yes"}]}
    Path("d.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    Path("r.json").write_text(json.dumps({"model_name": "m", "model_version": "1", "responses": [{"id": "a", "response": "yes"}]}), encoding="utf-8")


@pytest.mark.parametrize("metric", ["llm_judge", "checklist_solved"])
@pytest.mark.parametrize(("judge", "host", "key"), JUDGES)
def test_a_judge_gets_only_its_own_key(sent, capsys, metric, judge, host, key) -> None:
    """The model is at OpenAI with OpenAI's key, and the judge often somewhere else."""
    _files(metric)
    run = ["run", "--dataset", "d.jsonl", "--provider", "openai_compatible", "--endpoint", OPENAI_ENDPOINT, "--model", "m",
           "--metrics", metric, *judge]
    assert main([*run, "--dry-run"]) == 0 and sent == []
    said = capsys.readouterr().err
    assert main(run) == 0
    assert sent == [("api.openai.com", OPENAI), (host, key)]
    warned = f"at {host} gets no API key" in said
    assert warned is (key is None)
    assert ("gets no API key" in capsys.readouterr().err) is warned

    sent.clear()
    shutil.rmtree(".openbench_judge_cache")
    assert main(["evaluate", "--dataset", "d.jsonl", "--responses", "r.json", "--metrics", metric, *judge,
                 "--output", "out"]) == 0
    assert sent == [(host, key)]


def test_the_tested_model_keeps_its_key_as_before(sent) -> None:
    _files("llm_judge")
    run = ["run", "--dataset", "d.jsonl", "--provider", "openai_compatible", "--model", "m", "--metrics", "exact_match", "--no-cache"]
    assert main([*run, "--endpoint", "https://router.example.com/v1"]) == 0
    assert main([*run, "--endpoint", "https://router.example.com/v1", "--api-key-env", "OTHER_KEY"]) == 0
    assert sent == [("router.example.com", OPENAI), ("router.example.com", OTHER)]


@pytest.mark.parametrize("name", ["llm_judge", "checklist"])
def test_a_judge_made_in_python_or_from_a_profile_follows_the_rule(name) -> None:
    def variable(**options) -> str | None:
        metric = create_metric(name, model="j", **options)
        judge = metric.judge if name == "llm_judge" else metric.checklist_judge.model
        return judge._api_key_env

    assert variable(endpoint=OPENAI_ENDPOINT) == "OPENAI_API_KEY"
    assert variable() == "OPENAI_API_KEY" and variable(endpoint="https://router.example.com/v1") is None
    assert variable(endpoint="https://router.example.com/v1", api_key_env="JUDGE_KEY") == "JUDGE_KEY"


def test_a_profiles_key_stays_with_its_own_address() -> None:
    def judge(**given):
        options = {"provider": "openai_compatible", "model": "j", "endpoint": "https://one.example.com/v1", "api_key_env": "ONE"}
        config = EvaluationConfig(metric_names=["llm_judge"], metric_options={"llm_judge": options})
        found = judge_options(with_judge(config, **given), "llm_judge")
        return found.get("endpoint"), found.get("api_key_env")

    assert judge(model="other") == ("https://one.example.com/v1", "ONE")
    assert judge(endpoint="https://one.example.com/v2") == ("https://one.example.com/v2", "ONE")
    assert judge(endpoint="https://two.example.com/v1") == ("https://two.example.com/v1", None)
    assert judge(endpoint="https://two.example.com/v1", api_key_env="TWO") == ("https://two.example.com/v1", "TWO")
    assert judge(model="openai=other") == (OPENAI_ENDPOINT, None)


def test_a_resumed_run_can_name_the_key_that_its_judge_lacked(sent, capsys, monkeypatch) -> None:
    class Model(BaseModelAdapter):
        provider_name = "half_model"
        broken = True

        def generate_one(self, record) -> ResponseItem:
            if self.broken and record.id == "b":
                raise RuntimeError("down")
            return ResponseItem(id=record.id, response="yes", latency_ms=1.0)

    monkeypatch.setitem(PROVIDER_REGISTRY, "half_model", Model)
    _files("llm_judge")
    second = {"id": "b", "category": "c", "prompt": "And that?", "expected_answer": "yes"}
    with Path("d.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(second) + "\n")
    run = ["run", "--dataset", "d.jsonl", "--provider", "half_model", "--model", "m", "--metrics", "llm_judge",
           "--judge-model", "j", "--judge-endpoint", "https://router.example.com/v1", "--max-attempts", "1"]
    assert main(run) == 1
    run_id = ExperimentManager("experiments").list_runs()[0].run_id
    sent.clear()
    capsys.readouterr()
    assert main(["runs", "resume", run_id]) == 1  # still down
    assert "at router.example.com gets no API key" in capsys.readouterr().err
    Model.broken = False
    assert main(["runs", "resume", run_id, "--judge-api-key-env", "JUDGE_KEY"]) == 0
    assert sent == [("router.example.com", OWN)] and "gets no API key" not in capsys.readouterr().err


def test_the_other_commands_with_a_judge_or_a_model_of_their_own_follow_the_rule(sent, capsys) -> None:
    _files("llm_judge")
    for model in ("m1", "m2"):
        assert main(["run", "--dataset", "d.jsonl", "--provider", "mock", "--model", model, "--metrics", "exact_match"]) == 0
    runs = [run.run_id for run in ExperimentManager("experiments").list_runs()]
    judge = ["judge", "--runs", *runs, "--judge-provider", "openai_compatible", "--judge-model", "j", "--no-cache", "--judge-endpoint"]
    main([*judge, "https://router.example.com/v1"])
    assert sent and set(sent) == {("router.example.com", None)} and "gets no API key" in capsys.readouterr().err
    sent.clear()
    main([*judge, OPENAI_ENDPOINT])
    assert sent and set(sent) == {("api.openai.com", OPENAI)}

    sent.clear()
    Path("answers.csv").write_text("id,model,answer\na,m3,yes\n", encoding="utf-8")
    capsys.readouterr()
    main(["import-answers", "answers.csv", "--format", "csv", "--tasks", "d.jsonl", "--metrics", "llm_judge",
          "--judge-model", "j", "--judge-endpoint", "https://router.example.com/v1"])
    assert sent == [("router.example.com", None)] and "gets no API key" in capsys.readouterr().err

    sent.clear()
    Path("task.md").write_text("Is it?", encoding="utf-8")
    draft = ["checklist", "draft", "task.md", "--provider", "openai_compatible", "--model", "j", "--endpoint"]
    main([*draft, "https://router.example.com/v1"])
    main([*draft, "https://router.example.com/v1", "--api-key-env", "OTHER_KEY"])
    assert sent == [("router.example.com", None), ("router.example.com", OTHER)]


# -- redirects --------------------------------------------------------------------------------


class _Server:
    """A server on this computer that notes the key of each request and can send people elsewhere."""

    def __init__(self) -> None:
        self.keys: list[tuple[str, str | None]] = []
        self.moves: dict[str, tuple[int, str]] = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _answer(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                key = next((self.headers[h] for h in ("Authorization", "x-api-key", "x-goog-api-key") if self.headers[h]), None)
                outer.keys.append((self.path, key))
                status, target = outer.moves.get(self.path, (200 if key else 401, ""))
                body = json.dumps({"data": [{"id": "m"}]}).encode()
                self.send_response(status)
                if target:
                    self.send_header("Location", target)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = _answer  # noqa: N815

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def servers():
    pair = _Server(), _Server()
    yield pair
    for server in pair:
        server.http.shutdown()
        server.http.server_close()


@pytest.mark.parametrize("adapter", [OpenAICompatibleAdapter, AnthropicAdapter, GeminiAdapter])
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_key_does_not_follow_a_redirect_to_another_address(servers, adapter, status) -> None:
    from openbench.dataset import DatasetRecord

    first, second = servers
    provider = adapter(model_name="m", endpoint=first.url, api_key_env="OTHER_KEY", timeout_seconds=5)
    record = DatasetRecord("a", "c", "Is it?", "yes", {})
    for path in ("/models", "/chat/completions", "/messages", "/models/m:generateContent", "/models/m"):
        first.moves[path] = (status, f"{second.url}{path}")
    provider.check_connection()
    with pytest.raises(Exception):  # noqa: B017  (each adapter has its own error)
        provider.generate_one(record)
    assert first.keys and all(key and OTHER in key for _, key in first.keys)
    assert all(key is None for _, key in second.keys)
    if status in (301, 302, 303):
        assert second.keys  # it did go there, only without the key


def test_a_key_still_works_when_a_server_moves_a_page_within_itself(servers) -> None:
    first, _ = servers
    first.moves["/models"] = (302, f"{first.url}/v1/models")
    provider = create_provider("openai_compatible", model_name="m", endpoint=first.url, api_key_env="OTHER_KEY", timeout_seconds=5)
    assert provider.check_connection().available


@pytest.mark.parametrize("adapter", [OpenAICompatibleAdapter, AnthropicAdapter, GeminiAdapter])
@pytest.mark.parametrize("status", [400, 401, 429, 500])
@pytest.mark.parametrize("body", ['{{"error": {{"message": "{}No such user: {}"}}}}', "{}No such user: {}"])
@pytest.mark.parametrize("before", [0, 280])  # a message is cut after 300 characters, and half a key is too much as well
def test_a_key_that_the_server_repeats_isnt_shown(monkeypatch, adapter, status, body, before) -> None:
    key = "team-7-of-the-lab"  # nothing in it looks like a key
    monkeypatch.setenv("LAB", key)
    provider = adapter("m", endpoint="https://lab.example/v1", api_key_env="LAB",
                       transport_fn=lambda *request: (status, {}, body.format("x" * before, key)))
    health = provider.check_connection()
    assert not health.available and str(status) in health.message
    assert key[:5] not in health.message


def test_a_repeated_key_isnt_stored_with_the_run(monkeypatch, capsys) -> None:
    key = "team-7-of-the-lab"
    monkeypatch.setenv("LAB", key)

    class Repeats(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"error": {"message": f"No such user: {self.headers['Authorization'][7:]}"}}).encode()
            self.send_response(400)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Repeats)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        Path("one.jsonl").write_text(json.dumps({
            "id": "a", "category": "c", "difficulty": "easy", "prompt": "Say hi", "expected_answer": "hi",
            "source": "own", "version": "1",
        }), encoding="utf-8")
        main(["run", "--dataset", "one.jsonl", "--provider", "openai_compatible", "--model", "m",
              "--endpoint", f"http://127.0.0.1:{server.server_port}/v1", "--api-key-env", "LAB"])
    finally:
        server.shutdown()
        server.server_close()
    out = capsys.readouterr()
    stored = "".join(p.read_text(encoding="utf-8") for p in Path("experiments").rglob("*") if p.is_file())
    assert "No such user" in stored + out.err + out.out
    assert key not in stored + out.err + out.out
