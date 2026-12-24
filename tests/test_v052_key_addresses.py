"""v0.5.2: an API key only goes to the address it was meant for (offline)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from openbench.adapters import OpenAICompatibleAdapter
from openbench.cli import (
    _provider_from_stored_run,
    _resume_key_variable,
    _ResumeKeyVariableError,
    _takes_default_key,
    main,
)
from openbench.dataset import DatasetRecord
from openbench.exceptions import OpenBenchError
from openbench.experiments import ExperimentManager

RECORD = DatasetRecord("a", "c", "Is it?", "yes", {})
ROUTER = "https://router.example.com/v1"


@pytest.fixture(autouse=True)
def keys(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("ROUTER_KEY", "router-key")


# -- redirects --------------------------------------------------------------------------------


class _Server:
    """A server on this computer that notes the key of each request and can send people elsewhere."""

    def __init__(self) -> None:
        self.keys: list[str | None] = []
        self.moves: dict[str, tuple[int, str]] = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _answer(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.keys.append(self.headers["Authorization"])
                status, target = outer.moves.get(self.path, (200 if self.headers["Authorization"] else 401, ""))
                answer = {"data": [{"id": "m"}], "choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}]}
                body = json.dumps({} if target else answer).encode()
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


def _adapter(server: _Server) -> OpenAICompatibleAdapter:
    return OpenAICompatibleAdapter("m", endpoint=server.url, api_key_env="ROUTER_KEY", timeout_seconds=5)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_key_does_not_follow_a_redirect_to_another_address(servers, status) -> None:
    first, second = servers
    for path in ("/models", "/chat/completions"):
        first.moves[path] = (status, f"{second.url}{path}")
    _adapter(first).check_connection()
    with pytest.raises(OpenBenchError):
        _adapter(first).generate_one(RECORD)
    assert first.keys == ["Bearer router-key"] * 2
    assert set(second.keys) <= {None}
    if status in (301, 302, 303):
        assert second.keys  # the requests did go there, only without the key


def test_the_named_server_still_gets_the_key(servers) -> None:
    first, _ = servers
    assert _adapter(first).check_connection().available
    assert _adapter(first).generate_one(RECORD).response == "yes"
    assert first.keys == ["Bearer router-key"] * 2


def test_a_key_still_works_when_a_server_moves_a_page_within_itself(servers) -> None:
    first, _ = servers
    first.moves["/models"] = (302, f"{first.url}/v1/models")
    assert _adapter(first).check_connection().available


# -- resuming a stored run ----------------------------------------------------------------------


def _stored(endpoint: str | None, provider: str = "openai_compatible", **more) -> dict:
    return {
        "model_provider": provider, "model_name": "m", "model_version": "1",
        "generation_configuration": ({"endpoint": endpoint} if endpoint else {}) | more,
        "execution_configuration": {"timeout_seconds": 5.0},
    }


@pytest.mark.parametrize("endpoint", [
    "https://api.openai.com/v1", "https://API.OpenAI.com", "https://api.openai.com:443/v1", "http://localhost:8000/v1",
    "http://127.0.0.1:1234/v1", "http://[::1]:1/v1", None,
])
def test_the_usual_key_goes_to_openai_and_to_this_computer(endpoint) -> None:
    assert _resume_key_variable(_stored(endpoint), None) == "OPENAI_API_KEY"


@pytest.mark.parametrize("endpoint", [
    ROUTER,
    "http://router.example.com/v1",
    "https://api.openai.com.example.com/v1",
    "https://xapi.openai.com/v1",
    "https://api.openai.com@example.com/v1",
    "https://api.openai.com\\@example.com/v1",
    "https://example.com/?x=https://api.openai.com/v1",
    "https://api.openai.com:8443/v1",
    "https://api.openai.com:notaport/v1",
    "http://api.openai.com/v1",
    "http://localhost.example.com/v1",
    "http://localhost@example.com/v1",
    "https://[broken/v1",
])
def test_the_usual_key_goes_nowhere_else(endpoint) -> None:
    assert not _takes_default_key(endpoint)
    for provider in ("openai_compatible", "openai", " OpenAI-Compatible "):
        with pytest.raises(_ResumeKeyVariableError, match="--api-key-env NAME"):
            _provider_from_stored_run(_stored(endpoint, provider))


def test_a_named_variable_counts_and_a_stored_one_does_not() -> None:
    named = _provider_from_stored_run(_stored(ROUTER), " ROUTER_KEY ")
    assert named._headers()["Authorization"] == "Bearer router-key"
    # The run folder can come from someone else, so it doesn't choose which variable is read.
    with pytest.raises(_ResumeKeyVariableError):
        _provider_from_stored_run(_stored(ROUTER, api_key_env="ROUTER_KEY"))
    local = _provider_from_stored_run(_stored("http://localhost:1/v1", api_key_env="ROUTER_KEY"))
    assert local._headers()["Authorization"] == "Bearer openai-key"
    with pytest.raises(_ResumeKeyVariableError, match="must name"):
        _resume_key_variable(_stored(ROUTER), "  ")


def test_a_server_without_a_key_resumes_as_before(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY")
    assert "Authorization" not in _provider_from_stored_run(_stored(ROUTER))._headers()


def test_other_providers_resume_as_before() -> None:
    assert _provider_from_stored_run(_stored(None, "mock")).provider_name == "mock"
    assert _provider_from_stored_run(_stored("http://localhost:11434", "ollama"), "ROUTER_KEY").provider_name == "ollama"


@pytest.mark.parametrize("repetitions", [1, 2])
def test_the_command_asks_before_it_sends_anything(monkeypatch, capsys, repetitions) -> None:
    """A run and a repeat group: stopped without the option, finished with it."""
    sent: list[str | None] = []
    broken = True

    def request(self, method, path, payload=None):
        sent.append(self._headers().get("Authorization"))
        if broken:
            raise TimeoutError("no answer")
        return {"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", request)
    Path("d.jsonl").write_text(
        json.dumps({"id": "a", "category": "c", "prompt": "Is it?", "expected_answer": "yes"}) + "\n", encoding="utf-8"
    )
    main([
        "run", "--dataset", "d.jsonl", "--provider", "openai_compatible", "--model", "m", "--endpoint", ROUTER,
        "--api-key-env", "ROUTER_KEY", "--metrics", "exact_match", "--experiments-dir", "exp", "--cache-dir", "cache",
        "--repetitions", str(repetitions), "--seed", "1",
    ])
    assert set(sent) == {"Bearer router-key"}
    run = ExperimentManager("exp").list_runs()[0]
    name = run.repeat_group_id if repetitions > 1 else run.run_id
    resume = ["runs", "resume", name, "--experiments-dir", "exp", "--cache-dir", "cache"]
    sent.clear()
    broken = False
    capsys.readouterr()
    assert main(resume) == 2
    error = capsys.readouterr().err
    assert "router.example.com" in error and "--api-key-env NAME" in error and "-key" not in error.replace("--api-key-env", "")
    assert not sent
    assert main([*resume, "--api-key-env", "ROUTER_KEY"]) == 0
    assert set(sent) == {"Bearer router-key"}


# -- a profile with an address -----------------------------------------------------------------------


@pytest.fixture
def run_profile(monkeypatch):
    """Run a profile with the given provider settings and return the key of every request."""
    sent: list[tuple[str, str | None]] = []

    def request(self, method, path, payload=None):
        sent.append((self.endpoint, self._headers().get("Authorization")))
        return {"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", request)
    Path("d.jsonl").write_text(
        json.dumps({"id": "a", "category": "c", "prompt": "Is it?", "expected_answer": "yes"}) + "\n", encoding="utf-8"
    )

    def run(*options: str, name: str = "openai_compatible", **settings) -> list[tuple[str, str | None]]:
        sent.clear()
        profile = {"name": "p", "provider": {"name": name, "model": "m", **settings}}
        Path("p.json").write_text(json.dumps(profile), encoding="utf-8")
        assert main([
            "run", "--config", "p.json", "--dataset", "d.jsonl", "--metrics", "exact_match", "--no-cache",
            "--experiments-dir", "exp", *options,
        ]) == 0
        return list(sent)

    return run


@pytest.mark.parametrize("name", ["openai_compatible", "openai", "openai-compatible"])
def test_an_address_in_a_profile_does_not_get_the_usual_key(run_profile, capsys, name) -> None:
    assert run_profile(name=name, endpoint=ROUTER) == run_profile("--endpoint", "", name=name, endpoint=ROUTER) == [(ROUTER, None)]
    note = capsys.readouterr().err
    assert ROUTER in note and "gets no API key" in note and "provider.api_key_env" in note and "openai-key" not in note


@pytest.mark.parametrize("variable", ["ROUTER_KEY", "OPENAI_API_KEY"])
def test_a_named_variable_goes_to_the_address_in_a_profile(run_profile, capsys, variable) -> None:
    key = {"ROUTER_KEY": "Bearer router-key", "OPENAI_API_KEY": "Bearer openai-key"}[variable]
    assert run_profile(endpoint=ROUTER, api_key_env=variable) == [(ROUTER, key)]
    assert run_profile("--api-key-env", variable, endpoint=ROUTER) == [(ROUTER, key)]
    assert "gets no API key" not in capsys.readouterr().err


def test_what_was_safe_works_as_before(run_profile, monkeypatch, capsys) -> None:
    key = "Bearer openai-key"
    for endpoint in ("https://api.openai.com/v1", "http://localhost:8000/v1"):
        assert run_profile(endpoint=endpoint) == [(endpoint, key)]
    assert run_profile() == [("http://localhost:8000/v1", key)]  # the default address
    assert run_profile("--endpoint", ROUTER) == [(ROUTER, key)]  # typed by the person who runs it
    assert run_profile("--endpoint", ROUTER, endpoint="https://elsewhere.example.com/v1") == [(ROUTER, key)]
    assert run_profile(endpoint=ROUTER, api_key_env=None) == [(ROUTER, None)]
    monkeypatch.delenv("OPENAI_API_KEY")
    assert run_profile(endpoint=ROUTER) == [(ROUTER, None)]  # there is no key, so nothing changes and nothing is said
    assert "gets no API key" not in capsys.readouterr().err
