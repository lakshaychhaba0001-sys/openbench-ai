"""`runs resume` keeps a run's `extra_options` and reasoning effort, or refuses. No real network."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

import openbench.adapters  # noqa: F401  (registers the built-in providers)
from openbench.adapters.base import GenerationConfig
from openbench.adapters.mock import MockModelProvider
from openbench.adapters.openai_compatible import OpenAICompatibleAdapter
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.exceptions import ConfigurationError
from openbench.execution import ExecutionConfig, RetryPolicy
from openbench.experiments import ExperimentManager, ResumeSettingsError

SECRET = "zz-very-private-4711"


class _Server:
    """Stands in for the endpoint: keeps every payload, and fails for the prompts in ``down``."""

    def __init__(self) -> None:
        self.payloads: list[dict] = []
        self.down: set[str] = set()
        self.allowed: int | None = None

    def __call__(self, request, timeout=30.0):  # noqa: ARG002
        payload = json.loads(request.data.decode("utf-8"))
        prompt = payload["messages"][-1]["content"]
        if any(text in prompt for text in self.down):
            raise ConnectionError("down")
        if self.allowed is not None and len(self.payloads) >= self.allowed:
            raise ConnectionError("down")
        self.payloads.append(payload)
        return _Answer()


class _Answer:
    status = 200
    headers: dict[str, str] = {}

    def read(self) -> bytes:
        return json.dumps({"choices": [{"message": {"role": "assistant", "content": "4"}}]}).encode("utf-8")

    def __enter__(self) -> _Answer:
        return self

    def __exit__(self, *_args) -> bool:
        return False


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> _Server:
    stub = _Server()
    monkeypatch.setattr(urllib.request, "urlopen", stub)
    return stub


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    path = tmp_path / "two.jsonl"
    rows = [
        {"id": f"q{i}", "category": "reasoning", "prompt": f"What is {i}+2?", "expected_answer": str(i + 2)}
        for i in (1, 2)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _where(tmp_path: Path) -> list[str]:
    return ["--experiments-dir", str(tmp_path / "experiments"), "--cache-dir", str(tmp_path / "cache")]


def _run(tmp_path: Path, dataset: Path, generation: dict, *extra: str, **provider: str) -> int:
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps({"name": "with-options", "provider": provider, "generation": generation}), encoding="utf-8"
    )
    return main([
        "run", "--dataset", str(dataset), "--provider", "openai_compatible", "--model", "m",
        "--config", str(profile), "--max-attempts", "1", *_where(tmp_path), *extra,
    ])


def _resume(tmp_path: Path, run_id: str) -> int:
    return main(["runs", "resume", run_id, *_where(tmp_path)])


def _runs(tmp_path: Path) -> list:
    return ExperimentManager(tmp_path / "experiments").list_runs()


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _settings(payload: dict) -> dict:
    return {key: value for key, value in payload.items() if key != "messages"}


@pytest.mark.parametrize(
    "options",
    [
        {"top_k": 40, "min_p": 0.05, "logit_bias": {"50256": -100}, "chat_template_kwargs": {"enable_thinking": False}},
        {"reasoning_effort": "xhigh"},
        {"stop": ["\n\n"], "nothing": None, "n": 1},
        {},
    ],
    ids=["nested", "effort-in-the-options", "list-and-null", "none"],
)
def test_the_rest_of_a_run_gets_the_same_settings(options, tmp_path, dataset, server):
    server.down = {"2+2"}
    assert _run(tmp_path, dataset, {"extra_options": options}) == 1
    (run,) = _runs(tmp_path)
    before = run.generation_configuration
    server.down = set()
    assert _resume(tmp_path, run.run_id) == 0
    first, second = server.payloads
    assert "2+2" in second["messages"][-1]["content"]
    assert _settings(first) == _settings(second)
    assert options.items() <= second.items()
    (run,) = _runs(tmp_path)
    assert run.status == "completed"
    assert run.generation_configuration == before
    assert main(["runs", "verify", run.run_id, "--experiments-dir", str(tmp_path / "experiments")]) == 0


def test_a_run_can_be_resumed_twice(tmp_path, dataset, server):
    server.down = {"1+2", "2+2"}
    _run(tmp_path, dataset, {"extra_options": {"top_k": 7}})
    (run,) = _runs(tmp_path)
    server.down = {"2+2"}
    assert _resume(tmp_path, run.run_id) == 1
    server.down = set()
    assert _resume(tmp_path, run.run_id) == 0
    assert [payload["top_k"] for payload in server.payloads] == [7, 7]


@pytest.mark.parametrize(
    ("generation", "provider", "named"),
    [
        ({"extra_options": {"top_k": 7, "user_token": SECRET}}, {}, "extra_options.user_token"),
        ({"extra_options": {"hfToken": SECRET}}, {}, "extra_options.hfToken"),
        ({"extra_options": {"accesstoken": SECRET}}, {}, "extra_options.accesstoken"),
        ({"extra_options": {"extra_body": {"routes": [{"password": SECRET}]}}}, {}, "extra_options.extra_body.routes[0].password"),
        ({"extra_options": {"metadata": {"note": f"api_key={SECRET}"}}}, {}, "extra_options.metadata.note"),
        ({"extra_options": {"safety_identifier": "sk-abcdefgh12345678"}}, {}, "extra_options.safety_identifier"),
        ({"stop_sequences": ["END", f"secret={SECRET}"]}, {}, "stop_sequences[1]"),
        ({}, {"system_prompt": f"Never say password={SECRET}"}, "system_prompt"),
    ],
    ids=["name", "camel-case-name", "one-word-name", "deep", "inside-a-text", "token-prefix", "stop-sequence", "system-prompt"],
)
def test_a_setting_that_could_be_a_secret_stops_the_resume(generation, provider, named, tmp_path, dataset, server, capsys):
    server.down = {"2+2"}
    assert _run(tmp_path, dataset, generation, **provider) == 1
    (run,) = _runs(tmp_path)
    server.down = set()
    server.payloads.clear()
    before = _files(tmp_path / "experiments")
    capsys.readouterr()
    assert _resume(tmp_path, run.run_id) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert f"this one has some: {named}." in err
    assert "Start a new run instead" in err
    assert server.payloads == []
    after = _files(tmp_path / "experiments")
    assert after == before
    stored = b"".join([*after.values(), *_files(tmp_path / "cache").values()])
    for secret in (SECRET, "sk-abcdefgh12345678"):
        assert secret not in err
        assert secret.encode() not in stored


@pytest.mark.parametrize(
    "name",
    [
        "hfToken", "myAPIKey", "clientSecret", "tokenValue", "hf_token", "X-Api-Key",
        "accesstoken", "hftoken", "HFTOKEN", "userpassword", "clientsecret", "myapikey", "api_keys", "db_passwords",
    ],
)
def test_an_option_named_like_a_secret_is_not_stored(name):
    options = {name: SECRET, "nested": [{name: {"value": SECRET}}]}
    stored = GenerationConfig(extra_options=options).to_dict()["extra_options"]
    assert stored == {name: "[REDACTED]", "nested": [{name: "[REDACTED]"}]}
    assert options[name] == SECRET


@pytest.mark.parametrize(
    "name",
    [
        "max_tokens", "maxTokens", "maxtokens", "maxOutputTokens", "max_completion_tokens", "budget_tokens",
        "min_new_tokens", "skip_special_tokens", "tokens", "tokenizer", "top_k", "monkey", "secretary", "passwordless",
        "thinkingConfig", "include_reasoning",
    ],
)
def test_other_option_names_are_stored(name):
    options = {name: 5, "nested": [{name: {"value": 5}}]}
    assert GenerationConfig(extra_options=options).to_dict()["extra_options"] == options


def test_a_new_run_takes_the_answers_the_stopped_one_had_from_the_cache(tmp_path, dataset, server):
    """What docs/reliability.md says to do instead."""
    generation = {"extra_options": {"user_token": SECRET}}
    server.down = {"2+2"}
    _run(tmp_path, dataset, generation)
    server.down = set()
    server.payloads.clear()
    assert _run(tmp_path, dataset, generation) == 0
    (payload,) = server.payloads
    assert "2+2" in payload["messages"][-1]["content"]
    assert payload["user_token"] == SECRET


def test_a_finished_run_with_a_hidden_option_is_still_fine_to_resume(tmp_path, dataset, server):
    assert _run(tmp_path, dataset, {"extra_options": {"user_token": SECRET}}) == 0
    (run,) = _runs(tmp_path)
    server.payloads.clear()
    assert _resume(tmp_path, run.run_id) == 0
    assert server.payloads == []


# --- From Python, where the caller brings the provider ------------------------------------------


def _provider(**generation) -> OpenAICompatibleAdapter:
    return OpenAICompatibleAdapter(model_name="m", generation_config=GenerationConfig(**generation))


def _partial_run(tmp_path: Path, dataset: Path, server: _Server, provider) -> tuple[ExperimentManager, str]:
    manager = ExperimentManager(tmp_path / "experiments")
    server.down = {"2+2"}
    record, _, _ = manager.execute_and_record(
        dataset=DatasetLoader.load(dataset),
        provider=provider,
        execution_config=ExecutionConfig(retry_policy=RetryPolicy(max_attempts=1), use_cache=False),
    )
    assert record.status == "partial"
    server.down = set()
    server.payloads.clear()
    return manager, record.run_id


@pytest.mark.parametrize(
    ("started", "continued", "what"),
    [
        ({"extra_options": {"top_k": 40}}, {}, "extra options"),
        ({}, {"extra_options": {"top_k": 40}}, "extra options"),
        ({"extra_options": {"top_k": 40}}, {"extra_options": {"top_k": 41}}, "extra options"),
        ({"reasoning_effort": "low"}, {"reasoning_effort": "high"}, "reasoning effort"),
        ({"reasoning_effort": "low"}, {}, "reasoning effort"),
    ],
)
def test_a_provider_with_other_settings_is_refused(started, continued, what, tmp_path, dataset, server):
    manager, run_id = _partial_run(tmp_path, dataset, server, _provider(**started))
    before = _files(tmp_path / "experiments")
    with pytest.raises(ResumeSettingsError, match=f"was made with other {what}"):
        manager.resume_run(run_id, provider=_provider(**continued))
    assert server.payloads == []
    assert _files(tmp_path / "experiments") == before
    assert issubclass(ResumeSettingsError, ConfigurationError)


@pytest.mark.parametrize(
    "options",
    [{"user_token": SECRET, "top_k": 3}, {"logit_bias": {50256: -100}, "pair": (1, 2)}],
    ids=["secret", "not-json-types"],
)
def test_the_same_provider_can_finish_the_run(options, tmp_path, dataset, server):
    manager, run_id = _partial_run(tmp_path, dataset, server, _provider(extra_options=options))
    record, _, _ = manager.resume_run(run_id, provider=_provider(extra_options=options))
    assert record.status == "completed"
    (payload,) = server.payloads
    assert json.loads(json.dumps(options)).items() <= payload.items()


def test_a_run_from_an_earlier_version_keeps_its_options_too(tmp_path, dataset, server):
    """v0.3.x stored the options as well, but no lineage."""
    server.down = {"2+2"}
    _run(tmp_path, dataset, {"extra_options": {"top_k": 7}})
    (run,) = _runs(tmp_path)
    config = Path(run.run_dir) / "config.json"
    stored = json.loads(config.read_text(encoding="utf-8"))
    del stored["lineage"]
    config.write_text(json.dumps(stored), encoding="utf-8")
    server.down = set()
    assert _resume(tmp_path, run.run_id) == 0
    assert [payload["top_k"] for payload in server.payloads] == [7, 7]


# --- Repeat groups ------------------------------------------------------------------------------


def _group(tmp_path: Path) -> str:
    return _runs(tmp_path)[0].lineage["repeat_group_id"]


def _drop_options(run) -> None:
    """What `runs resume` of an earlier version left behind."""
    config = Path(run.run_dir) / "config.json"
    stored = json.loads(config.read_text(encoding="utf-8"))
    del stored["generation_configuration"]["extra_options"]
    config.write_text(json.dumps(stored), encoding="utf-8")


def _remove_member(run) -> None:
    for path in Path(run.run_dir).iterdir():
        path.unlink()
    Path(run.run_dir).rmdir()


def test_a_group_gets_the_same_settings(tmp_path, dataset, server):
    server.allowed = 3  # the second repetition stops halfway
    assert _run(tmp_path, dataset, {"extra_options": {"top_k": 7}}, "--repetitions", "3") == 1
    members = sorted(_runs(tmp_path), key=lambda r: r.repetition_index)
    _remove_member(members[2])
    server.allowed = None
    assert _resume(tmp_path, _group(tmp_path)) == 0
    assert [payload["top_k"] for payload in server.payloads] == [7] * 6
    assert {r.status for r in _runs(tmp_path)} == {"completed"}


@pytest.mark.parametrize("left", ["partial", "missing"])
def test_a_group_with_a_hidden_option_is_refused_while_something_is_left(left, tmp_path, dataset, server, capsys):
    server.allowed = 3 if left == "partial" else None
    _run(tmp_path, dataset, {"extra_options": {"user_token": SECRET}}, "--repetitions", "2")
    if left == "missing":
        _remove_member(max(_runs(tmp_path), key=lambda r: r.repetition_index))
    server.allowed = None
    server.payloads.clear()
    before = _files(tmp_path / "experiments")
    capsys.readouterr()
    assert _resume(tmp_path, _group(tmp_path)) == 2
    assert "extra_options.user_token" in capsys.readouterr().err
    assert server.payloads == []
    assert _files(tmp_path / "experiments") == before


def test_a_finished_group_with_a_hidden_option_is_still_fine_to_resume(tmp_path, dataset, server):
    assert _run(tmp_path, dataset, {"extra_options": {"user_token": SECRET}}, "--repetitions", "2") == 0
    server.payloads.clear()
    assert _resume(tmp_path, _group(tmp_path)) == 0
    assert server.payloads == []


@pytest.mark.parametrize("changed", [0, 1])
def test_a_group_whose_members_already_differ_is_not_continued(changed, tmp_path, dataset, server, capsys):
    _run(tmp_path, dataset, {"extra_options": {"top_k": 7}}, "--repetitions", "3")
    members = sorted(_runs(tmp_path), key=lambda r: r.repetition_index)
    _drop_options(members[changed])
    _remove_member(members[2])
    server.payloads.clear()
    capsys.readouterr()
    assert _resume(tmp_path, _group(tmp_path)) == 2
    assert "was made with other extra options" in capsys.readouterr().err
    assert server.payloads == []


def test_a_mock_run_is_resumed_as_before(tmp_path, dataset):
    manager = ExperimentManager(tmp_path / "experiments")
    record, _, _ = manager.execute_and_record(
        dataset=DatasetLoader.load(dataset), provider=MockModelProvider(fail_on_ids=["q2"]),
        execution_config=ExecutionConfig(retry_policy=RetryPolicy(max_attempts=1), use_cache=False),
    )
    assert record.status == "partial"
    assert manager.resume_run(record.run_id, provider=MockModelProvider())[0].status == "completed"
