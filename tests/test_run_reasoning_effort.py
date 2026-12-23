"""`openbench run --reasoning-effort` for openai_compatible (#420). No real network."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

import openbench.adapters  # noqa: F401  (registers the built-in providers)
from openbench.adapters.base import (
    PROVIDER_REGISTRY,
    BaseModelAdapter,
    GenerationConfig,
    create_provider,
    register_provider,
)
from openbench.cli import main
from openbench.dataset import DatasetRecord
from openbench.exceptions import ConfigurationError
from openbench.experiments import ExperimentManager


class _FakeResponse:
    status = 200
    headers: dict[str, str] = {}

    def read(self) -> bytes:
        return json.dumps({"choices": [{"message": {"role": "assistant", "content": "4"}}]}).encode("utf-8")

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args) -> bool:
        return False


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    payloads: list[dict] = []

    def fake_urlopen(request, timeout=30.0):  # noqa: ARG001
        payloads.append(json.loads(request.data.decode("utf-8")))
        return _FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return payloads


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    path = tmp_path / "two.jsonl"
    rows = [
        {"id": f"q{i}", "category": "reasoning", "prompt": f"What is {i}+2?", "expected_answer": str(i + 2)}
        for i in (1, 2)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _run(tmp_path: Path, dataset: Path, *extra: str, provider: str = "openai_compatible") -> int:
    command = ["run", "--dataset", str(dataset), "--provider", provider, "--model", "m"]
    return main([
        *command, "--experiments-dir", str(tmp_path / "experiments"), "--cache-dir", str(tmp_path / "cache"), *extra
    ])


def _runs(tmp_path: Path) -> list:
    return ExperimentManager(tmp_path / "experiments").list_runs()


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_the_level_is_sent_and_stored(effort, tmp_path, dataset, sent, capsys):
    assert _run(tmp_path, dataset, "--reasoning-effort", effort) == 0
    assert [payload["reasoning_effort"] for payload in sent] == [effort, effort]
    (run,) = _runs(tmp_path)
    assert run.generation_configuration["reasoning_effort"] == effort
    capsys.readouterr()
    assert main(["runs", "show", run.run_id, "--experiments-dir", str(tmp_path / "experiments")]) == 0
    assert f"  Effort        : {effort} (reasoning_effort)\n" in capsys.readouterr().out


def test_nothing_changes_without_the_flag(tmp_path, dataset, sent, capsys):
    assert _run(tmp_path, dataset) == 0
    assert list(sent[0]) == ["model", "messages", "temperature", "max_tokens", "top_p", "stream"]
    (run,) = _runs(tmp_path)
    assert "reasoning_effort" not in run.generation_configuration
    assert "reasoning_effort" not in GenerationConfig().to_dict()
    capsys.readouterr()
    assert main(["runs", "show", run.run_id, "--experiments-dir", str(tmp_path / "experiments")]) == 0
    assert "Effort" not in capsys.readouterr().out


def test_dry_run_shows_the_level(tmp_path, dataset, sent, capsys):
    assert _run(tmp_path, dataset, "--reasoning-effort", "low", "--dry-run") == 0
    assert "Reasoning effort: low\n" in capsys.readouterr().out
    assert _run(tmp_path, dataset, "--dry-run") == 0
    assert "Reasoning effort" not in capsys.readouterr().out
    assert sent == []


@pytest.mark.parametrize("provider", ["mock", "ollama", "anthropic", "gemini", "huggingface"])
@pytest.mark.parametrize("dry_run", [(), ("--dry-run",)])
def test_other_providers_refuse_it_before_any_request(provider, dry_run, tmp_path, dataset, sent, capsys):
    assert _run(tmp_path, dataset, "--reasoning-effort", "low", *dry_run, provider=provider) == 2
    error = capsys.readouterr().err
    assert f"provider '{provider}' does not take a reasoning effort" in error
    assert "Providers that take it: openai_compatible" in error
    assert sent == [] and not (tmp_path / "experiments").exists()


def test_an_endpoint_that_ignores_the_field_is_refused(tmp_path, dataset, sent, capsys):
    endpoint = "https://api.anthropic.com/v1"
    assert _run(tmp_path, dataset, "--reasoning-effort", "low", "--endpoint", endpoint) == 2
    assert "ignores reasoning_effort" in capsys.readouterr().err
    assert sent == []
    with pytest.raises(ConfigurationError, match="ignores reasoning_effort"):
        create_provider(
            "openai", model_name="m", endpoint=endpoint, generation_config=GenerationConfig(reasoning_effort="low")
        )
    create_provider("openai", model_name="m", endpoint=endpoint)


def test_an_unknown_level_is_refused(tmp_path, dataset, sent):
    with pytest.raises(SystemExit) as stop:
        _run(tmp_path, dataset, "--reasoning-effort", "extreme")
    assert stop.value.code == 2 and sent == []


def test_every_adapter_refuses_what_it_does_not_send():
    """From Python too: a setting is never dropped without a word."""
    config = GenerationConfig(reasoning_effort="low")
    for name in ("mock", "ollama", "anthropic", "gemini"):
        with pytest.raises(ConfigurationError, match="does not take a reasoning effort"):
            create_provider(name, model_name="m", generation_config=config)
    with pytest.raises(ConfigurationError, match="does not take a reasoning effort"):
        create_provider("huggingface", model_id="m", generation_config=config)


def test_a_plugin_adapter_can_take_it(tmp_path, dataset, sent, capsys):
    class Thinker(BaseModelAdapter):
        provider_name = "thinker_for_test"
        supports_reasoning_effort = True

        def generate_one(self, record):
            raise AssertionError("not called")

    register_provider(Thinker)
    try:
        assert _run(tmp_path, dataset, "--reasoning-effort", "low", "--dry-run", provider="thinker_for_test") == 0
        assert "Reasoning effort: low" in capsys.readouterr().out
        assert _run(tmp_path, dataset, "--reasoning-effort", "low", provider="mock") == 2
        assert "openai_compatible, thinker_for_test" in capsys.readouterr().err
    finally:
        del PROVIDER_REGISTRY["thinker_for_test"]


def test_the_flag_wins_over_a_profile(tmp_path, dataset, sent, capsys):
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        "name: thinking\ngeneration:\n  extra_options:\n    reasoning_effort: xhigh\n    top_k: 5\n", encoding="utf-8"
    )
    assert _run(tmp_path, dataset, "--config", str(profile), "--reasoning-effort", "low") == 0
    assert (sent[0]["reasoning_effort"], sent[0]["top_k"]) == ("low", 5)
    (run,) = _runs(tmp_path)
    assert run.generation_configuration["reasoning_effort"] == "low"
    assert run.generation_configuration["extra_options"] == {"top_k": 5}

    # A profile's own level still works as before, and is now shown as a setting.
    sent.clear()
    capsys.readouterr()
    assert _run(tmp_path, dataset, "--config", str(profile), "--dry-run") == 0
    assert "Reasoning effort: xhigh" in capsys.readouterr().out
    assert _run(tmp_path, dataset, "--config", str(profile)) == 0
    assert sent[0]["reasoning_effort"] == "xhigh"
    # From Python, the setting wins as well.
    adapter = create_provider(
        "openai", model_name="m",
        generation_config=GenerationConfig(reasoning_effort="high", extra_options={"reasoning_effort": "low"}),
    )
    record = DatasetRecord(id="q", category="reasoning", prompt="Hi", expected_answer="Hi")
    assert adapter.build_payload(record)["reasoning_effort"] == "high"


def test_two_levels_do_not_share_cached_answers(tmp_path, dataset, sent):
    for effort in ("low", "high", "low"):
        assert _run(tmp_path, dataset, "--reasoning-effort", effort) == 0
    assert [payload["reasoning_effort"] for payload in sent] == ["low", "low", "high", "high"]


def test_resume_sends_the_same_level(tmp_path, dataset, monkeypatch, sent):
    working = urllib.request.urlopen

    def fail_second(request, timeout=30.0):
        if b"2+2" in request.data:
            raise ConnectionError("down")
        return working(request, timeout)

    monkeypatch.setattr(urllib.request, "urlopen", fail_second)
    assert _run(tmp_path, dataset, "--reasoning-effort", "high", "--max-attempts", "1") == 1
    (run,) = _runs(tmp_path)
    assert run.status == "partial"
    monkeypatch.setattr(urllib.request, "urlopen", working)
    sent.clear()
    where = ["--experiments-dir", str(tmp_path / "experiments"), "--cache-dir", str(tmp_path / "cache")]
    assert main(["runs", "resume", run.run_id, *where]) == 0
    assert [payload["reasoning_effort"] for payload in sent] == ["high"]


def test_reports_say_which_run_had_which_level(tmp_path, dataset, sent, capsys):
    assert _run(tmp_path, dataset, "--reasoning-effort", "low", "--variant", "effort-low") == 0
    assert _run(tmp_path, dataset, "--variant", "no-effort") == 0
    ids = [run.run_id for run in sorted(_runs(tmp_path), key=lambda r: r.variant)]
    capsys.readouterr()
    where = ["--experiments-dir", str(tmp_path / "experiments")]
    assert main(["analyze", "--runs", *ids, "--metrics", "accuracy", "--format", "markdown", *where]) == 0
    text = capsys.readouterr().out
    assert "Settings that differ: reasoning effort (low for m [effort-low], not set for m [no-effort])." in text
    assert "`generation_configuration_differs`: Generation configuration differs: reasoning_effort" in text
