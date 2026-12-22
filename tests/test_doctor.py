"""Tests for the offline `openbench doctor` command (#208)."""

from __future__ import annotations

import json
import os
import socket
from collections import namedtuple
from pathlib import Path

import pytest

from openbench.adapters import PROVIDER_REGISTRY
from openbench.cli import main

FakeVersionInfo = namedtuple("FakeVersionInfo", "major minor micro")


def _find_spec_fake(missing: set[str] | None = None):
    missing = missing or set()

    def fake_find_spec(name: str):
        return None if name in missing else object()

    return fake_find_spec


def test_doctor_all_checks_pass_and_never_prints_the_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENBENCH_DOCTOR_KEY", "sk-secret-value-123")

    assert main(["doctor", "--api-key-env", "OPENBENCH_DOCTOR_KEY"]) == 0

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "Python " in output and "supported (requires >= 3.10)" in output
    assert "API key variable OPENBENCH_DOCTOR_KEY: set" in output
    assert "sk-secret-value-123" not in output
    assert "openbench providers check" in output


def test_doctor_default_api_key_variable_is_openai(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-another-secret")

    assert main(["doctor"]) == 0

    output = capsys.readouterr().out
    assert "API key variable OPENAI_API_KEY: set" in output
    assert "sk-another-secret" not in output


def test_doctor_missing_optional_extras_are_information_not_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "openbench.cli.importlib.util.find_spec", _find_spec_fake({"yaml", "jsonschema"})
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    assert main(["doctor"]) == 0

    output = capsys.readouterr().out
    assert "[info] Optional extra 'config': missing yaml" in output
    assert 'python -m pip install "openbench-ai[config]"' in output
    assert "[info] Optional extra 'metrics': missing jsonschema" in output
    assert 'python -m pip install "openbench-ai[metrics]"' in output
    assert "[ok] Optional extra 'huggingface': installed" in output
    assert "[ok] Optional extra 'semantic': installed" in output


def test_doctor_missing_default_api_key_is_information_not_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert main(["doctor"]) == 0

    captured = capsys.readouterr()
    assert "[info] API key variable OPENAI_API_KEY: not set" in captured.out
    assert "[fail]" not in captured.out
    assert "export OPENAI_API_KEY=..." in captured.out


def test_doctor_missing_named_api_key_fails_with_a_fix(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.delenv("OPENBENCH_DOCTOR_KEY", raising=False)

    assert main(["doctor", "--api-key-env", "OPENBENCH_DOCTOR_KEY"]) == 1

    captured = capsys.readouterr()
    assert "[fail] API key variable OPENBENCH_DOCTOR_KEY: not set" in captured.out
    assert "export OPENBENCH_DOCTOR_KEY=..." in captured.out
    assert "--api-key-env NAME" in captured.out


def test_doctor_old_python_fails_with_a_fix(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setattr("openbench.cli.sys.version_info", FakeVersionInfo(3, 9, 9))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    assert main(["doctor"]) == 1

    output = capsys.readouterr().out
    assert "[fail] Python 3.9.9: too old (requires >= 3.10)" in output
    assert "install Python 3.10 or newer" in output


def test_doctor_does_not_make_network_calls(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def fail_network(*args, **kwargs):
        raise AssertionError("doctor must not open a network connection")

    monkeypatch.setattr(socket, "create_connection", fail_network)
    monkeypatch.setattr(socket.socket, "connect", fail_network)

    assert main(["doctor"]) == 0
    assert "no network calls" in capsys.readouterr().out


def test_doctor_rejects_an_empty_api_key_variable_name(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["doctor", "--api-key-env", ""]) == 2
    assert "must name an environment variable" in capsys.readouterr().err


def test_doctor_json_matches_text_for_missing_extra_and_default_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake({"yaml"}))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert main(["doctor", "--format", "json"]) == 0
    raw = capsys.readouterr().out
    payload = json.loads(raw)

    assert payload["ok"] is True
    by_name = {check["name"]: check for check in payload["checks"]}
    assert by_name["python"]["status"] == "ok"
    assert by_name["python"]["fix"] is None
    assert by_name["extra:config"]["status"] == "info"
    assert 'python -m pip install "openbench-ai[config]"' == by_name["extra:config"]["fix"]
    assert by_name["extra:metrics"]["status"] == "ok"
    assert by_name["api_key"]["status"] == "info"
    assert by_name["api_key"]["fix"] is not None
    assert "pricing_file" not in by_name


def test_doctor_json_missing_named_key_fails_and_never_leaks_secret(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.delenv("OPENBENCH_DOCTOR_KEY", raising=False)

    assert main(["doctor", "--api-key-env", "OPENBENCH_DOCTOR_KEY", "--format", "json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    by_name = {check["name"]: check for check in payload["checks"]}
    assert by_name["api_key"]["status"] == "fail"
    assert "OPENBENCH_DOCTOR_KEY" in by_name["api_key"]["detail"]
    assert by_name["api_key"]["fix"] is not None

    monkeypatch.setenv("OPENBENCH_DOCTOR_KEY", "sk-json-secret-999")
    assert main(["doctor", "--api-key-env", "OPENBENCH_DOCTOR_KEY", "--format", "json"]) == 0
    raw = capsys.readouterr().out
    assert "sk-json-secret-999" not in raw
    payload_ok = json.loads(raw)
    assert payload_ok["ok"] is True
    by_name_ok = {check["name"]: check for check in payload_ok["checks"]}
    assert by_name_ok["api_key"]["status"] == "ok"
    assert by_name_ok["api_key"]["fix"] is None


def test_doctor_writable_experiments_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    assert main(["doctor", "--experiments-dir", str(experiments_dir)]) == 0

    output = capsys.readouterr().out
    assert "[ok] Experiments directory" in output


def test_doctor_missing_experiments_directory_is_not_created(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    experiments_dir = tmp_path / "missing-experiments"

    assert not experiments_dir.exists()
    assert main(["doctor", "--experiments-dir", str(experiments_dir)]) == 0
    assert not experiments_dir.exists()

    output = capsys.readouterr().out
    assert "[ok] Experiments directory" in output


def test_doctor_experiments_path_is_a_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    experiments_path = tmp_path / "not-a-directory"
    experiments_path.write_text("test")

    assert main(["doctor", "--experiments-dir", str(experiments_path)]) == 1

    output = capsys.readouterr().out
    assert "[fail] Experiments path" in output
    assert "is not a directory" in output


@pytest.mark.skipif(os.name == "nt", reason="POSIX-only permission test")
@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root can write to read-only folders",
)
def test_doctor_read_only_experiments_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    experiments_dir = tmp_path / "readonly-experiments"
    experiments_dir.mkdir()
    experiments_dir.chmod(0o555)

    try:
        assert main(["doctor", "--experiments-dir", str(experiments_dir)]) == 1

        output = capsys.readouterr().out
        assert "[fail] Experiments directory" in output
        assert "not writable" in output
    finally:
        experiments_dir.chmod(0o755)


def test_doctor_missing_root_path_fails_without_looping(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    experiments_dir = tmp_path / "missing-experiments"

    missing_paths = set()
    path = experiments_dir

    while True:
        missing_paths.add(path)
        if path.parent == path:
            break
        path = path.parent

    original_exists = Path.exists

    def fake_exists(path):
        if path in missing_paths:
            return False
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", fake_exists)

    assert main(["doctor", "--experiments-dir", str(experiments_dir)]) == 1

    output = capsys.readouterr().out
    assert "[fail] Experiments directory" in output
    assert "no existing parent directory was found" in output


def test_doctor_pricing_file_without_model_checks_every_entry(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    pricing_file = Path(__file__).resolve().parents[1] / "examples" / "pricing_example_2026-12.json"
    entries = json.loads(pricing_file.read_text(encoding="utf-8"))

    assert main(["doctor", "--pricing-file", str(pricing_file)]) == 0
    assert (
        f"[ok] Pricing file {pricing_file}: {len(entries)} of {len(entries)} entries valid."
        in capsys.readouterr().out
    )


def test_doctor_pricing_file_without_model_names_a_bad_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    pricing_file = tmp_path / "prices.json"
    pricing_file.write_text(
        json.dumps(
            {
                "good-model": {
                    "prompt_cost_per_1k_tokens": 0.1,
                    "completion_cost_per_1k_tokens": 0.2,
                },
                "bad-model": {"prompt_cost_per_1k_tokens": -1},
            }
        ),
        encoding="utf-8",
    )

    assert main(["doctor", "--pricing-file", str(pricing_file), "--format", "json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    check = next(item for item in payload["checks"] if item["name"] == "pricing_file")
    assert check["status"] == "fail"
    assert "1 of 2 entries valid" in check["detail"]
    assert "'bad-model'" in check["detail"]
    assert "docs/performance_monitoring.md#prices-for-several-models-in-one-file" in check["fix"]


def test_doctor_pricing_file_without_model_counts_a_non_object_entry_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    pricing_file = tmp_path / "prices.json"
    pricing_file.write_text(
        '{"good-model": {"prompt_cost_per_1k_tokens": 0.1,'
        ' "completion_cost_per_1k_tokens": 0.2}, "bad-model": 5}',
        encoding="utf-8",
    )

    assert main(["doctor", "--pricing-file", str(pricing_file), "--format", "json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    check = next(item for item in payload["checks"] if item["name"] == "pricing_file")
    assert check["status"] == "fail"
    assert "1 of 2 entries valid" in check["detail"]
    assert "'bad-model'" in check["detail"]
    assert "'good-model'" not in check["detail"]


def test_doctor_pricing_file_without_model_reports_a_repeated_key_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    pricing_file = tmp_path / "prices.json"
    entry = '{"prompt_cost_per_1k_tokens": 0.1, "completion_cost_per_1k_tokens": 0.2}'
    pricing_file.write_text(
        f'{{"demo-model": {entry}, "demo-model": {entry}}}',
        encoding="utf-8",
    )

    assert main(["doctor", "--pricing-file", str(pricing_file), "--format", "json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    check = next(item for item in payload["checks"] if item["name"] == "pricing_file")
    assert check["status"] == "fail"
    assert check["detail"].count("repeats the key") == 1
    assert "entries valid" not in check["detail"]


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("{}", "no entries to check"),
        ("[]", "must be a JSON object keyed by model name"),
        ("not json", "is not valid JSON"),
    ],
)
def test_doctor_pricing_file_without_model_reports_an_unusable_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture[str],
    contents: str,
    message: str,
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    pricing_file = tmp_path / "prices.json"
    pricing_file.write_text(contents, encoding="utf-8")

    assert main(["doctor", "--pricing-file", str(pricing_file), "--format", "json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    check = next(item for item in payload["checks"] if item["name"] == "pricing_file")
    assert check["status"] == "fail"
    assert message in check["detail"]


def test_doctor_accepts_a_valid_pricing_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    pricing_file = tmp_path / "prices.json"
    pricing_file.write_text(
        json.dumps(
            {
                "demo-model": {
                    "prompt_cost_per_1k_tokens": 0.1,
                    "completion_cost_per_1k_tokens": 0.2,
                }
            }
        ),
        encoding="utf-8",
    )

    assert main(
        ["doctor", "--pricing-file", str(pricing_file), "--model", "demo-model"]
    ) == 0
    assert f"[ok] Pricing file {pricing_file}: valid for model 'demo-model'" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("contents", "model", "message"),
    [
        (None, "demo-model", "pricing file not found"),
        ("not json", "demo-model", "is not valid JSON"),
        ('{"other-model": {}}', "demo-model", "has no entry for model 'demo-model'"),
    ],
)
def test_doctor_reports_invalid_pricing_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    capsys: pytest.CaptureFixture[str],
    contents: str | None,
    model: str,
    message: str,
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    pricing_file = tmp_path / "prices.json"
    if contents is not None:
        pricing_file.write_text(contents, encoding="utf-8")

    assert main(
        [
            "doctor",
            "--pricing-file",
            str(pricing_file),
            "--model",
            model,
            "--format",
            "json",
        ]
    ) == 1
    payload = json.loads(capsys.readouterr().out)
    check = next(item for item in payload["checks"] if item["name"] == "pricing_file")
    assert check["status"] == "fail"
    assert message in check["detail"]
    assert "docs/performance_monitoring.md#prices-for-several-models-in-one-file" in check["fix"]


@pytest.mark.parametrize("provider, env_name", [
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("gemini", "GEMINI_API_KEY"),
    ("openai_compatible", "OPENAI_API_KEY"),
    ("openai", "OPENAI_API_KEY"),
    ("openai-compatible", "OPENAI_API_KEY"),
])
@pytest.mark.parametrize("present", [False, True])
def test_doctor_provider_default_key(provider, env_name, present, monkeypatch, capsys):
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.delenv(env_name, raising=False)
    if present:
        monkeypatch.setenv(env_name, "test-secret-never-print")
    assert main(["doctor", "--provider", provider, "--format", "json"]) == (0 if present else 1)
    output = capsys.readouterr().out
    check = next(c for c in json.loads(output)["checks"] if c["name"] == "api_key")
    assert env_name in check["detail"]
    assert check["status"] == ("ok" if present else "fail")
    assert "test-secret-never-print" not in output


@pytest.mark.parametrize("present", [False, True])
def test_doctor_explicit_key_overrides_provider(present, monkeypatch, capsys):
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ignored-provider-secret")
    monkeypatch.delenv("CUSTOM_DOCTOR_KEY", raising=False)
    if present:
        monkeypatch.setenv("CUSTOM_DOCTOR_KEY", "custom-secret-never-print")
    assert main(["doctor", "--provider", "anthropic", "--api-key-env", "CUSTOM_DOCTOR_KEY",
                 "--format", "json"]) == (0 if present else 1)
    output = capsys.readouterr().out
    check = next(c for c in json.loads(output)["checks"] if c["name"] == "api_key")
    assert "CUSTOM_DOCTOR_KEY" in check["detail"]
    assert check["status"] == ("ok" if present else "fail")
    assert "ignored-provider-secret" not in output
    assert "custom-secret-never-print" not in output


def test_doctor_rejects_unknown_provider(capsys):
    assert main(["doctor", "--provider", "antropic"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Unknown model provider 'antropic'" in captured.err
    assert "Registered providers:" in captured.err
    assert "openai_compatible (aliases: openai, openai-compatible)" in captured.err
    for name in ("anthropic", "gemini", "mock", "ollama"):
        assert name in captured.err


@pytest.mark.parametrize("provider", ["mock", "ollama"])
def test_doctor_local_provider_preserves_optional_key(provider, monkeypatch, capsys):
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["doctor", "--provider", provider]) == 0
    assert "OPENAI_API_KEY: not set (only needed for hosted providers)" in capsys.readouterr().out


def test_doctor_loads_plugin_provider(monkeypatch, capsys):
    def load_provider_plugins(kind):
        assert kind == "providers"
        monkeypatch.setitem(PROVIDER_REGISTRY, "custom", PROVIDER_REGISTRY["mock"])

    monkeypatch.setattr("openbench.plugins.load_plugins", load_provider_plugins)
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["doctor", "--provider", "custom"]) == 0
    assert "OPENAI_API_KEY: not set (only needed for hosted providers)" in capsys.readouterr().out


def test_doctor_default_variable_names_match_the_provider_defaults():
    # doctor keeps its own literal copy of the default variable names; it must not drift.
    from openbench.adapters import DEFAULT_API_KEY_ENV
    from openbench.cli import (
        _DOCTOR_DEFAULT_VARIABLE_NAMES,
        _DOCTOR_FALLBACK_VARIABLE_NAME,
        _OPENAI_COMPATIBLE_NAMES,
        _default_api_key_env,
    )

    names = set(PROVIDER_REGISTRY) | set(_OPENAI_COMPATIBLE_NAMES) | set(_DOCTOR_DEFAULT_VARIABLE_NAMES)
    for provider in sorted(names):
        assert _DOCTOR_DEFAULT_VARIABLE_NAMES.get(provider) == _default_api_key_env(provider), provider
    assert _DOCTOR_FALLBACK_VARIABLE_NAME == DEFAULT_API_KEY_ENV
