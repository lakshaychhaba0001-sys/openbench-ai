"""Tests for the offline `openbench doctor` command (#208)."""

from __future__ import annotations

import socket
from collections import namedtuple

import pytest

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
