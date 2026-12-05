"""Tests for the offline `openbench doctor` command (#208)."""

from __future__ import annotations

import json
import os
import socket
import sys
from collections import namedtuple
from pathlib import Path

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
    assert "experiments_dir" in by_name_ok


def test_doctor_experiments_dir_existing_writable_does_not_write_files(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()

    assert main(["doctor", "--experiments-dir", str(exp_dir)]) == 0
    out = capsys.readouterr().out
    assert "[ok] Experiments folder" in out
    assert list(exp_dir.iterdir()) == []


def test_doctor_experiments_dir_missing_under_writable_parent_does_not_create_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    missing = tmp_path / "not_created" / "nested_exp"

    assert main(["doctor", "--experiments-dir", str(missing), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    by_name = {check["name"]: check for check in payload["checks"]}
    assert by_name["experiments_dir"]["status"] == "ok"
    assert by_name["experiments_dir"]["fix"] is None
    assert not missing.exists()
    assert not (tmp_path / "not_created").exists()


def test_doctor_experiments_dir_regular_file_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    file_path = tmp_path / "not_a_dir"
    file_path.write_text("hello", encoding="utf-8")

    assert main(["doctor", "--experiments-dir", str(file_path)]) == 1
    out = capsys.readouterr().out
    assert "[fail] Experiments folder" in out
    assert "--experiments-dir" in out


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions check")
def test_doctor_experiments_dir_read_only_folder_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses POSIX directory permissions")
    monkeypatch.setattr("openbench.cli.importlib.util.find_spec", _find_spec_fake())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()
    ro_dir.chmod(0o555)
    try:
        assert main(["doctor", "--experiments-dir", str(ro_dir), "--format", "json"]) == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is False
        by_name = {check["name"]: check for check in payload["checks"]}
        assert by_name["experiments_dir"]["status"] == "fail"
        assert "--experiments-dir" in (by_name["experiments_dir"]["fix"] or "")

        missing_child = ro_dir / "new_exp"
        assert main(["doctor", "--experiments-dir", str(missing_child)]) == 1
        assert "[fail] Experiments folder" in capsys.readouterr().out
        assert not missing_child.exists()
    finally:
        ro_dir.chmod(0o755)


def test_doctor_rejects_empty_experiments_dir(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor", "--experiments-dir", ""]) == 2
    assert "--experiments-dir must be a non-empty path" in capsys.readouterr().err
