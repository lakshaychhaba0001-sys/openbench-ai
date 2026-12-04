"""Tests for `openbench run --system-prompt` (#211)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.experiments import ExperimentManager

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "datasets" / "reasoning" / "sample.jsonl"


class _FakeResponse:
    def __init__(self, body: dict) -> None:
        self._bytes = json.dumps(body).encode("utf-8")
        self.status = 200
        self.headers: dict[str, str] = {}

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args) -> bool:
        return False


def _stub_urlopen(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    payloads: list[dict] = []

    def _fake_urlopen(req, timeout=30.0):  # noqa: ARG001
        payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResponse({"choices": [{"message": {"role": "assistant", "content": "4"}}]})

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    return payloads


def _one_item_dataset(tmp_path: Path) -> Path:
    ds = tmp_path / "one.jsonl"
    ds.write_text(
        json.dumps({"id": "q1", "category": "reasoning", "prompt": "What is 2+2?", "expected_answer": "4"}) + "\n",
        encoding="utf-8",
    )
    return ds


def test_system_prompt_reaches_adapter_and_stored_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payloads = _stub_urlopen(monkeypatch)
    ds = _one_item_dataset(tmp_path)
    experiments_dir = tmp_path / "experiments"

    exit_code = main(
        [
            "run",
            "--dataset", str(ds),
            "--provider", "openai_compatible",
            "--model", "m1",
            "--system-prompt", "Answer briefly.",
            "--experiments-dir", str(experiments_dir),
            "--no-cache",
        ]
    )

    assert exit_code == 0
    assert payloads[0]["messages"] == [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "What is 2+2?"},
    ]
    runs = ExperimentManager(experiments_root=str(experiments_dir)).list_runs()
    assert len(runs) == 1
    assert runs[0].generation_configuration["system_prompt"] == "Answer briefly."


def test_system_prompt_overrides_profile_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payloads = _stub_urlopen(monkeypatch)
    ds = _one_item_dataset(tmp_path)
    profile = tmp_path / "profile.yaml"
    profile.write_text(
        "\n".join(
            [
                "name: system-prompt-override",
                f"dataset:\n  path: {ds}",
                "provider:\n  name: openai_compatible\n  model: m1\n  system_prompt: From profile.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    experiments_dir = tmp_path / "experiments"

    exit_code = main(
        [
            "run",
            "--config", str(profile),
            "--system-prompt", "From CLI.",
            "--experiments-dir", str(experiments_dir),
            "--no-cache",
        ]
    )

    assert exit_code == 0
    assert payloads[0]["messages"][0] == {"role": "system", "content": "From CLI."}
    runs = ExperimentManager(experiments_root=str(experiments_dir)).list_runs()
    assert len(runs) == 1
    assert runs[0].generation_configuration["system_prompt"] == "From CLI."


def test_system_prompt_refused_for_mock_provider(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    experiments_dir = tmp_path / "experiments"

    exit_code = main(
        [
            "run",
            "--dataset", str(SAMPLE),
            "--provider", "mock",
            "--model", "m",
            "--system-prompt", "Answer briefly.",
            "--experiments-dir", str(experiments_dir),
        ]
    )

    assert exit_code == 2
    assert "openai_compatible" in capsys.readouterr().err
    assert not experiments_dir.exists()
