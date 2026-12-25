"""Hub imports use the local conversion rules without contacting the Hub in tests."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openbench.cli import main
from openbench.dataset import DatasetLoader

SHA = "a1b2c3d4" * 5
REPO = "example/questions"


class _Split(list):
    config_name = "english"

    @property
    def column_names(self):
        return list(self[0])


@pytest.fixture
def hub(monkeypatch, tmp_path):
    info = SimpleNamespace(sha=SHA, card_data={"license": "cc-by-4.0"})
    lookup = Mock(return_value=info)
    load = Mock(return_value=_Split([{"question": "2+2?", "answer": 4}]))
    api = SimpleNamespace(dataset_info=lookup)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: api))
    monkeypatch.setitem(
        sys.modules, "datasets",
        SimpleNamespace(load_dataset=load, config=SimpleNamespace(HF_DATASETS_CACHE=tmp_path)),
    )
    return SimpleNamespace(lookup=lookup, info=info, load=load)


def _args(out, fmt="qa-jsonl"):
    return [
        "import-dataset", "--format", fmt, "--category", "quiz", "--output", str(out),
        "--hub-dataset", REPO, "--split", "test",
    ]


def test_pins_the_resolved_commit_and_preserves_the_original_rows(hub, tmp_path, capsys):
    hub.load.return_value = _Split([
        {"key": "q1", "q": "  Capital of Japan? ", "a": "Tokyo"},
        {"key": "q2", "q": "", "a": "Skipped"},
        {"key": "q3", "q": "2 + 2?", "a": 4},
    ])
    out = tmp_path / "out.jsonl"
    assert main([
        *_args(out), "--config", "english", "--revision", "v1",
        "--question-field", "q", "--answer-field", "a", "--id-field", "key",
        "--id-prefix", "set", "--difficulty", "easy",
    ]) == 0
    assert "item 2" in capsys.readouterr().err
    hub.lookup.assert_called_once_with(REPO, revision="v1")
    args, kwargs = hub.load.call_args
    assert args == (f"hf://datasets/{REPO}",)
    assert kwargs["revision"] == SHA
    assert kwargs["trust_remote_code"] is False
    assert kwargs["name"] == "english" and kwargs["split"] == "test"

    first, last = DatasetLoader.load(out).records
    assert first.id == "set_q1"
    assert (first.prompt, first.expected_answer) == ("Capital of Japan?", "Tokyo")
    assert (last.id, last.expected_answer) == ("set_q3", "4")
    assert last.metadata == {
        "source": REPO, "source_id": "q3", "source_index": 2, "import_format": "qa-jsonl",
        "hub_dataset": REPO, "hub_config": "english", "hub_split": "test", "hub_revision": SHA,
        "license": "cc-by-4.0", "difficulty": "easy",
    }


def test_mcq_matches_local_import_and_records_the_resolved_default_config(hub, tmp_path):
    row = {"question": "Pick red", "choices": ["blue", "red"], "answer": 1}
    hub.load.return_value = _Split([row])
    hub.info.card_data = None
    src = tmp_path / "source.jsonl"
    src.write_text(json.dumps(row) + "\n", encoding="utf-8")
    local, remote = tmp_path / "local.jsonl", tmp_path / "remote.jsonl"
    assert main([
        "import-dataset", str(src), "--format", "mcq-jsonl", "--category", "quiz",
        "--output", str(local),
    ]) == 0
    hub.lookup.assert_not_called()
    hub.load.assert_not_called()
    assert main(_args(remote, "mcq-jsonl")) == 0
    result = DatasetLoader.load(remote).records[0]
    original = DatasetLoader.load(local).records[0]
    assert result.expected_answer == original.expected_answer == "B"
    assert result.prompt == original.prompt
    assert result.id == original.id == "quiz_00001"
    assert result.metadata["hub_config"] == "english"
    assert "source_file" not in result.metadata and "license" not in result.metadata
    assert "hub_dataset" not in original.metadata and original.metadata["source_file"] == src.name


def test_explicit_source_and_licence_keep_the_card_licences(hub, tmp_path):
    hub.info.card_data = {"license": ["mit", "apache-2.0"]}
    out = tmp_path / "out.jsonl"
    assert main([*_args(out), "--source", "Our copy", "--license", "Custom"]) == 0
    meta = DatasetLoader.load(out).records[0].metadata
    assert meta["source"] == "Our copy" and meta["license"] == "Custom"
    assert meta["hub_dataset"] == REPO and meta["hub_license"] == ["mit", "apache-2.0"]


def test_hub_lettered_choices_allow_a_null_in_an_unrelated_column(hub, tmp_path):
    hub.load.return_value = _Split([
        {"question": "Pick two", "A": "one", "B": "two", "answer": "B", "note": None}
    ])
    out = tmp_path / "out.jsonl"
    assert main(_args(out, "mcq-csv")) == 0
    assert DatasetLoader.load(out).records[0].expected_answer == "B"


def test_preserves_multiple_licences_for_a_dataset_card(hub, tmp_path):
    hub.info.card_data = {"license": ["mit", "apache-2.0"]}
    out = tmp_path / "out.jsonl"
    assert main(_args(out)) == 0
    meta = DatasetLoader.load(out).records[0].metadata
    assert meta["hub_license"] == ["mit", "apache-2.0"]
    assert meta["license"] == "mit, apache-2.0"


def test_missing_extra_explains_install_and_local_import_works(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "datasets", None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    out = tmp_path / "out.jsonl"
    assert main(_args(out)) == 1
    assert "openbench-ai[hub]" in capsys.readouterr().err
    assert not out.exists()
    src = tmp_path / "in.csv"
    src.write_text("question,answer\n2+2?,4\n", encoding="utf-8")
    assert main([
        "import-dataset", str(src), "--format", "qa-csv", "--category", "math",
        "--output", str(out),
    ]) == 0
    assert DatasetLoader.load(out).records[0].expected_answer == "4"


def test_bad_split_preserves_existing_output_even_with_overwrite(hub, tmp_path, capsys):
    hub.load.side_effect = ValueError("Unknown split 'test'")
    out = tmp_path / "saved.jsonl"
    out.write_text("original", encoding="utf-8")
    assert main(_args(out)) == 2
    hub.lookup.assert_not_called()
    assert main([*_args(out), "--overwrite"]) == 1
    assert "split 'test'" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "original"


@pytest.mark.parametrize("option", ["--question-field", "--answer-field", "--id-field"])
def test_unknown_hub_column_fails_before_writing(hub, tmp_path, capsys, option):
    out = tmp_path / "out.jsonl"
    assert main([*_args(out), option, "absent"]) == 1
    assert "absent" in capsys.readouterr().err
    assert not out.exists()


def test_no_commit_never_falls_back_to_a_moving_branch(hub, tmp_path, capsys):
    hub.info.sha = None
    out = tmp_path / "out.jsonl"
    assert main(_args(out)) == 1
    assert "commit" in capsys.readouterr().err
    hub.load.assert_not_called()
    assert not out.exists()


def test_bad_revision_stops_before_loading_rows(hub, tmp_path, capsys):
    hub.lookup.side_effect = OSError("unavailable")
    out = tmp_path / "out.jsonl"
    assert main([*_args(out), "--revision", "unknown"]) == 1
    assert "unknown" in capsys.readouterr().err
    hub.load.assert_not_called()
    assert not out.exists()


def test_requires_one_source_and_an_explicit_hub_split(hub, tmp_path):
    out = tmp_path / "out.jsonl"
    args = _args(out)
    with pytest.raises(SystemExit) as error:
        main([*args, "local.json"])
    assert error.value.code == 2
    assert main(args[:-2]) == 2
    assert main([*args[:-4], "local.json", "--revision", "main"]) == 2
    hub.lookup.assert_not_called()
    assert not out.exists()
