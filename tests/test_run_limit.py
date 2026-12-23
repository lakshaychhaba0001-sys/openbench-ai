"""Tests for `openbench run --limit N` and `Dataset.head` (#275)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from openbench.adapters import MockModelProvider
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.experiments import ExperimentManager

PRICES = ["--prompt-cost-per-1k", "1", "--completion-cost-per-1k", "1", "--max-tokens", "100"]


@pytest.fixture
def dataset_path(tmp_path: Path) -> Path:
    """20 items, q01 to q20: odd numbers are easy math, even numbers are hard logic."""
    rows = [
        {
            "id": f"q{n:02d}",
            "category": "math" if n % 2 else "logic",
            "prompt": f"Question number {n}",
            "expected_answer": f"answer {n}",
            "metadata": {
                "difficulty": "easy" if n % 2 else "hard",
                "language": "en" if n <= 10 else "de",
                "tags": ["third"] if n % 3 == 0 else ["other"],
            },
        }
        for n in range(1, 21)
    ]
    path = tmp_path / "twenty.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _args(tmp_path: Path, dataset_path: Path, *extra: str) -> list[str]:
    return [
        "run", "--dataset", str(dataset_path), "--provider", "mock", "--model", "demo",
        "--cache-dir", str(tmp_path / "cache"), "--experiments-dir", str(tmp_path / "runs"), *extra,
    ]


def _profile(tmp_path: Path, **sections: Any) -> str:
    pytest.importorskip("yaml")
    path = tmp_path / "profile.yaml"
    # JSON is valid YAML, and it keeps Windows paths readable.
    path.write_text(json.dumps({"name": "limited", **sections}), encoding="utf-8")
    return str(path)


def _run_configs(tmp_path: Path) -> list[dict[str, Any]]:
    paths = sorted((tmp_path / "runs").glob("run_*/config.json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def _evaluation(tmp_path: Path) -> dict[str, Any]:
    (path,) = (tmp_path / "runs").glob("run_*/evaluation.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluated_ids(tmp_path: Path) -> list[str]:
    return [item["id"] for item in _evaluation(tmp_path)["individual_results"]]


def _assert_dry_run_counts(args: list[str], capsys, items: int) -> None:
    capsys.readouterr()
    assert main([*args, "--dry-run"]) == 0
    assert f"\nItems: {items}\n" in capsys.readouterr().out


def test_limit_runs_the_first_items_in_dataset_order(tmp_path: Path, dataset_path: Path, capsys) -> None:
    args = _args(tmp_path, dataset_path, "--limit", "5")

    assert main(args) == 0

    (config,) = _run_configs(tmp_path)
    assert (config["total_items"], config["completed_items"]) == (5, 5)
    assert _evaluated_ids(tmp_path) == ["q01", "q02", "q03", "q04", "q05"]
    assert "filters" not in config["metric_configuration"]
    _assert_dry_run_counts(args, capsys, 5)


@pytest.mark.parametrize("limit", ["20", "21", "1000"])
def test_limit_of_the_dataset_size_or_more_runs_everything(
    tmp_path: Path, dataset_path: Path, capsys, limit: str
) -> None:
    args = _args(tmp_path, dataset_path, "--limit", limit)

    assert main(args) == 0

    assert _evaluated_ids(tmp_path) == [f"q{n:02d}" for n in range(1, 21)]
    _assert_dry_run_counts(args, capsys, 20)


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("value", ["0", "-1", "2.5", "five", ""])
def test_invalid_limit_exits_2_before_any_request(
    tmp_path: Path, dataset_path: Path, capsys, monkeypatch, value: str, dry_run: bool
) -> None:
    def unexpected_call(*_args, **_kwargs):
        raise AssertionError("an invalid limit must not reach the model")

    monkeypatch.setattr(MockModelProvider, "generate_one", unexpected_call)
    args = _args(tmp_path, dataset_path, f"--limit={value}")

    with pytest.raises(SystemExit) as exc:
        main([*args, "--dry-run"] if dry_run else args)

    assert exc.value.code == 2
    assert "--limit" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    ("sections", "expected"),
    [
        ({"dataset": {"category": "logic"}}, ["q02", "q04", "q06"]),
        ({"options": {"difficulty": "hard"}}, ["q02", "q04", "q06"]),
        ({"dataset": {"tags": ["third"]}}, ["q03", "q06", "q09"]),
        ({"dataset": {"language": "de"}}, ["q11", "q12", "q13"]),
        ({"dataset": {"category": "math", "tags": ["third"], "language": "de"}}, ["q15"]),
    ],
)
def test_limit_applies_after_the_profile_filters(
    tmp_path: Path, dataset_path: Path, capsys, sections: dict[str, Any], expected: list[str]
) -> None:
    args = _args(tmp_path, dataset_path, "--config", _profile(tmp_path, **sections), "--limit", "3")

    assert main(args) == 0

    assert _evaluated_ids(tmp_path) == expected
    _assert_dry_run_counts(args, capsys, len(expected))


@pytest.mark.parametrize("source", ["ids_file", "selected_ids"])
def test_limit_with_an_id_list_does_not_call_the_other_ids_unknown(
    tmp_path: Path, dataset_path: Path, capsys, source: str
) -> None:
    """The listed IDs past the limit are in the dataset, so strict_unknown_ids must accept them."""
    listed = ["q18", "q12", "q08", "q04", "q03"]
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("\n".join(listed) + "\n", encoding="utf-8")
    id_list = {"ids_file": str(ids_file)} if source == "ids_file" else {"selected_ids": listed}
    profile = _profile(tmp_path, options={"strict_unknown_ids": True, **id_list})
    args = _args(tmp_path, dataset_path, "--config", profile, "--limit", "2")

    assert main(args) == 0

    assert _evaluated_ids(tmp_path) == ["q03", "q04"]
    assert not [w for w in _evaluation(tmp_path)["warnings"] if "unknown" in w]
    (config,) = _run_configs(tmp_path)
    assert config["metric_configuration"]["filters"]["selected_ids"] == ["q03", "q04"]
    _assert_dry_run_counts(args, capsys, 2)


def test_limit_applies_after_an_id_list_and_a_category(tmp_path: Path, dataset_path: Path, capsys) -> None:
    profile = _profile(
        tmp_path,
        dataset={"category": "logic", "selected_ids": ["q03", "q04", "q05", "q06", "q08"]},
        options={"strict_unknown_ids": True},
    )
    args = _args(tmp_path, dataset_path, "--config", profile, "--limit", "2")

    assert main(args) == 0

    assert _evaluated_ids(tmp_path) == ["q04", "q06"]
    _assert_dry_run_counts(args, capsys, 2)


def test_an_id_that_is_not_in_the_dataset_is_still_reported(
    tmp_path: Path, dataset_path: Path, capsys
) -> None:
    ids = {"selected_ids": ["q01", "q02", "q03", "typo"]}
    lenient = _args(tmp_path, dataset_path, "--config", _profile(tmp_path, dataset=ids), "--limit", "2")

    assert main(lenient) == 0

    assert _evaluated_ids(tmp_path) == ["q01", "q02"]
    (warning,) = [w for w in _evaluation(tmp_path)["warnings"] if "unknown" in w]
    assert "typo" in warning
    assert "q03" not in warning

    strict_profile = _profile(tmp_path, dataset=ids, options={"strict_unknown_ids": True})
    capsys.readouterr()
    strict = _args(tmp_path, dataset_path, "--config", strict_profile, "--limit", "2")
    assert main(strict) != 0
    assert "typo" in capsys.readouterr().err
    assert len(_run_configs(tmp_path)) == 1


def test_every_repetition_uses_the_same_items(tmp_path: Path, dataset_path: Path, capsys) -> None:
    args = _args(tmp_path, dataset_path, "--limit", "4", "--repetitions", "3")

    assert main(args) == 0

    configs = _run_configs(tmp_path)
    assert len(configs) == 3
    for config in configs:
        assert config["lineage"]["selected_record_ids"] == ["q01", "q02", "q03", "q04"]
    capsys.readouterr()
    assert main([*args, "--dry-run"]) == 0
    assert "Total requests: 12" in capsys.readouterr().out


def test_cost_ceiling_counts_only_the_limited_items(tmp_path: Path, dataset_path: Path, capsys) -> None:
    """Completions alone cost 0.1 per item here, so 20 items break a limit of 1.0 and 5 don't."""
    args = _args(tmp_path, dataset_path, *PRICES, "--max-cost", "1.0")

    assert main(args) == 2
    assert not (tmp_path / "runs").exists()
    assert main([*args, "--limit", "5", "--dry-run"]) == 0
    assert "would pass" in capsys.readouterr().out
    assert main([*args, "--limit", "5"]) == 0
    assert len(_evaluated_ids(tmp_path)) == 5


@pytest.mark.parametrize("with_id_list", [False, True])
def test_resume_keeps_the_limited_items(
    tmp_path: Path, dataset_path: Path, monkeypatch, with_id_list: bool
) -> None:
    extra = ["--limit", "3"]
    expected = ["q01", "q02", "q03"]
    if with_id_list:
        ids = ["q02", "q04", "q06", "q08"]
        extra += ["--config", _profile(tmp_path, dataset={"selected_ids": ids})]
        expected = ["q02", "q04", "q06"]
    generate_one = MockModelProvider.generate_one

    def fail_on_the_second(self, record):
        if record.id == expected[1]:
            raise RuntimeError("simulated failure")
        return generate_one(self, record)

    with monkeypatch.context() as patch:
        patch.setattr(MockModelProvider, "generate_one", fail_on_the_second)
        assert main(_args(tmp_path, dataset_path, *extra)) == 1
    (config,) = _run_configs(tmp_path)
    assert (config["total_items"], config["completed_items"]) == (3, 2)

    ExperimentManager(tmp_path / "runs").resume_run(config["run_id"], provider=MockModelProvider("demo"))

    (config,) = _run_configs(tmp_path)
    assert (config["total_items"], config["completed_items"]) == (3, 3)
    assert _evaluated_ids(tmp_path) == expected


def test_a_run_without_limit_is_unchanged(tmp_path: Path, dataset_path: Path) -> None:
    """The configured ID list is recorded as it was given, not as the selected items."""
    profile = _profile(tmp_path, dataset={"selected_ids": ["q05", "q01"]})

    assert main(_args(tmp_path, dataset_path, "--config", profile)) == 0

    (config,) = _run_configs(tmp_path)
    assert config["metric_configuration"]["filters"]["selected_ids"] == ["q05", "q01"]
    assert _evaluated_ids(tmp_path) == ["q01", "q05"]


def test_head_returns_a_new_dataset_in_order(dataset_path: Path) -> None:
    dataset = DatasetLoader.load(dataset_path)

    first = dataset.head(2)

    assert [record.id for record in first] == ["q01", "q02"]
    assert (first.name, first.source_path, first.version) == (
        dataset.name, dataset.source_path, dataset.version,
    )
    assert len(dataset) == 20
    everything = dataset.head(99)
    assert everything.checksum == dataset.checksum
    assert everything.records is not dataset.records


@pytest.mark.parametrize("n", [0, -3, 2.0, "2", True, None])
def test_head_rejects_anything_but_a_positive_integer(dataset_path: Path, n: Any) -> None:
    with pytest.raises(ValueError, match="integer >= 1"):
        DatasetLoader.load(dataset_path).head(n)
