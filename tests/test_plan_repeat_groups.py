"""Regression tests for planning from repeat-group pilots (#466)."""

from __future__ import annotations

import json
from pathlib import Path

from _v040_helpers import write_dataset
from openbench.cli import main
from openbench.experiments import ExperimentManager


def _run_group(dataset: Path, experiments: Path, model: str) -> str:
    assert main(
        [
            "run",
            "--dataset",
            str(dataset),
            "--provider",
            "mock",
            "--model",
            model,
            "--repetitions",
            "2",
            "--no-cache",
            "--prompt-cost-per-1k",
            "1",
            "--completion-cost-per-1k",
            "1",
            "--experiments-dir",
            str(experiments),
        ]
    ) == 0
    groups = sorted({record.repeat_group_id for record in ExperimentManager(experiments).list_runs()})
    return next(group for group in groups if group and any(
        record.repeat_group_id == group and record.model_name == model
        for record in ExperimentManager(experiments).list_runs()
    ))


def _set_group_fixture(experiments: Path, group_id: str, totals: tuple[float, float], *, vary: bool) -> None:
    manager = ExperimentManager(experiments)
    records = sorted(manager.list_runs(repeat_group_id=group_id), key=lambda record: record.repetition_index)
    for index, record in enumerate(records):
        evaluation = Path(record.run_dir) / "evaluation.json"
        payload = json.loads(evaluation.read_text(encoding="utf-8"))
        if vary and index == 1:
            payload["individual_results"][0]["metrics"]["exact_match"]["score"] = 0.0
        evaluation.write_text(json.dumps(payload), encoding="utf-8")
        performance = Path(record.run_dir) / "performance.json"
        perf = json.loads(performance.read_text(encoding="utf-8"))
        perf["estimated_cost"]["estimated_total_cost"] = totals[index]
        performance.write_text(json.dumps(perf), encoding="utf-8")


def test_plan_accepts_two_repeat_groups_and_uses_paired_difference_sd(tmp_path, capsys):
    dataset = write_dataset(tmp_path / "dataset.jsonl", 4)
    experiments = tmp_path / "experiments"
    group_a = _run_group(dataset, experiments, "pilot-a")
    group_b = _run_group(dataset, experiments, "pilot-b")
    _set_group_fixture(experiments, group_a, (2.0, 4.0), vary=True)
    _set_group_fixture(experiments, group_b, (6.0, 10.0), vary=False)
    capsys.readouterr()

    assert main(
        [
            "plan",
            "--pilot-runs",
            group_a,
            group_b,
            "--difference",
            "0.05",
            "--experiments-dir",
            str(experiments),
            "--format",
            "json",
        ]
    ) == 0
    out = json.loads(capsys.readouterr().out)

    assert out["pilot"]["pilot_items"] == 4
    assert out["pilot"]["pilot_repetitions"] == [2, 2]
    assert out["pilot"]["planning_method"] == "paired_difference_sd"
    assert out["pilot"]["sd_difference"] > 0
    assert "same number of repetitions" in out["assumption"]
    assert [row["cost_per_item"] for row in out["cost"]["runs"]] == [0.75, 2.0]
    for fmt in ("markdown", "csv", "html"):
        assert main(
            [
                "plan",
                "--pilot-runs",
                group_a,
                group_b,
                "--difference",
                "0.05",
                "--experiments-dir",
                str(experiments),
                "--format",
                fmt,
            ]
        ) == 0
        text = capsys.readouterr().out
        assert "paired_difference_sd" in text
        assert "2, 2" in text or "2,2" in text
        assert "same number of repetitions" in text

    first = sorted(ExperimentManager(experiments).list_runs(repeat_group_id=group_b), key=lambda record: record.repetition_index)[0]
    performance = Path(first.run_dir) / "performance.json"
    missing = json.loads(performance.read_text(encoding="utf-8"))
    missing["estimated_cost"] = None
    performance.write_text(json.dumps(missing), encoding="utf-8")
    assert main(
        [
            "plan",
            "--pilot-runs",
            group_a,
            group_b,
            "--difference",
            "0.05",
            "--experiments-dir",
            str(experiments),
            "--format",
            "json",
        ]
    ) == 0
    assert "estimated cost" in json.loads(capsys.readouterr().out)["cost"]["unknown_reason"]

    missing["estimated_cost"] = {"estimated_total_cost": 6.0, "currency": "USD"}
    performance.write_text(json.dumps(missing), encoding="utf-8")
    second = sorted(ExperimentManager(experiments).list_runs(repeat_group_id=group_b), key=lambda record: record.repetition_index)[1]
    performance = Path(second.run_dir) / "performance.json"
    different = json.loads(performance.read_text(encoding="utf-8"))
    different["estimated_cost"]["currency"] = "EUR"
    performance.write_text(json.dumps(different), encoding="utf-8")
    assert main(
        [
            "plan",
            "--pilot-runs",
            group_a,
            group_b,
            "--difference",
            "0.05",
            "--experiments-dir",
            str(experiments),
            "--format",
            "json",
        ]
    ) == 0
    assert "different currencies" in json.loads(capsys.readouterr().out)["cost"]["unknown_reason"]


def test_plan_accepts_a_repeat_group_and_single_run(tmp_path, capsys):
    dataset = write_dataset(tmp_path / "dataset.jsonl", 4)
    experiments = tmp_path / "experiments"
    group_id = _run_group(dataset, experiments, "pilot-group")
    _set_group_fixture(experiments, group_id, (2.0, 4.0), vary=True)
    assert main(
        [
            "run",
            "--dataset",
            str(dataset),
            "--provider",
            "mock",
            "--model",
            "pilot-single",
            "--no-cache",
            "--experiments-dir",
            str(experiments),
        ]
    ) == 0
    capsys.readouterr()
    single = [record.run_id for record in ExperimentManager(experiments).list_runs() if record.repeat_group_id is None][0]

    assert main(
        [
            "plan",
            "--pilot-runs",
            group_id,
            single,
            "--difference",
            "0.05",
            "--experiments-dir",
            str(experiments),
            "--format",
            "json",
        ]
    ) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pilot"]["pilot_repetitions"] == [2, 1]
    assert out["pilot"]["planning_method"] == "paired_difference_sd"


def test_plan_keeps_single_run_pilot_output_binary(tmp_path, capsys):
    dataset = write_dataset(tmp_path / "dataset.jsonl", 4)
    experiments = tmp_path / "experiments"
    assert main(
        [
            "run",
            "--dataset",
            str(dataset),
            "--provider",
            "mock",
            "--model",
            "pilot-a",
            "--no-cache",
            "--experiments-dir",
            str(experiments),
        ]
    ) == 0
    assert main(
        [
            "run",
            "--dataset",
            str(dataset),
            "--provider",
            "mock",
            "--model",
            "pilot-b",
            "--no-cache",
            "--experiments-dir",
            str(experiments),
        ]
    ) == 0
    capsys.readouterr()
    runs = [record.run_id for record in ExperimentManager(experiments).list_runs()]
    assert main(
        [
            "plan",
            "--pilot-runs",
            *runs,
            "--difference",
            "0.05",
            "--experiments-dir",
            str(experiments),
            "--format",
            "json",
        ]
    ) == 0
    out = json.loads(capsys.readouterr().out)
    assert "pilot_repetitions" not in out["pilot"]
    assert "planning_method" not in out["pilot"]
    assert {"p01", "p10", "baseline_accuracy"} <= out["pilot"].keys()
