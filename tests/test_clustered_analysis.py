"""Clustered paired inference through the stored-evaluation and CLI entry points."""

import csv
import io
import json
from pathlib import Path

import pytest

from _v040_helpers import correct_answers, evaluate, write_dataset
from openbench import (
    DatasetLoader,
    EvaluationConfig,
    ExecutionConfig,
    ExperimentManager,
    MockModelProvider,
)
from openbench.cli import main

CLUSTER_BY = ["--cluster-by", "metadata.cluster_id"]


@pytest.fixture
def grouped_dataset(tmp_path):
    dataset = write_dataset(tmp_path / "dataset.jsonl", 7)
    records = [json.loads(line) for line in dataset.read_text().splitlines()]
    # Three observed groups with sums +3, -2, +1. The last item is missing in A
    # and contributes only to the failure-rate analysis under complete-case scoring.
    for record, group in zip(records, ["one", "one", "one", "two", "two", "three", "four"], strict=True):
        record["metadata"]["cluster_id"] = group
        record["metadata"]["passage_info"] = {"collection": "book-a" if group in ("one", "two") else "book-b"}
    dataset.write_text("".join(json.dumps(record) + "\n" for record in records))
    return dataset


@pytest.fixture
def files(tmp_path, grouped_dataset):
    a = evaluate(grouped_dataset, correct_answers(7, wrong=(1, 2, 3, 6), missing=(7,)), "a", tmp_path / "a.json")
    b = evaluate(grouped_dataset, correct_answers(7, wrong=(4, 5)), "b", tmp_path / "b.json", shuffle=True)
    return [str(a), str(b)]


def analyze(files, capsys, *options):
    args = ["analyze", "--results", *files, "--seed", "31", "--resamples", "100", *options]
    assert main(args) == 0
    return capsys.readouterr().out


def update_cluster_ids(path, updates):
    """Change or remove selected grouping labels in a saved evaluation."""
    path = Path(path)
    payload = json.loads(path.read_text())
    for item in payload["individual_results"]:
        if item["id"] in updates:
            label = updates[item["id"]]
            if label is None:
                item["metadata"].pop("cluster_id")
            else:
                item["metadata"]["cluster_id"] = label
    path.write_text(json.dumps(payload))


@pytest.fixture
def partially_labelled(files):
    # Some real labels resemble item IDs and identifiers that a fallback might generate.
    for path in files:
        update_cluster_ids(path, {"item_001": None, "item_002": None, "item_003": "item_001",
                                  "item_004": "singleton:item_002", "item_005": "singleton:item_002",
                                  "item_006": "__singleton__:item_001", "item_007": None})
    return files


def test_clustered_comparison_uses_the_paired_groups(files, capsys):
    report = json.loads(analyze(files, capsys, *CLUSTER_BY))
    assert report["provider_calls"] == 0
    assert report["parameters"]["cluster_by"] == "metadata.cluster_id"
    assert {row["metric"]["name"] for row in report["comparisons"]} == {"exact_match", "keyword_coverage"}
    for row in report["comparisons"]:
        assert (row["sample_count"], row["cluster_count"]) == (6, 3)
        assert row["missing_cluster_id_count"] == 0
        assert row["point_estimate"] == pytest.approx(2 / 6)
        assert row["test"]["test"] == "cluster_sign_flip"
        # Six of the eight group sign assignments have an absolute sum of at least two.
        assert row["p_value"] == 0.75
        assert row["confidence_interval"]["method"] == "cluster_percentile_bootstrap"
        assert all(ci["method"] == "cluster_percentile_bootstrap" for ci in row["arm_confidence_intervals"].values())
        assert "few_clusters" in {warning["code"] for warning in row["warnings"]}
        odd = row["breakdowns"]["by_category"]["alpha"]
        assert (odd["sample_count"], odd["cluster_count"]) == (3, 2)
        assert odd["confidence_interval"]["method"] == "cluster_percentile_bootstrap"
        assert odd["p_value"] is None and odd["descriptive_only"]
    failure = report["failure_rate_comparisons"][0]
    assert (failure["sample_count"], failure["cluster_count"]) == (7, 4)
    assert failure["test"]["test"] == "cluster_sign_flip"
    assert failure["confidence_interval"]["method"] == "cluster_percentile_bootstrap"

    plain = json.loads(analyze(files, capsys, "--metrics", "exact_match"))
    assert "cluster_by" not in plain["parameters"]
    assert "cluster_count" not in plain["comparisons"][0]
    assert plain["comparisons"][0]["test"]["test"] == "mcnemar_exact"
    assert plain["comparisons"][0]["p_value"] == 0.6875


def test_reordered_evaluations_give_the_same_clustered_inference(files, capsys):
    options = [*CLUSTER_BY, "--metrics", "exact_match"]
    first = json.loads(analyze(files, capsys, *options))
    for filename in files:
        path = Path(filename)
        payload = json.loads(path.read_text())
        payload["individual_results"].reverse()
        path.write_text(json.dumps(payload))
    second = json.loads(analyze(files[::-1], capsys, *options))
    assert first["comparisons"] == second["comparisons"]
    assert first["failure_rate_comparisons"] == second["failure_rate_comparisons"]


def test_filtered_to_one_cluster_reports_only_observed_difference(files, capsys, tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("item_001\nitem_002\n")
    report = json.loads(analyze(files, capsys, *CLUSTER_BY, "--ids-file", str(ids)))
    row = report["comparisons"][0]
    assert (row["sample_count"], row["cluster_count"]) == (2, 1)
    assert row["point_estimate"] == 1.0
    assert row["p_value"] is None
    ci = row["confidence_interval"]
    assert ci["lower"] is ci["upper"] is None
    assert ci["unavailable_reason"] == "insufficient_clusters"


@pytest.mark.parametrize(("count", "expect_warning"), [(19, True), (20, False)])
def test_small_cluster_warning_threshold(tmp_path, capsys, count, expect_warning):
    dataset = write_dataset(tmp_path / "dataset.jsonl", count)
    records = [json.loads(line) for line in dataset.read_text().splitlines()]
    for record in records:
        record["metadata"]["cluster_id"] = record["id"]
    dataset.write_text("".join(json.dumps(record) + "\n" for record in records))
    files = [
        str(evaluate(dataset, correct_answers(count), model, tmp_path / f"{model}.json"))
        for model in ("a", "b")
    ]
    report = json.loads(analyze(files, capsys, *CLUSTER_BY, "--metrics", "exact_match"))
    row = report["comparisons"][0]
    assert row["cluster_count"] == count
    assert any(w["code"] == "few_clusters" for w in row["warnings"]) == expect_warning


@pytest.mark.parametrize("fmt", ["csv", "markdown", "html"])
def test_cluster_reporting_formats(partially_labelled, capsys, fmt):
    data = analyze(partially_labelled, capsys, *CLUSTER_BY, "--format", fmt, "--metrics", "exact_match")
    if fmt == "csv":
        (row,) = csv.DictReader(io.StringIO(data))
        assert (row["cluster_by"], row["cluster_count"], row["missing_cluster_id_count"]) == ("metadata.cluster_id", "5", "2")
        assert row["ci_method"] == "cluster_percentile_bootstrap"
    else:
        assert "metadata.cluster_id" in data and "Clusters: 5" in data
        assert "Missing cluster IDs: 2" in data
    assert "few_clusters" in data and "missing_cluster_ids" in data


@pytest.mark.parametrize("fmt", ["markdown", "html"])
def test_cluster_columns_in_breakdown_tables(partially_labelled, capsys, fmt):
    data = analyze(partially_labelled, capsys, *CLUSTER_BY, "--format", fmt, "--metrics", "exact_match")
    if fmt == "html":
        tables = data.split("<h4>By category")[1].split("<h4>By difficulty")
        assert all("<th>Clusters</th><th>Missing cluster IDs</th><th>Warnings</th>" in t for t in tables)
    else:
        assert data.count("| Clusters | Missing cluster IDs | Warnings |") >= 3


@pytest.mark.parametrize("missing_policy", ["complete_case", "missing_as_failure"])
def test_missing_labels_become_distinct_singletons(partially_labelled, capsys, missing_policy):
    report = json.loads(analyze(partially_labelled, capsys, *CLUSTER_BY, "--metrics", "exact_match",
                                "--missing-policy", missing_policy))
    row = report["comparisons"][0]
    failure = report["failure_rate_comparisons"][0]
    counts = (6, 5, 2) if missing_policy == "complete_case" else (7, 6, 3)
    for section, expected in ((row, counts), (failure, (7, 6, 3))):
        assert (section["sample_count"], section["cluster_count"], section["missing_cluster_id_count"]) == expected
        assert section["test"]["test"] == "cluster_sign_flip"
        assert "missing_cluster_ids" in {w["code"] for w in section["warnings"]}


def test_all_missing_labels_match_itemwise_inference(files, capsys):
    # An older file with no item metadata must remain usable with either analysis.
    for path in map(Path, files):
        payload = json.loads(path.read_text())
        for item in payload["individual_results"]:
            item.pop("metadata")
        path.write_text(json.dumps(payload))
    plain = json.loads(analyze(files, capsys, "--metrics", "exact_match"))
    clustered = json.loads(analyze(files, capsys, "--metrics", "exact_match", *CLUSTER_BY))
    for name in ("comparisons", "failure_rate_comparisons"):
        row, reference = clustered[name][0], plain[name][0]
        assert row["missing_cluster_id_count"] == row["cluster_count"] == row["sample_count"]
        warning = next(w["message"].lower() for w in row["warnings"] if w["code"] == "missing_cluster_ids")
        assert "equivalent" in warning and "unclustered" in warning
        assert row["test"]["test"] == "cluster_sign_flip"
        assert row["p_value"] == reference["p_value"]
        for bound in ("lower", "upper"):
            assert row["confidence_interval"][bound] == reference["confidence_interval"][bound]


@pytest.mark.parametrize("bad_id", [None, True, "disagrees-with-other-arm"])
def test_invalid_or_inconsistent_cluster_metadata(files, capsys, bad_id):
    update_cluster_ids(files[1], {"item_001": bad_id})
    assert main(["analyze", "--results", *files, *CLUSTER_BY]) != 0
    captured = capsys.readouterr()
    assert "item_001" in captured.err and "metadata.cluster_id" in captured.err
    plain = json.loads(analyze(files, capsys, "--metrics", "exact_match"))
    assert plain["comparisons"][0]["test"]["test"] == "mcnemar_exact"


def test_stored_repeat_group_and_run_compare_item_means_by_cluster(grouped_dataset, tmp_path, capsys):
    data = DatasetLoader.load(grouped_dataset)
    root = tmp_path / "experiments"
    manager = ExperimentManager(root)
    opts = {"evaluation_config": EvaluationConfig(metric_names=["exact_match"]),
            "execution_config": ExecutionConfig(use_cache=False)}
    a = MockModelProvider(model_name="A", response_map={"item_001": "wrong", "item_002": "wrong"})
    group = manager.execute_repeated(data, a, 2, **opts)
    b, _, _ = manager.execute_and_record(data, MockModelProvider(model_name="B"), **opts)
    args = ["analyze", *CLUSTER_BY, "--experiments-dir", str(root), "--resamples", "100", "--runs"]
    assert main([*args, group.repeat_group_id, b.run_id, "--baseline", group.repeat_group_id]) == 0
    report = json.loads(capsys.readouterr().out)
    row = report["comparisons"][0]
    assert (row["sample_count"], row["cluster_count"]) == (7, 4)
    assert row["point_estimate"] == pytest.approx(2 / 7)
    assert row["p_value"] == 1.0  # both differences come from a single group
    assert report["provider_calls"] == 0
    assert not report["variability"]

    for record in [*group.records, b]:
        update_cluster_ids(Path(record.run_dir) / "evaluation.json", {"item_001": None})
    assert main([*args, group.repeat_group_id, b.run_id, "--baseline", group.repeat_group_id]) == 0
    report = json.loads(capsys.readouterr().out)
    row = report["comparisons"][0]
    assert (row["sample_count"], row["cluster_count"], row["missing_cluster_id_count"]) == (7, 5, 1)
    assert row["p_value"] == 0.5  # two nonzero groups now have independent signs
    assert main([*args, group.repeat_group_id]) != 0
    assert "--cluster-by" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--stratum-tests"], ["--stratified-bootstrap"], ["--equivalence-margin", "0.05"]])
def test_clustered_analysis_rejects_unsupported_itemwise_methods(files, capsys, extra):
    assert main(["analyze", "--results", *files, *CLUSTER_BY, *extra]) != 0
    error = capsys.readouterr().err
    assert "--cluster-by" in error and extra[0] in error


def test_evaluate_and_run_preserve_custom_metadata_for_analysis(grouped_dataset, tmp_path, capsys):
    responses = tmp_path / "responses.json"
    answers = correct_answers(7, wrong=(1, 2))
    responses.write_text(json.dumps({
        "model_name": "a", "model_version": "1",
        "responses": [{"id": item, "response": answer} for item, answer in answers.items()],
    }))
    options = ["--dataset", str(grouped_dataset), "--save-item-metadata", "--metrics", "exact_match"]
    baseline = tmp_path / "a.json"
    reports = tmp_path / "reports"
    assert main(["evaluate", *options, "--responses", str(responses), "--output", str(baseline)]) == 0
    assert main(["run", *options, "--provider", "mock", "--model", "b", "--no-cache",
                 "--experiments-dir", str(tmp_path / "experiments"), "--output", str(reports)]) == 0
    capsys.readouterr()
    paths = [str(baseline), str(reports / "b.json")]
    out = json.loads(analyze(paths, capsys, "--cluster-by", "metadata.passage_info.collection"))
    assert out["parameters"]["cluster_by"] == "metadata.passage_info.collection"
    row = out["comparisons"][0]
    assert (row["sample_count"], row["cluster_count"]) == (7, 2)
    assert row["point_estimate"] == pytest.approx(2 / 7)
