"""Round-trip and validation of the metadata used for clustered comparisons."""

import json
from pathlib import Path

import pytest

from openbench import (
    Dataset,
    DatasetRecord,
    EvaluationConfig,
    EvaluationResult,
    Evaluator,
    ExperimentManager,
    ModelResponseSet,
    ResponseItem,
)
from openbench.exceptions import ConfigurationError
from openbench.experiments import evaluation_config_from_record
from openbench.itemscores import cluster_ids_for_items, validate_cluster_by


def _evaluation(*, save_item_metadata=True):
    records = [
        DatasetRecord(id=rid, category="qa", prompt="Question", expected_answer="yes",
                      metadata={"cluster_id": document, "group": {"document": document}, "api_key": "private-value"})
        for rid, document in (("a", 1), ("b", "1"))
    ]
    config = EvaluationConfig(metric_names=["exact_match"], save_item_metadata=save_item_metadata)
    return Evaluator(config=config).evaluate(
        Dataset(name="pilot", records=records, source_path="pilot.jsonl"),
        ModelResponseSet(model_name="test", model_version="1", responses=[ResponseItem("a", "yes")]),
    )


def test_cluster_metadata_round_trip_includes_missing_responses():
    result = _evaluation()
    serialized = json.dumps(result.to_dict())
    assert "private-value" not in serialized
    restored = EvaluationResult.from_dict(json.loads(serialized))
    assert restored.config["save_item_metadata"] is True
    assert [item.status for item in restored.individual_results] == ["evaluated", "missing"]
    assert cluster_ids_for_items([result, restored], ["b", "a"], "metadata.group.document") == {
        "a": 1, "b": "1",
    }
    with pytest.raises(ConfigurationError, match=r"a.*redacted.*metadata.api_key"):
        cluster_ids_for_items([restored], ["a"], "metadata.api_key")


def test_default_evaluation_saves_only_declared_cluster_id():
    result = _evaluation(save_item_metadata=False)
    assert "save_item_metadata" not in result.config
    rows = result.to_dict()["individual_results"]
    assert [item["metadata"] for item in rows] == [{"cluster_id": 1}, {"cluster_id": "1"}]


def test_resume_restores_metadata_capture_only_for_runs_that_requested_it():
    manager = ExperimentManager(Path(__file__).parent / "data" / "v031_run_fixture")
    record = manager.load_run_record("run_v031fixturea")
    assert not evaluation_config_from_record(record).save_item_metadata
    record.metric_configuration = EvaluationConfig(save_item_metadata=True).to_dict()
    assert evaluation_config_from_record(record).save_item_metadata


def test_cluster_metadata_legacy_selection_and_conflicts():
    result = _evaluation()
    payload = result.to_dict()
    del payload["individual_results"][0]["metadata"]
    legacy = EvaluationResult.from_dict(payload)
    path = "metadata.group.document"
    assert cluster_ids_for_items([legacy], ["a", "b"], path) == {"a": None, "b": "1"}
    for sources in ([result, legacy], [legacy, result]):
        with pytest.raises(ConfigurationError, match=r"a.*conflicting.*metadata.group.document.*missing"):
            cluster_ids_for_items(sources, ["a"], path)
    # An absent row has no label to compare; alignment is handled by the caller.
    legacy.individual_results.pop(0)
    assert cluster_ids_for_items([result, legacy], ["a"], path) == {"a": 1}
    legacy.individual_results[0].metadata["group"]["document"] = 1
    with pytest.raises(ConfigurationError, match=r"b.*conflicting.*metadata.group.document"):
        cluster_ids_for_items([result, legacy], ["b"], path)


@pytest.mark.parametrize("group", [None, {}, {"document": None}, {"document": "  "}])
def test_unknown_cluster_id_survives_duplicate_observations(group):
    result = _evaluation()
    result.individual_results[0].metadata["group"] = group
    missing = _evaluation()
    missing.individual_results[0].metadata = {}
    assert cluster_ids_for_items([result, missing], ["a"], "metadata.group.document") == {"a": None}


def test_malformed_intermediate_field_is_not_a_missing_cluster_id():
    result = _evaluation()
    result.individual_results[0].metadata["group"] = []
    with pytest.raises(ConfigurationError, match=r"a.*object.*metadata.group.document"):
        cluster_ids_for_items([result], ["a"], "metadata.group.document")


@pytest.mark.parametrize("value", [False, 0.5, [], {}])
def test_invalid_cluster_id_reports_item_and_path(value):
    result = _evaluation()
    result.individual_results[0].metadata["group"]["document"] = value
    with pytest.raises(ConfigurationError, match=r"a.*non-empty string or integer.*metadata.group.document"):
        cluster_ids_for_items([result], ["a"], "metadata.group.document")


@pytest.mark.parametrize("path", [True, "category", "metadata", "metadata.", "metadata..id"])
def test_cluster_by_requires_metadata_path(path):
    with pytest.raises(ConfigurationError, match="metadata.cluster_id"):
        validate_cluster_by(path)
