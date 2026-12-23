"""Metrics that read their own metadata field keep scoring records with an empty expected answer.

Such records can't come from a JSONL file, but they can be built in Python or by a dataset plugin.
Nothing here uses a name added in v0.6.0, so that the same file can be run on an older version.
"""

from __future__ import annotations

import pytest

from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import EvaluationConfig, Evaluator, ModelResponseSet, ResponseItem

ELEMENTS = {"expected_elements": ["red", "green"]}
SCHEMA = {"type": "object", "required": ["city"]}

CASES = [
    ("exact_match", {"accepted_answers": ["CO2", "carbon dioxide"]}, "co2", "oxygen", 0.0),
    ("keyword_coverage", {"keywords": ["refund", "5 days"]}, "A refund in 5 days.", "A refund.", 0.5),
    ("regex_match", {"answer_pattern": r"\b\d{4}\b"}, "It was 1998.", "It was long ago.", 0.0),
    ("precision", ELEMENTS, "green, red", "red, blue, pink, grey", 0.25),
    ("recall", ELEMENTS, "green, red", "red, blue, pink, grey", 0.5),
    ("f1", ELEMENTS, "green, red", "red, blue, pink, grey", 1 / 3),
    ("structured_output", {"required_keys": ["city", "zip"]}, '{"city": "Oslo", "zip": 1}', '{"city": "Oslo"}', 0.5),
    ("structured_output", {"field_types": {"age": "int"}}, '{"age": 4}', '{"age": "four"}', 0.0),
    ("structured_output", {"expected_schema": SCHEMA}, '{"city": "Oslo"}', "not JSON", 0.0),
]


@pytest.mark.parametrize(("metric", "metadata", "good", "bad", "bad_score"), CASES)
@pytest.mark.parametrize("answer", ["", "  "])
def test_scores_from_the_metrics_own_field(metric, metadata, good, bad, bad_score, answer) -> None:
    records = [DatasetRecord(rid, "c", f"Question {rid}?", answer, dict(metadata)) for rid in ("good", "bad")]
    responses = ModelResponseSet("m", "1", [ResponseItem("good", good), ResponseItem("bad", bad)])
    result = Evaluator(config=EvaluationConfig(metric_names=[metric])).evaluate(
        Dataset("by_hand", records, "memory://by_hand"), responses
    )
    scores = {item.id: item.metrics[metric].score for item in result.individual_results}
    assert scores == {"good": 1.0, "bad": pytest.approx(bad_score)}
