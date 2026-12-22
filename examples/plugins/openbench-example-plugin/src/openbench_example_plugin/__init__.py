"""Three small OpenBench extension points for an offline addition demo."""

import re

from openbench.adapters.base import BaseModelAdapter
from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import ResponseItem
from openbench.metrics.base import BaseMetric, MetricResult

_ADDITION = re.compile(r"([+-]?[0-9]+)\s*\+\s*([+-]?[0-9]+)")


class ExampleAnswerMatch(BaseMetric):
    """Compare the generated answer with the dataset's reference answer."""

    name = "example_answer_match"
    description = "Exact answer match, ignoring leading and trailing whitespace."
    limitation_note = "Intended for short answers, not semantic equivalence."
    score_kind = "binary"

    def compute_item(self, record: DatasetRecord, response_text: str) -> MetricResult:
        passed = response_text.strip() == record.expected_answer.strip()
        return MetricResult(metric_name=self.name, score=float(passed), passed=passed)


class ExampleAdditionProvider(BaseModelAdapter):
    """Compute an answer from the prompt without using the reference answer."""

    provider_name = "example_addition"
    description = "Offline, rule-based integer addition for the example dataset."
    is_mock = True

    def generate_one(self, record: DatasetRecord) -> ResponseItem:
        match = _ADDITION.fullmatch(record.prompt.strip())
        if match is None:
            raise ValueError("example_addition expects two integers separated by '+'")
        left, right = map(int, match.groups())
        return ResponseItem(id=record.id, response=str(left + right))


def load_addition_tasks(argument: str) -> Dataset:
    """Return two fixed records; this dataset does not take an argument."""
    if argument:
        raise ValueError("example_addition_tasks does not accept a dataset argument")
    return Dataset(
        name="example_addition_tasks",
        version="1.0",
        source_path="plugin:example_addition_tasks",
        records=[
            DatasetRecord(
                id="addition-1", category="arithmetic", prompt="2 + 3", expected_answer="5"
            ),
            DatasetRecord(
                id="addition-2", category="arithmetic", prompt="7 + 5", expected_answer="12"
            ),
        ],
    )
