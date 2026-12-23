"""Store answers that OpenBench didn't request itself as a normal run (v0.6.0).

For answers pasted from a chat window or exported from another tool. The run is marked
``manually_imported``, and ``rank``, ``verdict`` and ``review`` read it like any other run. What
nobody measured, such as cost and time, stays unknown.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.evaluator import EvaluationConfig, Evaluator

if TYPE_CHECKING:
    from openbench.dataset import Dataset
    from openbench.evaluator import ModelResponseSet
    from openbench.experiments import ExperimentManager

ORIGIN = "manually_imported"


def make_evaluator(config: EvaluationConfig | None) -> Evaluator:
    """Return the evaluator for ``config``. ``None`` keeps the answers without scoring them.

    Tasks with a checklist need a person or a judge model. An unscored run can still be marked
    blind by people with ``openbench review``.
    """
    if config is not None:
        return Evaluator(config=config)
    evaluator = Evaluator(config=EvaluationConfig(metric_names=["exact_match"]))
    # An evaluator can't be made without a metric, but it works without one.
    evaluator.metrics = []
    evaluator.config = EvaluationConfig(metric_names=[])
    return evaluator


def imported_run_id(
    dataset: Dataset, answers: ModelResponseSet, evaluator: Evaluator, details: Mapping[str, Any]
) -> str:
    """The ID of the run that would hold exactly this. The same content always gets the same ID."""
    content = {
        "tasks": dataset.checksum,
        "model": [answers.model_name, answers.model_version, answers.model_provider],
        "answers": sorted((item.to_dict() for item in answers.responses), key=lambda item: item["id"]),
        "scoring": evaluator.config.to_dict(),
        "details": dict(details),
    }
    text = json.dumps(content, sort_keys=True, ensure_ascii=True)
    return f"run_{hashlib.sha256(text.encode('ascii')).hexdigest()[:12]}"


def store_imported_answers(
    manager: ExperimentManager,
    dataset: Dataset,
    answers: ModelResponseSet,
    evaluator: Evaluator,
    details: Mapping[str, Any] | None = None,
) -> tuple[str, bool, list[str]]:
    """Score the answers and store them. Return ``(run ID, whether the run is new, warnings)``.

    ``details`` says where the answers came from and is kept in the run's
    ``execution_configuration``. If this exact run is stored already, nothing is scored again, so
    no judge is paid twice.
    """
    details = dict(details or {})
    run_id = imported_run_id(dataset, answers, evaluator, details)
    if (Path(manager.root) / run_id / "reproducibility.json").exists():
        return run_id, False, []
    result = evaluator.evaluate(dataset, answers)
    manager.register_external_evaluation(
        dataset, answers, result, execution_origin=ORIGIN, run_id=run_id, execution_details=details
    )
    return run_id, True, list(result.warnings)
