"""Base metric interfaces, metadata, and structured result dataclasses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from openbench.checklist import ChecklistError
from openbench.dataset import DatasetRecord
from openbench.exceptions import ConfigurationError

if TYPE_CHECKING:
    from openbench.performance import PricingConfig
    from openbench.spend_guard import SpendGuard

#: The longest reply of a judge, if nothing else is said (v0.6.1). One that thinks first can use up a few thousand
#: tokens before it writes its mark, and then there is none. One that doesn't think never writes that much.
ROOM_FOR_A_JUDGE = 4096


@dataclass(frozen=True)
class MetricMetadata:
    """Descriptive metadata for a registered OpenBench metric."""

    name: str
    version: str
    description: str
    limitation_note: str
    is_optional: bool = False
    optional_dependencies: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "limitation_note": self.limitation_note,
            "is_optional": self.is_optional,
            "optional_dependencies": list(self.optional_dependencies),
        }


@dataclass(frozen=True)
class MetricResult:
    """Structured result for a single evaluation item on a single metric."""

    metric_name: str
    score: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize item metric result to a dictionary."""
        return {
            "metric_name": self.metric_name,
            "score": round(self.score, 6),
            "passed": self.passed,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class AggregateMetricResult:
    """Aggregate metric summary across a collection of evaluated items."""

    metric_name: str
    metric_version: str
    score: float
    total_items: int
    evaluated_items: int
    passed_items: int
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize aggregate metric result to a dictionary."""
        return {
            "metric_name": self.metric_name,
            "metric_version": self.metric_version,
            "score": round(self.score, 6),
            "total_items": self.total_items,
            "evaluated_items": self.evaluated_items,
            "passed_items": self.passed_items,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class EarlierMarks:
    """The marks a stored run already has, when its judge is asked again for the others (v0.6.0)."""

    #: Records to ask about. No other record gets a judge call.
    open_ids: frozenset[str]
    #: What the metric stored for each record it was asked about, by record ID.
    details: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class JudgeCallPlan:
    """The judge calls a metric would make, worked out before any request (v0.6.0)."""

    metric: str
    #: ``"provider/model"``
    judge: str
    calls: int
    #: Estimated locally, as an upper bound.
    prompt_tokens: int
    #: ``calls`` times the judge's ``max_tokens``.
    completion_tokens: int
    pricing: PricingConfig | None


def added(first: JudgeCallPlan | None, second: JudgeCallPlan | None) -> JudgeCallPlan | None:
    """Two plans of the same metric as one (v0.6.0). ``None`` stands for no judge."""
    if first is None or second is None:
        return first or second
    return replace(
        first,
        calls=first.calls + second.calls,
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
    )


class BaseMetric(ABC):
    """Abstract base interface for all OpenBench AI evaluation metrics.

    Developers can subclass `BaseMetric` to implement custom evaluation metrics
    that return structured item-level and aggregate results.
    """

    name: str = "base_metric"
    version: str = "0.1.0"
    description: str = "Abstract base metric."
    limitation_note: str = ""
    is_optional: bool = False
    optional_dependencies: tuple[str, ...] = ()
    #: Statistical kind of the per-item score: "binary" (always 0.0 or 1.0),
    #: "bounded_continuous" (in [0, 1]) or "unknown". Used only to select statistical
    #: procedures; it never changes scores. Custom metrics default to "unknown".
    score_kind: str = "unknown"
    #: Direction of the score (v0.4.0). Every built-in metric is higher-is-better; paired
    #: comparisons report Delta = challenger - baseline in this direction.
    higher_is_better: bool = True
    #: Opt-in. When True, ``compute_item`` may return ``None`` to say "no result for this
    #: item" (for example, an external judge failed). The item then has no entry for this
    #: metric, is left out of the metric's aggregates (it is not counted as 0.0), and the
    #: evaluator reports how many items were left out. When False (the default), returning
    #: ``None`` is an error, so every existing metric behaves as before.
    allows_missing_item_result: bool = False
    #: Whether the metric compares with ``expected_answer`` (v0.6.0). A metric that needs one is
    #: refused, before any request is made, on a dataset where some task has none and
    #: ``has_own_reference`` is false for it.
    needs_reference: bool = True
    #: Whether the metric reads ``metadata.checklist`` (v0.6.0). Refused in the same way.
    needs_checklist: bool = False
    #: The metric whose ``metric_options`` this one takes when it has none of its own (v0.6.0).
    options_from: str | None = None
    #: The cost limit of the run, set by the evaluator (v0.6.0). A metric that sends requests at
    #: prices the guard covers hands it to its ``ExecutionEngine``.
    spend_guard: SpendGuard | None = None
    #: Set to ask a judge only about answers without a mark (v0.6.0). Marks that are there stay, an
    #: unclear reply isn't taken from the cache again, and a judge that fails on every answer is no error.
    earlier_marks: EarlierMarks | None = None
    #: Set where the answers are stored, whatever the judge does (v0.6.0). A judge that fails on every
    #: answer is then no error: the details of the result say it, under ``judge_problem``.
    keeps_answers: bool = False

    @classmethod
    def get_metadata(cls) -> MetricMetadata:
        """Return structured metadata describing this metric class."""
        return MetricMetadata(
            name=cls.name,
            version=cls.version,
            description=cls.description,
            limitation_note=cls.limitation_note,
            is_optional=cls.is_optional,
            optional_dependencies=list(cls.optional_dependencies),
        )

    def has_own_reference(self, record: DatasetRecord) -> bool:
        """Whether this metric can score ``record`` without an ``expected_answer`` (v0.6.0).

        For a metric that can read what it needs from the record's metadata instead, such as
        ``answer_pattern`` for ``regex_match``. The default is ``False``.
        """
        return False

    def check_records(self, records: Sequence[DatasetRecord]) -> None:
        """Raise ``ConfigurationError`` if this metric can't score these records (v0.6.0).

        Called with the selected records before any request is made. The default goes by
        ``needs_reference``, ``has_own_reference`` and ``needs_checklist``. Override it for a
        finer rule.
        """
        if self.needs_reference:
            without = [
                record.id
                for record in records
                if not record.has_reference and not self.has_own_reference(record)
            ]
            if without:
                raise ConfigurationError(
                    f"Metric '{self.name}' needs a sample answer (expected_answer), but {len(without)} of "
                    f"{len(records)} task(s) have none (for example '{without[0]}'). For tasks with "
                    "a checklist, use --metrics checklist_solved checklist."
                )
        if self.needs_checklist:
            without = []
            for record in records:
                try:
                    if not record.checklist:
                        without.append(record.id)
                except ChecklistError as exc:
                    raise ConfigurationError(f"Task '{record.id}' has an invalid checklist: {exc}") from exc
            if without:
                raise ConfigurationError(
                    f"Metric '{self.name}' needs a checklist, but {len(without)} of {len(records)} "
                    f"task(s) have none (for example '{without[0]}')."
                )

    def plan_judge_calls(
        self,
        records: Sequence[DatasetRecord],
        *,
        max_response_tokens: int,
        repetitions: int = 1,
    ) -> JudgeCallPlan | None:
        """Return the judge calls needed for these records, or ``None`` for no judge (v0.6.0)."""
        return None

    def plan_answers(self, items: Sequence[tuple[DatasetRecord, str]]) -> JudgeCallPlan | None:
        """Return the judge calls that marking these answers still needs, or ``None`` for no judge (v0.6.0).

        Nothing is sent. A judge that keeps its replies leaves out the calls it wouldn't pay for again.
        The default counts every call that :meth:`plan_judge_calls` names.
        """
        from openbench.performance import ceiling_tokens

        plan: JudgeCallPlan | None = None
        for record, answer in items:
            plan = added(plan, self.plan_judge_calls([record], max_response_tokens=ceiling_tokens(answer)))
        return plan

    def bind_peers(self, metrics: Sequence[BaseMetric]) -> None:  # noqa: B027
        """Optional hook, called once with all selected metrics after they are made (v0.6.0).

        Metrics that need the same external work can agree here to do it once. ``metrics`` is in
        the order selected and includes this metric. The default does nothing.
        """

    def evaluation_warnings(self, model_name: str) -> list[str]:
        """Return warnings about using this metric on answers from ``model_name`` (v0.6.0)."""
        return []

    def prepare_items(self, items: list[tuple[DatasetRecord, str]]) -> None:  # noqa: B027
        """Optional hook, called once per response set before any ``compute_item`` call.

        ``items`` holds a ``(record, response_text)`` pair for every response that is present
        and valid (not empty, structurally valid), in dataset order. A metric that needs
        batched or external work can do it here and keep the results for ``compute_item``.
        The default does nothing.
        """

    @abstractmethod
    def compute_item(self, record: DatasetRecord, response_text: str) -> MetricResult | None:
        """Evaluate a single model response against a dataset record.

        May return ``None`` only if ``allows_missing_item_result`` is True.
        """

    def aggregate(
        self,
        item_results: list[MetricResult],
        total_dataset_items: int,
    ) -> AggregateMetricResult:
        """Compute aggregate statistics over all evaluated item results.

        Note: Missing responses are counted in `total_dataset_items` and penalized
        as 0.0 in `score` so models cannot inflate scores by omitting difficult prompts.
        Both `score` and `evaluated_only_score` are reported.
        """
        evaluated_count = len(item_results)
        passed_count = sum(1 for r in item_results if r.passed)
        total_score_sum = sum(r.score for r in item_results)

        denominator = max(total_dataset_items, 1)
        overall_score = total_score_sum / denominator if total_dataset_items > 0 else 0.0
        evaluated_only_score = (
            total_score_sum / evaluated_count if evaluated_count > 0 else 0.0
        )

        return AggregateMetricResult(
            metric_name=self.name,
            metric_version=self.version,
            score=overall_score,
            total_items=total_dataset_items,
            evaluated_items=evaluated_count,
            passed_items=passed_count,
            details={
                "evaluated_only_score": round(evaluated_only_score, 6),
                "missing_items": max(total_dataset_items - evaluated_count, 0),
                "limitation": self.limitation_note,
            },
        )

    def config_summary(self) -> dict[str, Any]:
        """Return a dictionary describing the metric's active configuration."""
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
        }
