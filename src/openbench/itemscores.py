"""Per-item score extraction from stored evaluations (v0.4.0).

Shared by repeated-run variability analysis and paired model comparison. Everything here
is read-only and keyed by stable record IDs; input file order never matters.

Per repetition, an item's status for one metric is:

* ``valid``: a response was evaluated, it is a valid response and the metric was computed;
* ``missing``: the item was in the evaluated universe but had no response;
* ``invalid``: a response existed but was empty or structurally invalid;
* ``metric_unavailable``: the metric was not computed for this item;
* ``absent``: the item was not part of that repetition's evaluated universe.

An item's value for an arm is the mean of its valid repetitions (plan section 1.3, D7). Since v0.6.1,
comparisons count an ``invalid`` one as not solved, see :meth:`ItemObservation.score`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from openbench.evaluator import EvaluationResult
from openbench.exceptions import ConfigurationError

VALID = "valid"
MISSING = "missing"
INVALID = "invalid"
METRIC_UNAVAILABLE = "metric_unavailable"
ABSENT = "absent"


_plugin_load_failed = False


def _registered_metric(metric_name: str) -> type | None:
    """Look up a registered metric class, loading metric plugins once if needed.

    A name that is not registered may belong to an installed plugin, so plugins are loaded
    once and the lookup is repeated (as ``create_metric`` does). A plugin that fails to load
    is remembered because ``load_plugins`` does not record a failed group as loaded and would
    otherwise retry on every lookup.
    """
    global _plugin_load_failed
    from openbench.exceptions import PluginError
    from openbench.metrics import METRIC_REGISTRY

    key = metric_name.strip().lower()
    if key not in METRIC_REGISTRY and not _plugin_load_failed:
        from openbench.plugins import load_plugins

        try:
            load_plugins("metrics")
        except PluginError:
            _plugin_load_failed = True
    return METRIC_REGISTRY.get(key)


def metric_score_kind(metric_name: str) -> str:
    """Return the declared ``score_kind`` of a registered metric, or ``"unknown"``."""
    cls = _registered_metric(metric_name)
    kind = getattr(cls, "score_kind", "unknown") if cls is not None else "unknown"
    return kind if kind in {"binary", "bounded_continuous", "unknown"} else "unknown"


def metric_higher_is_better(metric_name: str) -> bool:
    """Return the declared direction of a registered metric (default: higher is better).

    Unknown metrics, including metrics from plugins that failed to load, use the
    :class:`openbench.metrics.base.BaseMetric` default.
    """
    cls = _registered_metric(metric_name)
    return bool(getattr(cls, "higher_is_better", True)) if cls is not None else True


def unsolved_score(score_kind: str, higher_is_better: bool) -> float | None:
    """What a refused, empty or broken answer scores (v0.6.1): the worst there is, if the metric has a worst."""
    if score_kind not in ("binary", "bounded_continuous"):
        return None
    return 0.0 if higher_is_better else 1.0


def unsolved_score_of(metric_name: str) -> float | None:
    """:func:`unsolved_score` for a metric by its name."""
    return unsolved_score(metric_score_kind(metric_name), metric_higher_is_better(metric_name))


def metric_version_of(evaluation: EvaluationResult, metric_name: str) -> str | None:
    """Metric version as recorded in an evaluation (``metrics_used`` or the aggregate)."""
    for entry in evaluation.metrics_used:
        if isinstance(entry, dict) and entry.get("name") == metric_name:
            return str(entry.get("version")) if entry.get("version") is not None else None
    agg = evaluation.aggregate_results.get(metric_name)
    return agg.metric_version if agg is not None else None


def validate_cluster_by(cluster_by: str) -> list[str]:
    """Return the field names below metadata in a dotted cluster path."""
    parts = cluster_by.split(".") if isinstance(cluster_by, str) else []
    if len(parts) < 2 or parts[0] != "metadata" or any(not key or key != key.strip() for key in parts[1:]):
        raise ConfigurationError("cluster_by must be a dotted path such as metadata.cluster_id")
    return parts[1:]


def cluster_ids_for_items(
    evaluations: Sequence[EvaluationResult], item_ids: Sequence[str], cluster_by: str
) -> dict[str, str | int | None]:
    """Require every record for a selected item to agree on its cluster ID, including None."""
    fields = validate_cluster_by(cluster_by)
    selected = set(item_ids)
    clusters: dict[str, str | int | None] = {}
    for evaluation in evaluations:
        for item in evaluation.individual_results:
            if item.id not in selected:
                continue
            value: Any = item.metadata
            for key in fields:
                if value is None:
                    break
                if not isinstance(value, dict):
                    raise ConfigurationError(f"Item '{item.id}' needs an object on the path to '{cluster_by}'")
                value = value.get(key)
                if isinstance(value, str) and not value.strip():
                    value = None
            if isinstance(value, str) and ("[REDACTED]" in value or "[REDACTED_TOKEN]" in value):
                raise ConfigurationError(f"Item '{item.id}' has a redacted cluster ID at '{cluster_by}'")
            if value is not None and type(value) is not int and not isinstance(value, str):
                raise ConfigurationError(
                    f"Item '{item.id}' needs a non-empty string or integer cluster ID at '{cluster_by}'"
                )
            if item.id in clusters and clusters[item.id] != value:
                detail = " (missing in one record)" if value is None or clusters[item.id] is None else ""
                raise ConfigurationError(
                    f"Item '{item.id}' has conflicting cluster IDs at '{cluster_by}'{detail}"
                )
            clusters[item.id] = value
    return clusters


@dataclass(frozen=True)
class ItemObservation:
    """One item's per-repetition scores for one metric in one arm."""

    id: str
    category: str
    difficulty: str
    values: tuple[float | None, ...]
    statuses: tuple[str, ...]
    responses: tuple[str | None, ...] = ()
    latencies: tuple[float | None, ...] = ()
    total_tokens: tuple[int | None, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)
    #: v0.6.1: whether the metric gave the answer of that repetition a score, also if it is invalid.
    scored: tuple[bool, ...] = ()

    @property
    def valid_values(self) -> list[float]:
        return [v for v, s in zip(self.values, self.statuses, strict=True) if s == VALID and v is not None]

    @property
    def repetitions_used(self) -> int:
        return len(self.valid_values)

    @property
    def mean(self) -> float | None:
        vals = self.valid_values
        return math.fsum(vals) / len(vals) if vals else None

    def counts_as_unsolved(self, repetition: int) -> bool:
        """Whether that repetition has an answer that is refused, empty or broken, to a task the metric can score.

        ``number_match``, for one, leaves out a task whose sample answer is no number, whatever the answer is.
        """
        return self.statuses[repetition] == INVALID and repetition < len(self.scored) and self.scored[repetition]

    def score(self, unsolved: float | None) -> float | None:
        """The mean over the repetitions, with ``unsolved`` for a refused, empty or broken answer (v0.6.1).

        Repetitions without an answer are left out. With ``None``, so are refused, empty and broken answers.
        """
        if unsolved is None:
            return self.mean
        values = [
            unsolved if self.counts_as_unsolved(i) else value
            for i, (value, status) in enumerate(zip(self.values, self.statuses, strict=True))
            if self.counts_as_unsolved(i) or (status == VALID and value is not None)
        ]
        return math.fsum(v for v in values if v is not None) / len(values) if values else None

    @property
    def failure_share(self) -> float | None:
        """Share of repetitions (in which the item was evaluated) that are missing or invalid."""
        considered = [s for s in self.statuses if s in {VALID, MISSING, INVALID}]
        if not considered:
            return None
        return sum(1 for s in considered if s != VALID) / len(considered)

    @property
    def in_universe(self) -> bool:
        return any(s != ABSENT for s in self.statuses)


def _total_tokens(token_usage: dict[str, Any] | None) -> int | None:
    if not token_usage:
        return None
    if "total_tokens" in token_usage:
        try:
            return int(token_usage["total_tokens"])
        except (TypeError, ValueError):
            return None
    if "prompt_tokens" in token_usage and "completion_tokens" in token_usage:
        try:
            return int(token_usage["prompt_tokens"]) + int(token_usage["completion_tokens"])
        except (TypeError, ValueError):
            return None
    return None


def collect_item_scores(
    evaluations: list[EvaluationResult], metric_name: str
) -> dict[str, ItemObservation]:
    """Collect ``{record_id: ItemObservation}`` sorted by ID for one metric.

    ``evaluations`` are the repetitions of one arm, in repetition order. Item metadata
    (category, difficulty) comes from the first repetition that contains the item.
    """
    if not evaluations:
        raise ValueError("at least one evaluation is required")
    per_rep: list[dict[str, Any]] = []
    for ev in evaluations:
        mapping: dict[str, Any] = {}
        for item in ev.individual_results:
            if item.id in mapping:
                raise ValueError(
                    f"Evaluation '{ev.evaluation_id}' contains duplicate record ID '{item.id}'"
                )
            mapping[item.id] = item
        per_rep.append(mapping)
    all_ids = sorted(set().union(*[set(m) for m in per_rep]))
    out: dict[str, ItemObservation] = {}
    for rid in all_ids:
        values: list[float | None] = []
        statuses: list[str] = []
        responses: list[str | None] = []
        latencies: list[float | None] = []
        tokens: list[int | None] = []
        scored: list[bool] = []
        category = "unknown"
        difficulty = "unspecified"
        found_meta = False
        for mapping in per_rep:
            item = mapping.get(rid)
            if item is None:
                values.append(None)
                statuses.append(ABSENT)
                responses.append(None)
                latencies.append(None)
                tokens.append(None)
                scored.append(False)
                continue
            if not found_meta:
                category, difficulty, found_meta = item.category, item.difficulty, True
            responses.append(item.model_response)
            latencies.append(item.latency_ms)
            tokens.append(_total_tokens(item.token_usage))
            scored.append(metric_name in item.metrics)
            if item.status != "evaluated" or item.model_response is None:
                values.append(None)
                statuses.append(MISSING)
            elif not item.is_valid_response:
                values.append(None)
                statuses.append(INVALID)
            elif metric_name not in item.metrics:
                values.append(None)
                statuses.append(METRIC_UNAVAILABLE)
            else:
                score = float(item.metrics[metric_name].score)
                if not math.isfinite(score):
                    values.append(None)
                    statuses.append(METRIC_UNAVAILABLE)
                else:
                    values.append(score)
                    statuses.append(VALID)
        out[rid] = ItemObservation(
            id=rid,
            category=category,
            difficulty=difficulty,
            values=tuple(values),
            statuses=tuple(statuses),
            responses=tuple(responses),
            latencies=tuple(latencies),
            total_tokens=tuple(tokens),
            scored=tuple(scored),
        )
    return out
