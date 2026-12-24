"""How many answers of a stored run its scores rest on (v0.6.0).

A judge can fail, and a metric such as ``number_match`` leaves some tasks out. The score is then
the mean over the other answers, and alone it reads as if it were the whole run. The commands that
print the scores of stored runs read the counts here. Nothing is stored for them: they come from the
run's ``evaluation.json``, so they also hold for older runs and after marks were asked for again.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.judging import JUDGE_METRICS
from openbench.metrics import METRIC_REGISTRY

if TYPE_CHECKING:
    from openbench.experiments import ExperimentRecord


@dataclass(frozen=True)
class ScoredAnswers:
    """What one metric's score rests on."""

    metric: str
    #: Answers with a result, and all answers that the metric looked at.
    scored: int
    answered: int
    #: The first failed request to the judge, if it was stored.
    first_error: str | None = None

    @property
    def by_judge(self) -> bool:
        return self.metric in JUDGE_METRICS

    @property
    def left_out(self) -> int:
        return self.answered - self.scored

    def text(self, score: Any) -> str:
        """The score with its count, or that there is none. Just the score when nothing is left out."""
        word = "marked" if self.by_judge else "scored"
        if not self.scored and (self.answered or self.by_judge):
            return "no marks" if self.by_judge else "nothing scored"
        return f"{score} ({self.scored} of {self.answered} {word})" if self.left_out else str(score)


def _can_leave_out(metric: str) -> bool:
    known = METRIC_REGISTRY.get(metric)
    return known is None or known.allows_missing_item_result


def scored_answers(record: ExperimentRecord) -> dict[str, ScoredAnswers]:
    """The counts of a stored run, for each metric that can leave an answer out.

    A run whose evaluation can't be read has none, and its scores then show as they are stored.
    """
    names = [name for name in record.aggregate_scores if _can_leave_out(name)]
    if not names:
        return {}  # most runs: their evaluation, which can be large, isn't read
    try:
        evaluation = json.loads((Path(record.run_dir) / "evaluation.json").read_text(encoding="utf-8"))
        items = [item for item in evaluation["individual_results"] if item.get("status", "evaluated") == "evaluated"]
        found = {}
        for name in names:
            error = (evaluation["aggregate_results"][name].get("details") or {}).get("judge_first_error")
            scored = sum(name in (item.get("metrics") or {}) for item in items)
            found[name] = ScoredAnswers(name, scored, len(items), str(error) if error else None)
        return found
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def scores_text(record: ExperimentRecord, counts: Mapping[str, ScoredAnswers] | None = None) -> str:
    """All scores of a run as the commands print them. Same as before for a run with every mark."""
    counts = scored_answers(record) if counts is None else counts
    parts = [
        f"{name!r}: {counts[name].text(repr(score)) if name in counts else repr(score)}"
        for name, score in record.aggregate_scores.items()
    ]
    return "{" + ", ".join(parts) + "}"


def with_counts(record: ExperimentRecord) -> dict[str, Any]:
    """The run's own fields for JSON, with ``scored_answers`` if one of its metrics can leave answers out."""
    payload = record.to_dict()
    counts = scored_answers(record)
    if counts:
        payload["scored_answers"] = {
            name: {"scored": count.scored, "answered": count.answered} for name, count in counts.items()
        }
    return payload


def answers_without_marks(counts: Mapping[str, ScoredAnswers]) -> ScoredAnswers | None:
    """The judge's metric that misses the most marks, or ``None`` if no mark is missing."""
    missing = [count for count in counts.values() if count.by_judge and count.left_out]
    if not missing:
        return None
    worst = max(missing, key=lambda count: count.left_out)
    # The two checklist metrics can share one judge, whose calls stand under the first of them.
    error = worst.first_error or next((count.first_error for count in missing if count.first_error), None)
    return ScoredAnswers(worst.metric, worst.scored, worst.answered, error)


def run_time(record: ExperimentRecord) -> str:
    """When the run was stored, as ``2026-12-24 01:28 UTC``."""
    try:
        moment = datetime.fromisoformat(record.created_at.replace("Z", "+00:00"))
    except ValueError:
        return record.created_at
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc)
    return moment.strftime("%Y-%m-%d %H:%M UTC")
