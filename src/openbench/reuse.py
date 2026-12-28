"""Answers that were paid for earlier: find them, and say from which day they are (v0.6.0).

:class:`StoredRuns` looks for a stored run, or a repeat group, that is exactly what a new run would
be: the same model, settings, tasks, repetitions, metrics and judge, with nothing missing. Then
there is nothing to ask. If something differs, it says what, and the stored answers aren't used.

:func:`answer_days` tells when the answers of a run were given. A hosted model can change behind the
same name, so answers from different days are not quite the same test.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.exceptions import OpenBenchError
from openbench.judging import comparable_options
from openbench.lineage import asked_settings, record_content_hashes
from openbench.security import hidden_setting_names, redact_sensitive_data
from openbench.spend import arm_spend

if TYPE_CHECKING:
    from openbench.adapters.base import BaseModelAdapter
    from openbench.dataset import Dataset
    from openbench.evaluator import EvaluationResult, Evaluator
    from openbench.experiments import ExperimentManager, ExperimentRecord

#: Settings that don't change an answer. The seed is compared through the run's lineage, because
#: each repetition stores its own.
_NOT_AN_ANSWER_SETTING = ("timeout_seconds", "seed")
_CANT_COMPARE = "part of a setting looks like a password or key and isn't stored, so it can't be compared ({})"
_MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
    "November", "December",
)


# -- when ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AnswerDays:
    """The days (UTC) on which a model gave its answers."""

    #: ``YYYY-MM-DD``, sorted, each once.
    days: tuple[str, ...]
    #: Answers whose day isn't recorded: from the cache before v0.6.0, or kept by a resumed run.
    undated: int = 0

    def __str__(self) -> str:
        if not self.days:
            return "an unknown day"
        text = in_words(self.days[0])
        if len(self.days) > 1:
            text += f" to {in_words(self.days[-1])}"
        return text + (" and an unknown day" if self.undated else "")


def in_words(day: str) -> str:
    """``2026-12-21`` as ``21 December 2026``, the same on every computer."""
    parsed = date.fromisoformat(day)
    return f"{parsed.day} {_MONTHS[parsed.month - 1]} {parsed.year}"


def _day(value: Any) -> str | None:
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        return None


def days_of(timestamps: Iterable[Any]) -> AnswerDays:
    """Summarise ISO timestamps. ``None`` or an unreadable one counts as undated."""
    days = [_day(value) for value in timestamps]
    return AnswerDays(tuple(sorted({day for day in days if day})), sum(day is None for day in days))


def answer_days(run_records: Sequence[dict[str, Any]]) -> AnswerDays:
    """When the answers of these stored runs were given, from their logs.

    An answer from the cache counts for the day it was first given, not for the day of the run.
    """
    given: list[Any] = []
    for record in run_records:
        dated: dict[str, Any] = {}
        try:
            text = (Path(str(record["run_dir"])) / "logs.jsonl").read_text(encoding="utf-8")
            entries = [json.loads(line) for line in text.split("\n") if line.strip()]
        except (KeyError, OSError, ValueError):
            entries = []
        for entry in entries:
            if isinstance(entry, dict) and entry.get("event") in ("completed", "cache_hit"):
                key = "timestamp" if entry["event"] == "completed" else "cached_at"
                dated[str(entry.get("record_id"))] = entry.get(key)
        given += dated.values()
        given += [None] * max(0, int(record.get("completed_items") or 0) - len(dated))
    return days_of(given)


# -- which --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StoredAnswers:
    """A stored run or repeat group that takes the place of asking a model again."""

    identifier: str
    answers: int
    days: AnswerDays
    #: What the answers and their marking cost then, at the prices stored with them. ``None`` if unknown,
    #: and for marks that all came from the judge's cache.
    cost: float | None
    currency: str | None
    judge_cost: float | None
    judge_currency: str | None
    #: Some marks came from the judge's cache, so less than ``judge_cost`` was paid then.
    judge_part_cached: bool = False


@dataclass(frozen=True)
class StartedRun:
    """A stored run or repeat group that was stopped. The rest of it can be asked for."""

    identifier: str
    #: The tasks that have an answer, for each repetition.
    answered: tuple[frozenset[str], ...]

    @property
    def answers(self) -> int:
        return sum(map(len, self.answered))


class StoredRuns:
    """The stored runs of one experiments folder, read once."""

    def __init__(self, manager: ExperimentManager) -> None:
        self.manager = manager
        self._arms: dict[str, list[ExperimentRecord]] = {}
        for record in manager.list_runs():
            self._arms.setdefault(record.repeat_group_id or record.run_id, []).append(record)
        for members in self._arms.values():
            members.sort(key=lambda r: (r.repetition_index, r.run_id))

    def find(
        self,
        provider: BaseModelAdapter,
        *,
        evaluator: Evaluator,
        tasks: Dataset,
        repetitions: int,
        generation_base_seed: int | None,
        variant: str | None = None,
    ) -> tuple[StoredAnswers | None, str | None]:
        """Return the newest matching answers, or else why the nearest ones can't be used.

        Both are ``None`` when nothing is stored for this model on any of these tasks.
        """
        hashes = record_content_hashes(tasks.records)
        nearest: tuple[int, str] | None = None
        newest_first = sorted(self._arms.items(), key=lambda arm: (max(r.created_at for r in arm[1]), arm[0]), reverse=True)
        for identifier, members in newest_first:
            first = members[0]
            if (first.model_provider, first.model_name) != (provider.provider_name, provider.model_name):
                continue
            if not hashes.keys() & (first.lineage.get("record_content_sha256") or {}).keys():
                continue
            reasons = _what_differs(members, provider, hashes, repetitions, generation_base_seed, variant)
            if not reasons:
                try:
                    evaluations = [self.manager.load_evaluation(r.run_id) for r in members]
                    reasons = _what_is_marked_differently(members, evaluations, evaluator)
                    if not reasons and not all(self.manager.verify_run(r.run_id).valid for r in members):
                        reasons = ["its files were changed after the run"]
                except (OpenBenchError, OSError, KeyError, ValueError):
                    reasons = ["its files can't be read"]
            if not reasons:
                return self._describe(identifier, members, evaluator), None
            if nearest is None or len(reasons) < nearest[0]:
                nearest = (len(reasons), "; ".join(reasons))
        return None, nearest[1] if nearest else None

    def _describe(
        self, identifier: str, members: Sequence[ExperimentRecord], evaluator: Evaluator
    ) -> StoredAnswers:
        return describe_stored(self.manager, identifier, members, metric=evaluator.metrics[0].name)


def describe_stored(
    manager: ExperimentManager, identifier: str, members: Sequence[ExperimentRecord], *, metric: str
) -> StoredAnswers:
    """A complete stored run or repeat group, with its days and what it cost then."""
    from openbench.paired import ComparisonArm

    spend = arm_spend(ComparisonArm.from_experiments(manager, identifier), manager, metric=metric)
    cached = spend.get("judge_calls_cached", 0)
    return StoredAnswers(
        identifier=identifier,
        answers=sum(r.completed_items for r in members),
        days=answer_days([r.to_dict() for r in members]),
        cost=spend["cost_total"],
        currency=spend["currency"],
        # Marks from the judge's cache were paid for before, if at all.
        judge_cost=spend["judge_cost"] if cached < spend["judge_calls"] else None,
        judge_part_cached=0 < cached < spend["judge_calls"],
        judge_currency=spend["judge_currency"],
    )


def _plain(value: Any) -> Any:
    """``value`` as it reads after being stored: scrubbed, and through JSON."""
    return json.loads(json.dumps(redact_sensitive_data(value)))


def _masked(settings: Any) -> list[str]:
    """The settings that can't be compared, because part of them isn't stored.

    What looks like a password or key is masked before a run is stored. Two system prompts that
    differ only there look the same afterwards. The name of a key's variable is masked too, but it
    changes no answer.
    """
    return [name for name in hidden_setting_names(settings) if name.rpartition(".")[2] != "api_key_env"]


def _what_differs(
    members: Sequence[ExperimentRecord],
    provider: BaseModelAdapter,
    hashes: dict[str, str],
    repetitions: int,
    generation_base_seed: int | None,
    variant: str | None,
) -> list[str]:
    """Everything about the answers themselves that isn't as asked for now, in words."""
    if any(member.lineage.get("looks") for member in members):
        return ["they are from a test with early looks, and those answers only count in that test"]
    found: list[str] = []
    wanted = asked_settings(_plain(provider.reproducibility_metadata()))
    settings: set[str] = set()
    changed = 0
    for member in members:
        stored = asked_settings(member.generation_configuration)
        settings |= {key for key in wanted.keys() | stored.keys() if wanted.get(key) != stored.get(key)}
        known = member.lineage.get("record_content_sha256") or {}
        changed = max(changed, sum(known.get(task) != digest for task, digest in hashes.items()))
    settings -= set(_NOT_AN_ANSWER_SETTING)
    if members[0].model_version != provider.model_version:
        settings.add("model_version")
    if settings:
        found.append(f"other settings ({', '.join(sorted(settings))})")
    masked = _masked(wanted)
    if masked:
        found.append(_CANT_COMPARE.format(", ".join(masked)))
    if members[0].variant != variant:
        # The verdict calls a stored run by its own name.
        found.append(f"its variant is named {members[0].variant}" if members[0].variant else "its variant has no name")
    if any(m.lineage.get("generation_base_seed") != generation_base_seed for m in members):
        found.append("another seed")
    if changed:
        found.append(f"{changed} of {len(hashes)} tasks are new or were changed")
    elif any((m.lineage.get("record_content_sha256") or {}).keys() != hashes.keys() for m in members):
        found.append("it has more tasks than now")
    if any(m.execution_origin != "provider_executed" for m in members):
        found.append("OpenBench didn't ask for these answers itself")
    planned = int(members[0].lineage.get("repetition_count") or 1)
    if planned != repetitions:
        found.append(f"it has {planned} repetition{'s' if planned > 1 else ''}, not {repetitions}")
    if [m.repetition_index for m in members] != list(range(planned)) or any(m.status != "completed" for m in members):
        answered = all(m.completed_items == m.total_items for m in members)
        found.append(f"some of its answers {'have no mark' if answered and len(members) == planned else 'are missing'}")
    return found


def _what_is_marked_differently(
    members: Sequence[ExperimentRecord], evaluations: Sequence[EvaluationResult], evaluator: Evaluator
) -> list[str]:
    """Everything about the scoring that isn't as asked for now, the judge included."""
    now = evaluator.config.to_dict()
    for member, evaluation in zip(members, evaluations, strict=True):
        then = member.metric_configuration
        used = {str(summary.get("name")): summary for summary in evaluation.metrics_used}
        for name, metric in zip(evaluator.config.metric_names, evaluator.metrics, strict=True):
            if name not in evaluation.aggregate_results or metric.name not in used:
                return [f"it wasn't scored by {name}"]
            options_now = comparable_options(_plain((now.get("metric_options") or {}).get(name)))
            options_then = comparable_options((then.get("metric_options") or {}).get(name))
            # The summary names the judge, its settings, the pass mark and a hash of its prompt.
            now_used, then_used = (asked_settings(_plain(s)) for s in (metric.config_summary(), used[metric.name]))
            if now_used != then_used or options_now != options_then:
                return ["it was scored in another way (the metric, its options or the judge)"]
            unscored = evaluation.aggregate_results[name].details.get("unscored_results") or {}
            masked = _masked(options_now) + _masked(_plain(metric.config_summary()))
            if masked:
                return ["for the judge or metric, " + _CANT_COMPARE.format(", ".join(dict.fromkeys(masked)))]
            if any(point.get("reason") == "call_failed" for row in unscored.values() for point in row.get("points", ())):
                return ["the judge couldn't be reached for some of its answers"]
        if _plain(now["normalization"]) != then.get("normalization"):
            return ["it was scored in another way (text normalization)"]
    return []
