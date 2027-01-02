"""Ask a judge again for the marks that a stored run is missing, and for nothing else (v0.6.0).

A judge's request can fail, and a reply can be unreadable or quote words that aren't in the answer.
Such an answer has no mark, and enough of them leave a verdict open. :func:`mark_missing` sends only
these answers to the same judge again. The model is never asked, marks that are there stay as they
are, and a cost limit holds. It works for every stored run, also for imported and pasted answers.

Another judge never fills the gaps of the first one, because a page would then show the marks of two
judges as one result. :func:`mark_with_another_judge` lets it mark every answer instead, and stores
that as a new run. The comparison refuses runs whose judges differ, so no page can mix them.
"""

from __future__ import annotations

import json
import signal
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.dataset import Dataset, DatasetLoader
from openbench.evaluator import (
    EvaluationResult,
    Evaluator,
    ItemEvaluationResult,
    ResponseLoader,
    check_records,
)
from openbench.exceptions import ConfigurationError, NoRoomForAnswerError, OpenBenchError
from openbench.execution import ExecutionConfig
from openbench.experiments import (
    ExperimentRecord,
    JudgeKeyVariableError,
    JudgeNotLimitedError,
    _with_judge_key_variable,
    evaluation_config_from_record,
)
from openbench.interrupt import stop_requested
from openbench.judging import (
    JUDGE_METRICS,
    judge_key_notes,
    judge_metrics,
    with_judge,
    with_judge_timeout,
)
from openbench.lineage import is_repeat_group_id, new_repeat_group_id
from openbench.metrics.base import (
    AggregateMetricResult,
    BaseMetric,
    EarlierMarks,
    JudgeCallPlan,
    MetricResult,
)
from openbench.performance import PricingConfig, format_cost_amount
from openbench.security import redact_sensitive_data
from openbench.shell import command_line
from openbench.spend_guard import SpendGuard

if TYPE_CHECKING:
    from openbench.experiments import ExperimentManager

#: What a judge's calls add up to over all times it was asked.
_SUMS = ("judge_calls", "cached_judge_calls", "judge_failed_calls", "judge_prompt_tokens", "judge_completion_tokens")
#: Why a point has no mark although the judge's reply could be read.
_SAME_REPLY_AGAIN = frozenset({"quote_not_found", "quote_too_short", "no_line"})


@dataclass(frozen=True)
class JudgePlan:
    """What another judge would be sent, for people to read before the first request."""

    #: One for each set of calls: the judge, the most calls and tokens, and its prices if they are known.
    calls: list[JudgeCallPlan]
    #: Holds the judge that would be asked.
    evaluator: Evaluator
    max_cost: float | None
    #: The cost limit of the first run, which doesn't count here.
    old_limit: str | None
    #: Says so if this judge gets no API key.
    key_notes: list[str]


@dataclass(frozen=True)
class MarkedRun:
    """What asking again came to for one run."""

    record: ExperimentRecord
    #: Answers that had no mark, and how many of them still have none.
    asked: int
    still_missing: int
    #: The run's ``cost_limit``, if it has one.
    cost_limit: dict[str, Any] | None = None


def answers_without_mark(evaluation: EvaluationResult) -> dict[str, list[str]]:
    """The answers that a judge was asked about and gave no result for, by metric."""
    found = {
        name: [
            item.id for item in evaluation.individual_results
            if item.status == "evaluated" and item.is_valid_response and name not in item.metrics
        ]
        for name in evaluation.aggregate_results
        if name in JUDGE_METRICS
    }
    return {name: ids for name, ids in found.items() if ids}


def asking_again_can_help(manager: ExperimentManager, run_or_group_id: str) -> bool:
    """Whether the judge might mark an answer that has no mark, if it is asked the same once more.

    A failed request can work the next time. A judge that did reply is asked at temperature 0, so it most
    likely says the same again: a quote that isn't in the answer, or no line for a point. ``True`` if
    a run doesn't say why a mark is missing.
    """
    return judge_may_say_more(manager.load_evaluation(r.run_id) for r in _members(manager, run_or_group_id))


def judge_may_say_more(evaluations: Iterable[EvaluationResult]) -> bool:
    """:func:`asking_again_can_help` for runs that are already loaded."""
    for evaluation in evaluations:
        for name, ids in answers_without_mark(evaluation).items():
            unscored = evaluation.aggregate_results[name].details.get("unscored_results") or {}
            for item_id in ids:
                points = [p for p in unscored.get(item_id, {}).get("points", []) if p.get("found") is None]
                if not points or any(p.get("reason") not in _SAME_REPLY_AGAIN for p in points):
                    return True
    return False


#: What to say when :func:`asking_again_can_help` is false.
NO_USE_ASKING_AGAIN = (
    "The judge did reply, but its quotes aren't in these answers word for word, or it left a point out. Asked "
    "again, it would most likely say the same."
)


def only_out_of_room(manager: ExperimentManager, run_or_group_id: str) -> bool:
    """Whether every answer that a run misses used up its limit of output tokens. Asked again, it would again."""
    try:
        errors = [
            str(row.get("error_message"))
            for record in _members(manager, run_or_group_id)
            for row in manager.load_performance(record.run_id).get("per_request_telemetry") or []
            if row.get("status") in ("failed", "timeout")
        ]
    except (KeyError, OSError, ValueError, OpenBenchError):
        return False
    return bool(errors) and all(error.startswith(NoRoomForAnswerError.START) for error in errors)


def resume_command(manager: ExperimentManager, run_or_group_id: str, *, marks: bool) -> str | None:
    """The command that gets a run's missing marks, or its missing answers. ``None`` if none can.

    The name of a key's variable isn't stored, and a report shows no full path. Where the command
    needs one, it has ``NAME`` or ``FOLDER`` in its place.
    """
    from openbench.cli import _resume_key_variable, _ResumeKeyVariableError

    try:
        records = _members(manager, run_or_group_id)
        if marks:
            records = [r for r in records if answers_without_mark(manager.load_evaluation(r.run_id))]
        elif any(r.execution_origin != "provider_executed" for r in records):
            return None  # OpenBench didn't ask this model, so it can't ask it again
    except (KeyError, OSError, ValueError, OpenBenchError):
        return None
    if not records:
        return None
    command = ["openbench", "runs", "resume", run_or_group_id, *(["--missing-marks"] if marks else [])]
    if not marks:
        try:
            _resume_key_variable(records[0].to_dict(), None)
        except _ResumeKeyVariableError:
            command += ["--api-key-env", "NAME"]
    try:
        evaluation_config_from_record(records[0])
    except JudgeKeyVariableError:
        command += ["--judge-api-key-env", "NAME"]
    except ConfigurationError:
        pass  # the command itself says what is wrong
    return command_line([*command, *folder_option(manager)])


def folder_option(manager: ExperimentManager) -> list[str]:
    """``--experiments-dir`` for a command on a page, if it is needed. A page shows no full path."""
    if manager.root.absolute() == Path.cwd() / "experiments":
        return []
    return ["--experiments-dir", "FOLDER" if manager.root.is_absolute() else str(manager.root)]


def folder_of(manager: ExperimentManager) -> list[str]:
    """``--experiments-dir`` for a command on the terminal, if it is needed (v0.6.1)."""
    return [] if manager.root.absolute() == Path.cwd() / "experiments" else ["--experiments-dir", str(manager.root)]


def what_to_fill_in(commands: Sequence[str]) -> list[str]:
    """A sentence for each word in these commands of :func:`resume_command` that only the user knows."""
    return [
        text for part, text in (
            (" --api-key-env NAME", "In --api-key-env, write the variable that holds the model's key."),
            (" --judge-api-key-env NAME", "In --judge-api-key-env, write the variable that holds the judge's key."),
            (" --experiments-dir FOLDER", "In --experiments-dir, write the folder with your runs."),
        ) if any(part in command for command in commands)
    ]


def mark_missing(
    manager: ExperimentManager,
    run_or_group_id: str,
    *,
    judge_api_key_env: str | None = None,
    max_cost: float | None = None,
    timeout_seconds: float | None = None,
) -> list[MarkedRun]:
    """Ask the judge of a run, or of every run of a group, about the answers without a mark.

    The judge, its instructions and the checklists have to be those of the run, or nothing is sent.
    ``max_cost`` is as for ``ExperimentManager.resume_run``: a limit for everything the run or its
    group has used so far, and the stored one if there is one. ``timeout_seconds`` is how long to wait
    for each reply, in place of the time that the run was started with. Returns one entry for each run that
    had such answers, and stops after the run in which the limit is reached.

    Whatever ends it early, the marks that came in and their cost are stored. Inside
    ``openbench.interrupt.finish_on_ctrl_c``, Ctrl+C waits for the answers on their way.
    """
    records = _members(manager, run_or_group_id)
    if not any(judge_metrics(list(manager.load_evaluation(r.run_id).aggregate_results)) for r in records):
        raise ConfigurationError(f"'{run_or_group_id}' was not marked by a judge, so there is no judge to ask again.")
    # Everything is checked for all runs before the first request.
    open_runs = [
        _OpenRun(manager, record, judge_api_key_env, timeout_seconds)
        for record in records
        if answers_without_mark(manager.load_evaluation(record.run_id))
    ]
    guard = _guard(manager, open_runs, max_cost) if open_runs else None
    done = []
    for run in open_runs:
        done.append(run.mark(guard))
        if stop_requested() or (guard is not None and guard.stopped):
            break
    return done


@contextmanager
def _undisturbed() -> Iterator[None]:
    """Leave out Ctrl+C for the moment in which the files of a run are written."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    usual = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, usual)


def mark_with_another_judge(
    manager: ExperimentManager,
    run_or_group_id: str,
    judge_model: str,
    *,
    judge_endpoint: str | None = None,
    judge_api_key_env: str | None = None,
    pricing_file: str | Path | None = None,
    max_cost: float | None = None,
    timeout_seconds: float | None = None,
    on_plan: Callable[[JudgePlan], None] | None = None,
) -> tuple[str, list[MarkedRun]]:
    """Let another judge mark every answer of a run or repeat group, and store that as a new one.

    Returns the new ID and one entry for each run. The model isn't asked: its answers, their cost and
    their times are taken over. The rubric, the checklists and the pass mark stay the same. The first
    run isn't changed. ``max_cost`` limits what this judge costs. ``timeout_seconds`` is how long to wait
    for each of its replies.

    ``on_plan`` is called before the first request. It can raise an error to stop here. After a stop,
    everything is stored, and :func:`mark_missing` asks this judge for the rest.
    """
    from openbench.answer_import import judge_calls

    records = _members(manager, run_or_group_id)
    ready = []
    for record in records:
        evaluation = manager.load_evaluation(record.run_id)
        if not judge_metrics(list(evaluation.aggregate_results)):
            raise ConfigurationError(
                f"'{run_or_group_id}' was not marked by a judge, so there is none to replace. To mark its answers with "
                "a judge, use 'openbench evaluate' or 'openbench import-answers'."
            )
        answers = ResponseLoader.load_file(manager._run_dir(record.run_id) / "responses.json")
        config = with_judge(
            evaluation_config_from_record(record, check_judge_key=False), model=judge_model, endpoint=judge_endpoint,
            api_key_env=judge_api_key_env, pricing_file=pricing_file,
        )
        config = with_judge_timeout(_with_judge_key_variable(config, None), timeout_seconds)
        ready.append((record, _tasks_of(record, evaluation), answers, config))
    guard = None
    if max_cost is not None:
        prices = [_prices_of(m) for *_, config in ready for m in Evaluator(config=config).metrics if m.name in JUDGE_METRICS]
        first = prices[0]
        if first is None or any(p is None or p.currency != first.currency for p in prices):
            raise JudgeNotLimitedError("--max-cost needs token prices for this judge. Give them with --pricing-file.")
        guard = SpendGuard(max_cost, first.currency)
    if on_plan is not None:
        evaluator = Evaluator(config=ready[0][3])
        old = manager.load_performance(records[0].run_id).get("cost_limit") or manager._limit_of_group(records[0]) or {}
        on_plan(JudgePlan(
            calls=judge_calls(evaluator, ready[0][1], [answers for _, _, answers, _ in ready]),
            evaluator=evaluator,
            max_cost=max_cost,
            old_limit=f"{format_cost_amount(old['limit'])} {old['currency']}" if old.get("limit") is not None else None,
            key_notes=judge_key_notes(ready[0][3]),
        ))
    group = new_repeat_group_id() if is_repeat_group_id(run_or_group_id) else None
    # Marked first and stored after that, so that a judge that never answers leaves no half of a group.
    marked = []
    for _, tasks, answers, config in ready:
        spent_before = guard.spent if guard is not None else 0.0
        evaluator = Evaluator(config=config, spend_guard=guard)
        # A judge that fails on every answer is an error at the first request for the first run only.
        # After that there are marks to keep.
        for metric in [m for m in evaluator.metrics if m.name in JUDGE_METRICS][0 if marked else 1:]:
            metric.earlier_marks = EarlierMarks(frozenset(task.id for task in tasks.records), {})
        evaluation = evaluator.evaluate(tasks, answers)
        if guard is not None:
            guard.count_open_requests()
        marked.append((evaluation, guard.to_dict(used_by_run=guard.spent - spent_before) if guard is not None else None))
    done = []
    with _undisturbed():
        for (record, _, answers, config), (evaluation, limit) in zip(ready, marked, strict=True):
            still = set().union(*answers_without_mark(evaluation).values())
            performance = manager.load_performance(record.run_id)
            # The limit of the first run was for that run. This one has its own, for its judge.
            performance.pop("cost_limit", None)
            execution = {k: v for k, v in record.execution_configuration.items() if k != "max_cost"}
            if limit is not None:
                performance["cost_limit"] = limit
                execution["max_cost"] = limit["limit"]
            now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
            stopped = stop_requested() or (guard is not None and guard.stopped)
            new = replace(
                record,
                # As for a run whose cost limit was reached before its last mark.
                status="partial" if still and stopped and record.status == "completed" else record.status,
                run_id=manager._new_run_id(),
                created_at=now,
                metric_configuration=redact_sensitive_data(config.to_dict()),
                execution_configuration=execution,
                aggregate_scores={name: round(a.score, 6) for name, a in evaluation.aggregate_results.items()},
                lineage={
                    **record.lineage, **({"repeat_group_id": group} if group else {}),
                    # Its marks didn't decide when a test with early looks stopped.
                    **({"looks": {**record.lineage["looks"], "other_judge": True}} if record.lineage.get("looks") else {}),
                },
            )
            folder = manager._run_dir(new.run_id)
            new = replace(new, run_dir=str(folder))
            folder.mkdir(parents=True)
            manager._write_run_artifacts(
                run_dir=folder, record=new, response_set=answers, eval_result=evaluation, perf_report=performance,
                logs=[
                    *_logs_of(manager, record),  # they say when the model gave these answers
                    {"timestamp": now, "event": "marked_by_another_judge", "answers_from_run": record.run_id},
                ],
            )
            given = sum(i.status == "evaluated" and i.is_valid_response and i.has_answer for i in evaluation.individual_results)
            done.append(MarkedRun(new, given, len(still), limit))
        if group:
            manager.rebuild_group_index(group)
    return group or done[0].record.run_id, done


def _logs_of(manager: ExperimentManager, record: ExperimentRecord) -> list[dict[str, Any]]:
    path = manager._run_dir(record.run_id) / "logs.jsonl"
    try:
        # Only "\n" ends an entry. A prompt can hold other line breaks.
        return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    except (OSError, ValueError):
        return []


def _tasks_of(record: ExperimentRecord, evaluation: EvaluationResult) -> Dataset:
    """The tasks of a stored run, or an error if they are gone or no longer the same."""
    if not record.dataset_path:
        raise ConfigurationError(f"Run '{record.run_id}' doesn't say where its tasks are, so no judge can be asked.")
    try:
        dataset = DatasetLoader.load(record.dataset_path)
    except OSError as exc:
        raise ConfigurationError(
            f"The tasks of run '{record.run_id}' can't be read, so no judge can be asked: {exc}. "
            "Run this from the folder in which you made the run."
        ) from exc
    ids = [item.id for item in evaluation.individual_results]
    if set(ids) != {task.id for task in dataset.records}:
        dataset = dataset.filter(ids=ids)
    if dataset.checksum != record.dataset_checksum:
        raise ConfigurationError(
            f"The tasks in {dataset.source_path} have changed since run '{record.run_id}'. New marks would follow "
            "other tasks or checklists than the run did, so nothing was sent. Start a new run instead."
        )
    return dataset


def _members(manager: ExperimentManager, run_or_group_id: str) -> list[ExperimentRecord]:
    if is_repeat_group_id(run_or_group_id):
        return list(manager.load_group(run_or_group_id)["members"])
    return [manager.load_run_record(run_or_group_id)]


def _judge_of(metric: BaseMetric) -> Any:
    """What makes the calls. The two checklist metrics can share one judge."""
    return getattr(metric, "checklist_judge", metric)


def _prices_of(metric: BaseMetric) -> PricingConfig | None:
    return getattr(_judge_of(metric), "pricing", None)


class _OpenRun:
    """A stored run with answers that have no mark, ready to ask its judge about them."""

    def __init__(
        self, manager: ExperimentManager, record: ExperimentRecord, judge_api_key_env: str | None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.manager = manager
        self.record = record
        self.evaluation = manager.load_evaluation(record.run_id)
        self.open = answers_without_mark(self.evaluation)
        dataset = _tasks_of(record, self.evaluation)
        self.tasks = {task.id: task for task in dataset.records}
        self.answers = ResponseLoader.load_file(manager._run_dir(record.run_id) / "responses.json").response_map
        config = with_judge_timeout(
            evaluation_config_from_record(record, judge_api_key_env=judge_api_key_env), timeout_seconds
        )
        every = Evaluator(config=config).metrics
        self.metrics = [m for m in every if m.name in JUDGE_METRICS and m.name in self.evaluation.aggregate_results]
        for metric in self.metrics:
            check_records(metric, dataset.records)
        check_same_instructions(self.metrics, self.evaluation, self.record.run_id)

    def mark(self, guard: SpendGuard | None) -> MarkedRun:
        """Ask the judge, and store the run with the marks that it now has."""
        before = set().union(*self.open.values())
        spent_before = guard.spent if guard is not None else 0.0
        items = [i for i in self.evaluation.individual_results if i.status == "evaluated" and i.is_valid_response and i.has_answer]
        pairs = [(self.tasks[i.id], self.answers[i.id]) for i in items]
        for metric in self.metrics:
            peers = [m.name for m in self.metrics if _judge_of(m) is _judge_of(metric)]
            metric.spend_guard = guard
            metric.earlier_marks = EarlierMarks(
                open_ids=frozenset(i for name in peers for i in self.open.get(name, ())),
                details=self._details(metric.name, items),
            )
        asked = []
        try:
            for metric in self.metrics:
                metric.prepare_items(pairs)
                asked.append(metric)
        finally:  # also after an error or a second Ctrl+C: what came in is paid for
            with _undisturbed():
                marked = self._store(asked, guard, spent_before, before)
        return marked

    def _store(
        self, asked: Sequence[BaseMetric], guard: SpendGuard | None, spent_before: float, before: set[str]
    ) -> MarkedRun:
        for metric in asked:
            self._put_results(metric)
        still = set().union(*answers_without_mark(self.evaluation).values())
        now = datetime.now(timezone.utc)
        performance = self.manager.load_performance(self.record.run_id)
        execution = dict(self.record.execution_configuration)
        if guard is not None:
            guard.count_open_requests()  # only after a second Ctrl+C are there any
            earlier = performance.get("cost_limit")
            used_before = float(earlier.get("used_by_run") or 0.0) if isinstance(earlier, dict) else 0.0
            performance["cost_limit"] = guard.to_dict(used_by_run=used_before + guard.spent - spent_before)
            execution["max_cost"] = guard.limit
        # A cost limit can stop a run after its last answer and before its last mark.
        finished = not still and self.record.failed_items == 0 and self.record.completed_items == self.record.total_items
        self.record = replace(
            self.record,
            status="completed" if finished else self.record.status,
            execution_configuration=execution,
            aggregate_scores={name: round(a.score, 6) for name, a in self.evaluation.aggregate_results.items()},
        )
        self.manager.update_evaluation(self.record, self.evaluation, performance, {
            "timestamp": now.replace(microsecond=0).isoformat(), "event": "missing_marks_asked_again",
            "answers": len(before), "still_without_mark": len(still),
        })
        return MarkedRun(self.record, len(before), len(still), performance.get("cost_limit"))

    def _details(self, name: str, items: Sequence[ItemEvaluationResult]) -> dict[str, dict[str, Any]]:
        unscored = self.evaluation.aggregate_results[name].details.get("unscored_results") or {}
        return {i.id: i.metrics[name].details if name in i.metrics else unscored.get(i.id, {}) for i in items}

    def _put_results(self, metric: BaseMetric) -> None:
        """Put a metric's results into the stored evaluation, as the evaluator would have."""
        name = metric.name
        results: dict[str, MetricResult | None] = {}
        for item in self.evaluation.individual_results:
            if item.right_refusal:  # the judge has nothing to say about it
                results[item.id] = item.metrics.get(name)
            elif item.status == "evaluated":
                results[item.id] = result = metric.compute_item(
                    self.tasks[item.id], "" if item.blocked_reason else self.answers[item.id]
                )
                if result is not None:
                    item.metrics[name] = result

        def aggregate(chosen: Sequence[ItemEvaluationResult]) -> tuple[AggregateMetricResult, int, int]:
            scored = [r for i in chosen if (r := results.get(i.id)) is not None]
            unscored = sum(i.id in results for i in chosen) - len(scored)
            return metric.aggregate(scored, len(chosen) - unscored), len(scored), unscored

        everything = self.evaluation.individual_results
        whole, scored, unscored = aggregate(everything)
        old = self.evaluation.aggregate_results[name].details
        if unscored:
            whole.details["unscored_items"] = unscored
        _add_up(metric, old, whole.details, unscored)
        self.evaluation.aggregate_results[name] = whole
        notes = []
        for breakdown, kind in (
            (self.evaluation.category_breakdown, "category"), (self.evaluation.difficulty_breakdown, "difficulty")
        ):
            for value, row in breakdown.items():
                part, part_scored, part_unscored = aggregate([i for i in everything if getattr(i, kind) == value])
                none = bool(part_unscored and not part_scored)
                row["metrics"][name] = None if none else round(part.score, 6)
                if none:
                    notes.append(
                        f"Metric '{name}' returned no result for any of the {part_unscored} item(s) in {kind} "
                        f"'{value}'; its score there is n/a, not 0.0."
                    )
        if unscored:
            notes.insert(0, f"Metric '{name}' returned no result for {unscored} item(s); they are left out of its "
                            "scores, which are therefore means over fewer items.")
            if not scored:
                notes.append(f"Metric '{name}' has no result for any response. Its overall score is shown as 0.0 and means n/a.")
        kept = [w for w in self.evaluation.warnings if not w.startswith((f"Metric '{name}' returned", f"Metric '{name}' has no"))]
        self.evaluation.warnings = kept + notes


def _add_up(metric: BaseMetric, old: dict[str, Any], new: dict[str, Any], unscored: int) -> None:
    """Count the judge's calls and cost over all times it was asked."""
    for key in _SUMS:
        if key in old or key in new:
            new[key] = int(old.get(key) or 0) + int(new.get(key) or 0)
    # Calls from before they were counted one by one: then neither sum holds, and both are left out.
    counted = "judge_used" in old or not old.get("judge_calls")
    for key in ("judge_used", "judge_used_at_most"):
        if key in new and counted:
            new[key] = round(float(old.get(key) or 0.0) + float(new[key]), 9)
        elif key in old and "judge_calls" in new:
            new[key] = old[key]
        else:
            new.pop(key, None)
    if "judge_failed_items" in old or "judge_failed_items" in new:
        new["judge_failed_items"] = unscored
    prices = _prices_of(metric)
    if prices is not None and "judge_prompt_tokens" in new:
        new["judge_estimated_cost"] = prices.estimate_cost(new["judge_prompt_tokens"], new["judge_completion_tokens"])


def check_same_instructions(metrics: Sequence[BaseMetric], stored: EvaluationResult, run_id: str) -> None:
    """Refuse new marks beside a run's own marks if its judge was told something else than it would be told now."""
    for metric in metrics:
        entries = [e for e in stored.metrics_used if isinstance(e, dict) and e.get("name") == metric.name]
        then = (entries[0].get("judge") or {}).get("prompt_sha256") if entries else None
        if then is not None and metric.name in JUDGE_METRICS and then != metric.config_summary()["judge"]["prompt_sha256"]:
            raise ConfigurationError(
                f"The instructions for the judge of '{metric.name}' have changed since run '{run_id}', "
                "so new marks wouldn't match the marks that are there. Nothing was sent. Start a new run instead."
            )


def keep_marks(evaluator: Evaluator, before: EvaluationResult | None, tasks: Dataset, run_id: str | None = None) -> None:
    """Let a run that grows keep its marks: its judge is only asked about answers without one.

    For a test with early looks (:mod:`openbench.looks`). A second opinion on an answer that a look has counted
    would change what that look saw. A judge that fails on every answer is no error here, because
    the answers are paid for and have to be stored.
    """
    if before is not None:
        check_same_instructions(evaluator.metrics, before, str(run_id))
    items = [] if before is None else [i for i in before.individual_results if i.status == "evaluated" and i.is_valid_response]
    for metric in evaluator.metrics:
        if metric.name not in JUDGE_METRICS:
            continue
        stored = before.aggregate_results.get(metric.name) if before is not None else None
        unscored = (stored.details.get("unscored_results") or {}) if stored is not None else {}
        metric.earlier_marks = EarlierMarks(
            open_ids=frozenset(task.id for task in tasks.records) - {i.id for i in items if metric.name in i.metrics},
            details={i.id: i.metrics[metric.name].details if metric.name in i.metrics else unscored.get(i.id, {}) for i in items},
        )


def add_up_judge_calls(evaluator: Evaluator, before: EvaluationResult | None, after: EvaluationResult) -> None:
    """Count what the judge was asked before into ``after``, once :func:`keep_marks` was used."""
    for metric in evaluator.metrics:
        if before is not None and metric.name in JUDGE_METRICS and metric.name in before.aggregate_results:
            details = after.aggregate_results[metric.name].details
            _add_up(
                metric, before.aggregate_results[metric.name].details, details, int(details.get("unscored_items") or 0)
            )


def _guard(manager: ExperimentManager, runs: Sequence[_OpenRun], max_cost: float | None) -> SpendGuard | None:
    """The cost limit for these runs: the one given, or the one that they were made with."""
    first = runs[0].record
    stored = manager.load_performance(first.run_id).get("cost_limit") or manager._limit_of_group(first) or {}
    limit = max_cost if max_cost is not None else stored.get("limit")
    if limit is None:
        return None
    metrics = [metric for run in runs for metric in run.metrics]
    currencies = [
        stored.get("currency"),
        (first.execution_configuration.get("pricing") or {}).get("currency"),
        *(prices.currency for metric in metrics if (prices := _prices_of(metric)) is not None),
    ]
    currency = next((c for c in currencies if c), None)
    for metric in metrics:
        prices = _prices_of(metric)
        if currency is None or prices is None or prices.currency.strip().upper() != currency.strip().upper():
            why = "it has no prices" if prices is None else f"its prices are in {prices.currency}"
            raise JudgeNotLimitedError(
                f"The cost limit can't count the judge of '{metric.name}', because {why}. A stored run keeps the "
                "prices it was started with. " + (
                    "Leave out --max-cost to ask the judge without a limit." if max_cost is not None
                    else "Nothing was sent, because this run has a limit."
                )
            )
    assert currency is not None
    config = ExecutionConfig(timeout_seconds=1, max_cost=float(limit), pricing=PricingConfig(0.0, 0.0, currency))
    return manager._guard_for_resume(first.run_id, config)
