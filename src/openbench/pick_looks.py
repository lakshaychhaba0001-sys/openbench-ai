"""Run a comparison that may stop early: ``openbench pick --looks N`` (v0.6.0).

:func:`plan_with_looks` makes the plan of :func:`openbench.pick.plan_pick` with looks: how many tasks, in
which random order, and when both models are looked at. :func:`run_with_looks` asks part after part and
stops at the first look that settles it. What a look means is in :mod:`openbench.looks`.

What keeps the looks valid:

* The number of tasks, the looks, the gap and the order are stored before the first request.
* A look comes only when both models have been asked every task up to it. A stop in between, with
  Ctrl+C or by the cost limit, is never a look, and the same command goes on where it stopped.
* No answer from another test is used, neither from a stored run nor from the cache. Its result may be
  known already, and an order could then be picked until one gives the winner that is wanted.
* The same command on a finished test shows its result again and asks nothing. Only ``--fresh`` starts
  another test, and that one says how many of these tasks the models had answered before
  (:mod:`openbench.look_history`).
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import shutil
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.cache import ResponseCache
from openbench.exceptions import ConfigurationError, OpenBenchError
from openbench.filewrite import is_link, write_text
from openbench.interrupt import stop_requested
from openbench.judging import comparable_options
from openbench.lineage import RunLineage, asked_settings, new_repeat_group_id, record_content_hashes
from openbench.look_history import earlier_answers, model_key, pair_key, question_of
from openbench.looks import (
    SCHEMA_VERSION,
    LookTest,
    LookView,
    look_of,
    stored_test,
    tested_before,
)
from openbench.missing_marks import answers_without_mark
from openbench.reuse import _NOT_AN_ANSWER_SETTING, StartedRun, _masked, _plain, describe_stored
from openbench.security import sanitize_error_message
from openbench.stats.sequential import BETTER, CONTINUE, TIED, plan_looks
from openbench.verdict import outcomes_from_arms

if TYPE_CHECKING:
    from openbench.dataset import Dataset
    from openbench.evaluator import EvaluationConfig, EvaluationResult
    from openbench.experiments import ExperimentManager, ExperimentRecord
    from openbench.pick import ModelPlan, ModelRun, PickModel, PickPlan, PickResult
    from openbench.spend_guard import SpendGuard

#: Folder in the experiments root with one small file for every test with looks.
_TESTS = "look_tests"
_TEST_ID = re.compile(r"looks_[0-9a-f]{12}")
#: ``open`` is a test that didn't say how it ended: it is still going, or the computer went off.
OPEN, STOPPED, FINISHED = "open", "stopped", "finished"


class LookTestStillOpenError(ConfigurationError):
    """The last run of this test didn't say how it ended, so it may still be going."""


@dataclass(frozen=True)
class LookRun:
    """What is stored about a test with looks, from before its first request."""

    test: LookTest
    #: What makes it the same test: the tasks, the models and their settings, the marking and the plan.
    fingerprint: str
    #: The two models and their settings alone, to find earlier tests of them.
    models: str
    #: A checksum of every task's question, to find earlier tests of the same tasks. IDs can repeat in other files.
    questions: tuple[str, ...] = ()
    state: str = OPEN
    #: Looks that were taken.
    looks_taken: int = 0
    #: The run or repeat group of each model. ``None`` before its first answers.
    runs: tuple[str | None, str | None] = (None, None)
    #: What it cost so far, by its own count, and the part of it that no provider reported.
    spent: float = 0.0
    assumed: float = 0.0
    currency: str | None = None
    budget_id: str | None = None
    #: When it was planned, in UTC.
    started_at: str = ""
    #: Whether it is on disk, and not only planned.
    stored: bool = False
    #: The newest test with this fingerprint when a new one was planned, and its state. Not stored.
    after: tuple[str, str] | None = None

    def store(self, manager: ExperimentManager) -> LookRun:
        folder = _tests_folder(manager)
        path = folder / f"{self.test.test_id}.json"
        data = {
            "schema_version": SCHEMA_VERSION,
            **{key: value for key, value in asdict(self).items() if key not in ("test", "stored", "after")},
            "test": self.test.to_dict(0),
        }
        try:
            folder.mkdir(parents=True, exist_ok=True)
            write_text(path, json.dumps(data, indent=2) + "\n")
        except OSError as exc:
            raise ConfigurationError(f"cannot write to {folder}: {exc}") from None
        return replace(self, stored=True)


def _tests_folder(manager: ExperimentManager) -> Path:
    return _not_a_link(manager.root / _TESTS)


def _not_a_link(folder: Path) -> Path:
    """The folder, or an error. Through a link, a folder that somebody sent could have files elsewhere changed."""
    if is_link(folder):
        raise ConfigurationError(
            f"{folder} is a link to another place, so nothing is read from it or written there. Remove the link and try again."
        )
    return folder


def _answers_folder(run: LookRun, manager: ExperimentManager, model: int | None = None) -> Path:
    """Where a test keeps the answers of the part it is asking, until they are in its runs.

    A cache for this test alone. Without it, a computer that goes off would lose answers that are paid for.
    """
    folder = _not_a_link(_tests_folder(manager) / f"{run.test.test_id}-answers")
    return folder if model is None else _not_a_link(folder / str(model))


def _has_answers(run: LookRun, manager: ExperimentManager) -> bool:
    """Whether somebody can have seen an answer of this test, also if it was stopped before its first look."""
    for identifier in run.runs:
        members = _members(manager, identifier)
        # A run that is gone was there once, and could be read.
        if identifier is not None and (not members or any(record.completed_items for record in members)):
            return True
    return any(path.is_file() for path in _answers_folder(run, manager).rglob("*"))


def _runs_show_all(run: LookRun, manager: ExperimentManager) -> bool:
    """Whether the runs of a test hold every answer that it got.

    Not if one is gone or can't be read, or if the computer went off: then the last answers are only in
    the folder of :func:`_answers_folder`.
    """
    for number, identifier in enumerate(run.runs):
        members = _members(manager, identifier)
        if identifier is not None and not members:
            return False
        answered = set()
        try:
            for record in members:
                items = manager.load_evaluation(record.run_id).individual_results
                answered |= {item.id for item in items if item.model_response is not None}
            for path in _answers_folder(run, manager, number).glob("*.jsonl"):
                if any(json.loads(line)["record_id"] not in answered for line in path.read_text(encoding="utf-8").splitlines()):
                    return False
        except (OpenBenchError, OSError, KeyError, TypeError, ValueError):
            return False
    return True


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _stored_tests(manager: ExperimentManager) -> list[LookRun]:
    """Every stored test that can be read, oldest first."""
    found = []
    for path in _tests_folder(manager).glob("*.json"):
        # The name is part of paths that are written to and deleted, so it has to be one that was made here.
        if not _TEST_ID.fullmatch(path.stem) or is_link(path):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            first, second = data["runs"]
            if data["test"]["test_id"] != path.stem or not all(isinstance(i, str | None) for i in (first, second)):
                continue
            found.append(LookRun(
                LookTest.from_dict(data["test"]), str(data["fingerprint"]), str(data["models"]),
                tuple(data["questions"]), str(data["state"]), int(data["looks_taken"]), (first, second), float(data["spent"]), float(data["assumed"]),
                data["currency"], data["budget_id"], _utc(datetime.fromisoformat(data["started_at"])), stored=True,
            ))
        except (OSError, ValueError, TypeError, KeyError, AttributeError, ConfigurationError):
            continue
    return sorted(found, key=lambda run: (run.started_at, run.test.test_id))


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


def _sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _model_settings(model: PickModel) -> dict[str, Any]:
    provider = model.provider
    settings = asked_settings(_plain(provider.reproducibility_metadata()))
    masked = _masked(settings)
    if masked:
        raise ConfigurationError(
            f"--looks can't be used with {model.label}: a setting there looks like a password or key ({', '.join(masked)}) "
            "and isn't stored. A test that was stopped couldn't be finished with the same settings."
        )
    return {
        # Without the variant's name, so that another name doesn't hide an earlier test.
        "key": model_key(provider.provider_name, provider.model_name, provider.model_version, settings),
        "provider": provider.provider_name, "model": provider.model_name, "version": provider.model_version,
        "endpoint": str(getattr(provider, "endpoint", None)), "variant": model.variant,
        "settings": {k: v for k, v in settings.items() if k not in _NOT_AN_ANSWER_SETTING},
    }


def plan_with_looks(
    dataset: Dataset,
    models: Sequence[PickModel],
    evaluation: EvaluationConfig,
    *,
    metric: str,
    looks: int,
    manager: ExperimentManager,
    fresh: bool = False,
    go_on: bool = False,
    order_seed: int | None = None,
    **options: Any,
) -> PickPlan:
    """Plan a comparison of two models that stops as soon as a look settles it.

    ``options`` are those of :func:`openbench.pick.plan_pick`, except the ones that reuse answers. If the
    same test was stopped, the plan goes on with it, and if it is finished, nothing is asked. ``fresh``
    starts a new test in both cases. ``go_on`` goes on with one that didn't say how it ended; without it,
    :class:`LookTestStillOpenError` is raised. ``order_seed`` fixes the random order, for tests of your
    own code; without it, it is drawn anew for every test.
    """
    from openbench.pick import plan_pick

    if len(models) > 2:
        raise ConfigurationError(
            f"--looks works for two models only, and there are {len(models)}. With more models, each pair would need "
            "looks of its own, and that isn't built yet. Leave --looks out, or compare two of them."
        )
    if options.get("gap") is None:
        raise ConfigurationError("--looks needs the gap before anything else, because the plan of the looks depends on it")
    for name in ("reuse_from", "cache", "earlier"):
        if options.pop(name, None):
            raise ConfigurationError("a test with early looks can't use answers from elsewhere")
    plan = plan_pick(dataset, models, evaluation, metric=metric, **options)
    records = plan.dataset.records
    try:
        look_plan = plan_looks(plan.tasks, looks, gap=float(options["gap"]), alpha=plan.alpha)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"--looks {looks}: {exc}") from exc

    hashes = record_content_hashes(records)
    settings = [_model_settings(model) for model in models]
    marking = plan.evaluation.to_dict()
    keys = (settings[0]["key"], settings[1]["key"])
    pair = pair_key(keys)
    fingerprint = _sha256({
        "tasks": hashes, "models": [{k: v for k, v in s.items() if k != "key"} for s in settings],
        "metric": metric, "metrics": list(plan.evaluation.metric_names),
        "options": {name: comparable_options(_plain(value)) for name, value in (marking.get("metric_options") or {}).items()},
        "normalization": _plain(marking["normalization"]), "repetitions": plan.repetitions,
        "generation_seed": plan.generation_base_seed, "tasks_planned": look_plan.tasks, "looks": look_plan.looks,
        "gap": look_plan.gap, "alpha": look_plan.alpha,
    })
    before = _stored_tests(manager)
    same = [run for run in before if run.fingerprint == fingerprint]
    last = same[-1] if same else None
    if go_on and (last is None or last.state == FINISHED or fresh):
        raise ConfigurationError("There is no test with these settings that waits to be finished.")
    if last is not None and not fresh:
        if last.state == OPEN and not go_on:
            raise LookTestStillOpenError(
                "The last run of this test didn't say how it ended: it may still be running in another window, or the "
                "computer went off."
            )
        return _go_on(plan, last, dataset, models, evaluation, manager, metric=metric, options=options)
    questions = tuple(sorted({question_of(record.prompt) for record in records}))
    # Not only tests that were looked at: the answers of a test that was stopped can be read too.
    seen = earlier_answers(manager, models=keys, questions=[question_of(record.prompt) for record in records], tests={
        run.test.test_id: run.questions for run in before
        if run.models == pair and _has_answers(run, manager) and not _runs_show_all(run, manager)
    })
    test = LookTest.draw(
        f"looks_{uuid.uuid4().hex[:12]}", look_plan, metric, [record.id for record in records],
        seed=secrets.randbits(63) if order_seed is None else order_seed, earlier_tests=seen.tests,
        earlier_comparisons=seen.comparisons, known_tasks=seen.tasks,
    )
    warnings = (tested_before(look_plan.tasks, seen.tasks, seen.tests, seen.comparisons),) if seen else ()
    now = datetime.now(timezone.utc)
    if before:  # the newest one counts, also if the clock is coarse or was set back
        now = max(now, datetime.fromisoformat(before[-1].started_at) + timedelta(microseconds=1))
    after = (last.test.test_id, last.state) if last is not None else None
    return _with(plan, LookRun(test, fingerprint, pair, questions, started_at=_utc(now), after=after), warnings)


def _with(plan: PickPlan, run: LookRun, warnings: tuple[str, ...] = ()) -> PickPlan:
    return replace(
        plan, looks=run, warnings=(*plan.warnings, *warnings), execution=replace(plan.execution, use_cache=True)
    )


def _go_on(
    plan: PickPlan,
    run: LookRun,
    dataset: Dataset,
    models: Sequence[PickModel],
    evaluation: EvaluationConfig,
    manager: ExperimentManager,
    *,
    metric: str,
    options: dict[str, Any],
) -> PickPlan:
    """The plan for the rest of a stored test, or one with nothing to ask if it is finished."""
    from openbench.pick import plan_pick

    earlier: list[Any] = []
    for identifier in run.runs:
        members = _members(manager, identifier)
        # A test that was looked at has every repetition. Asked again under the same name, it would get a second chance.
        gone = identifier is not None and (not members or (run.looks_taken and len(members) < plan.repetitions))
        if gone or (run.state == FINISHED and not members):
            raise ConfigurationError(
                f"Runs of this test are gone from {manager.root}, so it can't go on, and its result can't be shown. "
                "Use --fresh to start a new test."
            )
        if not members:
            earlier.append(None)
        elif run.state == FINISHED:
            earlier.append(describe_stored(manager, str(identifier), members, metric=metric))
        else:
            answered = {
                record.repetition_index: frozenset(
                    item.id for item in manager.load_evaluation(record.run_id).individual_results
                    if item.status == "evaluated"
                ) for record in members
            }
            earlier.append(StartedRun(
                str(identifier), tuple(answered.get(i, frozenset()) for i in range(plan.repetitions))
            ))
    warnings: tuple[str, ...] = ()
    if run.state == OPEN and plan.max_cost is not None:
        warnings = ("What was sent right before the last run ended without a word isn't counted in the cost limit.",)
    return _with(plan_pick(dataset, models, evaluation, metric=metric, earlier=earlier, **options), run, warnings)


def _members(manager: ExperimentManager, identifier: str | None) -> list[ExperimentRecord]:
    if identifier is None:
        return []
    if identifier.startswith("grp_"):
        return sorted(manager.list_runs(repeat_group_id=identifier), key=lambda r: r.repetition_index)
    try:
        return [manager.load_run_record(identifier)]
    except (KeyError, OpenBenchError, OSError):
        return []


def plan_lines(run: LookRun) -> list[str]:
    """What the plan says about the looks, before the first request."""
    plan = run.test.plan
    points = ", ".join(map(str, plan.points[:-1]))
    if run.state == FINISHED:
        return [
            f"This test is finished, after look {run.looks_taken} of {plan.looks}. Its result is shown again, and nothing "
            "is asked. --fresh starts a new test, which gives luck another chance."
        ]
    lines = [
        f"May stop early: {plan.looks} looks, after {points} and {plan.tasks} tasks, in a random order. The first look "
        "that settles it ends the test, and the rest isn't asked. The amounts below are for all tasks.",
        "All looks together share the usual error rate. So a close case can stay open that one look at the end would "
        "have settled.",
    ]
    if not run.stored:
        lines.append(
            "Answers from earlier runs aren't used, because you may already know their result. So tasks that these models "
            "have answered before are asked again, and paid for again."
        )
    if run.stored:
        lines.append(f"Going on with a test that was stopped. Looks taken so far: {run.looks_taken}.")
    return lines


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def run_with_looks(
    plan: PickPlan,
    manager: ExperimentManager,
    *,
    on_progress: Callable[[str], None] | None = None,
) -> PickResult:
    """Ask both models part after part until a look settles the test, and return the verdict.

    Called by :func:`openbench.pick.run_pick`, which has checked the plan. The verdict is always the
    one that ``openbench verdict`` gives for the stored runs.
    """
    from openbench.pick import ModelRun, PickResult, _no_key_sent, spend_guard_for

    run = plan.looks
    assert run is not None
    tell = on_progress or (lambda message: None)
    test = run.test
    if run.state == FINISHED:
        done = [
            ModelRun(step.model.label, identifier, step.stored.answers, step.stored.answers)
            for step, identifier in zip(plan.models, run.runs, strict=True) if step.stored
        ]
        return _with_report(PickResult(test.test_id, tuple(done), None), plan, manager)
    _still_the_same(run, manager)
    for number in range(2):  # a link is refused before anything is sent
        _answers_folder(run, manager, number)

    known = bool(plan.currencies) and run.currency == plan.currencies[0]
    spent, assumed = _used(run, manager) if known else (0.0, 0.0)
    guard = spend_guard_for(plan, spent=spent, assumed=assumed, budget_id=run.budget_id if known else None)
    before = guard.spent if guard is not None else 0.0

    def note(**changes: Any) -> None:
        nonlocal run
        assert run is not None
        if guard is not None:
            changes |= {
                "spent": guard.spent, "assumed": guard.assumed, "currency": guard.currency, "budget_id": guard.budget_id,
            }
        run = replace(run, **changes).store(manager)

    note(state=OPEN)
    results: list[ModelRun | None] = [None, None]
    problems: list[str] = []
    view: LookView | None = None
    try:
        # The last look is taken again if nothing more was asked since: failed requests may have an answer now.
        begun = max((r.total_items for i in run.runs for r in _members(manager, i)), default=0)
        first = next(j for j, tasks in enumerate(test.plan.points, start=1) if tasks >= begun)
        for look in range(first, test.plan.looks + 1):
            tasks = test.tasks_at(look)
            tell(f"Part {look} of up to {test.plan.looks}: both models up to {len(tasks)} of {test.plan.tasks} tasks")
            for number, step in enumerate(plan.models):
                result, failure, nothing_new = _ask_part(number, step, plan, manager, run, tasks, guard)
                results[number] = result
                identifiers = list(run.runs)
                identifiers[number] = result.identifier or run.runs[number]
                note(runs=(identifiers[0], identifiers[1]))
                problem = _problem(result, failure, guard, nothing_new)
                if problem:
                    if result.key_refused:
                        problem += _no_key_sent(result.label, step.model.provider)
                    problems.append(problem)
                if problems or stop_requested():
                    break
                tell(f"  {result.label}: {result.answered} of {result.expected} answered -> {result.identifier}")
                if result.empty:
                    tell(f"  {result.empty}")
                if result.cut_off:
                    tell(f"  {result.cut_off}")
                if result.answered < result.expected:
                    tell(f"  {result.expected - result.answered} not answered. First error: {result.error}")
            if problems or stop_requested():
                break
            view = _look(plan, manager, run)
            if view is None:
                problems.append("Stopped, because the stored runs no longer fit the plan of this test. They were changed since.")
                break
            note(looks_taken=max(look, run.looks_taken))
            if view.outcome != CONTINUE:
                if view.gaps_could_settle:
                    how = "not settled, but results that are still missing could change that."
                elif look == test.plan.looks:
                    how = "the test is over."
                else:
                    how = f"this settles it, so the other {test.plan.tasks - len(tasks)} tasks aren't asked."
                tell(f"Look {look} of {test.plan.looks}: {how}")
                break
            # No numbers here: a test that is stopped and started anew at the right moment would be worthless.
            tell(f"Look {look} of {test.plan.looks}: not settled yet, so the test goes on.")
    except BaseException:
        note(state=STOPPED)
        raise
    settled = view is not None and view.outcome in (BETTER, TIED)
    # After the last look, results that are still missing can settle it, and the same command asks for them.
    over = settled or (view is not None and view.outcome != CONTINUE and not view.gaps_could_settle)
    interrupted = stop_requested() and not problems and not over
    note(state=FINISHED if over else STOPPED)
    if over:
        shutil.rmtree(_answers_folder(run, manager), ignore_errors=True)
    if guard is not None and not guard.stopped:
        tell(guard.cost_line(before=before, without=plan.unknown_costs))
    outcome = PickResult(
        test.test_id,
        tuple(
            r or ModelRun(step.model.label, run.runs[i], 0, len(test.tasks_at(1)) * plan.repetitions, "not asked")
            for i, (r, step) in enumerate(zip(results, plan.models, strict=True))
        ),
        None, tuple(problems), stopped=bool(problems) or interrupted, interrupted=interrupted,
    )
    return outcome if interrupted else _with_report(outcome, plan, manager)


def _problem(result: ModelRun, failure: str | None, guard: SpendGuard | None, nothing_new: bool) -> str | None:
    """Why the test can't go on after this part, or ``None``."""
    if guard is not None and guard.stopped:
        return guard.message() + (f" {result.label}: {failure}" if failure else "")
    if result.key_refused:
        return f"Stopped, because the API key for {result.label} wasn't accepted."
    if failure is not None:
        return f"Stopped at {result.label}: {failure}"
    if nothing_new and not stop_requested():
        if result.answered < result.expected:
            return f"Stopped, because {result.label} answered none of these tasks. First error: {result.error}"
        return f"Stopped, because the judge marked none of the new answers of {result.label}."
    return None


def _still_the_same(run: LookRun, manager: ExperimentManager) -> None:
    """Raise if another window has changed this test, or started the same one, since it was planned."""
    now = next((r for r in reversed(_stored_tests(manager)) if r.fingerprint == run.fingerprint), None)
    changed = now != run if run.stored else ((now.test.test_id, now.state) if now is not None else None) != run.after
    if changed:
        raise ConfigurationError("this test was started in another window in the meantime, so nothing was sent")


def _used(run: LookRun, manager: ExperimentManager) -> tuple[float, float]:
    """What the test has cost so far, also if ``runs resume`` has asked for something in between."""
    used = (run.spent, run.assumed)
    for identifier in run.runs:
        for record in _members(manager, identifier):
            limit = manager.load_performance(record.run_id).get("cost_limit")
            if isinstance(limit, dict) and limit.get("budget_id") == run.budget_id:
                used = max(used, (float(limit.get("used_in_all") or 0.0), float(limit.get("counted_at_most") or 0.0)))
    return used


def _ask_part(
    number: int,
    step: ModelPlan,
    plan: PickPlan,
    manager: ExperimentManager,
    run: LookRun,
    tasks: Sequence[str],
    guard: SpendGuard | None,
) -> tuple[ModelRun, str | None, bool]:
    """Ask one model everything up to the next look that it has no answer for, in every repetition.

    Its runs grow: they always hold the tasks asked so far, and the answers that are there stay. The
    second value is an error that would hit the next model too. The third says that nothing came of
    the tasks that are new in this part: the model answered none, or the judge marked none.
    """
    from openbench.evaluator import EMPTY_COUNTS, ResponseLoader, cut_off_note, empty_note
    from openbench.experiments import _is_finished, first_run_error, judge_failure
    from openbench.pick import ModelRun, _key_was_refused

    part = plan.dataset.filter(ids=list(tasks))
    before = {record.repetition_index: record for record in _members(manager, run.runs[number])}
    marked_before = sum(
        item.status == "evaluated" and (not item.is_valid_response or plan.metric in item.metrics)
        for record in before.values() for item in manager.load_evaluation(record.run_id).individual_results
    )
    larger = any(i not in before or before[i].total_items < len(tasks) for i in range(plan.repetitions))
    group = None
    if plan.repetitions > 1:
        group = run.runs[number] or new_repeat_group_id()
    stored: list[ExperimentRecord] = []
    evaluations: list[EvaluationResult] = []
    failure = judged = None
    for index in range(plan.repetitions):
        record = before.get(index)
        if record is not None and record.total_items >= len(tasks) and _is_finished(record):
            evaluation = manager.load_evaluation(record.run_id)
            if not answers_without_mark(evaluation):
                stored.append(record)
                evaluations.append(evaluation)
                continue
        # The run says which two models the test is about, so that it is found when its own file is gone.
        block = {**run.test.to_dict(number), "models": run.models}
        seed = plan.generation_base_seed
        if record is not None:
            lineage = RunLineage.from_dict(record.lineage)
        elif group is not None:
            lineage = RunLineage.for_repetition(
                group, index, plan.repetitions, generation_base_seed=seed, experiment_id=run.test.test_id,
                variant=step.model.variant, looks=block,
            )
        else:
            lineage = RunLineage(
                generation_base_seed=seed, repetition_seed=seed, experiment_id=run.test.test_id,
                variant=step.model.variant, looks=block,
            )
        try:
            answers = {}
            if record is not None and record.completed_items:
                answers = ResponseLoader.load_file(manager._run_dir(record.run_id) / "responses.json").response_item_map
            new, evaluation, _ = manager.execute_and_record(
                part, step.model.provider, plan.evaluation,
                replace(plan.execution, pricing=step.model.pricing, max_cost=plan.max_cost),
                cache=ResponseCache(cache_dir=_answers_folder(run, manager, number)),
                run_id=record.run_id if record is not None else None, existing_responses=answers, lineage=lineage,
                spend_guard=guard, stored_metric_configuration=dict(record.metric_configuration) if record else None,
            )
        except (OpenBenchError, OSError) as exc:
            failure = sanitize_error_message(str(exc)).rstrip(".") + "."
            if record is not None:
                stored.append(record)
            break
        stored.append(new)
        evaluations.append(evaluation)
        judged = judge_failure(evaluation)
        if judged is not None:
            failure = judged.rstrip(".") + "."
        if stop_requested() or judged is not None or (guard is not None and guard.stopped):
            break
    answered = sum(record.completed_items for record in stored)
    expected = len(tasks) * plan.repetitions
    unmarked = sum(
        item.status == "evaluated" and item.is_valid_response and plan.metric not in item.metrics
        for evaluation in evaluations for item in evaluation.individual_results
    )
    cut = (stop_requested() or (guard is not None and guard.stopped)) and (answered < expected or unmarked > 0)
    return ModelRun(
        step.model.label, (group or stored[0].run_id) if stored else None, answered, expected,
        (None if judged else failure) or next((e for e in map(first_run_error, stored) if e), None), cut, unmarked,
        key_refused=any(map(_key_was_refused, stored)), judge_failed=judged is not None,
        empty=empty_note((item for evaluation in evaluations for item in evaluation.individual_results), called=EMPTY_COUNTS),
        cut_off=cut_off_note(
            (item for evaluation in evaluations for item in evaluation.individual_results),
            step.model.provider.generation_config.max_tokens,
        ),
    ), failure, (larger or not marked_before) and answered - unmarked <= marked_before


def _look(plan: PickPlan, manager: ExperimentManager, run: LookRun) -> LookView | None:
    from openbench.pick import _arms

    arms = _arms(manager, [str(identifier) for identifier in run.runs])
    found = stored_test(arms, metric=plan.metric, gap=run.test.plan.gap, alpha=run.test.plan.alpha)
    if found is None:
        return None
    outcomes, _ = outcomes_from_arms(arms, plan.metric, with_looks=True)
    return look_of(found, outcomes)


def _with_report(result: PickResult, plan: PickPlan, manager: ExperimentManager) -> PickResult:
    from openbench.pick import _arms
    from openbench.report_verdict import verdict_report

    identifiers = [run.identifier for run in result.runs]
    if len(identifiers) < 2 or None in identifiers:
        return replace(result, problems=(*result.problems, "No verdict: the first look hasn't come yet."))
    try:
        report = verdict_report(
            _arms(manager, [str(identifier) for identifier in identifiers]), manager, gap=float(plan.gap or 0.0),
            metric=plan.metric, alpha=plan.alpha, resamples=plan.resamples, analysis_seed=plan.analysis_seed,
            prices={
                run.identifier: step.model.pricing for run, step in zip(result.runs, plan.models, strict=True)
                if run.identifier is not None and step.model.pricing is not None
            },
        )
    except OpenBenchError as exc:
        return replace(result, problems=(*result.problems, f"No verdict: {sanitize_error_message(str(exc))}"))
    return replace(result, report=report)
