"""Compare models on your own tasks in one go: plan, limit, run, verdict (v0.6.0).

:func:`plan_pick` works out what a comparison would do before anything is sent: how many requests
each model gets, how many calls the judge makes, what it could cost, and which services would see
the tasks. It refuses here what could otherwise only fail after the models have been paid.
:func:`run_pick` checks the plan's limit, asks one model after another and makes the verdict.

Given an experiments folder, the plan uses complete answers that are stored there instead of asking
again (:mod:`openbench.reuse`), and says so. Its cost only ever counts what would be sent now.

A plan makes no request and writes no file, so it can be used on its own.
"""

from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import urlparse

from openbench.evaluator import (
    EMPTY_COUNTS,
    EvaluationConfig,
    EvaluationResult,
    Evaluator,
    cut_off_note,
    empty_note,
)
from openbench.exceptions import ConfigurationError, OpenBenchError
from openbench.execution import ExecutionConfig
from openbench.interrupt import stop_requested
from openbench.judging import (
    CHECKLIST_METRICS,
    LOCAL_PROVIDERS,
    CostCeiling,
    is_ollama_cloud,
    judge_cost,
    judge_pace,
    judge_plans,
    key_in_words,
    no_key_note,
    takes_key_variable,
)
from openbench.lineage import validate_variant, variant_label
from openbench.metrics.number_match import parse_number
from openbench.performance import PricingConfig, format_cost_amount
from openbench.places import file_name
from openbench.reuse import AnswerDays, StartedRun, StoredAnswers, StoredRuns, days_of
from openbench.security import sanitize_error_message
from openbench.spend_guard import SpendGuard
from openbench.stats import BINARY_EXACT_MAX_N, mcnemar_exact
from openbench.verdict import _is_solved_or_not, decide

if TYPE_CHECKING:
    from openbench.adapters.base import BaseModelAdapter
    from openbench.cache import ResponseCache
    from openbench.dataset import Dataset
    from openbench.experiments import ExperimentManager, ExperimentRecord
    from openbench.metrics import BaseMetric
    from openbench.pick_looks import LookRun

#: Providers that refuse to send a request without an API key.
_KEY_NEEDED = ("anthropic", "gemini")
_KEY_NEEDED_HOSTS = ("api.openai.com",)
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PickModel:
    """One model to compare. ``provider`` already holds its settings; making it sends nothing."""

    provider: BaseModelAdapter
    pricing: PricingConfig | None = None
    #: Short name for this model's settings, so that one model can be compared with itself (#419).
    variant: str | None = None

    @property
    def label(self) -> str:
        return variant_label(f"{self.provider.provider_name}/{self.provider.model_name}", self.variant)


@dataclass(frozen=True)
class ModelPlan:
    """What one model would be asked, and the most that it and the judge of its answers can cost."""

    model: PickModel
    #: One for every task and repetition.
    answers: int
    ceiling: CostCeiling
    #: A stored run that is used as it is. Then there is nothing to ask and nothing to pay.
    stored: StoredAnswers | None = None
    #: Why a stored run of this model isn't used, if there is one.
    not_stored_because: str | None = None
    #: Answers that the cache already has, and from when. The judge still marks them.
    cached: int = 0
    cached_days: AnswerDays | None = None
    #: A stopped run of this model that is finished instead of starting a new one. Then ``cached``
    #: is the number of answers that it has.
    started: StartedRun | None = None

    @property
    def requests(self) -> int:
        return 0 if self.stored else self.answers - self.cached

    @property
    def judge_calls(self) -> int:
        return sum(plan.calls for plan in self.ceiling.judges)


class Destination(NamedTuple):
    """A service that would receive the tasks. ``key`` is the variable that holds its API key."""

    who: str
    where: str
    gets: str
    provider: str
    key: str | None

    def __str__(self) -> str:
        key = key_in_words(self.provider, self.key)
        return f"{self.who}: {self.gets}, at {self.where}{', ' if key else ''}{key}"


class StoredMarks(NamedTuple):
    """Replies of a judge that are stored in ``folder``. Where one fits, the judge isn't asked."""

    judge: str
    replies: int
    folder: str

    def __str__(self) -> str:
        return (
            f"{self.judge} (judge): {self.replies} of its replies are stored in {self.folder}. Where one fits, it is "
            "used, and the judge isn't asked."
        )


@dataclass(frozen=True)
class PickPlan:
    """A checked comparison that hasn't started. Made by :func:`plan_pick`."""

    dataset: Dataset
    models: tuple[ModelPlan, ...]
    evaluation: EvaluationConfig
    execution: ExecutionConfig
    metric: str
    tasks: int
    repetitions: int
    gap: float | None
    alpha: float
    resamples: int
    analysis_seed: int
    generation_base_seed: int | None
    max_cost: float | None
    destinations: tuple[Destination, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    #: What stops a real run apart from the cost limit, such as a missing API key.
    missing: tuple[str, ...] = field(default_factory=tuple)
    #: The command-line option that asks every model again.
    fresh_option: str = "--fresh"
    #: Files with a system prompt, and how many characters each has.
    prompt_files: tuple[tuple[str, int], ...] = field(default_factory=tuple)
    stored_marks: tuple[StoredMarks, ...] = field(default_factory=tuple)
    #: Keys that go to an address only because a file names both. A real run asks about them first.
    keys_to_confirm: tuple[str, ...] = field(default_factory=tuple)
    #: The plan and state of a test that may stop early. Made by :func:`openbench.pick_looks.plan_with_looks`.
    looks: LookRun | None = None

    @property
    def requests(self) -> int:
        return sum(m.requests for m in self.models)

    @property
    def judge_calls(self) -> int:
        return sum(m.judge_calls for m in self.models)

    @property
    def reuses_answers(self) -> bool:
        return any(m.stored or m.cached for m in self.models)

    @property
    def unpriced(self) -> list[str]:
        """Models and judges that would be asked something and have no price."""
        names = [m.model.label for m in self.models if m.ceiling.model is None and m.requests]
        names += [
            f"{plan.judge} (judge)" for m in self.models for plan in m.ceiling.judges
            if plan.calls and plan.pricing is None
        ]
        return list(dict.fromkeys(names))

    def _amounts(self) -> list[tuple[str, float]]:
        """``(currency, amount)`` of everything that has a price."""
        amounts = []
        for m in self.models:
            if m.ceiling.model is not None:
                amounts.append((str(m.ceiling.currency), float(m.ceiling.model["estimated_total_cost"])))
            amounts += [
                (plan.pricing.currency, judge_cost(plan))
                for plan in m.ceiling.judges if plan.calls and plan.pricing is not None
            ]
        return amounts

    @property
    def currencies(self) -> list[str]:
        return sorted({currency.strip().upper() for currency, _ in self._amounts()})

    @property
    def total(self) -> float | None:
        """The most that this can cost from now on, for all models and the judge together. What
        reused answers cost earlier isn't in it. ``None`` if a price is missing or the prices are in
        more than one currency."""
        if self.unpriced or len(self.currencies) > 1:
            return None
        return round(math.fsum(amount for _, amount in self._amounts()), 6)

    @property
    def unknown_costs(self) -> list[str]:
        """The part of :attr:`unpriced` that isn't on this computer, so it may cost something."""
        here = {service.who for service in self.destinations if "this computer" in service.where}
        return [name for name in self.unpriced if name not in here]

    def blockers(self) -> list[str]:
        """Why a real run would be refused before its first request. Empty when it can start."""
        found = list(self.missing)
        if self.max_cost is None:
            return found
        total = self.total
        if self.unpriced:
            found.append(
                f"the cost limit needs a price for every model and for the judge, and there is none for "
                f"{', '.join(self.unpriced)}. Add them to the pricing file, with prices of 0 for a model "
                "that costs nothing."
            )
        elif total is None:
            found.append(
                f"the cost limit can't be checked, because the prices are in {' and '.join(self.currencies)}. "
                "Amounts in different currencies are never added."
            )
        # Written so that a total that isn't a number is never within a limit.
        elif not total <= self.max_cost:
            judges = sum(judge_cost(plan) for m in self.models for plan in m.ceiling.judges if plan.calls)
            mostly_the_judge = (
                "Most of that is the judge, with each reply counted at its longest. In a test file, a lower max_tokens "
                "under judge brings it down. "
            ) if judges > total / 2 else ""
            found.append(
                f"this could cost up to {self._money(total)}, which is more than the limit of "
                f"{self._money(self.max_cost)}. {mostly_the_judge}Use fewer tasks, repetitions or models, fewer output tokens "
                "(--max-tokens, or max_tokens in a test file), or a higher limit."
            )
        return found

    def _money(self, amount: float) -> str:
        return " ".join([format_cost_amount(amount), *self.currencies])

    def to_dict(self) -> dict[str, Any]:
        """The plan as plain data. ``None`` stands for a cost that isn't known."""
        return {
            "schema_version": "0.6.0",
            "kind": "pick_plan",
            "tasks_from": file_name(self.dataset.source_path),
            "tasks": self.tasks,
            "repetitions": self.repetitions,
            "metric": self.metric,
            "gap": self.gap,
            "requests": self.requests,
            "judge_calls": self.judge_calls,
            "models": [
                {
                    "provider": m.model.provider.provider_name,
                    "model": m.model.provider.model_name,
                    **({"variant": m.model.variant} if m.model.variant else {}),
                    "answers": m.answers,
                    "requests": m.requests,
                    "answers_from_cache": m.cached,
                    "stored": {
                        "run": m.stored.identifier,
                        "answered_on": list(m.stored.days.days),
                        "cost_then": m.stored.cost,
                        "currency": m.stored.currency,
                        "judge_cost_then": m.stored.judge_cost,
                        "judge_currency": m.stored.judge_currency,
                    } if m.stored else None,
                    "stored_not_used_because": m.not_stored_because,
                    "cost_ceiling": m.ceiling.model["estimated_total_cost"] if m.ceiling.model else None,
                    "currency": m.ceiling.currency,
                    "judges": [
                        {
                            "judge": plan.judge,
                            "calls": plan.calls,
                            "cost_ceiling": judge_cost(plan) if plan.pricing else None,
                            "currency": plan.pricing.currency if plan.pricing else None,
                        }
                        for plan in m.ceiling.judges
                    ],
                }
                for m in self.models
            ],
            "cost_ceiling": self.total,
            "currency": self.currencies[0] if self.total is not None and self.currencies else None,
            "max_cost": self.max_cost,
            **({"looks": self._looks_as_data()} if self.looks else {}),
            "system_prompt_files": [{"file": file, "characters": length} for file, length in self.prompt_files],
            "stored_judge_replies": [marks._asdict() for marks in self.stored_marks],
            "sent_to": [
                {"who": service.who, "where": service.where, "gets": service.gets, "key_variable": service.key}
                for service in self.destinations
            ],
            "warnings": list(self.warnings),
            "blockers": self.blockers(),
        }

    def _looks_as_data(self) -> dict[str, Any]:
        assert self.looks is not None
        test = self.looks.test
        return {
            "test_id": test.test_id if self.looks.stored else None, "state": self.looks.state if self.looks.stored else "new",
            "looks": test.plan.looks, "after_tasks": list(test.plan.points), "looks_taken": self.looks.looks_taken,
            "earlier_tests": test.earlier_tests, "earlier_comparisons": test.earlier_comparisons,
            "known_tasks": test.known_tasks,
        }

    def lines(self) -> list[str]:
        """The plan for people to read."""
        times = f", {self.repetitions} times each" if self.repetitions > 1 else ""
        lines = [f"Plan: {len(self.models)} models on {self.tasks} tasks{times}"]
        if self.metric == "checklist_solved":
            lines.append("Solved means: a judge model finds enough of the checklist in the answer (checklist_solved)")
        elif self.metric == "accuracy":
            lines.append("Solved means: the sample answer appears in the reply (accuracy)")
        else:
            lines.append(f"Solved means: whatever the metric {self.metric} counts as solved")
        if self.gap is not None:
            lines.append(f"Smallest difference that matters to you: {_percentage_points(self.gap)}")
        if self.looks is not None:
            from openbench.pick_looks import plan_lines

            lines += plan_lines(self.looks)
        rows = [
            (m.model.label, "nothing to ask" if m.requests == 0 else f"{m.requests} requests",
             _stored_in_words(m.stored) if m.stored else
             _up_to(m.ceiling.model["estimated_total_cost"], m.ceiling.currency) if m.ceiling.model else "no price given")
            for m in self.models
        ]
        judges: dict[str, tuple[int, float | None, str | None]] = {}
        for m in self.models:
            for plan in m.ceiling.judges:
                calls, cost, _ = judges.get(plan.judge, (0, 0.0, None))
                price = judge_cost(plan) if plan.pricing else None
                judges[plan.judge] = (
                    calls + plan.calls,
                    None if cost is None or price is None else cost + price,
                    plan.pricing.currency if plan.pricing else None,
                )
        rows += [
            (f"{judge} (judge)", f"up to {calls} calls", "no price given" if cost is None else _up_to(round(cost, 6), currency))
            for judge, (calls, cost, currency) in judges.items()
        ]
        if self.total is not None and self.currencies:
            now = "Together now" if self.reuses_answers else "Together"
            rows.append((now, f"{self.requests + self.judge_calls} calls", f"up to {self._money(self.total)}"))
        widths = [max(len(row[i]) for row in rows) for i in (0, 1)]
        lines += [f"  {name:<{widths[0]}}  {calls:>{widths[1]}}  {cost}" for name, calls, cost in rows]
        if self._amounts():
            lines.append(
                "The amounts are estimates at your own prices: prompts are counted from above, and every reply at "
                "its longest. Requests that have to be repeated are not in them."
            )
            if self.max_cost is not None and self.total is not None:
                lines.append(
                    f"The limit of {self._money(self.max_cost)} holds for everything together. It is checked "
                    "before every request, and requests that have to be repeated count."
                )
        elif self.requests or self.judge_calls:
            lines.append("The cost isn't known, because no prices were given (--pricing-file).")
        for m in self.models:
            if m.started:
                lines.append(f"{m.model.label}: {m.cached} of {m.answers} answers are there from before the stop.")
            elif m.cached:
                lines.append(
                    f"{m.model.label}: {m.cached} of {m.answers} answers are in the cache, from {m.cached_days}. They "
                    "aren't asked for again."
                )
            if m.not_stored_because and m.requests:
                lines.append(f"{m.model.label}: stored answers aren't used, because {m.not_stored_because}.")
        if self.reuses_answers:
            lines.append(f"A hosted model can change behind the same name. {self.fresh_option} asks every model again.")
        lines += [str(marks) for marks in self.stored_marks]
        if self.destinations:
            lines.append("What is sent:")
            lines.append(f"  the tasks in {tasks_as_shown(self.dataset.source_path)}")
            lines += [f"  the system prompt in {file} ({length} characters)" for file, length in self.prompt_files]
        lines.append("Who gets your tasks:" if self.destinations else "Nobody gets your tasks: everything is stored.")
        lines += [f"  {service}" for service in self.destinations]
        lines += [f"Note: {warning}" for warning in self.warnings]
        return lines


def _stored_in_words(stored: StoredAnswers) -> str:
    text = f"{stored.answers} stored answers from {stored.days}"
    then = []
    if stored.cost is not None:
        then.append(f"{format_cost_amount(stored.cost)} {stored.currency}")
    if stored.judge_cost is not None:
        most = "up to " if stored.judge_part_cached else ""
        then.append(f"{most}{format_cost_amount(stored.judge_cost)} {stored.judge_currency} for the judge")
    return f"{text}, paid then: {' and '.join(then)}" if then else text


def _percentage_points(gap: float) -> str:
    text = f"{100 * gap:.6g}"
    return f"{text} percentage point{'' if text == '1' else 's'}"


def _up_to(amount: Any, currency: str | None) -> str:
    return f"up to {format_cost_amount(amount)} {currency}"


def choose_metric(dataset: Dataset, metric: str | None = None) -> tuple[str, list[str]]:
    """Return the metric that decides what counts as solved, and all metrics to compute.

    Without ``metric``: ``checklist_solved`` when every task has a checklist, ``accuracy`` when
    none has. A mix is refused, because one result needs one way of scoring.
    """
    if metric is None:
        without = [record.id for record in dataset if not record.checklist]
        if without and len(without) < len(dataset):
            raise ConfigurationError(
                f"{len(dataset) - len(without)} of {len(dataset)} tasks have a checklist and the others don't "
                f"(for example '{without[0]}'). All tasks have to be scored in one way: give every task a "
                "checklist, or name a metric that fits all of them."
            )
        metric = "accuracy" if without else "checklist_solved"
    metric = metric.strip().lower()
    return metric, list(CHECKLIST_METRICS) if metric == "checklist_solved" else [metric]


def plan_pick(
    dataset: Dataset,
    models: Sequence[PickModel],
    evaluation: EvaluationConfig,
    *,
    metric: str,
    gap: float | None = None,
    repetitions: int = 1,
    execution: ExecutionConfig | None = None,
    generation_base_seed: int | None = None,
    max_cost: float | None = None,
    alpha: float = 0.05,
    resamples: int = 10_000,
    analysis_seed: int = 0,
    reuse_from: ExperimentManager | None = None,
    cache: ResponseCache | None = None,
    earlier: Sequence[StoredAnswers | StartedRun | None] = (),
) -> PickPlan:
    """Check a comparison and work out its requests, judge calls and cost, without sending anything.

    ``evaluation`` names the metrics and holds the judge's options and prices
    (:func:`openbench.judging.with_judge`); ``metric`` is the one that says solved or not solved.
    ``execution`` applies to every model alike, each with its own prices. Only :func:`run_pick`
    needs ``gap``.

    ``reuse_from`` is where complete stored answers may be taken from; without it, every model is
    asked. ``cache`` is the answer cache that the run will use, to leave out what it already has.
    ``earlier`` is what a stopped run already has, one entry for each model: it is used or finished.

    Raises :class:`ConfigurationError` for a comparison that can't give a verdict. A cost above
    ``max_cost`` doesn't raise here, so that the plan can be shown: see :meth:`PickPlan.blockers`.
    """
    # Imported here, because the command line imports every command, and `pick` is one.
    from openbench.cli import _estimate_model_cost

    if len(models) < 2:
        hint = ". Separate the names with a space" if any("," in m.provider.model_name for m in models) else ""
        raise ConfigurationError(f"a comparison needs at least two models{hint}")
    seen: set[tuple[Any, ...]] = set()
    settings: dict[tuple[Any, ...], str] = {}
    for model in models:
        p = model.provider
        identity = (p.provider_name, p.model_name, p.model_version, getattr(p, "endpoint", None), model.variant)
        if identity in seen:
            raise ConfigurationError(f"the model {model.label} is named twice")
        seen.add(identity)
        validate_variant(model.variant)
        # The same settings would also get the same answers from the cache, and look like a tie.
        same = (
            json.dumps(p.reproducibility_metadata(), sort_keys=True, default=str),
            getattr(p, "endpoint", None), getattr(p, "system_prompt", None),
        )
        if same in settings:
            raise ConfigurationError(f"{settings[same]} and {model.label} are the same model with the same settings")
        settings[same] = model.label
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
        raise ConfigurationError("repetitions must be a whole number, 1 or more")
    if max_cost is None and execution is not None:
        max_cost = execution.max_cost
    if max_cost is not None and not (math.isfinite(max_cost) and max_cost >= 0):
        raise ConfigurationError("the cost limit must be a number, 0 or more")
    if metric not in evaluation.metric_names:
        raise ConfigurationError(f"the metric '{metric}' is not among the metrics to compute")
    # An unknown metric, a judge that can't be made, and tasks it can't score all stop here.
    evaluator = Evaluator(config=evaluation)
    if not _is_solved_or_not(metric):
        raise ConfigurationError(
            f"the metric '{metric}' doesn't say solved or not solved, and the verdict needs that. Use "
            "checklist_solved for tasks with a checklist, or accuracy or exact_match for tasks with an answer."
        )
    scorer = next(m for m, name in zip(evaluator.metrics, evaluation.metric_names, strict=True) if name == metric)
    without = [
        record.id for record in evaluator._apply_configured_filters(dataset)
        if record.checklist and not record.has_reference and not scorer.has_own_reference(record)
    ]
    if without and scorer.needs_reference:
        raise ConfigurationError(
            f"the metric '{metric}' compares with a sample answer, and {len(without)} of {len(dataset)} tasks have only "
            f"a checklist (for example '{without[0]}'). Leave the metric out, so that a judge marks the checklists."
        )
    evaluator.check_dataset(dataset)
    records = evaluator._apply_configured_filters(dataset)
    if len(records) < 2:
        raise ConfigurationError(f"a comparison needs at least two tasks, and there is {len(records)}")
    unscorable = _try_metric(scorer, records)
    # A trial verdict on two invented tasks: a wrong gap, alpha or resamples is told now.
    decide(
        {"a": {"1": 1.0, "2": 0.0}, "b": {"1": 0.0, "2": 1.0}},
        gap=0.5 if gap is None else gap, alpha=alpha, resamples=resamples, analysis_seed=analysis_seed,
    )

    execution = execution or ExecutionConfig()
    stored_runs = StoredRuns(reuse_from) if reuse_from is not None else None
    # The cache keeps the answers of each repeat group apart, so it only helps a single run.
    use_cache = cache is not None and execution.use_cache and repetitions == 1
    plans = []
    for number, model in enumerate(models):
        provider = model.provider
        answers = len(records) * repetitions
        before = earlier[number] if earlier else None
        started = before if isinstance(before, StartedRun) else None
        stored, why_not = (before, None) if isinstance(before, StoredAnswers) else stored_runs.find(
            provider, evaluator=evaluator, tasks=records, repetitions=repetitions,
            generation_base_seed=generation_base_seed, variant=model.variant,
        ) if stored_runs else (None, None)
        if stored:
            plans.append(ModelPlan(model, answers, CostCeiling(None), stored=stored))
            continue
        cached = _in_cache(records, provider, cache, generation_base_seed) if cache is not None and use_cache else {}
        to_ask = [r for r in records if r.id not in cached] * repetitions
        if started:
            done = (*started.answered, *[frozenset[str]()] * (repetitions - len(started.answered)))
            to_ask = [r for seen in done for r in records if r.id not in seen]
        max_tokens = int(provider.generation_config.max_tokens)
        cost, note = None, ""
        if model.pricing is not None:
            cost, note = _estimate_model_cost(
                to_ask, pricing=model.pricing, repeat_count=1, max_tokens=max_tokens,
                provider_name=provider.provider_name,
                prov_cfg={"system_prompt": getattr(provider, "system_prompt", None)},
            )
        judges = judge_plans(
            evaluator.metrics, records.records, max_response_tokens=max_tokens, repetitions=repetitions
        )
        plans.append(ModelPlan(
            model, answers, CostCeiling(cost, note, tuple(judges)), not_stored_because=why_not,
            cached=answers - len(to_ask), cached_days=days_of(cached.values()), started=started,
        ))

    judge_adapters = _judge_adapters(evaluator)
    services = [
        (m.model.label, m.model.provider,
         "the tasks and the system prompt" if getattr(m.model.provider, "system_prompt", None) else "the tasks")
        for m in plans if m.requests
    ]
    asked = {plan.judge for m in plans for plan in m.ceiling.judges if plan.calls}
    services += [
        (f"{name} (judge)", judge, "the tasks and every answer")
        for name, judge in judge_adapters.items() if name in asked
    ]
    missing, warnings = _key_notes(services)
    warnings += unscorable + _size_warnings(len(models), len(records), alpha)
    if metric == "accuracy" and all(parse_number(record.expected_answer or "") is not None for record in records):
        warnings.append(
            "Every sample answer is a number. The metric number_match compares numbers by value, so 12.50 counts for "
            "12.5. accuracy looks for the number as it is written."
        )
    for m in plans:
        for selected in evaluator.metrics:
            warnings += selected.evaluation_warnings(m.model.provider.model_name)
    return PickPlan(
        dataset=dataset, models=tuple(plans), evaluation=evaluator.config, execution=execution, metric=metric,
        tasks=len(records), repetitions=repetitions, gap=gap, alpha=alpha, resamples=resamples,
        analysis_seed=analysis_seed, generation_base_seed=generation_base_seed, max_cost=max_cost,
        destinations=tuple(destination(who, provider, gets) for who, provider, gets in services),
        stored_marks=stored_marks(evaluator, asked),
        warnings=tuple(dict.fromkeys(warnings)), missing=tuple(missing),
    )


def _in_cache(
    records: Dataset, provider: BaseModelAdapter, cache: ResponseCache, seed: int | None
) -> dict[str, str]:
    """The tasks whose answer is in the cache, with the time it was given."""
    if seed is not None and provider.generation_config.seed != seed:
        provider = provider.with_generation_seed(seed)  # as the run itself does
    found = {}
    for record in records:
        entry = cache.get(
            provider_name=provider.provider_name, model_name=provider.model_name,
            model_version=provider.model_version, dataset_name=records.name, dataset_version=records.version,
            record_id=record.id, prompt=record.prompt, generation_config=provider.inference_config,
        )
        if entry is not None:
            found[record.id] = entry.cached_at
    return found


def _try_metric(scorer: BaseMetric, records: Dataset) -> list[str]:
    """Score an invented answer to every task, to find tasks that the metric can never score.

    ``number_match``, for example, has no result when the expected answer isn't a number. Only for
    built-in metrics without a judge: they cost nothing, and a plugin may call a service.
    """
    if scorer.needs_checklist or not type(scorer).__module__.startswith("openbench.metrics."):
        return []
    without = []
    for record in records:
        try:
            if scorer.compute_item(record, "an answer") is None:
                without.append(record.id)
        except OpenBenchError as exc:
            raise ConfigurationError(f"the metric '{scorer.name}' can't score task '{record.id}': {exc}") from exc
    if not without:
        return []
    message = (
        f"the metric '{scorer.name}' can't score {len(without)} of {len(records)} tasks (for example "
        f"'{without[0]}'), because their sample answer doesn't fit it"
    )
    if len(records) - len(without) < 2:
        raise ConfigurationError(message)
    return [f"{message}. They are paid for and don't count."]


def _judge_adapters(evaluator: Evaluator) -> Mapping[str, BaseModelAdapter]:
    """The judge models behind the selected metrics, by name."""
    found = {}
    for scorer in evaluator.metrics:
        judge = getattr(scorer, "checklist_judge", None)
        adapter = judge.model if judge is not None else getattr(scorer, "judge", None)  # llm_judge
        if adapter is not None and hasattr(adapter, "provider_name"):
            found[f"{adapter.provider_name}/{adapter.model_name}"] = adapter
    return found


def _where(provider: BaseModelAdapter) -> str:
    """Where a provider sends its prompts, in words."""
    return place_of(provider.provider_name, getattr(provider, "endpoint", None), provider.model_name)


def place_of(provider: str, endpoint: str | None, model: str) -> str:
    """Where a model gets its prompts, in words. ``endpoint`` is the address that is really used."""
    if not endpoint:
        return "this computer" if provider.strip().lower() in LOCAL_PROVIDERS else "a place its plugin decides"
    local = urlparse(str(endpoint)).hostname in _LOCAL_HOSTS
    if local and is_ollama_cloud(model):
        return f"{endpoint} (a cloud model: passed on to Ollama's servers)"
    return f"{endpoint} (this computer)" if local else str(endpoint)


def tasks_as_shown(source: str | Path | None) -> str:
    """Where the tasks are, written the way this computer writes paths. A plugin's name stays as it is.

    A dataset made in Python can have a ``Path`` there, or nothing.
    """
    text = str(source or "")
    if not text:
        return "the dataset"
    return text if text.startswith("plugin:") else str(Path(text))


def destination(who: str, provider: BaseModelAdapter, gets: str) -> Destination:
    """Say where a provider sends its prompts, and with which key."""
    name = provider.provider_name
    return Destination(
        who, _where(provider), gets, name, getattr(provider, "_api_key_env", None)
    )


def count_stored_replies(cache: ResponseCache, name: str) -> int:
    """How many replies of the model ``PROVIDER/NAME`` a cache has."""
    return sum(row["entries"] for row in cache.stats()["by_model"] if f"{row['provider']}/{row['model']}" == name)


def stored_marks(evaluator: Evaluator, asked: Collection[str]) -> tuple[StoredMarks, ...]:
    """The judges of ``asked`` that have stored replies, with their number and folder."""
    from openbench.cache import ResponseCache
    from openbench.metrics.llm_judge import JUDGE_CACHE_DIR

    found = {}
    for scorer in evaluator.metrics:
        judge = getattr(scorer, "checklist_judge", None) or scorer  # llm_judge is its own judge
        adapter = getattr(judge, "model", None) or getattr(judge, "judge", None)
        name = f"{getattr(adapter, 'provider_name', '')}/{getattr(adapter, 'model_name', '')}"
        if name not in asked or not hasattr(judge, "cache_dir"):
            continue
        folder = str(judge.cache_dir or JUDGE_CACHE_DIR)
        if (name, folder) not in found:
            found[name, folder] = count_stored_replies(ResponseCache(cache_dir=folder), name)
    return tuple(StoredMarks(name, replies, folder) for (name, folder), replies in found.items() if replies)


def _key_option(who: str) -> str:
    option = "--judge-api-key-env" if who.endswith(" (judge)") else "--api-key-env"
    return f"{option}, or with api_key_env in a test file"


def _no_key_sent(who: str, provider: BaseModelAdapter) -> str:
    """Why no API key was sent, as a sentence after another one, or ``""`` if there was one."""
    variable = getattr(provider, "_api_key_env", None)
    if not variable:
        return f" No key was sent, because none is named for this address. Name its variable with {_key_option(who)}."
    if not os.environ.get(variable, "").strip():
        return f" No key was sent, because the environment variable {variable} isn't set."
    return ""


def _key_notes(services: Sequence[tuple[str, BaseModelAdapter, str]]) -> tuple[list[str], list[str]]:
    """Return what is certain to fail without an API key, and what may fail."""
    missing, warnings = [], []
    for who, provider, _ in services:
        variable = getattr(provider, "_api_key_env", None)
        endpoint = getattr(provider, "endpoint", None)
        if not variable:
            note = no_key_note(who, provider.provider_name, endpoint, option=_key_option(who))
            warnings += [note] if note else []
            continue
        if os.environ.get(variable, "").strip():
            continue
        host = urlparse(str(endpoint)).hostname if endpoint else None
        if provider.provider_name in _KEY_NEEDED or host in _KEY_NEEDED_HOSTS:
            missing.append(f"{who} needs an API key, and the environment variable {variable} isn't set.")
        elif host and host not in _LOCAL_HOSTS:
            warnings.append(f"{who} gets no API key, because the environment variable {variable} isn't set.")
    return missing, warnings


def _size_warnings(models: int, tasks: int, alpha: float) -> list[str]:
    pairs = models * (models - 1) // 2
    fewest = next(n for n in count(1) if pairs * (mcnemar_exact(n, 0).p_value or 1.0) <= alpha)
    if tasks < fewest:
        return [
            f"With {models} models, {tasks} tasks are too few to find any model better: it takes at least {fewest}, "
            "and usually many more."
        ]
    if tasks > BINARY_EXACT_MAX_N:
        return [f"With more than {BINARY_EXACT_MAX_N} tasks a tie can't be confirmed, only a difference."]
    return []


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelRun:
    """What came of one model."""

    label: str
    #: The stored run (``run_...``) or repeat group (``grp_...``). ``None`` if nothing was stored.
    identifier: str | None
    answered: int
    expected: int
    #: Why answers are missing, if some are.
    error: str | None = None
    #: The cost limit or Ctrl+C came during this model, so some answers or their marks are missing.
    cut_short: bool = False
    #: Answers that the judge couldn't mark.
    unmarked: int = 0
    #: The provider didn't accept the API key.
    key_refused: bool = False
    #: The judge as a whole failed, so answers have no mark. The same command asks it again.
    judge_failed: bool = False
    #: How many answers reached the limit of output tokens, in a sentence, if any did.
    cut_off: str | None = None
    #: How many answers have no text, in a sentence, if any do (v0.6.1).
    empty: str | None = None

    @property
    def how_far(self) -> str:
        """``"3 of 8 answered"``, and how many were marked if the judge is what failed."""
        text = f"{self.answered} of {self.expected} answered"
        return f"{text}, {self.answered - self.unmarked} marked" if self.unmarked else text

    @property
    def is_complete(self) -> bool:
        return self.identifier is not None and self.answered == self.expected and not (self.cut_short or self.judge_failed)


@dataclass(frozen=True)
class PickResult:
    """The runs of a comparison and, if at least two models gave answers, the verdict on them."""

    experiment_id: str
    runs: tuple[ModelRun, ...]
    #: From :func:`openbench.report_verdict.verdict_report`. ``None`` when there is no verdict.
    report: dict[str, Any] | None
    #: What went wrong apart from single requests, in sentences.
    problems: tuple[str, ...] = ()
    #: Something ended it before every model was asked everything: Ctrl+C, the cost limit, a refused
    #: key, or a judge that failed on every call. Failed requests alone don't.
    stopped: bool = False
    #: It was Ctrl+C. Then there is no verdict, and no problem to explain.
    interrupted: bool = False

    @property
    def is_complete(self) -> bool:
        return self.report is not None and not self.stopped and not self.problems and all(run.is_complete for run in self.runs)

    @property
    def compared(self) -> list[str]:
        """The stored runs that the verdict is about: every model that answered something.

        A model that the cost limit cut short, or whose judge failed, is left out when at least two
        others remain. Only tasks that every model answered count, so it would take tasks away from
        the finished ones. One without a single mark is always left out.
        """
        useful = [run for run in self.runs if run.identifier is not None and run.answered > run.unmarked]
        whole = [run for run in useful if not (run.cut_short or run.judge_failed)]
        return [str(run.identifier) for run in (whole if len(whole) >= 2 else useful)]


def run_pick(
    plan: PickPlan,
    manager: ExperimentManager,
    *,
    cache: ResponseCache | None = None,
    experiment_id: str | None = None,
    on_progress: Callable[[str], None] | None = None,
    spend_guard: SpendGuard | None = None,
) -> PickResult:
    """Ask every model of ``plan``, one after another, and return the verdict.

    Raises :class:`ConfigurationError` before the first request if :meth:`PickPlan.blockers` has
    something to say, or if the plan has no gap. A model that fails on some or all tasks doesn't
    stop the others. A judge that fails does: the next model would be paid for and then meet the
    same error. So does an error outside the requests. All runs share one ``experiment_id``.

    ``plan.max_cost`` is one limit for all models and the judge. It is checked again before every
    request (:mod:`openbench.spend_guard`). When it is reached, nothing more is sent, and the
    verdict is made from the answers that are there. ``spend_guard`` is one that already knows what
    an earlier part of the run cost (:func:`spend_guard_for`).

    Inside :func:`openbench.interrupt.finish_on_ctrl_c`, Ctrl+C ends it early, and what was answered
    is stored.

    A plan with looks (:mod:`openbench.pick_looks`) asks both models part after part and may stop early.
    """
    from openbench.report_verdict import verdict_report

    if plan.gap is None:
        raise ConfigurationError("a verdict needs a gap, the smallest difference that matters to you")
    blockers = plan.blockers()
    if blockers:
        raise ConfigurationError(" ".join(blockers))
    if plan.looks is not None:
        from openbench.pick_looks import run_with_looks

        return run_with_looks(plan, manager, on_progress=on_progress)
    experiment_id = experiment_id or f"pick_{uuid.uuid4().hex[:12]}"
    tell = on_progress or (lambda message: None)

    runs: list[ModelRun] = []
    problems: list[str] = []
    guard = spend_guard or spend_guard_for(plan)
    before = guard.spent if guard is not None else 0.0
    not_asked: list[str] = []
    for number, step in enumerate(plan.models, start=1):
        head = f"Model {number} of {len(plan.models)}: {step.model.label}"
        if step.stored:
            tell(f"{head}, {step.stored.answers} stored answers from {step.stored.days} -> {step.stored.identifier}")
            runs.append(ModelRun(step.model.label, step.stored.identifier, step.answers, step.answers))
            continue
        if problems or stop_requested():
            not_asked.append(step.model.label)
            runs.append(ModelRun(step.model.label, None, 0, step.answers, "not asked"))
            continue
        tell(f"{head}, {step.requests} requests")
        run, failure = _ask(step, plan, manager, cache, experiment_id, guard, tell)
        runs.append(run)
        if guard is not None and guard.stopped:
            problems.append(guard.message())
            if failure is not None:  # a higher limit alone wouldn't help
                problems.append(f"{run.label}: {failure}")
        elif run.key_refused:
            no_key = _no_key_sent(run.label, step.model.provider)
            problems.append(
                f"Stopped, because {run.label} asks for an API key.{no_key}" if no_key else
                f"Stopped, because the API key for {run.label} wasn't accepted."
            )
        elif failure is not None:
            problems.append(f"Stopped at {run.label}: {failure}")
    if not_asked and problems:
        problems[0] += f" Not asked: {', '.join(not_asked)}."
    interrupted = stop_requested() and not problems and not all(run.is_complete for run in runs)
    if guard is not None and not guard.stopped:
        tell(guard.cost_line(before=before, without=plan.unknown_costs))

    result = PickResult(
        experiment_id, tuple(runs), None, tuple(problems), stopped=bool(problems) or interrupted, interrupted=interrupted
    )
    if interrupted:
        return result
    if len(result.compared) < 2:
        problems.append("No verdict: fewer than two models gave answers that could be scored.")
        return replace(result, problems=tuple(problems))
    try:
        report = verdict_report(
            _arms(manager, result.compared), manager, gap=plan.gap, metric=plan.metric, alpha=plan.alpha,
            resamples=plan.resamples, analysis_seed=plan.analysis_seed,
            prices={
                run.identifier: step.model.pricing for run, step in zip(result.runs, plan.models, strict=True)
                if run.identifier is not None and step.model.pricing is not None
            },
        )
    except OpenBenchError as exc:
        problems.append(f"No verdict: {sanitize_error_message(str(exc))}")
        return replace(result, problems=tuple(problems))
    return replace(result, report=report)


def spend_guard_for(
    plan: PickPlan, *, spent: float = 0.0, assumed: float = 0.0, budget_id: str | None = None
) -> SpendGuard | None:
    """What counts the money of ``plan``, and stops it at its limit if it has one.

    ``None`` when nothing has a price, or when prices are in more than one currency: those are never
    added. With a limit, the blockers of the plan have made sure that every price is covered.
    """
    if len(plan.currencies) != 1:
        return None
    return SpendGuard(
        plan.max_cost, plan.currencies[0], already_spent=spent, already_assumed=assumed, budget_id=budget_id
    )


def _arms(manager: ExperimentManager, identifiers: Sequence[str]) -> list[Any]:
    from openbench.paired import ComparisonArm

    return [ComparisonArm.from_experiments(manager, identifier) for identifier in identifiers]


def _key_was_refused(record: ExperimentRecord) -> bool:
    try:
        logs = (Path(record.run_dir) / "logs.jsonl").read_text(encoding="utf-8")
        return any(json.loads(line).get("key_refused") is True for line in logs.split("\n") if line.strip())
    except (OSError, ValueError):
        return False


def refused_keys(plan: PickPlan) -> list[str]:
    """Models and judges whose provider doesn't accept the API key, in sentences.

    Asks each provider for its list of models, once for each address and key. That costs nothing
    and sends no task, so a wrong key is known before the first model is paid for. A provider that
    gives its list to anyone, or has none, isn't noticed here: then the run stops at its first
    refusal.
    """
    asked = {judge.judge for m in plan.models for judge in m.ceiling.judges if judge.calls}
    services = [(m.model.label, m.model.provider) for m in plan.models if m.requests]
    services += [
        (f"{name} (judge)", judge)
        for name, judge in _judge_adapters(Evaluator(config=plan.evaluation)).items() if name in asked
    ]
    found = []
    seen = set()
    for who, provider in services:
        variable = getattr(provider, "_api_key_env", None)
        account = (provider.provider_name, getattr(provider, "endpoint", None), variable)
        if not takes_key_variable(provider.provider_name) or account in seen:
            continue
        seen.add(account)
        health = provider.check_connection()
        if not health.available and "was rejected (HTTP 401)" in health.message:
            found.append(f"{who}: {health.message}{_no_key_sent(who, provider)}")
    return found


def _ask(
    step: ModelPlan,
    plan: PickPlan,
    manager: ExperimentManager,
    cache: ResponseCache | None,
    experiment_id: str,
    guard: SpendGuard | None,
    tell: Callable[[str], None],
) -> tuple[ModelRun, str | None]:
    """Run one model. The second value is an error that would hit the next model too."""
    from openbench.experiments import first_run_error, judge_failure

    stored: list[ExperimentRecord] = []
    failure: str | None = None
    unmarked = 0
    judge_failed = False
    judge_error: str | None = None
    cut_off: str | None = None
    empty: str | None = None
    try:
        if step.started:
            stored, evaluations = _finish(step.started, step, plan, manager, cache, guard)
        else:
            evaluations = manager.execute_repeated(
                plan.dataset,
                step.model.provider,
                plan.repetitions,
                generation_base_seed=plan.generation_base_seed,
                evaluation_config=plan.evaluation,
                execution_config=replace(plan.execution, pricing=step.model.pricing, max_cost=plan.max_cost),
                cache=cache,
                experiment_id=experiment_id,
                on_repetition=stored.append,
                spend_guard=guard,
                variant=step.model.variant,
            ).evaluations
        unmarked = sum(
            item.status == "evaluated" and item.is_valid_response and plan.metric not in item.metrics
            for evaluation in evaluations for item in evaluation.individual_results
        )
        cut_off = cut_off_note(
            (item for evaluation in evaluations for item in evaluation.individual_results),
            step.model.provider.generation_config.max_tokens,
        )
        empty = empty_note((item for evaluation in evaluations for item in evaluation.individual_results), called=EMPTY_COUNTS)
        found = next((text for text in map(judge_failure, evaluations) if text), None)
        if found is not None:
            judge_failed, failure = True, found.rstrip(".") + "."
        judge_error = next((
            str(aggregate.details["judge_first_error"]) for evaluation in evaluations
            for aggregate in evaluation.aggregate_results.values() if aggregate.details.get("judge_first_error")
        ), None)
    except (OpenBenchError, OSError) as exc:
        failure = sanitize_error_message(str(exc)).rstrip(".") + "."
    answered = sum(record.completed_items for record in stored)
    error = (None if judge_failed else failure) or next((e for e in map(first_run_error, stored) if e), None)
    identifier = (stored[0].repeat_group_id or stored[0].run_id) if stored else None
    cut_short = (stop_requested() or (guard is not None and guard.stopped)) and (answered < step.answers or unmarked > 0)
    if failure is not None and not stored and cache is not None and plan.repetitions == 1:
        # An error like a full disk leaves no stored run. The answers are in the cache.
        records = Evaluator(config=plan.evaluation)._apply_configured_filters(plan.dataset)
        answered = unmarked = len(_in_cache(records, step.model.provider, cache, plan.generation_base_seed))
    run = ModelRun(
        step.model.label, identifier, answered, step.answers, error, cut_short, unmarked,
        key_refused=any(map(_key_was_refused, stored)), judge_failed=judge_failed, cut_off=cut_off, empty=empty,
    )
    if (failure is None or judge_failed) and not stop_requested():
        tell(f"  {answered} of {step.answers} answered -> {identifier}")
        if error and not run.is_complete:
            tell(f"  {step.answers - answered} not answered. First error: {error}")
        if empty:
            tell(f"  {empty}")
        if cut_off:
            tell(f"  {cut_off}")
        why = f" First error of the judge: {judge_error}" if judge_error else ""
        if judge_failed:
            pass  # the caller says how
        elif unmarked and cut_short:
            tell(f"  {unmarked} answered but not scored: the cost limit stopped the judge.{why}")
        elif unmarked:
            tell(f"  {unmarked} answered but not scored: the judge gave no clear result.{why}")
    return run, failure


def _finish(
    started: StartedRun,
    step: ModelPlan,
    plan: PickPlan,
    manager: ExperimentManager,
    cache: ResponseCache | None,
    guard: SpendGuard | None,
) -> tuple[list[ExperimentRecord], list[EvaluationResult]]:
    """Ask only for what a stopped run doesn't have yet."""
    options = (plan.evaluation.metric_options or {}).values()
    judge_key = next((str(o["api_key_env"]) for o in options if o.get("api_key_env")), None)
    pace = judge_pace(plan.evaluation)  # as it is now: the first run may have stopped because it was wrong
    if started.identifier.startswith("grp_"):
        group = manager.resume_group(
            started.identifier, step.model.provider, cache=cache, judge_api_key_env=judge_key,
            max_cost=plan.max_cost, spend_guard=guard, judge_pace=pace,
        )
        return group.records, group.evaluations
    record, evaluation, _ = manager.resume_run(
        started.identifier, step.model.provider, cache=cache, judge_api_key_env=judge_key,
        max_cost=plan.max_cost, spend_guard=guard, judge_pace=pace,
    )
    return [record], [evaluation]
