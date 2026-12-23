"""Compare models on your own tasks in one go: plan, limit, run, verdict (v0.6.0).

:func:`plan_pick` works out what a comparison would do before anything is sent: how many requests
each model gets, how many calls the judge makes, what it could cost, and which services would see
the tasks. It refuses here what could otherwise only fail after the models have been paid.
:func:`run_pick` checks the plan's limit, asks one model after another and makes the verdict.

A plan makes no request and writes no file, so it can be used on its own.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import count
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from openbench.evaluator import EvaluationConfig, Evaluator
from openbench.exceptions import ConfigurationError
from openbench.execution import ExecutionConfig
from openbench.judging import CHECKLIST_METRICS, CostCeiling, judge_cost, judge_plans
from openbench.performance import PricingConfig, format_cost_amount
from openbench.stats import BINARY_EXACT_MAX_N, mcnemar_exact
from openbench.verdict import _is_solved_or_not, _points, decide

if TYPE_CHECKING:
    from openbench.adapters.base import BaseModelAdapter
    from openbench.dataset import Dataset

#: Providers that refuse to send a request without an API key.
_KEY_NEEDED = ("anthropic", "gemini")
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PickModel:
    """One model to compare. ``provider`` already holds its settings; making it sends nothing."""

    provider: BaseModelAdapter
    pricing: PricingConfig | None = None

    @property
    def label(self) -> str:
        return f"{self.provider.provider_name}/{self.provider.model_name}"


@dataclass(frozen=True)
class ModelPlan:
    """What one model would be asked, and the most that it and the judge of its answers can cost."""

    model: PickModel
    requests: int
    ceiling: CostCeiling

    @property
    def judge_calls(self) -> int:
        return sum(plan.calls for plan in self.ceiling.judges)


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
    #: ``(who, where, what they get)`` for every service that would receive the tasks.
    destinations: tuple[tuple[str, str, str], ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    #: What stops a real run apart from the cost limit, such as a missing API key.
    missing: tuple[str, ...] = field(default_factory=tuple)

    @property
    def requests(self) -> int:
        return sum(m.requests for m in self.models)

    @property
    def judge_calls(self) -> int:
        return sum(m.judge_calls for m in self.models)

    @property
    def unpriced(self) -> list[str]:
        """Models and judges with something to do and no price."""
        names = [m.model.label for m in self.models if m.ceiling.model is None]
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
        """The most that all models and the judge can cost together. ``None`` if a price is
        missing or the prices are in more than one currency."""
        if self.unpriced or len(self.currencies) != 1:
            return None
        return round(math.fsum(amount for _, amount in self._amounts()), 6)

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
            found.append(
                f"this could cost up to {self._money(total)}, which is more than the limit of "
                f"{self._money(self.max_cost)}. Use fewer tasks, repetitions or models, a lower --max-tokens, "
                "or a higher limit."
            )
        return found

    def _money(self, amount: float) -> str:
        return f"{format_cost_amount(amount)} {self.currencies[0]}"

    def to_dict(self) -> dict[str, Any]:
        """The plan as plain data. ``None`` stands for a cost that isn't known."""
        return {
            "schema_version": "0.6.0",
            "kind": "pick_plan",
            "tasks_from": self.dataset.source_path,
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
                    "requests": m.requests,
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
            "currency": self.currencies[0] if self.total is not None else None,
            "max_cost": self.max_cost,
            "sent_to": [{"who": who, "where": where, "gets": gets} for who, where, gets in self.destinations],
            "warnings": list(self.warnings),
            "blockers": self.blockers(),
        }

    def lines(self) -> list[str]:
        """The plan for people to read."""
        times = f", {self.repetitions} times each" if self.repetitions > 1 else ""
        lines = [f"Plan: {len(self.models)} models on {self.tasks} tasks{times}"]
        if self.metric == "checklist_solved":
            lines.append("Solved means: a judge model finds enough of the checklist in the answer (checklist_solved)")
        elif self.metric == "accuracy":
            lines.append("Solved means: the expected answer appears in the reply (accuracy)")
        else:
            lines.append(f"Solved means: whatever the metric {self.metric} counts as solved")
        if self.gap is not None:
            lines.append(f"Smallest difference that matters to you: {_points(self.gap)}")
        rows = [
            (m.model.label, f"{m.requests} requests", _up_to(m.ceiling.model["estimated_total_cost"], m.ceiling.currency)
             if m.ceiling.model else "no price")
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
            (f"{judge} (judge)", f"up to {calls} calls", "no price" if cost is None else _up_to(round(cost, 6), currency))
            for judge, (calls, cost, currency) in judges.items()
        ]
        if self.total is not None:
            rows.append(("Together", f"{self.requests + self.judge_calls} calls", f"up to {self._money(self.total)}"))
        widths = [max(len(row[i]) for row in rows) for i in (0, 1)]
        lines += [f"  {name:<{widths[0]}}  {calls:>{widths[1]}}  {cost}" for name, calls, cost in rows]
        if self._amounts():
            lines.append(
                "The amounts are estimates at your own prices: prompts are counted roughly, and every reply is "
                "counted at its longest. Requests that have to be repeated are not in them."
            )
        else:
            lines.append("The cost isn't known, because no prices were given (--pricing-file).")
        lines.append("Who gets your tasks:")
        lines += [f"  {who}: {gets}, at {where}" for who, where, gets in self.destinations]
        lines += [f"Note: {warning}" for warning in self.warnings]
        return lines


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
) -> PickPlan:
    """Check a comparison and work out its requests, judge calls and cost, without sending anything.

    ``evaluation`` names the metrics and holds the judge's options and prices
    (:func:`openbench.judging.with_judge`); ``metric`` is the one that says solved or not solved.
    ``execution`` applies to every model alike, each with its own prices. Only :func:`run_pick`
    needs ``gap``.

    Raises :class:`ConfigurationError` for a comparison that can't give a verdict. A cost above
    ``max_cost`` doesn't raise here, so that the plan can be shown: see :meth:`PickPlan.blockers`.
    """
    # Imported here, because the command line imports every command, and `pick` is one.
    from openbench.cli import _estimate_model_cost

    if len(models) < 2:
        raise ConfigurationError("a comparison needs at least two models")
    seen: set[tuple[Any, ...]] = set()
    for model in models:
        p = model.provider
        identity = (p.provider_name, p.model_name, p.model_version, getattr(p, "endpoint", None))
        if identity in seen:
            raise ConfigurationError(f"the model {model.label} is named twice")
        seen.add(identity)
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
        raise ConfigurationError("repetitions must be a whole number, 1 or more")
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
    evaluator.check_dataset(dataset)
    records = evaluator._apply_configured_filters(dataset)
    if len(records) < 2:
        raise ConfigurationError(f"a comparison needs at least two tasks, and there is {len(records)}")
    # A trial verdict on two invented tasks: a wrong gap, alpha or resamples is told now.
    decide(
        {"a": {"1": 1.0, "2": 0.0}, "b": {"1": 0.0, "2": 1.0}},
        gap=0.5 if gap is None else gap, alpha=alpha, resamples=resamples, analysis_seed=analysis_seed,
    )

    execution = execution or ExecutionConfig()
    plans = []
    for model in models:
        provider = model.provider
        max_tokens = int(provider.generation_config.max_tokens)
        cost, note = None, ""
        if model.pricing is not None:
            cost, note = _estimate_model_cost(
                records, pricing=model.pricing, repeat_count=repetitions, max_tokens=max_tokens,
                provider_name=provider.provider_name,
                prov_cfg={"system_prompt": getattr(provider, "system_prompt", None)},
            )
        judges = judge_plans(
            evaluator.metrics, records.records, max_response_tokens=max_tokens, repetitions=repetitions
        )
        plans.append(ModelPlan(model, len(records) * repetitions, CostCeiling(cost, note, tuple(judges))))

    judge_adapters = _judge_adapters(evaluator)
    services = [(m.model.label, m.model.provider, "the tasks") for m in plans]
    services += [(f"{name} (judge)", judge, "the tasks and every answer") for name, judge in judge_adapters.items()]
    missing, warnings = _key_notes(services)
    warnings += _size_warnings(len(models), len(records), alpha)
    for m in plans:
        for scorer in evaluator.metrics:
            warnings += scorer.evaluation_warnings(m.model.provider.model_name)
    return PickPlan(
        dataset=dataset, models=tuple(plans), evaluation=evaluator.config, execution=execution, metric=metric,
        tasks=len(records), repetitions=repetitions, gap=gap, alpha=alpha, resamples=resamples,
        analysis_seed=analysis_seed, generation_base_seed=generation_base_seed, max_cost=max_cost,
        destinations=tuple((who, _where(provider), gets) for who, provider, gets in services),
        warnings=tuple(dict.fromkeys(warnings)), missing=tuple(missing),
    )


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
    endpoint = getattr(provider, "endpoint", None)
    if not endpoint:
        return "this computer" if provider.provider_name in ("mock", "huggingface_transformers") else "a place its plugin decides"
    local = urlparse(str(endpoint)).hostname in _LOCAL_HOSTS
    return f"{endpoint} (this computer)" if local else str(endpoint)


def _key_notes(services: Sequence[tuple[str, BaseModelAdapter, str]]) -> tuple[list[str], list[str]]:
    """Return what is certain to fail without an API key, and what may fail."""
    missing, warnings = [], []
    for who, provider, _ in services:
        variable = getattr(provider, "_api_key_env", None)
        endpoint = getattr(provider, "endpoint", None)
        if not variable or os.environ.get(variable, "").strip():
            continue
        if provider.provider_name in _KEY_NEEDED:
            missing.append(f"{who} needs an API key, and the environment variable {variable} isn't set.")
        elif endpoint and urlparse(str(endpoint)).hostname not in _LOCAL_HOSTS:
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
