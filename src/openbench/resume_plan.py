"""What finishing a stored run can still cost, worked out before its first request (v0.6.0).

A run says before it starts what it can cost at most. Resumed, it asks for less: its stored answers are
kept, and what is in the cache is free. :func:`plan_resume` counts what is left, by the same rules
as the first estimate (:class:`openbench.judging.CostCeiling`). It sends nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from openbench.adapters.base import BaseModelAdapter
from openbench.cache import ResponseCache
from openbench.dataset import Dataset
from openbench.evaluator import EvaluationConfig, EvaluationResult, Evaluator
from openbench.execution import ExecutionConfig, ExecutionEngine
from openbench.judging import CostCeiling, judge_plans
from openbench.lineage import RunLineage
from openbench.metrics.base import JudgeCallPlan, added
from openbench.missing_marks import keep_marks
from openbench.performance import ceiling_tokens


@dataclass(frozen=True)
class OpenRun:
    """A run that isn't finished, with the settings it goes on with."""

    dataset: Dataset
    evaluation: EvaluationConfig
    execution: ExecutionConfig
    lineage: RunLineage
    #: The answers it has, by record ID.
    answers: Mapping[str, str]
    run_id: str | None = None
    #: Its marks so far. Only a test with early looks keeps them. Any other judge has them in its cache.
    marks: EvaluationResult | None = None


@dataclass(frozen=True)
class ResumePlan:
    """The most that is left to ask and to pay."""

    #: ``"provider/model"``
    model: str
    requests: int
    ceiling: CostCeiling

    def lines(self) -> list[str]:
        """For people to read. Empty when nothing has a price, or nothing is left to ask."""
        calls = sum(plan.calls for plan in self.ceiling.judges)
        cost = self.ceiling.lines()
        if not cost or not (self.requests or calls):
            return []
        judge = f", and up to {calls} judge call(s)" if self.ceiling.judges else ""
        return [f"Still to ask: {self.requests} request(s) to {self.model}{judge}. What is stored or cached isn't paid again.", *cost]


def stored_elsewhere(run: OpenRun, provider: BaseModelAdapter, cache: ResponseCache, used: Sequence[str]) -> int:
    """How many of its missing answers a run would get from a cache folder that it hasn't ``used`` before (v0.6.1).

    When none of those folders is there any more, this may be one of them under a new name, so it counts as used.
    """
    before = [Path(folder) for folder in used if Path(folder).is_dir()]
    if not cache.enabled or not before or Path(cache.cache_dir).resolve() in [folder.resolve() for folder in before]:
        return 0
    tasks = Evaluator(config=run.evaluation)._apply_configured_filters(run.dataset)
    missing = [task for task in tasks.records if task.id not in run.answers]
    return len(_engine(run, provider, cache).cached_answers(replace(tasks, records=missing))) if missing else 0


def _engine(run: OpenRun, provider: BaseModelAdapter, cache: ResponseCache | None) -> ExecutionEngine:
    seed = run.lineage.repetition_seed
    return ExecutionEngine(
        provider if seed is None else provider.with_generation_seed(seed), run.execution, cache,
        repetition_context=run.lineage.repetition_context,
    )


def plan_resume(runs: Sequence[OpenRun], provider: BaseModelAdapter, cache: ResponseCache | None = None) -> ResumePlan:
    """Count what these runs of one model still need. Nothing is sent."""
    max_tokens = int(provider.generation_config.max_tokens)
    system_prompt = getattr(provider, "system_prompt", None)
    in_every_request = ceiling_tokens(str(system_prompt)) if system_prompt else 0
    requests = prompt_tokens = 0
    judges: dict[str, JudgeCallPlan] = {}
    for run in runs:
        evaluator = Evaluator(config=run.evaluation)
        evaluator.check_dataset(run.dataset)
        tasks = evaluator._apply_configured_filters(run.dataset)
        if run.lineage.looks is not None:
            keep_marks(evaluator, run.marks, tasks, run.run_id)
        engine = _engine(run, provider, cache)
        missing = [task for task in tasks.records if task.id not in run.answers]
        answers = {**engine.cached_answers(replace(tasks, records=missing)), **run.answers} if missing else run.answers
        to_ask = [task for task in missing if task.id not in answers]
        requests += len(to_ask)
        prompt_tokens += sum(ceiling_tokens(task.prompt) + in_every_request for task in to_ask)
        given = [(task, answers[task.id]) for task in tasks.records if task.id in answers]
        given = [(task, answer) for task, answer in given if evaluator._check_response(task, answer)[0]]
        plans = [metric.plan_answers(given) for metric in evaluator.metrics]
        for plan in [*plans, *(judge_plans(evaluator.metrics, to_ask, max_response_tokens=max_tokens) if to_ask else [])]:
            both = added(judges.get(plan.metric), plan) if plan is not None else None
            if both is not None:
                judges[both.metric] = both
    pricing = next((run.execution.pricing for run in runs if run.execution.pricing is not None), None)
    note = "prompt tokens estimated locally" + (", system prompt included" if system_prompt else "")
    return ResumePlan(
        f"{provider.provider_name}/{provider.model_name}",
        requests,
        CostCeiling(
            pricing.estimate_cost(prompt_tokens, requests * max_tokens) if pricing is not None else None,
            note,
            [plan for plan in judges.values() if plan.calls],
        ),
    )
