"""``llm_judge``: score each response with a judge model against a rubric (issue #69).

The judge is another model's opinion, not ground truth; check it against people before relying
on it (see ``docs/llm_judge.md``).

Calls are made once per response set in :meth:`LLMJudgeMetric.prepare_items`, through the
``ExecutionEngine`` (retries, rate limits, concurrency) with a judge cache that is separate from
the model cache. A judge call that fails or cannot be parsed says nothing about the answer, so the
item gets no result (``compute_item`` returns ``None``) and is left out of the means, with a count
and a warning. If the judge fails on every response sent, that is an error.
"""

from __future__ import annotations

import hashlib
import re
import string
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.dataset import DatasetRecord
from openbench.exceptions import ConfigurationError
from openbench.interrupt import stop_requested
from openbench.metrics.base import (
    ROOM_FOR_A_JUDGE,
    AggregateMetricResult,
    BaseMetric,
    JudgeCallPlan,
    MetricResult,
)

if TYPE_CHECKING:
    from openbench.dataset import Dataset
    from openbench.execution import ExecutionEngine
    from openbench.performance import PricingConfig
    from openbench.spend_guard import SpendGuard

JUDGE_PROMPT_VERSION = "rubric-v1"

DEFAULT_RUBRIC = (
    "Rate how well the response answers the question: correctness first, then completeness and "
    "clarity. Do not prefer a response because it is longer."
)

JUDGE_TEMPLATE = """You are an impartial judge scoring one AI response to a question.
{rubric}

[Question]
{question}
{reference_block}
[Response]
{response}

Reply with only the integer score, from {scale_min} to {scale_max}, on the first line."""

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_PARSING_MODES = ("strict",)
JUDGE_CACHE_DIR = ".openbench_judge_cache"


def parse_score(text: str, scale_min: int, scale_max: int) -> int | None:
    """Return the integer score on the first non-empty line, or None when it cannot be read.

    The line must contain exactly one distinct number, and it must be an integer within the
    scale. ``4/5``, ``3 or 4`` and ``4.5`` are unparsed. A repeated number counts once.
    """
    for line in (text or "").splitlines():
        line = line.strip().strip("*").strip()
        if not line:
            continue
        tokens = set(_NUMBER.findall(line.rstrip(string.punctuation)))
        if len(tokens) != 1:
            return None
        token = tokens.pop()
        if "." in token:
            return None
        value = int(token)
        return value if scale_min <= value <= scale_max else None
    return None


def first_error(outcome: Any) -> str:
    """The first error of a judge's requests as a sentence, else the first reason of an empty reply, or nothing."""
    errors = error_to_store(outcome)
    if errors:
        return "".join(f". First error: {error}" for error in errors.values())
    empty = [str(log["empty_reason"]) for log in outcome.execution_logs if log.get("empty_reason")]
    return f". First reason: {empty[0]}" if empty else ""


def error_to_store(outcome: Any) -> dict[str, str]:
    """The first error of a judge's requests, for the details of its metric. Empty if none failed."""
    errors = [str(log["error_message"]) for log in outcome.execution_logs if log.get("error_message")]
    return {"judge_first_error": errors[0]} if errors else {}


#: A judge isn't asked any more if none of its first replies, this many, can be used (v0.6.0).
GIVE_UP_AFTER = 8


def judge_problem(outcome: Any, calls: int, usable: int, unusable: str) -> str | None:
    """Why the judge as a whole failed, as a sentence without its full stop. ``None`` if it didn't.

    ``calls`` were planned and ``usable`` have a reply that can be read. ``unusable`` names the
    other replies.
    """
    logs = outcome.execution_logs
    if outcome.gave_up:
        rest = calls - len(logs)
        text = f"the judge wasn't asked any further, because {outcome.gave_up}"
        return text + (f". {rest} of {calls} calls weren't made" if rest else "") + first_error(outcome)
    if usable and key_refused(outcome):
        return f"the judge stopped accepting the API key, so {calls - usable} of {calls} calls have no reply{first_error(outcome)}"
    if usable or outcome.was_cancelled or not logs:
        return None
    if outcome.stopped_by_limit is not None:
        return f"the judge failed on all {len(logs)} call(s) that were made before the cost limit{first_error(outcome)}"
    return f"the judge failed on all {calls} call(s) (failed requests or {unusable}){first_error(outcome)}"


def key_refused(outcome: Any) -> bool:
    """Whether the judge's provider didn't accept the API key."""
    return any(log.get("key_refused") for log in outcome.execution_logs)


class JudgeCosts:
    """What asking a judge uses, counted for the details of its metric (v0.6.0).

    With a cost limit, ``guard`` is the run's own. Without one, it is a guard that only counts, so a
    limit that is first given on resume knows what the judge used before. ``None`` without prices.
    """

    def __init__(self, run_guard: SpendGuard | None, pricing: PricingConfig | None) -> None:
        from openbench.spend_guard import SpendGuard

        covered = run_guard is not None and run_guard.covers(pricing)
        self.guard = run_guard if covered else SpendGuard(None, pricing.currency) if pricing is not None else None
        self._before = (self.guard.spent, self.guard.assumed) if self.guard is not None else (0.0, 0.0)

    def details(self) -> dict[str, float]:
        """``judge_used``, and the part of it that is counted at the most, for calls without token counts."""
        if self.guard is None:
            return {}
        used, at_most = self.guard.spent - self._before[0], self.guard.assumed - self._before[1]
        return {"judge_used": round(used, 9), "judge_used_at_most": round(at_most, 9)}


class LLMJudgeMetric(BaseMetric):
    """Scores each response 1..N with a judge model and a rubric (normalised to 0..1)."""

    name = "llm_judge"
    version = "0.1.0"
    description = "Rubric score from a judge model, normalised to [0, 1]."
    limitation_note = (
        "Scores are another model's opinion and can share its blind spots; they are not ground "
        "truth. Check the judge against people before relying on it."
    )
    score_kind = "bounded_continuous"
    allows_missing_item_result = True
    needs_reference = False

    def __init__(
        self,
        provider: str = "openai_compatible",
        model: str | None = None,
        model_version: str = "latest",
        endpoint: str | None = None,
        api_key_env: str | None = None,
        rubric: str | None = None,
        rubric_file: str | None = None,
        scale_min: int = 1,
        scale_max: int = 5,
        parsing: str = "strict",
        pass_threshold: float = 0.5,
        show_reference: bool = False,
        cache_dir: str | None = None,
        concurrency: int = 1,
        timeout_seconds: float = 30.0,
        max_requests_per_minute: float | None = None,
        max_tokens: int = ROOM_FOR_A_JUDGE,
        prompt_cost_per_1k_tokens: float | None = None,
        completion_cost_per_1k_tokens: float | None = None,
        currency: str = "USD",
        judge: Any = None,
        price_source: str | None = None,
        price_source_file: str | None = None,
        stored_max_tokens: int | None = None,
    ) -> None:
        if parsing not in _PARSING_MODES:
            raise ConfigurationError(
                f"llm_judge: unknown parsing mode {parsing!r}; choose from {', '.join(_PARSING_MODES)}"
            )
        for label, value in (("scale_min", scale_min), ("scale_max", scale_max)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigurationError(f"llm_judge: {label} must be a non-negative integer")
        if scale_min >= scale_max:
            raise ConfigurationError("llm_judge: scale_min must be smaller than scale_max")
        if not 0.0 <= float(pass_threshold) <= 1.0:
            raise ConfigurationError("llm_judge: pass_threshold must lie in [0, 1]")
        if rubric is not None and rubric_file is not None:
            raise ConfigurationError("llm_judge: give either rubric or rubric_file, not both")
        if rubric_file is not None:
            try:
                rubric = Path(rubric_file).read_text(encoding="utf-8")
            except OSError as exc:
                raise ConfigurationError(f"llm_judge: cannot read rubric_file {rubric_file!r}: {exc}") from exc
        rubric = (rubric if rubric is not None else DEFAULT_RUBRIC).strip()
        if not rubric:
            raise ConfigurationError("llm_judge: the rubric must not be empty")
        if (prompt_cost_per_1k_tokens is None) != (completion_cost_per_1k_tokens is None):
            raise ConfigurationError(
                "llm_judge: give both prompt_cost_per_1k_tokens and completion_cost_per_1k_tokens, or neither"
            )

        self.rubric = rubric
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.parsing = parsing
        self.pass_threshold = float(pass_threshold)
        self.show_reference = bool(show_reference)
        self.cache_dir = cache_dir
        self.concurrency = int(concurrency)
        self.timeout_seconds = float(timeout_seconds)
        self.max_requests_per_minute = max_requests_per_minute
        self.pricing = None
        if prompt_cost_per_1k_tokens is not None and completion_cost_per_1k_tokens is not None:
            from openbench.performance import PricingConfig

            self.pricing = PricingConfig(
                float(prompt_cost_per_1k_tokens),
                float(completion_cost_per_1k_tokens),
                currency,
                source=price_source,
                source_file=price_source_file,
            )
        if judge is not None:
            self.judge = judge
        else:
            self.judge = self._build_judge(provider, model, model_version, endpoint, api_key_env, stored_max_tokens or max_tokens)
            self.judge.endpoint_option = "--judge-endpoint"  # what a message tells people to use

        self._scores: dict[str, int | None] | None = None
        self._judge_stats: dict[str, Any] = {}

    def _build_judge(
        self,
        provider: str,
        model: str | None,
        model_version: str,
        endpoint: str | None,
        api_key_env: str | None,
        max_tokens: int,
    ) -> Any:
        from openbench.adapters.base import GenerationConfig, create_provider
        from openbench.judging import key_variable_for, takes_key_variable

        if not model or not str(model).strip():
            raise ConfigurationError(
                "llm_judge: metric_options.model (the judge model) is required; name it there or with --judge-model"
            )
        kwargs: dict[str, Any] = {
            "model_name": str(model),
            "model_version": model_version,
            "generation_config": GenerationConfig(temperature=0.0, max_tokens=int(max_tokens)),
            "timeout_seconds": self.timeout_seconds,
        }
        if endpoint is not None:
            kwargs["endpoint"] = endpoint
        if takes_key_variable(provider):
            # Always passed on, because the adapter would send its usual key to any address.
            kwargs["api_key_env"] = key_variable_for(provider, endpoint, api_key_env)
        elif api_key_env is not None:
            kwargs["api_key_env"] = api_key_env
        return create_provider(provider, **kwargs)

    # -- prompt and provenance -------------------------------------------------------------

    def prompt_sha256(self) -> str:
        material = "\n".join(
            [JUDGE_TEMPLATE, self.rubric, f"{self.scale_min}-{self.scale_max}", f"reference={self.show_reference}"]
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def build_prompt(self, record: DatasetRecord, response_text: str) -> str:
        reference_block = ""
        if self.show_reference and record.expected_answer:
            reference_block = f"\n[Reference answer]\n{record.expected_answer}\n"
        return JUDGE_TEMPLATE.format(
            rubric=self.rubric,
            question=record.prompt,
            reference_block=reference_block,
            response=response_text,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
        )

    def config_summary(self) -> dict[str, Any]:
        summary = super().config_summary()
        summary["judge"] = {
            "provider": self.judge.provider_name,
            "model_name": self.judge.model_name,
            "model_version": self.judge.model_version,
            "generation": self.judge.reproducibility_metadata(),
            "prompt_version": JUDGE_PROMPT_VERSION,
            "prompt_sha256": self.prompt_sha256(),
            "scale": [self.scale_min, self.scale_max],
            "parsing": self.parsing,
            "pass_threshold": self.pass_threshold,
            "show_reference": self.show_reference,
        }
        return summary

    # -- judging ---------------------------------------------------------------------------

    def plan_judge_calls(
        self,
        records: Sequence[DatasetRecord],
        *,
        max_response_tokens: int,
        repetitions: int = 1,
    ) -> JudgeCallPlan:
        """One call per response, as if every response is judged and is as long as allowed (v0.6.0)."""
        from openbench.performance import ceiling_tokens

        calls = len(records) * repetitions
        prompt_tokens = sum(
            ceiling_tokens(self.build_prompt(record, "")) + max_response_tokens for record in records
        )
        return JudgeCallPlan(
            metric=self.name,
            judge=f"{self.judge.provider_name}/{self.judge.model_name}",
            calls=calls,
            prompt_tokens=prompt_tokens * repetitions,
            completion_tokens=calls * int(self.judge.generation_config.max_tokens),
            pricing=self.pricing,
        )

    def plan_answers(self, items: Sequence[tuple[DatasetRecord, str]]) -> JudgeCallPlan:
        """One call per answer that has no mark yet and no reply in the judge's cache (v0.6.0)."""
        from openbench.performance import ceiling_tokens

        left: list[DatasetRecord] = []
        open_items = self._without_mark(items)
        if open_items:
            engine, dataset = self._asking(open_items)
            cached = engine.cached_answers(dataset)
            left = [record for record in dataset.records if record.id not in cached]
        return JudgeCallPlan(
            metric=self.name,
            judge=f"{self.judge.provider_name}/{self.judge.model_name}",
            calls=len(left),
            prompt_tokens=sum(ceiling_tokens(record.prompt) for record in left),
            completion_tokens=len(left) * int(self.judge.generation_config.max_tokens),
            pricing=self.pricing,
        )

    def _without_mark(self, items: Sequence[tuple[DatasetRecord, str]]) -> list[tuple[DatasetRecord, str]]:
        earlier = self.earlier_marks
        if earlier is None:
            return list(items)
        return [
            item for item in items
            if item[0].id in earlier.open_ids and earlier.details.get(item[0].id, {}).get("judge_score") is None
        ]

    def _asking(
        self, items: Sequence[tuple[DatasetRecord, str]], *, guard: SpendGuard | None = None, known_usable: bool = False
    ) -> tuple[ExecutionEngine, Dataset]:
        """What asks the judge about these answers, and the requests for it. Nothing is sent yet."""
        from openbench.cache import ResponseCache
        from openbench.dataset import Dataset
        from openbench.execution import ExecutionConfig, ExecutionEngine

        records: list[DatasetRecord] = []
        for record, text in items:
            records.append(
                DatasetRecord(
                    id=record.id,
                    category=record.category,
                    prompt=self.build_prompt(record, text),
                    expected_answer="",
                    metadata={"difficulty": record.difficulty},
                )
            )
        dataset = Dataset(
            name=f"openbench-llm-judge/{self.judge.model_name}",
            version=f"{JUDGE_PROMPT_VERSION}+{self.prompt_sha256()[:12]}",
            records=records,
            source_path="llm_judge",
        )
        config = ExecutionConfig(
            timeout_seconds=self.timeout_seconds,
            concurrency=self.concurrency,
            max_requests_per_minute=self.max_requests_per_minute,
            pricing=self.pricing,
        )

        def usable(record_id: str, reply: str) -> bool:
            """Whether a reply can be read. Any other isn't kept, and is asked for again."""
            return parse_score(reply, self.scale_min, self.scale_max) is not None

        cache = ResponseCache(cache_dir=self.cache_dir or JUDGE_CACHE_DIR, enabled=True, accept=usable)
        engine = ExecutionEngine(
            self.judge, config, cache, spend_guard=guard, is_usable=usable, give_up_after=GIVE_UP_AFTER,
            known_usable=known_usable,
        )
        return engine, dataset

    def prepare_items(self, items: list[tuple[DatasetRecord, str]]) -> None:
        from openbench.performance import ceiling_tokens, format_cost_amount

        self._scores = {}
        self._judge_stats = {}
        earlier = self.earlier_marks
        if earlier is not None:
            stored = {record.id: earlier.details.get(record.id, {}).get("judge_score") for record, _ in items}
            self._scores = dict(stored)
            items = self._without_mark(items)
        if not items:
            return

        marked_before = any(score is not None for score in self._scores.values())
        costs = JudgeCosts(self.spend_guard, self.pricing)
        engine, dataset = self._asking(items, guard=costs.guard, known_usable=marked_before)
        planned = len(dataset.records)
        message = f"llm_judge: {planned} judge call(s) planned with {self.judge.provider_name}/{self.judge.model_name}"
        cached = engine.cached_answers(dataset)
        if cached:
            message += f", {len(cached)} of them free from its cache"
        if self.pricing is not None:
            prompt_tokens = sum(ceiling_tokens(r.prompt) for r in dataset.records if r.id not in cached)
            completion_tokens = (planned - len(cached)) * int(self.judge.generation_config.max_tokens)
            est = self.pricing.estimate_cost(prompt_tokens, completion_tokens)
            amount = format_cost_amount(est["estimated_total_cost"])
            message += f"; estimated cost ceiling {amount} {est['currency']} (estimate, not an invoice)"
        if not stop_requested():
            print(message, file=sys.stderr)
        outcome = engine.execute_dataset(dataset)

        raw = {item.id: item for item in outcome.response_set.responses}
        parsed = 0
        prompt_tokens_total = 0
        completion_tokens_total = 0
        for record, _ in items:
            item = raw.get(record.id)
            score = parse_score(item.response, self.scale_min, self.scale_max) if item is not None else None
            self._scores[record.id] = score
            if score is not None:
                parsed += 1
            usage = item.token_usage if item is not None and item.token_usage else {}
            prompt_tokens_total += int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens_total += int(usage.get("completion_tokens", 0) or 0)
        # A run that was stopped, by its cost limit or with Ctrl+C, keeps its answers. So does one that
        # is stored in any case. They can be judged after a resume.
        problem = judge_problem(outcome, planned, parsed, "replies that were not a single integer within the scale")
        if problem and not parsed and outcome.stopped_by_limit is None and earlier is None and not self.keeps_answers:
            raise ConfigurationError(f"llm_judge: {problem}. No scores to report")
        if problem:
            print(f"llm_judge: {problem}", file=sys.stderr)
        if marked_before and not key_refused(outcome):
            problem = None  # a few answers it can't mark don't make a judge that fails
        self._judge_stats = {
            # Only what was really asked: a judge that is stopped or given up isn't asked for the rest.
            "judge_calls": len(outcome.execution_logs),
            "cached_judge_calls": sum(1 for log in outcome.execution_logs if log.get("event") == "cache_hit"),
            "judge_failed_items": planned - parsed,
            "judge_prompt_tokens": prompt_tokens_total,
            "judge_completion_tokens": completion_tokens_total,
            **costs.details(),
            **error_to_store(outcome),
            **({"judge_problem": problem} if problem else {}),
        }
        if self.pricing is not None:
            self._judge_stats["judge_estimated_cost"] = self.pricing.estimate_cost(
                prompt_tokens_total, completion_tokens_total
            )

    def compute_item(self, record: DatasetRecord, response_text: str) -> MetricResult | None:
        if self._scores is None:
            raise ConfigurationError("llm_judge must be run through the Evaluator (prepare_items was not called)")
        if record.id not in self._scores:
            # Empty or structurally invalid responses are not sent to the judge and score 0.
            return MetricResult(
                metric_name=self.name,
                score=0.0,
                passed=False,
                details={"judged": False, "reason": "response not sent to the judge (empty or invalid)"},
            )
        raw_score = self._scores[record.id]
        if raw_score is None:
            return None
        normalised = (raw_score - self.scale_min) / (self.scale_max - self.scale_min)
        return MetricResult(
            metric_name=self.name,
            score=normalised,
            passed=normalised >= self.pass_threshold,
            details={"judged": True, "judge_score": raw_score, "scale": [self.scale_min, self.scale_max]},
        )

    def aggregate(self, item_results: list[MetricResult], total_dataset_items: int) -> AggregateMetricResult:
        result = super().aggregate(item_results, total_dataset_items)
        result.details.update(self._judge_stats)
        result.details["judge"] = {
            "model_name": self.judge.model_name,
            "prompt_version": JUDGE_PROMPT_VERSION,
            "prompt_sha256": self.prompt_sha256(),
        }
        return result
