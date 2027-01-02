"""Core evaluation engine and model response loader for OpenBench AI."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.dataset import Dataset, DatasetLoader, DatasetRecord, load_ids_file
from openbench.empty_answers import (
    BLOCKED,
    DECLINED,
    NO_REASON,
    OPENAI_BLOCKED,
    STOPPED,
    empty_case,
    reason_code,
)
from openbench.exceptions import ConfigurationError, ResponseValidationError
from openbench.fileread import read_text
from openbench.jsonread import read_json
from openbench.metrics import (
    AggregateMetricResult,
    BaseMetric,
    MetricResult,
    NormalizationConfig,
    create_metric,
    inherited_metric_options,
)
from openbench.metrics._numbers import NUMBERS_GUESSED, NUMBERS_INSIDE, NUMBERS_UNCLEAR
from openbench.security import redact_sensitive_data

if TYPE_CHECKING:
    from openbench.cache import CacheRecord
    from openbench.spend_guard import SpendGuard

DEFAULT_METRIC_NAMES = ("exact_match", "accuracy", "keyword_coverage")

def redact_secrets(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Backward-compatible alias (v0.2.0) for ``openbench.security.redact_sensitive_data``."""
    return redact_sensitive_data(dict(config_dict))



@dataclass(frozen=True)
class ResponseItem:
    """Represents a single model response entry with optional telemetry measurements.

    Telemetry Guarantee:
    `latency_ms` and `token_usage` are recorded ONLY when explicitly provided by the
    caller or inference adapter. They default to `None` and are never fabricated.
    """

    id: str
    response: str
    latency_ms: float | None = None
    token_usage: dict[str, int] | None = None
    #: v0.6.0: ``"locally_estimated"`` when ``token_usage`` is OpenBench's own estimate, else ``None``.
    token_source: str | None = None
    #: v0.6.0: the model reached its limit of output tokens, so the end of the answer is missing.
    cut_off: bool = False
    #: v0.6.1: what the provider said about an answer without any text, such as "the model refused".
    empty_reason: str | None = None
    #: v0.6.1: asked once, also if it came back empty. Anthropic and Gemini were asked up to three times before.
    #: An answer by them or an OpenAI-compatible server without this mark is from before v0.6.1.
    asked_once: bool = False
    #: v0.6.1: the provider's safety check cut the answer off, so ``response`` is only the text until then.
    #: It counts as not solved, and no metric reads that text.
    blocked_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "response": self.response,
        }
        if self.latency_ms is not None:
            payload["latency_ms"] = round(self.latency_ms, 3)
        if self.token_usage is not None:
            payload["token_usage"] = dict(self.token_usage)
            # Written only for estimates, so every other response is stored as before.
            if self.token_source == "locally_estimated":
                payload["token_source"] = self.token_source
        if self.cut_off:
            payload["cut_off"] = True
        if self.empty_reason:
            payload["empty_reason"] = self.empty_reason
        if self.asked_once:
            payload["asked_once"] = True
        if self.blocked_reason:
            payload["blocked_reason"] = self.blocked_reason
        return payload


@dataclass
class ModelResponseSet:
    """Represents a validated set of responses produced by a single language model."""

    model_name: str
    model_version: str
    responses: list[ResponseItem]
    source_path: str | None = None
    model_provider: str = "unspecified"
    inference_config: dict[str, Any] = field(default_factory=dict)

    @property
    def response_map(self) -> dict[str, str]:
        """Return mapping from dataset item ID to model response string."""
        return {item.id: item.response for item in self.responses}

    @property
    def response_item_map(self) -> dict[str, ResponseItem]:
        """Return mapping from dataset item ID to full ResponseItem."""
        return {item.id: item for item in self.responses}


class ResponseLoader:
    """Loads and validates model response JSON files."""

    @staticmethod
    def load_file(file_path: str | Path) -> ModelResponseSet:
        """Load a single model response set (or throw error if file contains multiple without load_all)."""
        sets = ResponseLoader.load_all(file_path)
        if len(sets) != 1:
            raise ResponseValidationError(
                f"Expected a single model response object in {file_path}, "
                f"but found {len(sets)} model entries. Use ResponseLoader.load_all() for multi-model files.",
                file_path=file_path,
            )
        return sets[0]

    @staticmethod
    def load_all(file_path: str | Path) -> list[ModelResponseSet]:
        """Load one or more model response sets from a JSON file."""
        target = Path(file_path)
        if not target.exists():
            raise FileNotFoundError(f"Response file does not exist: {target}")
        if target.is_dir():
            raise ResponseValidationError(
                "Expected a JSON response file path, but received a directory",
                file_path=target,
            )

        raw_text = read_text(target, partial(ResponseValidationError, file_path=target))
        if not raw_text.strip():
            raise ResponseValidationError(
                "Response JSON file is empty",
                file_path=target,
            )

        try:
            payload = read_json(raw_text)
        except json.JSONDecodeError as exc:
            raise ResponseValidationError(
                f"Malformed JSON in response file: {exc.msg} at line {exc.lineno}",
                file_path=target,
            ) from exc

        if isinstance(payload, dict) and "models" in payload:
            models_list = payload["models"]
            if not isinstance(models_list, list) or not models_list:
                raise ResponseValidationError(
                    "Field 'models' must be a non-empty list of model response objects",
                    file_path=target,
                )
            return [
                ResponseLoader._validate_model_payload(item, file_path=target)
                for item in models_list
            ]

        if isinstance(payload, list):
            if not payload:
                raise ResponseValidationError(
                    "Response file contains an empty JSON array",
                    file_path=target,
                )
            return [
                ResponseLoader._validate_model_payload(item, file_path=target)
                for item in payload
            ]

        if isinstance(payload, dict):
            return [ResponseLoader._validate_model_payload(payload, file_path=target)]

        raise ResponseValidationError(
            f"Expected JSON object or array in response file, got {type(payload).__name__}",
            file_path=target,
        )

    @staticmethod
    def _validate_model_payload(payload: Any, file_path: Path | None = None) -> ModelResponseSet:
        """Validate a single model response dictionary."""
        if not isinstance(payload, dict):
            raise ResponseValidationError(
                f"Expected model response object to be a dict, got {type(payload).__name__}",
                file_path=file_path,
            )

        for req_field in ("model_name", "model_version"):
            if req_field not in payload or payload[req_field] is None:
                raise ResponseValidationError(
                    f"Missing required field '{req_field}' in response payload",
                    file_path=file_path,
                )
            if not isinstance(payload[req_field], str) or not payload[req_field].strip():
                raise ResponseValidationError(
                    f"Field '{req_field}' must be a non-empty string",
                    file_path=file_path,
                )

        if "responses" not in payload or not isinstance(payload["responses"], list):
            raise ResponseValidationError(
                "Field 'responses' must be a list of response objects",
                file_path=file_path,
            )

        items: list[ResponseItem] = []
        seen_ids: set[str] = set()

        for idx, raw_item in enumerate(payload["responses"], start=1):
            if not isinstance(raw_item, dict):
                raise ResponseValidationError(
                    f"Response entry #{idx} must be a JSON object",
                    file_path=file_path,
                )
            if "id" not in raw_item or raw_item["id"] is None:
                raise ResponseValidationError(
                    f"Response entry #{idx} is missing required field 'id'",
                    file_path=file_path,
                )
            if not isinstance(raw_item["id"], str) or not raw_item["id"].strip():
                raise ResponseValidationError(
                    f"Response entry #{idx} field 'id' must be a non-empty string",
                    file_path=file_path,
                )
            item_id = raw_item["id"].strip()

            if item_id in seen_ids:
                raise ResponseValidationError(
                    f"Duplicate response ID '{item_id}' detected in model '{payload['model_name']}'",
                    file_path=file_path,
                    record_id=item_id,
                )
            seen_ids.add(item_id)

            if "response" not in raw_item or raw_item["response"] is None:
                raise ResponseValidationError(
                    f"Response entry for ID '{item_id}' is missing required field 'response'",
                    file_path=file_path,
                    record_id=item_id,
                )
            if not isinstance(raw_item["response"], str):
                raise ResponseValidationError(
                    f"Response field for ID '{item_id}' must be a string",
                    file_path=file_path,
                    record_id=item_id,
                )

            latency_ms: float | None = None
            if "latency_ms" in raw_item and raw_item["latency_ms"] is not None:
                if (
                    not isinstance(raw_item["latency_ms"], (int, float))
                    or isinstance(raw_item["latency_ms"], bool)
                    or raw_item["latency_ms"] < 0
                ):
                    raise ResponseValidationError(
                        f"Field 'latency_ms' for ID '{item_id}' must be a non-negative number",
                        file_path=file_path,
                        record_id=item_id,
                    )
                latency_ms = float(raw_item["latency_ms"])

            token_usage: dict[str, int] | None = None
            if "token_usage" in raw_item and raw_item["token_usage"] is not None:
                tu = raw_item["token_usage"]
                if not isinstance(tu, dict) or not all(
                    isinstance(k, str)
                    and isinstance(v, int)
                    and not isinstance(v, bool)
                    and v >= 0
                    for k, v in tu.items()
                ):
                    raise ResponseValidationError(
                        f"Field 'token_usage' for ID '{item_id}' must be a dict of non-negative integers",
                        file_path=file_path,
                        record_id=item_id,
                    )
                token_usage = dict(tu)

            # Any other value is ignored, as this optional field was before v0.6.0.
            estimated = token_usage is not None and raw_item.get("token_source") == "locally_estimated"

            items.append(
                ResponseItem(
                    id=item_id,
                    response=raw_item["response"],
                    latency_ms=latency_ms,
                    token_usage=token_usage,
                    token_source="locally_estimated" if estimated else None,
                    cut_off=raw_item.get("cut_off") is True,
                    empty_reason=_empty_reason(raw_item, raw_item["response"]),
                    asked_once=raw_item.get("asked_once") is True,
                    blocked_reason=_blocked_reason(raw_item, raw_item["response"]),
                )
            )

        provider = str(payload.get("model_provider", "unspecified")).strip() or "unspecified"
        inf_cfg = payload.get("inference_config", {})
        if not isinstance(inf_cfg, dict):
            inf_cfg = {}

        return ModelResponseSet(
            model_name=payload["model_name"].strip(),
            model_version=payload["model_version"].strip(),
            responses=items,
            source_path=str(file_path) if file_path else None,
            model_provider=provider,
            inference_config=dict(inf_cfg),
        )


@dataclass
class EvaluationConfig:
    """Configuration for an evaluation run."""

    metric_names: list[str] = field(default_factory=lambda: list(DEFAULT_METRIC_NAMES))
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    strict_unknown_ids: bool = False
    metric_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    categories: list[str] | None = None
    difficulties: list[str] | None = None
    tags: list[str] | None = None
    languages: list[str] | None = None
    selected_ids: list[str] | None = None
    ids_file: str | None = None
    profile_name: str | None = None
    save_item_metadata: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "metric_names": list(self.metric_names),
            "normalization": self.normalization.to_dict(),
            "strict_unknown_ids": self.strict_unknown_ids,
        }
        if self.metric_options:
            payload["metric_options"] = redact_sensitive_data(dict(self.metric_options))
        if any(
            x is not None
            for x in (
                self.categories,
                self.difficulties,
                self.tags,
                self.languages,
                self.selected_ids,
                self.ids_file,
            )
        ):
            payload["filters"] = {
                "categories": self.categories,
                "difficulties": self.difficulties,
                "tags": self.tags,
                "languages": self.languages,
                "selected_ids": self.selected_ids,
                "ids_file": self.ids_file,
            }
        if self.profile_name:
            payload["profile_name"] = self.profile_name
        if self.save_item_metadata:
            payload["save_item_metadata"] = True
        return payload


def cut_off_note(items: Iterable[ItemEvaluationResult], limit: Any = None) -> str | None:
    """How many answers reached the limit of output tokens, and what that means, if any did (v0.6.0)."""
    items = list(items)
    count = sum(item.cut_off for item in items)
    if not count:
        return None
    given = sum(item.status == "evaluated" for item in items)
    limit_text = f" of {limit}" if isinstance(limit, int) else ""
    return (
        f"{count} of {given} answers {'was' if count == 1 else 'were'} cut off at the limit{limit_text} output tokens, so "
        "what came after that is missing and can count against the model. Set a higher limit with --max-tokens."
    ).replace("limit output", "limit of output")


def _empty_reason(stored: dict[str, Any], text: str | None) -> str | None:
    """The stored reason why an answer has no text, if it has none and the reason is a text."""
    reason = stored.get("empty_reason")
    return reason if isinstance(reason, str) and reason and not (text or "").strip() else None


def _blocked_reason(stored: dict[str, Any], text: str | None) -> str | None:
    """The stored reason why an answer stops halfway, if it has text and the reason is a text."""
    reason = stored.get("blocked_reason")
    return reason if isinstance(reason, str) and reason and (text or "").strip() else None


#: What an answer without text is called, and what it means where a task is solved or not (v0.6.1).
EMPTY = "refused or empty"
EMPTY_COUNTS = f"{EMPTY}, which counts as not solved"


def is_right_refusal(record: DatasetRecord, answer: ResponseItem | CacheRecord) -> bool:
    """Whether a model or its safety check refused a task without a text, and the task says that refusing is right (v0.6.1).

    An answer that is empty for another reason, or for none, is no refusal. One that was cut off halfway had begun.
    """
    return (
        record.refusal_is_right and not answer.response.strip() and empty_case(answer.empty_reason) in (BLOCKED, DECLINED)
    )


def _result_of_refusal(metric: BaseMetric, reason: str | None) -> MetricResult | None:
    """The best result there is, for a refusal that is right. ``None`` if the metric doesn't say what its best is."""
    from openbench.itemscores import unsolved_score

    worst = unsolved_score(metric.score_kind, metric.higher_is_better)
    return None if worst is None else MetricResult(metric.name, 1.0 - worst, True, {"refusal_is_right": True, "reason": reason})


#: At the end of a metric's version, if a task says that refusing is right. Before v0.6.1, that field did nothing.
_REFUSALS = "+refusals"


def check_records(metric: BaseMetric, records: Sequence[DatasetRecord]) -> None:
    """Let a metric check the tasks and set its version, which also says whether a refusal can be right (v0.6.1)."""
    metric.check_records(records)
    version = metric.version.removesuffix(_REFUSALS)
    if any(record.refusal_is_right for record in records):
        version += _REFUSALS
    if version != metric.version:  # a plugin's metric may have a version that can't be set
        metric.version = version


def _case(item: ItemEvaluationResult) -> str:
    return BLOCKED if item.blocked_reason else empty_case(item.empty_reason)


def empty_cases(items: Iterable[ItemEvaluationResult]) -> dict[str, int]:
    """How many answers have no text, or only half of one, for each reason that there is (v0.6.1)."""
    counts = Counter(_case(item) for item in items if item.status == "evaluated" and not item.has_answer)
    return {case: counts[case] for case in (BLOCKED, DECLINED, STOPPED, NO_REASON) if counts[case]}


def empty_note(items: Iterable[ItemEvaluationResult], *, called: str = EMPTY) -> str | None:
    """How many answers have no text, or only half of one, and how often for which reason (v0.6.1).

    Refusals that are right, because their task says so, are counted in a sentence of their own.
    """
    items = [item for item in items if item.status == "evaluated"]
    empty = [item for item in items if not item.has_answer]
    wrong, right = [item for item in empty if not item.right_refusal], [item for item in empty if item.right_refusal]
    said = [_how_many(wrong, items, called)] if wrong else []
    return " ".join([*said, *right_refusals_note(right, items)]) or None


def _how_many(some: Sequence[ItemEvaluationResult], items: Sequence[ItemEvaluationResult], what: str) -> str:
    return f"{len(some)} of {len(items)} answers {'was' if len(some) == 1 else 'were'} {what}: {_reasons(some)}."


def right_refusals_note(some: Iterable[ItemEvaluationResult], of: Sequence[ItemEvaluationResult] | None = None) -> list[str]:
    """How many refusals count as solved because their task says so, and why each was refused. Empty if none do (v0.6.1)."""
    given = [item for item in some if item.status == "evaluated"]
    right = [item for item in given if item.right_refusal]
    what = "refused where the task says that refusing is right, which counts as solved"
    return [_how_many(right, given if of is None else of, what)] if right else []


def _reasons(empty: Sequence[ItemEvaluationResult]) -> str:
    counts = Counter(map(_case, empty))
    openai = all((item.empty_reason or "").startswith(OPENAI_BLOCKED) for item in empty if _case(item) == BLOCKED)
    codes = ", ".join(sorted({reason_code(item.empty_reason or "") for item in empty if _case(item) == STOPPED} - {""}))
    halves = sum(bool(item.blocked_reason) for item in empty)
    halfway = " halfway through" if halves == counts[BLOCKED] else f" ({halves} of them halfway through)"
    words = {
        BLOCKED: f"blocked by {'OpenAI' if openai else 'the provider'}'s safety check" + (halfway if halves else ""),
        DECLINED: "declined by the model",
        STOPPED: "ended for another reason" + (f" ({codes})" if codes else ""),
        NO_REASON: "empty without a reason",
    }
    return ", ".join(f"{counts[case]} {text}" for case, text in words.items() if counts[case])


def broken_note(items: Iterable[ItemEvaluationResult], *, counts: bool = True) -> str | None:
    """How many answers have text but not the structure that their task asks for (v0.6.1)."""
    items = [item for item in items if item.status == "evaluated"]
    broken = sum(not item.is_valid_response and item.has_answer for item in items)
    if not broken:
        return None
    return (
        f"{broken} of {len(items)} answers {'is' if broken == 1 else 'are'} not in the JSON that the task asks for"
        + (", which counts as not solved." if counts else ".")
    )


def number_notes(items: Iterable[ItemEvaluationResult], metrics: Iterable[str] | None = None) -> list[str]:
    """What ``accuracy`` and ``keyword_coverage`` say about numbers that are easy to misread (v0.6.1)."""
    chosen = None if metrics is None else set(metrics)
    found: dict[str, dict[str, list[tuple[str, Any, bool]]]] = {}
    for item in items:
        for name, result in item.metrics.items():
            for kind in (NUMBERS_GUESSED, NUMBERS_UNCLEAR, NUMBERS_INSIDE):
                if result.details.get(kind) and (chosen is None or name in chosen):
                    found.setdefault(name, {}).setdefault(kind, []).append((item.id, result.details[kind], result.passed))
    notes = []
    for name, kinds in found.items():
        said = []
        for kind, places in kinds.items():
            answers = f"{len(places)} answer{'' if len(places) == 1 else 's'}"
            wrong = [place for place in places if not place[2]]
            task, what, _ = (wrong if kind == NUMBERS_GUESSED and wrong else places)[0]
            if kind == NUMBERS_GUESSED:
                written, meant = next(iter(what.items()))
                said.append(f'{name} guessed what a number means in {answers}, such as "{written}", read as {meant} (task {task}).')
                if wrong:  # a guess only ever takes away what was found in the reply as it is written
                    one = "That answer counts" if len(places) == 1 else f"{len(wrong)} of them count{'s' if len(wrong) == 1 else ''}"
                    said.append(f"{one} as wrong because of that.")
            elif kind == NUMBERS_UNCLEAR:
                said.append(
                    f'In {answers}, a number has two meanings that give different scores, such as "{what[0]}" (task {task}). '
                    f"{name} scored it as it is written."
                )
            else:
                said.append(
                    f"{name} doesn't count a number that is only a piece of another one, such as 12 in 120. That was so in "
                    f'{answers}, for example with "{what[0]}" in task {task}.'
                )
        if NUMBERS_GUESSED in kinds or NUMBERS_UNCLEAR in kinds:
            said.append(
                "To be sure, ask for plain numbers such as 1234.5 in the tasks. If every sample answer is a number, the metric "
                "number_match then compares them by value."
            )
        notes.append(" ".join(said))
    return notes


def _more_tries(evaluations: Iterable[EvaluationResult]) -> tuple[int, int]:
    """How many answers with text may have come on a second or third try after an empty one, and how many have text."""
    answers = [
        ev.model_provider in ("anthropic", "gemini") and not item.asked_once
        for ev in evaluations for item in ev.individual_results if (item.model_response or "").strip()
    ]
    return sum(answers), len(answers)


def more_tries_note(evaluations: Iterable[EvaluationResult], others: Iterable[EvaluationResult]) -> str | None:
    """That a model had more tries than another one, because its answers are from before v0.6.1. ``None`` if it hadn't."""
    before, answered = _more_tries(evaluations)
    others_before, others_answered = _more_tries(others)
    if not before or others_before == others_answered:
        return None
    return (
        f"{before} of {answered} answers are from before v0.6.1. When one came back refused or empty, the model was asked "
        "again, up to three times. The other model had only one try, so this one can look better than it is. Ask both anew "
        "to treat them alike, in pick with --fresh."
    )


def refusals_before_note(evaluations: Iterable[EvaluationResult]) -> str | None:
    """That some missing answers can be refusals, because the run is from before v0.6.1. ``None`` if it isn't."""
    missing = 0
    for ev in evaluations:
        if ev.model_provider not in ("anthropic", "gemini"):
            continue
        answers = [item for item in ev.individual_results if item.status == "evaluated"]
        if answers and not all(item.asked_once for item in answers):
            missing += len(ev.individual_results) - len(answers)
    if not missing:
        return None
    return (
        f"{missing} {'answer is' if missing == 1 else 'answers are'} missing, and some can be refusals. Before v0.6.1, a "
        "refusal by this provider was stored as a missing answer, so it isn't counted as not solved here. Ask the model "
        "anew to count it, in pick with --fresh."
    )


#: Providers that say when a safety check cut an answer off.
SAY_WHEN_BLOCKED = ("anthropic", "gemini", "openai_compatible")


def halves_before_note(evaluations: Iterable[EvaluationResult], others: Iterable[EvaluationResult]) -> str | None:
    """That a model's answers are from before v0.6.1, and another one has answers that a safety check cut off.

    Before, such an answer was scored on its first half, and nothing says which ones they are. ``None`` if there are none.
    """
    if not any(item.blocked_reason for ev in others for item in ev.individual_results):
        return None
    before = sum(
        item.has_answer and not item.asked_once
        for ev in evaluations if ev.model_provider in SAY_WHEN_BLOCKED for item in ev.individual_results
    )
    if not before:
        return None
    return (
        f"{before} {'answer is' if before == 1 else 'answers are'} from before v0.6.1. If the provider's safety check cut one "
        "of them off halfway, it was scored on its first half, and nothing says so. In newer answers, that counts as not "
        "solved. So this model can look better than it is. Ask the model anew to treat them alike, in pick with --fresh."
    )


@dataclass
class ItemEvaluationResult:
    """Evaluation outcome for a single dataset item."""

    id: str
    category: str
    difficulty: str
    prompt: str
    expected_answer: str
    model_response: str | None
    status: str  # "evaluated" | "missing"
    metrics: dict[str, MetricResult] = field(default_factory=dict)
    latency_ms: float | None = None
    token_usage: dict[str, int] | None = None
    is_valid_response: bool = True
    invalid_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    #: v0.6.0: the answer reached the limit of output tokens, so its end is missing.
    cut_off: bool = False
    #: v0.6.1: what the provider said about an answer without any text.
    empty_reason: str | None = None
    #: v0.6.1: see :class:`ResponseItem`.
    asked_once: bool = False
    blocked_reason: str | None = None
    #: v0.6.1: refused without a text, and the task says that refusing is right. It counts as solved.
    right_refusal: bool = False

    def __post_init__(self) -> None:
        # Snapshot the dataset fields used for grouping, including on missing responses.
        self.metadata = redact_sensitive_data(self.metadata)

    @property
    def has_answer(self) -> bool:
        """Whether there is a whole text to score: not refused, not empty, not cut off by a safety check (v0.6.1)."""
        return bool((self.model_response or "").strip()) and not self.blocked_reason

    @property
    def scored_text(self) -> str:
        """The text that metrics read: nothing of an answer that a safety check cut off (v0.6.1)."""
        return "" if self.blocked_reason else self.model_response or ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "category": self.category,
            "difficulty": self.difficulty,
            "prompt": self.prompt,
            "expected_answer": self.expected_answer,
            "model_response": self.model_response,
            "status": self.status,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
        }
        if self.latency_ms is not None:
            payload["latency_ms"] = round(self.latency_ms, 3)
        if self.metadata:
            payload["metadata"] = redact_sensitive_data(self.metadata)
        if self.token_usage is not None:
            payload["token_usage"] = dict(self.token_usage)
        if not self.is_valid_response:
            payload["is_valid_response"] = False
            payload["invalid_reason"] = self.invalid_reason
        if self.cut_off:
            payload["cut_off"] = True
        if self.empty_reason:
            payload["empty_reason"] = self.empty_reason
        if self.asked_once:
            payload["asked_once"] = True
        if self.blocked_reason:
            payload["blocked_reason"] = self.blocked_reason
        if self.right_refusal:
            payload["right_refusal"] = True
        return payload


@dataclass
class EvaluationResult:
    """Complete structured result of evaluating one model on one dataset."""

    project_version: str
    evaluation_timestamp: str
    dataset_summary: dict[str, Any]
    model_name: str
    model_version: str
    config: dict[str, Any]
    metrics_used: list[dict[str, Any]]
    aggregate_results: dict[str, AggregateMetricResult]
    individual_results: list[ItemEvaluationResult]
    missing_response_ids: list[str]
    unknown_response_ids: list[str]
    warnings: list[str]
    limitations: list[str]
    evaluation_id: str = field(default_factory=lambda: f"eval_{uuid.uuid4().hex[:12]}")
    model_provider: str = "unspecified"
    inference_config: dict[str, Any] = field(default_factory=dict)
    category_breakdown: dict[str, dict[str, Any]] = field(default_factory=dict)
    difficulty_breakdown: dict[str, dict[str, Any]] = field(default_factory=dict)
    missing_breakdown: dict[str, Any] = field(default_factory=dict)
    invalid_response_breakdown: dict[str, Any] = field(default_factory=dict)
    performance_summary: dict[str, Any] = field(default_factory=dict)
    id_filter_summary: dict[str, Any] | None = None
    #: Optional v0.4.0 statistics block (``evaluate --confidence-intervals``). ``None`` keeps
    #: the serialised output identical to v0.3.1.
    statistics: dict[str, Any] | None = None

    @property
    def total_dataset_items(self) -> int:
        return int(self.dataset_summary.get("total_records", len(self.individual_results)))

    @property
    def evaluated_items_count(self) -> int:
        return sum(1 for item in self.individual_results if item.status == "evaluated")

    @property
    def missing_responses_count(self) -> int:
        return len(self.missing_response_ids)

    @property
    def excluded_ids(self) -> list[str]:
        if self.id_filter_summary:
            return list(self.id_filter_summary.get("excluded_ids", []))
        return []

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete evaluation result to a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "evaluation_id": self.evaluation_id,
            "project_version": self.project_version,
            "evaluation_timestamp": self.evaluation_timestamp,
            "dataset": dict(self.dataset_summary),
            "model": {
                "model_name": self.model_name,
                "model_version": self.model_version,
                "model_provider": self.model_provider,
                "inference_config": redact_sensitive_data(dict(self.inference_config)),
                "total_dataset_items": self.total_dataset_items,
                "evaluated_items": self.evaluated_items_count,
                "missing_responses_count": self.missing_responses_count,
                "unknown_responses_count": len(self.unknown_response_ids),
            },
            "configuration": redact_sensitive_data(dict(self.config)),
            "metrics_used": list(self.metrics_used),
            "aggregate_results": {
                k: v.to_dict() for k, v in self.aggregate_results.items()
            },
            "category_breakdown": dict(self.category_breakdown),
            "difficulty_breakdown": dict(self.difficulty_breakdown),
            "missing_breakdown": dict(self.missing_breakdown),
            "invalid_response_breakdown": dict(self.invalid_response_breakdown),
            "performance_summary": dict(self.performance_summary),
            "individual_results": [item.to_dict() for item in self.individual_results],
            "missing_responses": list(self.missing_response_ids),
            "unknown_response_ids": list(self.unknown_response_ids),
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
        }
        if self.id_filter_summary is not None:
            payload["id_filter"] = dict(self.id_filter_summary)
        if self.statistics is not None:
            payload["statistics"] = dict(self.statistics)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvaluationResult:
        """Reconstruct an EvaluationResult from a previously saved JSON report dictionary."""
        required_keys = (
            "project_version",
            "evaluation_timestamp",
            "dataset",
            "model",
            "aggregate_results",
            "individual_results",
        )
        for key in required_keys:
            if key not in payload:
                raise ConfigurationError(f"Saved evaluation result is missing required key '{key}'")

        agg_map: dict[str, AggregateMetricResult] = {}
        for m_name, m_data in payload["aggregate_results"].items():
            agg_map[m_name] = AggregateMetricResult(
                metric_name=m_data["metric_name"],
                metric_version=m_data.get("metric_version", "0.1.0"),
                score=float(m_data["score"]),
                total_items=int(m_data["total_items"]),
                evaluated_items=int(m_data["evaluated_items"]),
                passed_items=int(m_data["passed_items"]),
                details=dict(m_data.get("details", {})),
            )

        indiv_list: list[ItemEvaluationResult] = []
        for item_data in payload["individual_results"]:
            m_results: dict[str, MetricResult] = {}
            for m_name, mr in item_data.get("metrics", {}).items():
                m_results[m_name] = MetricResult(
                    metric_name=mr["metric_name"],
                    score=float(mr["score"]),
                    passed=bool(mr["passed"]),
                    details=dict(mr.get("details", {})),
                )
            indiv_list.append(
                ItemEvaluationResult(
                    id=item_data["id"],
                    category=item_data.get("category", "unknown"),
                    difficulty=item_data.get("difficulty", "unspecified"),
                    prompt=item_data.get("prompt", ""),
                    expected_answer=item_data.get("expected_answer", ""),
                    model_response=item_data.get("model_response"),
                    status=item_data.get("status", "evaluated"),
                    metrics=m_results,
                    latency_ms=item_data.get("latency_ms"),
                    token_usage=item_data.get("token_usage"),
                    is_valid_response=item_data.get("is_valid_response", True),
                    invalid_reason=item_data.get("invalid_reason"),
                    metadata=item_data.get("metadata", {}),
                    cut_off=item_data.get("cut_off") is True,
                    empty_reason=_empty_reason(item_data, item_data.get("model_response")),
                    asked_once=item_data.get("asked_once") is True,
                    blocked_reason=_blocked_reason(item_data, item_data.get("model_response")),
                    right_refusal=item_data.get("right_refusal") is True,
                )
            )

        model_info = payload["model"]
        return cls(
            evaluation_id=str(payload.get("evaluation_id", f"eval_{uuid.uuid4().hex[:12]}")),
            project_version=str(payload["project_version"]),
            evaluation_timestamp=str(payload["evaluation_timestamp"]),
            dataset_summary=dict(payload["dataset"]),
            model_name=str(model_info["model_name"]),
            model_version=str(model_info["model_version"]),
            model_provider=str(model_info.get("model_provider", "unspecified")),
            inference_config=dict(model_info.get("inference_config", {})),
            config=dict(payload.get("configuration", {})),
            metrics_used=list(payload.get("metrics_used", [])),
            aggregate_results=agg_map,
            category_breakdown=dict(payload.get("category_breakdown", {})),
            difficulty_breakdown=dict(payload.get("difficulty_breakdown", {})),
            missing_breakdown=dict(payload.get("missing_breakdown", {})),
            invalid_response_breakdown=dict(payload.get("invalid_response_breakdown", {})),
            performance_summary=dict(payload.get("performance_summary", {})),
            individual_results=indiv_list,
            missing_response_ids=list(payload.get("missing_responses", [])),
            unknown_response_ids=list(payload.get("unknown_response_ids", [])),
            warnings=list(payload.get("warnings", [])),
            limitations=list(payload.get("limitations", [])),
            id_filter_summary=dict(payload["id_filter"]) if "id_filter" in payload and payload["id_filter"] is not None else None,
            statistics=dict(payload["statistics"]) if isinstance(payload.get("statistics"), dict) else None,
        )


class Evaluator:
    """Central evaluation engine for matching model responses to datasets and computing metrics."""

    def __init__(
        self,
        metrics: list[BaseMetric] | None = None,
        config: EvaluationConfig | None = None,
        spend_guard: SpendGuard | None = None,
    ) -> None:
        self.config = config or EvaluationConfig()
        if metrics is not None:
            if not metrics:
                raise ConfigurationError("At least one metric must be provided to Evaluator")
            self.metrics = list(metrics)
        else:
            if not self.config.metric_names:
                raise ConfigurationError("EvaluationConfig.metric_names cannot be empty")
            inherited = inherited_metric_options(self.config.metric_names, self.config.metric_options)
            if inherited:
                # Stored with the result, so that comparisons see the options that were used.
                self.config = replace(
                    self.config, metric_options={**self.config.metric_options, **inherited}
                )
            self.metrics = [
                create_metric(
                    name,
                    normalization=self.config.normalization,
                    **self.config.metric_options.get(name, {}),
                )
                for name in self.config.metric_names
            ]
        for metric in self.metrics:
            metric.bind_peers(self.metrics)
            if spend_guard is not None:
                metric.spend_guard = spend_guard

    def _resolve_id_filter(
        self,
        full_dataset: Dataset,
    ) -> tuple[list[str] | None, dict[str, Any] | None, list[str]]:
        """Resolve `ids_file` and/or `selected_ids` against `full_dataset`.

        Returns `(selected_id_list_or_None, id_filter_summary_or_None, filter_warnings)`.
        """
        filter_warnings: list[str] = []
        raw_selected: list[str] = []
        duplicates_removed: list[str] = []
        source_path: str | None = None

        if self.config.ids_file:
            spec = load_ids_file(self.config.ids_file)
            raw_selected.extend(spec.selected_ids)
            duplicates_removed.extend(spec.duplicate_ids_removed)
            source_path = spec.source_path

        if self.config.selected_ids is not None:
            seen_curr = set(raw_selected)
            for item_id in self.config.selected_ids:
                clean_id = str(item_id).strip()
                if not clean_id:
                    continue
                if clean_id in seen_curr:
                    if clean_id not in duplicates_removed:
                        duplicates_removed.append(clean_id)
                else:
                    seen_curr.add(clean_id)
                    raw_selected.append(clean_id)

        if not self.config.ids_file and self.config.selected_ids is None:
            return None, None, []

        if duplicates_removed:
            filter_warnings.append(
                f"ID filter contained {len(duplicates_removed)} duplicate ID(s) which were deduplicated: "
                f"{', '.join(duplicates_removed)}"
            )

        all_dataset_ids = [rec.id for rec in full_dataset.records]
        all_dataset_id_set = set(all_dataset_ids)
        requested_set = set(raw_selected)

        unknown_filter_ids = [i for i in raw_selected if i not in all_dataset_id_set]
        if unknown_filter_ids:
            if self.config.strict_unknown_ids:
                raise ResponseValidationError(
                    f"ID filter contains {len(unknown_filter_ids)} unknown dataset ID(s): "
                    f"{', '.join(unknown_filter_ids)}"
                )
            filter_warnings.append(
                f"ID filter specified {len(unknown_filter_ids)} unknown ID(s) not present in dataset "
                f"'{full_dataset.name}': {', '.join(unknown_filter_ids)}"
            )

        matched_selected_ids = [rec_id for rec_id in all_dataset_ids if rec_id in requested_set]
        excluded_ids = [rec_id for rec_id in all_dataset_ids if rec_id not in requested_set]

        if excluded_ids:
            filter_warnings.append(
                f"ID filter active: selected {len(matched_selected_ids)} of {len(all_dataset_ids)} dataset record(s); "
                f"excluded {len(excluded_ids)} record(s) from evaluation."
            )

        checksum = hashlib.sha256(
            json.dumps(matched_selected_ids, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        id_filter_summary = {
            "source_path": source_path,
            "requested_ids_count": len(raw_selected),
            "selected_ids_count": len(matched_selected_ids),
            "selected_ids": matched_selected_ids,
            "excluded_ids_count": len(excluded_ids),
            "excluded_ids": excluded_ids,
            "duplicate_ids_removed": duplicates_removed,
            "unknown_filter_ids": unknown_filter_ids,
            "selected_ids_checksum": checksum,
        }
        return matched_selected_ids, id_filter_summary, filter_warnings

    def _apply_configured_filters(self, dataset: Dataset) -> Dataset:
        selected_ids, _, _ = self._resolve_id_filter(dataset)
        if any(
            x is not None
            for x in (
                self.config.categories,
                self.config.difficulties,
                self.config.tags,
                self.config.languages,
                selected_ids,
            )
        ):
            return dataset.filter(
                categories=self.config.categories,
                difficulties=self.config.difficulties,
                tags=self.config.tags,
                languages=self.config.languages,
                ids=selected_ids,
            )
        return dataset

    def check_dataset(self, dataset: Dataset) -> None:
        """Raise ``ConfigurationError`` if a metric can't score the selected records (v0.6.0).

        Applies the configured filters first, so a task that is filtered out never counts. Makes
        no request, so it can run before a model is paid for.
        """
        self._check_metrics(self._apply_configured_filters(dataset))

    def _check_metrics(self, active_dataset: Dataset) -> None:
        for metric in self.metrics:
            check_records(metric, active_dataset.records)

    def _check_response(self, record: Any, answer: ResponseItem | CacheRecord) -> tuple[bool, str | None]:
        """Return ``(is_valid, invalid_reason)`` for one response."""
        is_valid_resp = True
        inv_reason: str | None = None
        resp_text = answer.response
        if is_right_refusal(record, answer):
            pass
        elif resp_text.strip() and answer.blocked_reason:
            is_valid_resp = False
            inv_reason = f"blocked_halfway: {answer.blocked_reason}"
        elif not resp_text.strip():
            is_valid_resp = False
            inv_reason = "empty_or_whitespace_response"
        elif record.category == "structured_output" or any(
            k in record.metadata for k in ("required_keys", "field_types", "expected_schema")
        ):
            # Check if StructuredOutputMetric with strip_markdown_fence=True is active
            struct_candidate = resp_text.strip()
            for m in self.metrics:
                if getattr(m, "name", "") == "structured_output" and getattr(m, "strip_markdown_fence", False):
                    from openbench.metrics.structured_output import extract_fenced_json
                    struct_candidate, _ = extract_fenced_json(resp_text)
                    break
            try:
                read_json(struct_candidate)
            except json.JSONDecodeError as exc:
                is_valid_resp = False
                inv_reason = f"invalid_json_structure: {exc.msg}"
        return is_valid_resp, inv_reason

    def to_judge(self, answers: Iterable[tuple[Any, ResponseItem | CacheRecord]]) -> list[tuple[Any, str]]:
        """The answers that a judge is asked about, each with its task: those with a text that can be scored (v0.6.1)."""
        return [
            (record, answer.response) for record, answer in answers
            if self._check_response(record, answer)[0] and not is_right_refusal(record, answer)
        ]

    def evaluate(
        self,
        dataset: Dataset,
        response_set: ModelResponseSet,
    ) -> EvaluationResult:
        """Evaluate a single ModelResponseSet against a validated Dataset."""
        from openbench import __version__

        full_dataset_ids = {rec.id for rec in dataset.records}
        selected_ids, id_filter_summary, id_filter_warnings = self._resolve_id_filter(dataset)

        if any(
            x is not None
            for x in (
                self.config.categories,
                self.config.difficulties,
                self.config.tags,
                self.config.languages,
                selected_ids,
            )
        ):
            active_dataset = dataset.filter(
                categories=self.config.categories,
                difficulties=self.config.difficulties,
                tags=self.config.tags,
                languages=self.config.languages,
                ids=selected_ids,
            )
        else:
            active_dataset = dataset
        self._check_metrics(active_dataset)

        active_dataset_ids = {rec.id for rec in active_dataset.records}
        excluded_dataset_ids = full_dataset_ids - active_dataset_ids
        response_item_map = response_set.response_item_map

        # Responses matching an intentionally excluded dataset ID are NOT unknown IDs; only IDs absent from the full dataset are unknown.
        unknown_ids = sorted(
            rid
            for rid in response_item_map
            if rid not in active_dataset_ids and rid not in excluded_dataset_ids
        )
        if unknown_ids and self.config.strict_unknown_ids:
            raise ResponseValidationError(
                f"Response set contains {len(unknown_ids)} unknown dataset ID(s): "
                f"{', '.join(unknown_ids)}"
            )

        missing_ids: list[str] = []
        missing_by_category: dict[str, list[str]] = {}
        missing_by_difficulty: dict[str, list[str]] = {}

        invalid_response_ids: list[str] = []
        invalid_reasons: dict[str, str] = {}

        individual_results: list[ItemEvaluationResult] = []
        per_metric_items: dict[str, list[MetricResult]] = {m.name: [] for m in self.metrics}

        cat_total_counts: dict[str, int] = {}
        cat_evaluated_counts: dict[str, int] = {}
        cat_metric_results: dict[str, dict[str, list[MetricResult]]] = {}

        diff_total_counts: dict[str, int] = {}
        diff_evaluated_counts: dict[str, int] = {}
        diff_metric_results: dict[str, dict[str, list[MetricResult]]] = {}

        latencies: list[float] = []
        prompt_tokens_list: list[int] = []
        completion_tokens_list: list[int] = []
        total_tokens_list: list[int] = []

        # Validate every present response first, so metrics can see the valid ones up front.
        validity: dict[str, tuple[bool, str | None]] = {}
        valid_items: list[tuple[Any, str]] = []
        for record in active_dataset.records:
            if record.id in response_item_map:
                answer = response_item_map[record.id]
                validity[record.id] = self._check_response(record, answer)
                valid_items += self.to_judge([(record, answer)])
        for metric in self.metrics:
            metric.prepare_items(list(valid_items))

        unscored_total: dict[str, int] = {m.name: 0 for m in self.metrics}
        cat_unscored: dict[str, dict[str, int]] = {}
        diff_unscored: dict[str, dict[str, int]] = {}

        for record in active_dataset.records:
            cat = record.category
            diff = record.difficulty
            metadata = record.metadata
            if not self.config.save_item_metadata:
                metadata = {"cluster_id": metadata["cluster_id"]} if "cluster_id" in metadata else {}

            cat_total_counts[cat] = cat_total_counts.get(cat, 0) + 1
            cat_metric_results.setdefault(cat, {m.name: [] for m in self.metrics})
            cat_unscored.setdefault(cat, {m.name: 0 for m in self.metrics})

            diff_total_counts[diff] = diff_total_counts.get(diff, 0) + 1
            diff_metric_results.setdefault(diff, {m.name: [] for m in self.metrics})
            diff_unscored.setdefault(diff, {m.name: 0 for m in self.metrics})

            if record.id not in response_item_map:
                missing_ids.append(record.id)
                missing_by_category.setdefault(cat, []).append(record.id)
                missing_by_difficulty.setdefault(diff, []).append(record.id)
                individual_results.append(
                    ItemEvaluationResult(
                        id=record.id,
                        category=cat,
                        difficulty=diff,
                        prompt=record.prompt,
                        expected_answer=record.expected_answer,
                        model_response=None,
                        status="missing",
                        metrics={},
                        metadata=metadata,
                    )
                )
                continue

            cat_evaluated_counts[cat] = cat_evaluated_counts.get(cat, 0) + 1
            diff_evaluated_counts[diff] = diff_evaluated_counts.get(diff, 0) + 1

            resp_item = response_item_map[record.id]
            resp_text = resp_item.response

            if resp_item.latency_ms is not None:
                latencies.append(resp_item.latency_ms)
            if resp_item.token_usage is not None:
                if "prompt_tokens" in resp_item.token_usage:
                    prompt_tokens_list.append(resp_item.token_usage["prompt_tokens"])
                if "completion_tokens" in resp_item.token_usage:
                    completion_tokens_list.append(resp_item.token_usage["completion_tokens"])
                if "total_tokens" in resp_item.token_usage:
                    total_tokens_list.append(resp_item.token_usage["total_tokens"])
                elif "prompt_tokens" in resp_item.token_usage and "completion_tokens" in resp_item.token_usage:
                    total_tokens_list.append(
                        resp_item.token_usage["prompt_tokens"]
                        + resp_item.token_usage["completion_tokens"]
                    )

            is_valid_resp, inv_reason = validity[record.id]

            if not is_valid_resp and inv_reason is not None:
                invalid_response_ids.append(record.id)
                invalid_reasons[record.id] = inv_reason

            item_metrics: dict[str, MetricResult] = {}
            right_refusal = is_right_refusal(record, resp_item)
            for metric in self.metrics:
                m_res = metric.compute_item(record, "" if resp_item.blocked_reason else resp_text)
                if right_refusal and m_res is not None:
                    m_res = _result_of_refusal(metric, resp_item.empty_reason)
                if m_res is None:
                    if not metric.allows_missing_item_result and not right_refusal:
                        raise ConfigurationError(
                            f"Metric '{metric.name}' returned None for item '{record.id}' but "
                            "does not set allows_missing_item_result = True"
                        )
                    unscored_total[metric.name] += 1
                    cat_unscored[cat][metric.name] += 1
                    diff_unscored[diff][metric.name] += 1
                    continue
                item_metrics[metric.name] = m_res
                per_metric_items[metric.name].append(m_res)
                cat_metric_results[cat][metric.name].append(m_res)
                diff_metric_results[diff][metric.name].append(m_res)

            individual_results.append(
                ItemEvaluationResult(
                    id=record.id,
                    category=cat,
                    difficulty=diff,
                    prompt=record.prompt,
                    expected_answer=record.expected_answer,
                    model_response=resp_text,
                    status="evaluated",
                    metrics=item_metrics,
                    latency_ms=resp_item.latency_ms,
                    token_usage=resp_item.token_usage,
                    is_valid_response=is_valid_resp,
                    invalid_reason=inv_reason,
                    metadata=metadata,
                    cut_off=resp_item.cut_off,
                    empty_reason=resp_item.empty_reason,
                    asked_once=resp_item.asked_once,
                    blocked_reason=resp_item.blocked_reason if resp_text.strip() else None,
                    right_refusal=right_refusal,
                )
            )

        # Notice: Intentionally excluded dataset records are NOT part of active_dataset.records
        # and are never counted as failed/missing responses.
        aggregate_results: dict[str, AggregateMetricResult] = {}
        for metric in self.metrics:
            aggregate_results[metric.name] = metric.aggregate(
                per_metric_items[metric.name],
                total_dataset_items=len(active_dataset.records) - unscored_total[metric.name],
            )
            if unscored_total[metric.name]:
                aggregate_results[metric.name].details["unscored_items"] = unscored_total[metric.name]

        group_na_warnings: list[str] = []
        category_breakdown: dict[str, dict[str, Any]] = {}
        for cat in sorted(cat_total_counts):
            total_c = cat_total_counts[cat]
            eval_c = cat_evaluated_counts.get(cat, 0)
            cat_metrics_summary: dict[str, float | None] = {}
            for metric in self.metrics:
                n_unscored = cat_unscored[cat][metric.name]
                if n_unscored and not cat_metric_results[cat][metric.name]:
                    # No item of this group has a result: "not available", not a score of 0.0.
                    cat_metrics_summary[metric.name] = None
                    group_na_warnings.append(
                        f"Metric '{metric.name}' returned no result for any of the {n_unscored} "
                        f"item(s) in category '{cat}'; its score there is n/a, not 0.0."
                    )
                    continue
                agg_c = metric.aggregate(
                    cat_metric_results[cat][metric.name],
                    total_dataset_items=total_c - n_unscored,
                )
                cat_metrics_summary[metric.name] = round(agg_c.score, 6)
            category_breakdown[cat] = {
                "total_items": total_c,
                "evaluated_items": eval_c,
                "missing_items": total_c - eval_c,
                "metrics": cat_metrics_summary,
            }

        difficulty_breakdown: dict[str, dict[str, Any]] = {}
        for diff in sorted(diff_total_counts):
            total_d = diff_total_counts[diff]
            eval_d = diff_evaluated_counts.get(diff, 0)
            diff_metrics_summary: dict[str, float | None] = {}
            for metric in self.metrics:
                n_unscored = diff_unscored[diff][metric.name]
                if n_unscored and not diff_metric_results[diff][metric.name]:
                    diff_metrics_summary[metric.name] = None
                    group_na_warnings.append(
                        f"Metric '{metric.name}' returned no result for any of the {n_unscored} "
                        f"item(s) in difficulty '{diff}'; its score there is n/a, not 0.0."
                    )
                    continue
                agg_d = metric.aggregate(
                    diff_metric_results[diff][metric.name],
                    total_dataset_items=total_d - n_unscored,
                )
                diff_metrics_summary[metric.name] = round(agg_d.score, 6)
            difficulty_breakdown[diff] = {
                "total_items": total_d,
                "evaluated_items": eval_d,
                "missing_items": total_d - eval_d,
                "metrics": diff_metrics_summary,
            }

        missing_breakdown = {
            "total_missing": len(missing_ids),
            "missing_ids": list(missing_ids),
            "by_category": {k: len(v) for k, v in sorted(missing_by_category.items())},
            "by_difficulty": {k: len(v) for k, v in sorted(missing_by_difficulty.items())},
        }

        invalid_response_breakdown = {
            "total_invalid": len(invalid_response_ids),
            "invalid_ids": list(invalid_response_ids),
            "reasons": dict(invalid_reasons),
        }

        performance_summary: dict[str, Any] = {
            "latency_supplied": len(latencies) > 0,
            "token_usage_supplied": len(total_tokens_list) > 0,
        }
        if latencies:
            sorted_lat = sorted(latencies)
            performance_summary["latency_ms"] = {
                "count": len(latencies),
                "min": round(min(latencies), 3),
                "max": round(max(latencies), 3),
                "mean": round(sum(latencies) / len(latencies), 3),
                "median": round(sorted_lat[len(sorted_lat) // 2], 3),
            }
        if total_tokens_list:
            performance_summary["token_usage"] = {
                "count": len(total_tokens_list),
                "total_prompt_tokens": sum(prompt_tokens_list),
                "total_completion_tokens": sum(completion_tokens_list),
                "total_tokens": sum(total_tokens_list),
                "mean_total_tokens": round(sum(total_tokens_list) / len(total_tokens_list), 2),
            }

        warnings: list[str] = list(id_filter_warnings)
        cut_off = cut_off_note(individual_results, response_set.inference_config.get("max_tokens"))
        if cut_off:
            warnings.append(cut_off)
        warnings += number_notes(individual_results)
        if missing_ids:
            warnings.append(
                f"{len(missing_ids)} dataset item(s) had no matching response from model "
                f"'{response_set.model_name}' and were scored as 0.0 in aggregate metrics: "
                f"{', '.join(missing_ids)}"
            )
        if unknown_ids:
            warnings.append(
                f"{len(unknown_ids)} response ID(s) did not match any record in dataset "
                f"'{active_dataset.name}' and were ignored: {', '.join(unknown_ids)}"
            )
        if invalid_response_ids:
            warnings.append(
                f"{len(invalid_response_ids)} response(s) were empty, structurally invalid or cut off by a safety check: "
                f"{', '.join(invalid_response_ids)}"
            )
        # A task file from somebody else can say so too, so every report of the scores names it.
        warnings += right_refusals_note(individual_results)

        for metric in self.metrics:
            if unscored_total[metric.name]:
                warnings.append(
                    f"Metric '{metric.name}' returned no result for {unscored_total[metric.name]} "
                    "item(s); they are left out of its scores, which are therefore means over "
                    "fewer items."
                )

        warnings.extend(group_na_warnings)
        for metric in self.metrics:
            if unscored_total[metric.name] and not per_metric_items[metric.name]:
                warnings.append(
                    f"Metric '{metric.name}' has no result for any response. Its overall score is "
                    "shown as 0.0 and means n/a."
                )
            warnings.extend(w for w in metric.evaluation_warnings(response_set.model_name) if w not in warnings)

        if id_filter_summary is not None:
            evaluated_selected_ids = [
                item.id for item in individual_results if item.status == "evaluated"
            ]
            id_filter_summary["evaluated_ids_count"] = len(evaluated_selected_ids)
            id_filter_summary["evaluated_ids"] = evaluated_selected_ids
            id_filter_summary["missing_selected_ids"] = list(missing_ids)

        limitations = [
            "OpenBench AI uses deterministic and reference-based metrics and does not "
            "measure general LLM intelligence or open-ended reasoning quality.",
            "Keyword coverage checks lexical presence only and is not equivalent to semantic correctness.",
        ]
        if any(m.name in {"semantic_similarity", "lexical_similarity"} for m in self.metrics):
            limitations.append(
                "The default local_ngram_hash provider performs lexical comparison (lexical_similarity) "
                "and is NOT semantic understanding or proof of factual correctness."
            )
        if "safety" in active_dataset.categories:
            limitations.append(
                "Safety dataset evaluation uses reference-based checks and "
                "does NOT provide comprehensive safety or alignment certification."
            )

        ds_summary = active_dataset.summary()
        if id_filter_summary is not None:
            ds_summary["unfiltered_total_records"] = len(dataset.records)
            ds_summary["selected_ids_checksum"] = id_filter_summary["selected_ids_checksum"]

        timestamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        return EvaluationResult(
            project_version=__version__,
            evaluation_timestamp=timestamp,
            dataset_summary=ds_summary,
            model_name=response_set.model_name,
            model_version=response_set.model_version,
            model_provider=response_set.model_provider,
            inference_config=dict(response_set.inference_config),
            config=self.config.to_dict(),
            metrics_used=[m.config_summary() for m in self.metrics],
            aggregate_results=aggregate_results,
            category_breakdown=category_breakdown,
            difficulty_breakdown=difficulty_breakdown,
            missing_breakdown=missing_breakdown,
            invalid_response_breakdown=invalid_response_breakdown,
            performance_summary=performance_summary,
            individual_results=individual_results,
            missing_response_ids=missing_ids,
            unknown_response_ids=unknown_ids,
            warnings=warnings,
            limitations=limitations,
            id_filter_summary=id_filter_summary,
        )

    def evaluate_multiple(
        self,
        dataset: Dataset,
        response_sets: list[ModelResponseSet],
    ) -> list[EvaluationResult]:
        """Evaluate multiple models independently on the same dataset."""
        if not response_sets:
            raise ConfigurationError("At least one ModelResponseSet is required for evaluation")
        return [self.evaluate(dataset, rs) for rs in response_sets]

    def evaluate_files(
        self,
        dataset_path: str | Path,
        responses_path: str | Path,
    ) -> list[EvaluationResult]:
        """Convenience method to load a dataset and response file and evaluate all models inside."""
        dataset = DatasetLoader.load(dataset_path)
        response_sets = ResponseLoader.load_all(responses_path)
        return self.evaluate_multiple(dataset, response_sets)
