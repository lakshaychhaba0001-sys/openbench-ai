"""Structured Experiment & Run Management System for OpenBench AI (v0.3.0; lineage and repeat groups v0.4.0)."""

from __future__ import annotations

import json
import platform
import shutil
import stat
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from openbench.adapters.base import BaseModelAdapter
from openbench.cache import ResponseCache
from openbench.comparison import ComparisonResult, ModelComparator
from openbench.dataset import Dataset, DatasetLoader
from openbench.evaluator import (
    EvaluationConfig,
    EvaluationResult,
    Evaluator,
    ModelResponseSet,
    ResponseItem,
    ResponseLoader,
)
from openbench.exceptions import ConfigurationError, OpenBenchError, RunNotWholeError
from openbench.execution import ExecutionConfig, ExecutionEngine
from openbench.filewrite import write_text
from openbench.history import ResultHistoryStore
from openbench.integrity import (
    IntegrityCheckResult,
    RunIntegrityVerifier,
    compute_dict_sha256,
    compute_file_sha256,
)
from openbench.interrupt import stop_requested
from openbench.judging import (
    judge_metrics,
    judge_options,
    judge_plans,
    judge_rooms,
    no_key_note,
    why_not_limited,
    with_judge_pace,
    with_stored_rooms,
)
from openbench.lineage import (
    GROUP_INDEX_SCHEMA_VERSION,
    RUN_SCHEMA_VERSION,
    SEED_DISCLAIMER,
    RunLineage,
    generation_config_without_seed,
    ids_sha256,
    is_variant_name,
    legacy_lineage,
    new_repeat_group_id,
    record_content_hashes,
    seed_status,
    validate_repeat_group_id,
    validate_run_id,
    validate_variant,
    variant_label,
)
from openbench.own_runs import with_mark
from openbench.performance import (
    PerformanceMonitor,
    PerformanceReport,
    PricingConfig,
    RequestTelemetry,
    ceiling_tokens,
    stored_price_source,
    token_source_of,
)
from openbench.places import file_name, from_stored, map_settings, shown_place, to_stored
from openbench.reporting import ReportGenerator
from openbench.security import hidden_setting_names, redact_sensitive_data
from openbench.spend_guard import SpendGuard, SpendLimitError

if TYPE_CHECKING:
    from openbench.resume_plan import ResumePlan


@dataclass
class ExperimentRecord:
    """Complete metadata record for a managed OpenBench AI experiment run."""

    run_id: str
    created_at: str
    started_at: str
    completed_at: str | None
    status: str  # "completed" | "partial" | "failed"
    execution_origin: str  # "provider_executed" | "external_responses_evaluated" | "manually_imported"
    dataset_identifier: str
    dataset_path: str
    dataset_version: str
    dataset_checksum: str
    model_provider: str
    model_name: str
    model_version: str
    is_mock_provider: bool
    metric_configuration: dict[str, Any]
    generation_configuration: dict[str, Any]
    execution_configuration: dict[str, Any]
    openbench_version: str
    environment_metadata: dict[str, Any]
    run_dir: str
    aggregate_scores: dict[str, float] = field(default_factory=dict)
    total_items: int = 0
    completed_items: int = 0
    failed_items: int = 0
    failure_info: dict[str, Any] = field(default_factory=dict)
    #: v0.4.0 lineage block (empty for records built without one; legacy runs are mapped
    #: to :func:`openbench.lineage.legacy_lineage` when loaded).
    lineage: dict[str, Any] = field(default_factory=dict)

    @property
    def repeat_group_id(self) -> str | None:
        return self.lineage.get("repeat_group_id") if self.lineage else None

    @property
    def repetition_index(self) -> int:
        return int(self.lineage.get("repetition_index", 0)) if self.lineage else 0

    @property
    def variant(self) -> str | None:
        """The short name given to this run's settings, or ``None`` (v0.6.0)."""
        name = self.lineage.get("variant") if self.lineage else None
        return name if is_variant_name(name) else None

    @property
    def model_label(self) -> str:
        """``MODEL [NAME]`` for a run with a variant name, otherwise the model name (v0.6.0)."""
        return variant_label(self.model_name, self.variant)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "status": self.status,
            "execution_origin": self.execution_origin,
            "dataset_identifier": self.dataset_identifier,
            "dataset_path": self.dataset_path,
            "dataset_version": self.dataset_version,
            "dataset_checksum": self.dataset_checksum,
            "model_provider": self.model_provider,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "is_mock_provider": self.is_mock_provider,
            "metric_configuration": redact_sensitive_data(dict(self.metric_configuration)),
            "generation_configuration": redact_sensitive_data(dict(self.generation_configuration)),
            "execution_configuration": redact_sensitive_data(dict(self.execution_configuration)),
            "openbench_version": self.openbench_version,
            "environment_metadata": dict(self.environment_metadata),
            "run_dir": self.run_dir,
            "aggregate_scores": {k: round(v, 6) for k, v in self.aggregate_scores.items()},
            "total_items": self.total_items,
            "completed_items": self.completed_items,
            "failed_items": self.failed_items,
            "failure_info": dict(self.failure_info),
        }
        if self.lineage:
            payload["lineage"] = dict(self.lineage)
        return payload


@dataclass
class RepeatGroupResult:
    """Result of executing (or resuming) a repeat group of runs (v0.4.0)."""

    repeat_group_id: str | None
    planned_repetitions: int
    records: list[ExperimentRecord]
    evaluations: list[EvaluationResult]
    performance_reports: list[PerformanceReport]
    index_path: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def completed_repetitions(self) -> int:
        return sum(1 for r in self.records if r.status == "completed")

    @property
    def is_complete(self) -> bool:
        return (
            len(self.records) == self.planned_repetitions
            and self.completed_repetitions == self.planned_repetitions
        )


class ExperimentManager:
    """Manages structured experiment execution, storage, resumption, comparison, and integrity verification.

    Directory Layout per Run (`<experiments_root>/run_<id>/`):
    - `config.json`: Full experiment, dataset, metric, execution, and generation configuration.
    - `model_metadata.json`: Provider, model name, revision, mock status, and execution origin.
    - `responses.json`: Standard OpenBench response payload (`model_name`, `model_version`, `responses`).
    - `evaluation.json`: Full `EvaluationResult` report with category/difficulty breakdowns.
    - `performance.json`: Full `PerformanceReport` with latency percentiles, token accounting, and retries.
    - `reproducibility.json`: Cryptographic SHA-256 checksums for all artifacts, configs, and dataset.
    - `logs.jsonl`: Per-request execution event stream.
    """

    def __init__(
        self,
        experiments_root: str | Path | None = None,
        history_store: ResultHistoryStore | None = None,
    ) -> None:
        if experiments_root is not None:
            self.root = Path(experiments_root)
        else:
            self.root = Path.cwd() / "experiments"
        if self.root.exists() and not self.root.is_dir():
            raise ConfigurationError(f"the experiments folder {self.root} is a file")
        self.history_store = history_store

    def _run_dir(self, run_id: str) -> Path:
        try:
            folder_name = validate_run_id(run_id)
        except ConfigurationError as exc:
            # Unsafe IDs are reported as unknown runs (never resolved outside the root).
            raise KeyError(str(exc)) from exc
        return self.root / folder_name

    def validate_run_for_deletion(self, run_id: str) -> ExperimentRecord:
        """Validate a stored run before deleting it, without changing any files."""
        path = self._run_dir(run_id)
        is_junction = getattr(path, "is_junction", lambda: False)
        if (path.is_symlink() or is_junction() or not path.is_dir()
                or path.resolve().parent != self.root.resolve()):
            raise KeyError(f"Run {run_id!r} is not a real directory directly inside the runs root")
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
        if attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
            raise KeyError(f"Run {run_id!r} is a reparse point")
        record = self.load_run_record(run_id)
        if record.repeat_group_id:
            validate_repeat_group_id(record.repeat_group_id)
            index_tmp = self._group_index_path(record.repeat_group_id).with_suffix(".json.tmp")
            if index_tmp.is_symlink() or getattr(index_tmp, "is_junction", lambda: False)():
                raise KeyError(f"Group index temporary file {index_tmp} is a link")
            if index_tmp.exists() and getattr(index_tmp.lstat(), "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
                raise KeyError(f"Group index temporary file {index_tmp} is a reparse point")
        return record

    def delete_run(self, run_id: str) -> None:
        """Delete a validated run and rebuild its repeat-group index, if any."""
        record = self.validate_run_for_deletion(run_id)
        group_id = record.repeat_group_id
        if group_id and self._read_group_index(group_id) is None:
            # Preserve the planned count if this is the last member and the index was missing.
            self.rebuild_group_index(group_id)
        shutil.rmtree(self._run_dir(run_id))
        if group_id:
            self.rebuild_group_index(group_id)

    def _group_index_path(self, repeat_group_id: str) -> Path:
        validate_repeat_group_id(repeat_group_id)
        # Stored as a file at the experiments root (not a sub-directory) so tools that
        # enumerate run directories, including v0.3.1 readers, are unaffected.
        return self.root / f"{repeat_group_id}.json"

    @staticmethod
    def _environment_metadata() -> dict[str, Any]:
        return {
            "python_version": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
        }

    def execute_and_record(
        self,
        dataset: Dataset,
        provider: BaseModelAdapter,
        evaluation_config: EvaluationConfig | None = None,
        execution_config: ExecutionConfig | None = None,
        cache: ResponseCache | None = None,
        run_id: str | None = None,
        existing_responses: dict[str, ResponseItem] | None = None,
        lineage: RunLineage | None = None,
        spend_guard: SpendGuard | None = None,
        stored_metric_configuration: dict[str, Any] | None = None,
    ) -> tuple[ExperimentRecord, EvaluationResult, PerformanceReport]:
        """Run a dataset through `ExecutionEngine`, evaluate via `Evaluator`, and persist all 7 run artifacts.

        v0.4.0: ``lineage`` identifies the run's repeat group and repetition (``None`` means
        a single run). A repetition seed in the lineage is applied to the provider, and the
        repetition context isolates the run's cache entries.

        v0.6.0: ``spend_guard`` holds a cost limit for the model and its judges, and can be shared
        by several runs. Without one, ``execution_config.max_cost`` makes one for this run. A run
        that is stopped, by the limit or with Ctrl+C (:mod:`openbench.interrupt`), keeps its answers
        and is stored as ``partial``. So is one whose judge failed as a whole (:func:`judge_failure`), and
        resuming it asks the judge again. A resumed run is
        stored with ``stored_metric_configuration``, the one it began with, so that the members of
        a repeat group still agree on it. The items that ran are in its lineage.
        """
        from openbench import __version__

        run_lineage = lineage or RunLineage()
        if (
            run_lineage.repetition_seed is not None
            and provider.generation_config.seed != run_lineage.repetition_seed
        ):
            provider = provider.with_generation_seed(run_lineage.repetition_seed)

        eval_cfg = evaluation_config or EvaluationConfig()
        exec_cfg = execution_config or ExecutionConfig(timeout_seconds=provider.timeout_seconds)

        spend_guard = spend_guard or _guard_from_config(exec_cfg)
        only_counts = spend_guard if spend_guard is not None and spend_guard.limit is None else None
        spent_before = spend_guard.spent if spend_guard is not None else 0.0
        evaluator = Evaluator(config=eval_cfg, spend_guard=spend_guard)
        active_dataset = evaluator._apply_configured_filters(dataset)
        for metric in evaluator.metrics:
            metric.keeps_answers = True  # they are paid for, so a judge that fails doesn't lose them
        # Before the run folder and the first request: nothing is stored or paid for if refused.
        evaluator.check_dataset(dataset)

        judged_before = None
        if run_lineage.looks is not None:
            from openbench.missing_marks import add_up_judge_calls, keep_marks

            with suppress(KeyError):
                judged_before = self.load_evaluation(run_id) if run_id else None
            keep_marks(evaluator, judged_before, active_dataset, run_id)

        resolved_run_id = run_id or self._new_run_id()
        if not resolved_run_id.startswith("run_"):
            resolved_run_id = f"run_{resolved_run_id}"
        run_dir = self._run_dir(resolved_run_id)
        is_new = not run_dir.exists()
        judges_before: dict[str, tuple[float, float]] = {}
        if not is_new:
            with suppress(KeyError, OpenBenchError):
                judges_before = self._used_by_judges(self.load_run_record(resolved_run_id))
        run_dir.mkdir(parents=True, exist_ok=True)

        created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        forwarded_before = int(getattr(provider, "seed_forward_count", 0))
        engine = ExecutionEngine(
            provider=provider,
            config=exec_cfg,
            cache=cache,
            repetition_context=run_lineage.repetition_context,
            # One that only counts leaves out what has no price. A limit refuses it.
            spend_guard=None if only_counts and not only_counts.covers(exec_cfg.pricing) else spend_guard,
        )
        try:
            outcome = engine.execute_dataset(
                active_dataset,
                existing_responses=existing_responses,
            )
            forwarded = int(getattr(provider, "seed_forward_count", 0)) - forwarded_before
            eval_result = evaluator.evaluate(active_dataset, outcome.response_set)
            if run_lineage.looks is not None:
                add_up_judge_calls(evaluator, judged_before, eval_result)
                judges_before = {}  # added up with the calls
            for name, before in judges_before.items():
                if not before[0] or name not in eval_result.aggregate_results:
                    continue
                # Asked again, the marks from before come from the judge's cache, but they were paid for.
                details = eval_result.aggregate_results[name].details
                for key, amount in zip(("judge_used", "judge_used_at_most"), before, strict=True):
                    details[key] = round(float(details.get(key) or 0.0) + amount, 9)
        except BaseException:
            if is_new:  # nothing was stored, and an empty folder looks like a broken run
                with suppress(OSError):
                    run_dir.rmdir()
            raise
        perf_report = outcome.performance_report

        if len(outcome.failed_record_ids) == 0 and not outcome.was_cancelled:
            status = "completed"
        elif len(outcome.completed_record_ids) > 0:
            status = "partial"
        else:
            status = "failed"
        # Every task may have its answer and the judging still not be finished.
        if status == "completed" and stop_requested() and any(
            item.status == "evaluated" and item.is_valid_response and len(item.metrics) < len(evaluator.metrics)
            for item in eval_result.individual_results
        ):
            status = "partial"
        if status == "completed" and judge_failure(eval_result):
            status = "partial"
        if spend_guard is not None and spend_guard.limit is not None:
            if spend_guard.stopped and status == "completed":
                status = "partial"
            earlier = self.load_performance(resolved_run_id).get("cost_limit")  # when resumed
            used_before = float(earlier.get("used_by_run") or 0.0) if isinstance(earlier, dict) else 0.0
            perf_report.cost_limit = spend_guard.to_dict(used_by_run=used_before + spend_guard.spent - spent_before)

        failure_info = {
            "failed_record_ids": list(outcome.failed_record_ids),
            "failed_count": len(outcome.failed_record_ids),
            "timeout_count": perf_report.timeout_count,
            "retry_count": perf_report.retry_count,
            "was_cancelled": outcome.was_cancelled,
        }
        # v0.5.0: rate-limit counters are recorded only when they apply, so v0.4.0 runs are unchanged.
        if outcome.rate_limited_retries:
            failure_info["rate_limited_retries"] = outcome.rate_limited_retries
        if exec_cfg.max_requests_per_minute:
            failure_info["rate_limit_wait_seconds"] = outcome.rate_limit_wait_seconds
        logs = outcome.execution_logs
        if run_lineage.looks is not None:
            # A look may only count tasks that were really asked, so a stop in the middle is noted.
            sent = {entry["record_id"] for entry in logs if not entry.get("key_refused")}
            failure_info["not_sent"] = sum(task not in sent for task in outcome.failed_record_ids)
            # Such a run grows with every look. Its log still says when each answer was given.
            logs = self._logs_of_answers(run_dir, existing_responses or {}) + logs

        env_meta = self._environment_metadata()
        gen_cfg_dict = redact_sensitive_data(provider.reproducibility_metadata())
        eval_cfg_dict = stored_metric_configuration or redact_sensitive_data(eval_cfg.to_dict())
        rooms = judge_rooms(metric.config_summary() for metric in evaluator.metrics)
        if rooms and stored_metric_configuration is None:
            eval_cfg_dict[_JUDGE_ROOMS] = rooms  # for a resume in a version with another usual one
        exec_cfg_dict = redact_sensitive_data(exec_cfg.to_dict())
        folders = self._cache_folders(run_dir, engine.cache)
        if folders:
            exec_cfg_dict[_CACHE_FOLDERS] = folders

        record = ExperimentRecord(
            run_id=resolved_run_id,
            created_at=created_at,
            started_at=outcome.started_at,
            completed_at=outcome.completed_at,
            status=status,
            execution_origin="provider_executed",
            dataset_identifier=active_dataset.name,
            dataset_path=active_dataset.source_path,
            dataset_version=active_dataset.version,
            dataset_checksum=active_dataset.checksum,
            model_provider=provider.provider_name,
            model_name=provider.model_name,
            model_version=provider.model_version,
            is_mock_provider=bool(provider.is_mock),
            metric_configuration=eval_cfg_dict,
            generation_configuration=gen_cfg_dict,
            execution_configuration=exec_cfg_dict,
            openbench_version=__version__,
            environment_metadata=env_meta,
            run_dir=str(run_dir),
            aggregate_scores={
                k: round(v.score, 6) for k, v in eval_result.aggregate_results.items()
            },
            total_items=len(active_dataset),
            completed_items=len(outcome.completed_record_ids),
            failed_items=len(outcome.failed_record_ids),
            failure_info=failure_info,
            lineage=self._build_lineage(
                run_lineage,
                provider=provider,
                active_dataset=active_dataset,
                forwarded_requests=forwarded,
                cache_enabled=bool(engine.cache.enabled),
                cached_requests=perf_report.cached_requests,
                preserved_items=len(existing_responses or {}),
                run_id=resolved_run_id,
            ),
        )

        try:
            self._write_run_artifacts(
                run_dir=run_dir,
                record=record,
                response_set=outcome.response_set,
                eval_result=eval_result,
                perf_report=perf_report,
                logs=logs,
            )
        except OSError as exc:
            raise self._not_whole(resolved_run_id, str(exc)) from exc

        if self.history_store is not None:
            self.history_store.record(eval_result, report_path=run_dir / "evaluation.json")

        if run_lineage.repeat_group_id is not None:
            self.rebuild_group_index(run_lineage.repeat_group_id)

        return record, eval_result, perf_report

    @staticmethod
    def _log_entries(run_dir: Path) -> list[dict[str, Any]]:
        try:
            lines = (run_dir / "logs.jsonl").read_text(encoding="utf-8").split("\n")
            return [json.loads(line) for line in lines if line.strip()]
        except (OSError, ValueError):
            return []

    def _logs_of_answers(self, run_dir: Path, answers: dict[str, ResponseItem]) -> list[dict[str, Any]]:
        """The log entries of a stored run that say when these answers were given."""
        return [e for e in self._log_entries(run_dir) if e.get("event") in ("completed", "cache_hit") and e.get("record_id") in answers]

    def _cache_folders(self, run_dir: Path, cache: ResponseCache) -> list[str]:
        """The folders of stored answers that a run has used, now and before it was resumed (v0.6.1).

        A folder that can't be written down without the names above it is left out, as if it weren't known.
        """
        before = []
        with suppress(OSError, OpenBenchError):
            before = list(self._load_record_from_dir(run_dir).execution_configuration.get(_CACHE_FOLDERS) or [])
        now = Path(cache.cache_dir).resolve().as_posix()
        if cache.enabled and now not in before and to_stored(now, self.root) != now:
            before.append(now)
        return before

    def _new_run_id(self) -> str:
        while True:
            candidate = f"run_{uuid.uuid4().hex[:12]}"
            if not (self.root / candidate).exists():
                return candidate

    @staticmethod
    def _build_lineage(
        run_lineage: RunLineage,
        provider: BaseModelAdapter,
        active_dataset: Dataset,
        forwarded_requests: int,
        cache_enabled: bool,
        cached_requests: int,
        preserved_items: int,
        run_id: str,
    ) -> dict[str, Any]:
        seed_supplied = provider.generation_config.seed
        supported = bool(getattr(provider, "supports_generation_seed", False))
        base_seed = run_lineage.generation_base_seed
        rep_seed = run_lineage.repetition_seed
        if base_seed is None and rep_seed is None and seed_supplied is not None:
            # Single run with a seed from the profile or GenerationConfig.
            base_seed = rep_seed = seed_supplied
        selected = sorted(rec.id for rec in active_dataset.records)
        identity = run_lineage.to_dict()
        identity["experiment_id"] = run_lineage.experiment_id or (
            run_lineage.repeat_group_id or run_id
        )
        identity["generation_base_seed"] = base_seed
        identity["repetition_seed"] = rep_seed
        return {
            "schema_version": RUN_SCHEMA_VERSION,
            **identity,
            "seed_supplied": seed_supplied,
            "seed_supported_by_adapter": supported,
            "seed_passed_to_provider": forwarded_requests > 0,
            "seed_status": seed_status(seed_supplied, supported, forwarded_requests),
            "seed_disclaimer": SEED_DISCLAIMER,
            "selected_record_ids": selected,
            "selected_record_ids_sha256": ids_sha256(selected),
            "record_content_sha256": record_content_hashes(active_dataset.records),
            "cache_provenance": {
                "cache_enabled": cache_enabled,
                "repetition_context": (
                    list(run_lineage.repetition_context)
                    if run_lineage.repetition_context is not None
                    else None
                ),
                "cached_requests": int(cached_requests),
                "preserved_items_from_previous_attempt": int(preserved_items),
            },
        }

    def register_external_evaluation(
        self,
        dataset: Dataset,
        response_set: ModelResponseSet,
        eval_result: EvaluationResult,
        execution_origin: str = "external_responses_evaluated",
        run_id: str | None = None,
    ) -> ExperimentRecord:
        """Record an evaluation of externally supplied responses into the experiment store with honest provenance."""
        from openbench import __version__

        if execution_origin not in {"external_responses_evaluated", "manually_imported"}:
            raise ConfigurationError(
                "External evaluations must use execution_origin='external_responses_evaluated' or 'manually_imported'"
            )

        resolved_run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        if not resolved_run_id.startswith("run_"):
            resolved_run_id = f"run_{resolved_run_id}"
        run_dir = self._run_dir(resolved_run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        telemetry_items: list[RequestTelemetry] = []
        resp_map = response_set.response_item_map
        for rec in dataset.records:
            if rec.id in resp_map:
                ri = resp_map[rec.id]
                tok_src = token_source_of(ri.token_usage, ri.token_source)
                telemetry_items.append(
                    RequestTelemetry(
                        record_id=rec.id,
                        category=rec.category,
                        difficulty=rec.difficulty,
                        status="completed",
                        latency_ms=ri.latency_ms,
                        token_source=tok_src,
                        prompt_tokens=ri.token_usage.get("prompt_tokens") if ri.token_usage else None,
                        completion_tokens=ri.token_usage.get("completion_tokens") if ri.token_usage else None,
                        total_tokens=ri.token_usage.get("total_tokens") if ri.token_usage else None,
                        reasoning_tokens=(ri.token_usage or {}).get("reasoning_tokens"),
                    )
                )
            else:
                telemetry_items.append(
                    RequestTelemetry(
                        record_id=rec.id,
                        category=rec.category,
                        difficulty=rec.difficulty,
                        status="failed",
                        error_type="missing_response",
                    )
                )

        perf_report = PerformanceMonitor.summarize(telemetry_items, total_duration_ms=None)
        record = ExperimentRecord(
            run_id=resolved_run_id,
            created_at=now_iso,
            started_at=now_iso,
            completed_at=now_iso,
            status="completed" if eval_result.missing_responses_count == 0 else "partial",
            execution_origin=execution_origin,
            dataset_identifier=dataset.name,
            dataset_path=dataset.source_path,
            dataset_version=dataset.version,
            dataset_checksum=dataset.checksum,
            model_provider=response_set.model_provider,
            model_name=response_set.model_name,
            model_version=response_set.model_version,
            is_mock_provider=False,
            metric_configuration=redact_sensitive_data(eval_result.config),
            generation_configuration=redact_sensitive_data(response_set.inference_config),
            execution_configuration={"execution_origin": execution_origin},
            openbench_version=__version__,
            environment_metadata=self._environment_metadata(),
            run_dir=str(run_dir),
            aggregate_scores={
                k: round(v.score, 6) for k, v in eval_result.aggregate_results.items()
            },
            total_items=len(dataset),
            completed_items=eval_result.evaluated_items_count,
            failed_items=eval_result.missing_responses_count,
            failure_info={"missing_response_ids": list(eval_result.missing_response_ids)},
        )

        self._write_run_artifacts(
            run_dir=run_dir,
            record=record,
            response_set=response_set,
            eval_result=eval_result,
            perf_report=perf_report,
            logs=[
                {
                    "timestamp": now_iso,
                    "event": execution_origin,
                    "source_path": file_name(response_set.source_path),
                }
            ],
        )
        return record

    def _write_run_artifacts(
        self,
        run_dir: Path,
        record: ExperimentRecord,
        response_set: ModelResponseSet,
        eval_result: EvaluationResult,
        perf_report: PerformanceReport | dict[str, Any],
        logs: list[dict[str, Any]],
    ) -> None:
        config_path = run_dir / "config.json"
        model_meta_path = run_dir / "model_metadata.json"
        responses_path = run_dir / "responses.json"
        eval_path = run_dir / "evaluation.json"
        perf_path = run_dir / "performance.json"
        repro_path = run_dir / "reproducibility.json"
        logs_path = run_dir / "logs.jsonl"

        block = record.lineage.get("looks") if record.lineage else None
        if block:
            from openbench.looks import run_notes

            # An evaluation file can be read on its own, so it says too that this isn't a full test.
            eval_result.config = {**eval_result.config, "looks": block}
            notes = run_notes(block, len(eval_result.individual_results))
            eval_result.limitations = [*notes, *(text for text in eval_result.limitations if text not in notes)]

        def write_config(status: str) -> None:
            payload = with_mark({**_stored_record(record, self.root), "status": status})
            write_text(config_path, json.dumps(payload, indent=2) + "\n")

        # Not "completed" before everything else is there. If the disk fills up on the way, the run can then
        # be resumed: its answers are kept, and only what is missing is done again.
        write_config("partial" if record.status == "completed" else record.status)

        model_meta_payload = {
            "run_id": record.run_id,
            "execution_origin": record.execution_origin,
            "model_provider": record.model_provider,
            "model_name": record.model_name,
            "model_version": record.model_version,
            "is_mock_provider": record.is_mock_provider,
            "generation_configuration": record.generation_configuration,
        }
        if record.lineage:
            model_meta_payload["repeat_group_id"] = record.lineage.get("repeat_group_id")
            model_meta_payload["repetition_index"] = record.lineage.get("repetition_index", 0)
        write_text(model_meta_path, json.dumps(model_meta_payload, indent=2) + "\n")

        responses_payload = {
            "model_name": response_set.model_name,
            "model_version": response_set.model_version,
            "model_provider": response_set.model_provider,
            "inference_config": redact_sensitive_data(response_set.inference_config),
            "responses": [item.to_dict() for item in response_set.responses],
        }
        write_text(responses_path, json.dumps(responses_payload, indent=2) + "\n")

        ReportGenerator.save_json(eval_result, eval_path)
        performance = perf_report if isinstance(perf_report, dict) else perf_report.to_dict()
        write_text(perf_path, json.dumps(performance, indent=2) + "\n")

        log_lines = [json.dumps(entry, ensure_ascii=False) for entry in logs]
        write_text(logs_path, ("\n".join(log_lines) + "\n") if log_lines else "")
        if record.status == "completed":
            write_config(record.status)

        repro_payload = {
            "schema_version": RUN_SCHEMA_VERSION if record.lineage else "0.3.0",
            "run_id": record.run_id,
            "execution_origin": record.execution_origin,
            "created_at": record.created_at,
            "started_at": record.started_at,
            "completed_at": record.completed_at,
            "openbench_version": record.openbench_version,
            "environment_metadata": record.environment_metadata,
            "dataset_identifier": record.dataset_identifier,
            "dataset_version": record.dataset_version,
            "dataset_checksum": record.dataset_checksum,
            "model_provider": record.model_provider,
            "model_name": record.model_name,
            "model_version": record.model_version,
            "is_mock_provider": record.is_mock_provider,
            "metrics": [
                {"name": m.get("name"), "version": m.get("version", "0.1.0")}
                for m in eval_result.metrics_used
            ],
            "evaluation_configuration_checksum": compute_dict_sha256(record.metric_configuration),
            "generation_configuration_checksum": compute_dict_sha256(record.generation_configuration),
            "artifact_checksums": {
                "config_sha256": compute_file_sha256(config_path),
                "model_metadata_sha256": compute_file_sha256(model_meta_path),
                "responses_sha256": compute_file_sha256(responses_path),
                "evaluation_sha256": compute_file_sha256(eval_path),
                "performance_sha256": compute_file_sha256(perf_path),
            },
            "integrity_disclaimer": (
                "SHA-256 checksums verify file and configuration integrity on disk; "
                "they do NOT prove the factual truthfulness of a model result."
            ),
        }
        if record.lineage:
            repro_payload["lineage"] = dict(record.lineage)
            repro_payload["generation_configuration_without_seed_checksum"] = compute_dict_sha256(
                generation_config_without_seed(record.generation_configuration)
            )
        write_text(repro_path, json.dumps(repro_payload, indent=2) + "\n")

    def list_runs(
        self,
        status: str | None = None,
        provider: str | None = None,
        repeat_group_id: str | None = None,
        model: str | None = None,
        dataset: str | None = None,
    ) -> list[ExperimentRecord]:
        """List all experiment runs stored under `self.root` (optionally one repeat group)."""
        if not self.root.exists():
            return []
        records: list[ExperimentRecord] = []
        for d in sorted(self.root.iterdir()):
            if not d.is_dir() or not d.name.startswith("run_"):
                continue
            cfg_file = d / "config.json"
            if not cfg_file.exists():
                continue
            try:
                rec = self._load_record_from_dir(d)
            except OpenBenchError:
                # Skip corrupted run directories during listing rather than crashing list_runs()
                continue
            if status and rec.status.lower() != status.lower():
                continue
            if provider and rec.model_provider.lower() != provider.lower():
                continue
            if model and rec.model_name.lower() != model.lower():
                continue
            if dataset and rec.dataset_identifier.lower() != dataset.lower():
                continue
            if repeat_group_id is not None and rec.repeat_group_id != repeat_group_id:
                continue
            records.append(rec)
        return records

    def load_performance(self, run_id: str) -> dict[str, Any]:
        """Return a run's performance object, or an empty dict if it cannot be read."""
        path = self._run_dir(run_id) / "performance.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def inspect_run(self, run_id: str) -> dict[str, Any]:
        """Load complete metadata, evaluation summary, performance summary, and integrity status for a run."""
        run_dir = self._run_dir(run_id)
        if not run_dir.exists():
            raise KeyError(f"Experiment run '{run_id}' does not exist in {self.root}")
        rec = self._load_record_from_dir(run_dir)
        integrity = RunIntegrityVerifier.verify_run_directory(run_dir)
        try:
            perf_data = (
                json.loads((run_dir / "performance.json").read_text(encoding="utf-8"))
                if (run_dir / "performance.json").exists()
                else {}
            )
        except json.JSONDecodeError as exc:
            perf_data = {"error": f"Corrupted performance.json: {exc.msg}"}
        except UnicodeDecodeError:
            perf_data = {"error": "Corrupted performance.json: not valid UTF-8"}
        try:
            repro_data = (
                json.loads((run_dir / "reproducibility.json").read_text(encoding="utf-8"))
                if (run_dir / "reproducibility.json").exists()
                else {}
            )
        except json.JSONDecodeError as exc:
            repro_data = {"error": f"Corrupted reproducibility.json: {exc.msg}"}
        except UnicodeDecodeError:
            repro_data = {"error": "Corrupted reproducibility.json: not valid UTF-8"}
        return {
            "experiment": rec.to_dict(),
            "integrity": integrity.to_dict(),
            "performance": perf_data,
            "reproducibility": repro_data,
        }

    def verify_run(self, run_id: str) -> IntegrityCheckResult:
        """Run cryptographic checksum and provenance verification on a stored run."""
        run_dir = self._run_dir(run_id)
        if not run_dir.exists():
            raise KeyError(f"Experiment run '{run_id}' does not exist in {self.root}")
        return RunIntegrityVerifier.verify_run_directory(run_dir)

    def resume_run(
        self,
        run_id: str,
        provider: BaseModelAdapter,
        cache: ResponseCache | None = None,
        judge_api_key_env: str | None = None,
        max_cost: float | None = None,
        spend_guard: SpendGuard | None = None,
        judge_pace: Mapping[str, Any] | None = None,
        on_plan: Callable[[ResumePlan], None] | None = None,
    ) -> tuple[ExperimentRecord, EvaluationResult, PerformanceReport]:
        """Resume an interrupted or partial run, preserving already completed response items.

        ``judge_api_key_env`` (v0.6.0) names the variable with the key of the run's judge. A run
        doesn't store that name, so a run with a hosted judge can't be finished without it.

        A run with a cost limit keeps it (v0.6.0), and what was used under it before still counts,
        failed attempts included. ``max_cost`` sets another limit for the same total. A run that
        had none is refused if its judge has no prices in the currency of the limit.

        ``judge_pace`` (v0.6.0) replaces the judge's stored ``timeout_seconds``, ``concurrency`` and
        ``max_requests_per_minute``, each where it is given. They don't change a mark. ``None`` for one
        of them brings back its default.

        ``on_plan`` (v0.6.0) gets what is left to ask and the most it can cost, before the first
        request. It isn't called for a finished run. It can raise an error to stop here.

        ``provider`` must have the run's own ``extra_options`` and reasoning effort (v0.6.0).
        Otherwise :class:`ResumeSettingsError` is raised before any request.
        """
        run_dir = self._run_dir(run_id)
        if not run_dir.exists():
            raise KeyError(f"Experiment run '{run_id}' does not exist in {self.root}")

        rec = self._load_record_from_dir(run_dir)
        if rec.execution_origin != "provider_executed":
            raise ConfigurationError(
                f"Run '{rec.run_id}' has origin '{rec.execution_origin}' and is not eligible for provider resumption"
            )
        if _is_finished(rec):
            eval_res = self.load_evaluation(rec.run_id)
            perf_data = self.load_performance(rec.run_id)
            perf_rep = PerformanceReport(
                total_duration_ms=perf_data.get("total_duration_ms"),
                total_requests=perf_data.get("total_requests", rec.total_items),
                completed_requests=perf_data.get("completed_requests", rec.completed_items),
                cached_requests=perf_data.get("cached_requests", 0),
                failed_requests=perf_data.get("failed_requests", 0),
                timeout_count=perf_data.get("timeout_count", 0),
                retry_count=perf_data.get("retry_count", 0),
                latency_summary=perf_data.get("latency_summary", {}),
                throughput_requests_per_sec=perf_data.get("throughput_requests_per_sec"),
                token_usage_summary=perf_data.get("token_usage_summary", {}),
                estimated_cost=perf_data.get("estimated_cost"),
                cost_limit=perf_data.get("cost_limit"),
            )
            return rec, eval_res, perf_rep

        _check_resume_settings([rec], provider)
        dataset = DatasetLoader.load(rec.dataset_path)
        preserved_items = _stored_answers(rec)

        is_v040 = bool(rec.lineage) and not rec.lineage.get("legacy_run", False)
        eval_cfg = with_judge_pace(
            evaluation_config_from_record(rec, judge_api_key_env=judge_api_key_env), judge_pace or {}
        )
        lineage = RunLineage.from_dict(rec.lineage) if is_v040 else None
        exec_cfg = execution_config_from_record(rec, provider) if is_v040 else None
        if max_cost is None and spend_guard is None:
            max_cost = (self._limit_of_group(rec) or {}).get("limit")
        if max_cost is not None:
            exec_cfg = replace(exec_cfg or ExecutionConfig(timeout_seconds=provider.timeout_seconds), max_cost=max_cost)
        if spend_guard is None and exec_cfg is not None:
            _check_judges_are_limited(rec, eval_cfg, exec_cfg, provider, dataset)
            spend_guard = self._guard_for_resume(rec.run_id, exec_cfg)
        self._prepare_resume([rec], provider, cache, judge_api_key_env, on_plan)

        return self.execute_and_record(
            dataset=dataset,
            provider=provider,
            evaluation_config=eval_cfg,
            execution_config=exec_cfg,
            cache=cache,
            run_id=rec.run_id,
            existing_responses=preserved_items,
            lineage=lineage,
            spend_guard=spend_guard,
            stored_metric_configuration=dict(rec.metric_configuration) if is_v040 else None,
        )

    def _prepare_resume(
        self,
        records: Sequence[ExperimentRecord],
        provider: BaseModelAdapter,
        cache: ResponseCache | None,
        judge_api_key_env: str | None,
        on_plan: Callable[[ResumePlan], None] | None,
        template: ExperimentRecord | None = None,
        new: Sequence[RunLineage] = (),
    ) -> None:
        """Check the folder of stored answers, and tell ``on_plan`` what these runs still need.

        ``new`` are missing repetitions, with the settings of ``template``.
        """
        from openbench.resume_plan import OpenRun, plan_resume, stored_elsewhere

        runs = []
        every: list[tuple[ExperimentRecord, RunLineage | None]] = [(record, None) for record in records]
        every += [(template, lineage) for lineage in new] if template is not None else []
        for record, lineage in every:
            is_v040 = bool(record.lineage) and not record.lineage.get("legacy_run", False)
            marks = None
            if lineage is None and record.lineage.get("looks"):
                with suppress(KeyError):
                    marks = self.load_evaluation(record.run_id)
            runs.append(OpenRun(
                dataset=DatasetLoader.load(record.dataset_path),
                evaluation=evaluation_config_from_record(record, judge_api_key_env=judge_api_key_env),
                execution=execution_config_from_record(record, provider) if is_v040 else ExecutionConfig(),
                lineage=lineage or (RunLineage.from_dict(record.lineage) if is_v040 else RunLineage()),
                answers={} if lineage is not None else {name: item.response for name, item in _stored_answers(record).items()},
                run_id=record.run_id if lineage is None else None,
                marks=marks,
            ))
            used = record.execution_configuration.get(_CACHE_FOLDERS)
            if cache is not None and used and (found := stored_elsewhere(runs[-1], provider, cache, used)):
                raise OtherCacheError(record.run_id, used, cache.cache_dir, found)
        if on_plan is not None:
            on_plan(plan_resume(runs, provider, cache))

    def _guard_for_resume(self, run_id: str, config: ExecutionConfig) -> SpendGuard | None:
        """A guard for a stored run's limit that knows what was used under it so far.

        Runs that shared the limit, such as the repetitions of a group, carry the same budget ID.
        """
        if config.max_cost is None:
            return None
        stored = self.load_performance(run_id).get("cost_limit")
        if not isinstance(stored, dict):
            stored = self._limit_of_group(self.load_run_record(run_id))
        if not isinstance(stored, dict):
            used, assumed = self._used_without_limit(run_id)
            return _guard_from_config(config, already_spent=used, already_assumed=assumed)
        newest = stored
        for record in self.list_runs():
            if record.execution_configuration.get("max_cost") is None:
                continue
            other = self.load_performance(record.run_id).get("cost_limit")
            if (
                isinstance(other, dict)
                and other.get("budget_id") == stored.get("budget_id")
                # The total only grows, so the largest one is the newest.
                and float(other.get("used_in_all") or 0.0) > float(newest.get("used_in_all") or 0.0)
            ):
                newest = other
        return _guard_from_config(
            config,
            already_spent=float(newest.get("used_in_all") or 0.0),
            already_assumed=float(newest.get("counted_at_most") or 0.0),
            budget_id=stored.get("budget_id"),
        )

    def _limit_of_group(self, record: ExperimentRecord) -> dict[str, Any] | None:
        """The newest limit stored in a run's repeat group. One first given on resume isn't in every run."""
        group_id = record.lineage.get("repeat_group_id")
        newest, found = (-1.0, ""), None
        for member in self.list_runs(repeat_group_id=group_id) if group_id else []:
            limit = self.load_performance(member.run_id).get("cost_limit")
            if isinstance(limit, dict):
                # A resume that sends nothing changes the limit, but not what was used.
                age = (float(limit.get("used_in_all") or 0.0), str(limit.get("updated_at") or ""))
                if age >= newest:
                    newest, found = age, limit
        return found

    def _used_without_limit(self, run_id: str) -> tuple[float, float]:
        """What a run without a limit used so far, with the rest of its group, and how much of it is assumed.

        Every stored answer counts as a :class:`SpendGuard` counts a new one: without token counts, at
        the most it can have cost. Answers and marks from a cache cost nothing. A failed request isn't
        in it, because a run without a limit doesn't store whether the provider refused it.
        """
        record = self.load_run_record(run_id)
        group_id = record.lineage.get("repeat_group_id")
        used = assumed = 0.0
        for member in self.list_runs(repeat_group_id=group_id) if group_id else [record]:
            for spent, at_most in (self._used_by_model(member), *self._used_by_judges(member).values()):
                used += spent
                assumed += at_most
        return used, assumed

    def _used_by_model(self, record: ExperimentRecord) -> tuple[float, float]:
        performance = self.load_performance(record.run_id)
        prices = _stored_prices(record)
        if prices is None:
            return 0.0, 0.0
        telemetry = performance.get("per_request_telemetry")
        if telemetry is None and not performance:  # lost with a full disk, and the answers were paid for
            telemetry = [
                {"record_id": name, "status": "completed", "latency_ms": item.latency_ms, "token_source": item.token_source,
                 **(item.token_usage or {})}
                for name, item in _stored_answers(record).items()
            ]
        rows = [r for r in telemetry or [] if r.get("status") in ("completed", "cached")]
        sent = {entry.get("record_id") for entry in self._log_entries(Path(record.run_dir)) if entry.get("event") == "completed"}
        # A resumed run no longer says that an older answer came from the cache. It keeps its 0 ms.
        rows = [r for r in rows if not r.get("cache_hit") and (r.get("latency_ms") != 0 or r.get("record_id") in sent)]
        counts = [None if r.get("token_source") == "locally_estimated" else r for r in rows]
        prompts: dict[str, int] = {}
        config = record.generation_configuration or {}
        if not all(SpendGuard.is_counted(usage) for usage in counts):
            system = ceiling_tokens(str(config["system_prompt"])) if config.get("system_prompt") else 0
            prompts = {task.id: ceiling_tokens(task.prompt) + system for task in DatasetLoader.load(str(record.dataset_path))}
        try:
            guard = SpendGuard.for_stored_answers(
                [(usage, prompts.get(str(row.get("record_id")))) for usage, row in zip(counts, rows, strict=True)],
                prices, config.get("max_tokens"),
            )
        except SpendLimitError as exc:
            raise CostNotKnownError(
                f"Run '{record.run_id}' has answers without token counts, and the most that they can have cost isn't "
                f"known: {exc}. So a cost limit can't count them, and nothing was sent. Resume the run without "
                "--max-cost, or start a new one."
            ) from exc
        return guard.spent, guard.assumed

    def _used_by_judges(self, record: ExperimentRecord) -> dict[str, tuple[float, float]]:
        """The same for the judges of a run, by the metric that holds their numbers."""
        used = {}
        try:
            results = self.load_evaluation(record.run_id).aggregate_results
        except RunNotWholeError:
            # Lost with a full disk. Nobody knows how many calls came through, so each answer counts.
            for name in judge_metrics(list(record.metric_configuration.get("metric_names") or [])):
                if at_most := self._most_of_judge(record, name, len(_stored_answers(record))):
                    used[name] = (at_most, at_most)
            return used
        for name, result in results.items():
            found = result.details
            paid = int(found.get("judge_calls") or 0) - int(found.get("cached_judge_calls") or 0)
            if "judge_used" in found:
                used[name] = (float(found["judge_used"]), float(found.get("judge_used_at_most") or 0.0))
            elif paid > 0 and found.get("judge_prompt_tokens") and found.get("judge_completion_tokens"):
                used[name] = (float((found.get("judge_estimated_cost") or {}).get("estimated_total_cost") or 0.0), 0.0)
            elif paid > 0:
                # Stored before a judge's calls were counted one by one, by a server that counts no tokens.
                at_most = self._most_of_judge(record, name, paid)
                used[name] = (at_most, at_most)
        return used

    @staticmethod
    def _most_of_judge(record: ExperimentRecord, metric: str, calls: int) -> float:
        """The most that this many calls of a run's judge can have cost: those about its longest tasks."""
        evaluator = Evaluator(config=evaluation_config_from_record(record, check_judge_key=False))
        tasks = evaluator._apply_configured_filters(DatasetLoader.load(str(record.dataset_path))).records
        longest = int((record.generation_configuration or {}).get("max_tokens") or 0)
        costs: list[float] = []
        for task in tasks:
            for plan in judge_plans([m for m in evaluator.metrics if m.name == metric], [task], max_response_tokens=longest):
                if plan.calls and plan.pricing is not None:
                    tokens = plan.prompt_tokens / 1000, plan.completion_tokens / 1000
                    cost = tokens[0] * plan.pricing.prompt_cost_per_1k_tokens
                    cost += tokens[1] * plan.pricing.completion_cost_per_1k_tokens
                    costs += [cost / plan.calls] * plan.calls
        costs.sort(reverse=True)
        return sum(costs[:calls]) + (costs[0] * max(calls - len(costs), 0) if costs else 0.0)

    def compare_runs(self, run_ids: list[str]) -> ComparisonResult:
        """Compare two or more stored experiment runs using `ModelComparator`."""
        if len(run_ids) < 2:
            raise ConfigurationError("At least 2 run IDs are required for comparison")
        eval_results: list[EvaluationResult] = []
        task_hashes: list[dict[str, str] | None] = []
        for rid in run_ids:
            result = self.load_evaluation(rid)
            # Two named runs of one model would otherwise share a name in every table.
            result.model_name = variant_label(result.model_name, self.run_variant(rid))
            eval_results.append(result)
            task_hashes.append(self._task_hashes(rid))
        names = [r.model_name for r in eval_results]
        labels = [n if names.count(n) == 1 else f"{n} ({rid})" for n, rid in zip(names, run_ids, strict=True)]
        return ModelComparator.compare(eval_results, labels=labels, task_hashes=task_hashes)

    def _task_hashes(self, run_id: str) -> dict[str, str] | None:
        """The content hash of each task of a run, or ``None`` for an older or unreadable one."""
        try:
            hashes = self.load_run_record(run_id).lineage.get("record_content_sha256")
        except (KeyError, OpenBenchError, OSError, ValueError):
            return None
        return hashes if isinstance(hashes, dict) else None

    def run_variant(self, run_id: str) -> str | None:
        """A run's variant name, or ``None`` if it has none or its config.json can't be read (v0.6.0)."""
        try:
            return self.load_run_record(run_id).variant
        except (KeyError, OpenBenchError, OSError, ValueError):
            return None

    def load_run_record(self, run_id: str) -> ExperimentRecord:
        """Load a run's :class:`ExperimentRecord` (read-only; v0.4.0)."""
        run_dir = self._run_dir(run_id)
        if not (run_dir / "config.json").exists():
            raise KeyError(f"Experiment run '{run_id}' does not exist in {self.root}")
        return self._load_record_from_dir(run_dir)

    def load_evaluation(self, run_id: str) -> EvaluationResult:
        """Load a stored run's evaluation without constructing any provider (read-only; v0.4.0)."""
        run_dir = self._run_dir(run_id)
        eval_file = run_dir / "evaluation.json"
        if not eval_file.exists():
            raise self._not_whole(run_id, "it has no evaluation.json")
        try:
            payload = json.loads(eval_file.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise self._not_whole(run_id, f"Malformed evaluation.json: {getattr(exc, 'msg', 'not UTF-8')}") from exc
        if not isinstance(payload, dict):
            raise self._not_whole(run_id, "Malformed evaluation.json: expected an object")
        try:
            return EvaluationResult.from_dict(payload)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise self._not_whole(run_id, f"Malformed evaluation.json: {type(exc).__name__}: {exc}") from exc

    def _not_whole(self, run_id: str, problem: str) -> RunNotWholeError:
        """The error for a run without readable scores, with the command that helps if it has answers."""
        from openbench.missing_marks import folder_of
        from openbench.shell import command_line

        command = None
        with suppress(KeyError, OSError, OpenBenchError):
            record = self.load_run_record(run_id)
            if record.execution_origin == "provider_executed" and _stored_answers(record):
                used = (record.execution_configuration.get(_CACHE_FOLDERS) or [""])[-1]
                other = used and Path(used) != (Path.cwd() / ".openbench_cache").resolve()
                command = command_line([
                    "openbench", "runs", "resume", record.run_id, *(["--cache-dir", used] if other else []), *folder_of(self)
                ])
        return RunNotWholeError(run_id, problem, resume=command)

    # ------------------------------------------------------------------
    # Repeat groups (v0.4.0)
    # ------------------------------------------------------------------

    def execute_repeated(
        self,
        dataset: Dataset,
        provider: BaseModelAdapter,
        repetitions: int,
        generation_base_seed: int | None = None,
        evaluation_config: EvaluationConfig | None = None,
        execution_config: ExecutionConfig | None = None,
        cache: ResponseCache | None = None,
        repeat_group_id: str | None = None,
        experiment_id: str | None = None,
        parent_experiment_id: str | None = None,
        on_repetition: Callable[[ExperimentRecord], None] | None = None,
        variant: str | None = None,
        spend_guard: SpendGuard | None = None,
    ) -> RepeatGroupResult:
        """Execute ``repetitions`` independent repetitions of one configuration.

        ``repetitions == 1`` is a single run (no group). ``repetitions >= 2`` creates a repeat
        group ``grp_<12 hex>``: every repetition is its own run with lineage, its own cache
        context and, when ``generation_base_seed`` is given, the seed
        ``generation_base_seed + repetition_index``. ``variant`` (v0.6.0) is a short name for
        these settings, stored with every run and shown next to the model in comparisons.

        v0.6.0: a cost limit (``spend_guard``, or ``execution_config.max_cost``) holds for all
        repetitions together. Once it stops one, no further repetition is started.
        """
        validate_variant(variant)
        if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
            raise ConfigurationError("repetitions must be an integer >= 1")
        if generation_base_seed is not None and (
            isinstance(generation_base_seed, bool) or not isinstance(generation_base_seed, int)
        ):
            raise ConfigurationError("generation_base_seed must be an integer or None")

        if spend_guard is None and execution_config is not None:
            spend_guard = _guard_from_config(execution_config)
        if repetitions == 1:
            lineage = RunLineage(
                generation_base_seed=generation_base_seed,
                repetition_seed=generation_base_seed,
                experiment_id=experiment_id,
                parent_experiment_id=parent_experiment_id,
                variant=variant,
            )
            rec, ev, perf = self.execute_and_record(
                dataset=dataset,
                provider=provider,
                evaluation_config=evaluation_config,
                execution_config=execution_config,
                cache=cache,
                lineage=lineage,
                spend_guard=spend_guard,
            )
            if on_repetition is not None:
                on_repetition(rec)
            return RepeatGroupResult(None, 1, [rec], [ev], [perf])

        group_id = repeat_group_id or new_repeat_group_id()
        validate_repeat_group_id(group_id)
        if self._group_index_path(group_id).exists() or self.list_runs(repeat_group_id=group_id):
            raise ConfigurationError(
                f"Repeat group '{group_id}' already exists; use resume_group() to continue it"
            )
        # A refused group must not leave its index behind.
        Evaluator(config=evaluation_config).check_dataset(dataset)
        self._write_group_index(group_id, planned=repetitions, members=[], extra={
            "experiment_id": experiment_id or group_id,
            "parent_experiment_id": parent_experiment_id,
            "generation_base_seed": generation_base_seed,
        })

        records: list[ExperimentRecord] = []
        evaluations: list[EvaluationResult] = []
        perfs: list[PerformanceReport] = []
        for index in range(repetitions):
            lineage = RunLineage.for_repetition(
                group_id,
                index,
                repetitions,
                generation_base_seed=generation_base_seed,
                experiment_id=experiment_id or group_id,
                parent_experiment_id=parent_experiment_id,
                variant=variant,
            )
            rec, ev, perf = self.execute_and_record(
                dataset=dataset,
                provider=provider,
                evaluation_config=evaluation_config,
                execution_config=execution_config,
                cache=cache,
                lineage=lineage,
                spend_guard=spend_guard,
            )
            records.append(rec)
            evaluations.append(ev)
            perfs.append(perf)
            if on_repetition is not None:
                on_repetition(rec)
            if stop_requested() or (spend_guard is not None and spend_guard.stopped) or judge_failure(ev):
                break
        index_path = self._group_index_path(group_id)
        return RepeatGroupResult(group_id, repetitions, records, evaluations, perfs, str(index_path))

    def _scan_group_members(self, repeat_group_id: str) -> list[ExperimentRecord]:
        members = self.list_runs(repeat_group_id=repeat_group_id)
        return sorted(members, key=lambda r: (r.repetition_index, r.run_id))

    def _read_group_index(self, repeat_group_id: str) -> dict[str, Any] | None:
        path = self._group_index_path(repeat_group_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    def _write_group_index(
        self,
        repeat_group_id: str,
        planned: int,
        members: list[ExperimentRecord],
        extra: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        index = self._compose_group_index(repeat_group_id, planned, members, extra, warnings)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._group_index_path(repeat_group_id)
        write_text(path, json.dumps(index, indent=2) + "\n")
        return index

    def _compose_group_index(
        self,
        repeat_group_id: str,
        planned: int,
        members: list[ExperimentRecord],
        extra: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        previous = self._read_group_index(repeat_group_id) or {}
        member_entries = []
        repro_checksums = []
        for rec in members:
            repro_file = Path(rec.run_dir) / "reproducibility.json"
            repro_sha = compute_file_sha256(repro_file) if repro_file.exists() else None
            repro_checksums.append(repro_sha or "")
            member_entries.append(
                {
                    "repetition_index": rec.repetition_index,
                    "run_id": rec.run_id,
                    "status": rec.status,
                    "repetition_seed": rec.lineage.get("repetition_seed"),
                    "seed_status": rec.lineage.get("seed_status"),
                    "reproducibility_sha256": repro_sha,
                }
            )
        completed = sorted({m["repetition_index"] for m in member_entries if m["status"] == "completed"})
        shared: dict[str, Any] = {}
        if members:
            first = members[0]
            shared = {
                "dataset_identifier": first.dataset_identifier,
                "dataset_checksum": first.dataset_checksum,
                "model_provider": first.model_provider,
                "model_name": first.model_name,
                "model_version": first.model_version,
                "is_mock_provider": first.is_mock_provider,
                "evaluation_configuration_checksum": compute_dict_sha256(first.metric_configuration),
                "generation_configuration_without_seed_checksum": compute_dict_sha256(
                    generation_config_without_seed(first.generation_configuration)
                ),
                "selected_record_ids_sha256": first.lineage.get("selected_record_ids_sha256"),
            }
        base = {k: previous.get(k) for k in ("experiment_id", "parent_experiment_id", "generation_base_seed", "created_at")}
        if members:
            base["experiment_id"] = members[0].lineage.get("experiment_id", base.get("experiment_id"))
            base["parent_experiment_id"] = members[0].lineage.get("parent_experiment_id")
            base["generation_base_seed"] = members[0].lineage.get("generation_base_seed")
        if extra:
            base.update(extra)
        index = {
            "schema_version": GROUP_INDEX_SCHEMA_VERSION,
            "repeat_group_id": repeat_group_id,
            "experiment_id": base.get("experiment_id") or repeat_group_id,
            "parent_experiment_id": base.get("parent_experiment_id"),
            "generation_base_seed": base.get("generation_base_seed"),
            "created_at": base.get("created_at") or now_iso,
            "updated_at": now_iso,
            "planned_repetitions": planned,
            "member_count": len(member_entries),
            "completed_repetitions": len(completed),
            "missing_repetition_indices": [i for i in range(planned) if i not in {m["repetition_index"] for m in member_entries}],
            "status": "complete" if len(completed) == planned and len(member_entries) == planned else "incomplete",
            "members": member_entries,
            "shared_configuration": shared,
            "members_reproducibility_sha256": compute_dict_sha256({"checksums": repro_checksums}),
            "rebuild_warnings": list(warnings or []),
            "note": (
                "Rebuildable index. Per-run lineage in each run's config.json and "
                "reproducibility.json is authoritative; if they disagree, lineage wins."
            ),
        }
        return index

    def rebuild_group_index(self, repeat_group_id: str) -> dict[str, Any]:
        """Rebuild a group index from member lineage and write it (lineage wins over a stale index)."""
        return self._group_index_from_lineage(repeat_group_id, write=True)

    def _group_index_from_lineage(self, repeat_group_id: str, write: bool) -> dict[str, Any]:
        validate_repeat_group_id(repeat_group_id)
        members = self._scan_group_members(repeat_group_id)
        previous = self._read_group_index(repeat_group_id)
        warnings: list[str] = []
        counts = {int(m.lineage.get("repetition_count", 1)) for m in members}
        if len(counts) > 1:
            warnings.append(
                f"Members disagree on repetition_count {sorted(counts)}; using the largest."
            )
        if counts:
            planned = max(counts)
        elif previous is not None:
            planned = int(previous.get("planned_repetitions", 0))
        else:
            raise KeyError(f"Repeat group '{repeat_group_id}' does not exist in {self.root}")
        indices = [m.repetition_index for m in members]
        duplicates = sorted({i for i in indices if indices.count(i) > 1})
        if duplicates:
            warnings.append(f"Duplicate repetition indices in lineage: {duplicates}")
        if previous is not None:
            prev_members = {
                (m.get("repetition_index"), m.get("run_id"))
                for m in previous.get("members", [])
                if isinstance(m, dict)
            }
            now_members = {(m.repetition_index, m.run_id) for m in members}
            if prev_members and prev_members != now_members:
                warnings.append(
                    "Group index disagreed with run lineage; the index was rebuilt from lineage."
                )
            if counts and int(previous.get("planned_repetitions", planned)) != planned:
                warnings.append(
                    "Group index planned_repetitions disagreed with lineage; lineage used."
                )
        if write:
            return self._write_group_index(repeat_group_id, planned, members, warnings=warnings)
        return self._compose_group_index(repeat_group_id, planned, members, warnings=warnings)

    def load_group(self, repeat_group_id: str) -> dict[str, Any]:
        """Return the group index (recomputed from lineage, in memory) and its member records.

        Read-only: nothing under the experiments root is written.
        """
        index = self._group_index_from_lineage(repeat_group_id, write=False)
        members = self._scan_group_members(repeat_group_id)
        return {"index": index, "members": members}

    def list_groups(self) -> list[dict[str, Any]]:
        """List repeat-group index files under the experiments root (read-only)."""
        if not self.root.exists():
            return []
        out = []
        for path in sorted(self.root.glob("grp_*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and data.get("repeat_group_id"):
                out.append(data)
        return out

    def load_group_evaluations(self, repeat_group_id: str) -> list[EvaluationResult]:
        """Evaluations of a group's members in repetition order (read-only; no providers)."""
        validate_repeat_group_id(repeat_group_id)
        members = self._scan_group_members(repeat_group_id)
        if not members:
            raise KeyError(f"Repeat group '{repeat_group_id}' has no member runs in {self.root}")
        return [self.load_evaluation(m.run_id) for m in members]

    def update_evaluation(
        self, record: ExperimentRecord, evaluation: EvaluationResult, performance: dict[str, Any], event: dict[str, Any]
    ) -> None:
        """Store new marks for a run whose answers stay as they are (v0.6.0).

        Rewrites the run's record, evaluation and performance, adds ``event`` to its log and renews
        the checksums. The answers and what is known about the model aren't touched.
        """
        run_dir = self._run_dir(record.run_id)
        paths = {
            "config_sha256": run_dir / "config.json",
            "evaluation_sha256": run_dir / "evaluation.json",
            "performance_sha256": run_dir / "performance.json",
        }
        write_text(paths["config_sha256"], json.dumps(with_mark(_stored_record(record, self.root)), indent=2) + "\n")
        ReportGenerator.save_json(evaluation, paths["evaluation_sha256"])
        write_text(paths["performance_sha256"], json.dumps(performance, indent=2) + "\n")
        logs_path = run_dir / "logs.jsonl"
        log = logs_path.read_text(encoding="utf-8") if logs_path.exists() else ""
        write_text(logs_path, log + json.dumps(event, ensure_ascii=False) + "\n")
        repro_path = run_dir / "reproducibility.json"
        repro = json.loads(repro_path.read_text(encoding="utf-8"))
        repro["artifact_checksums"].update({name: compute_file_sha256(path) for name, path in paths.items()})
        write_text(repro_path, json.dumps(repro, indent=2) + "\n")
        if self.history_store is not None:
            self.history_store.record(evaluation, report_path=paths["evaluation_sha256"])
        if record.repeat_group_id is not None:
            self.rebuild_group_index(record.repeat_group_id)

    def resume_group(
        self,
        repeat_group_id: str,
        provider: BaseModelAdapter,
        cache: ResponseCache | None = None,
        judge_api_key_env: str | None = None,
        max_cost: float | None = None,
        spend_guard: SpendGuard | None = None,
        judge_pace: Mapping[str, Any] | None = None,
        on_plan: Callable[[ResumePlan], None] | None = None,
    ) -> RepeatGroupResult:
        """Resume a repeat group: finish partial members and create missing repetitions.

        Completed members are never re-requested. Partial members are resumed in place,
        keeping their completed items. Missing repetition indices are executed under the
        same group ID with their own lineage, seed and cache context. ``judge_api_key_env`` and
        ``max_cost`` are as for :meth:`resume_run`, with one limit for the whole group, and so is
        ``judge_pace``. A ``spend_guard`` is one that is shared with other runs. ``on_plan`` gets
        what is left of the whole group.
        Every member must have the ``extra_options`` and reasoning effort of ``provider`` (v0.6.0).
        """
        group = self.load_group(repeat_group_id)
        index = group["index"]
        members: list[ExperimentRecord] = group["members"]
        planned = int(index["planned_repetitions"])
        by_index: dict[int, list[ExperimentRecord]] = {}
        for m in members:
            by_index.setdefault(m.repetition_index, []).append(m)
        duplicates = sorted(i for i, ms in by_index.items() if len(ms) > 1)
        if duplicates:
            raise ConfigurationError(
                f"Cannot resume repeat group '{repeat_group_id}': duplicate repetition indices "
                f"{duplicates} in run lineage. Inspect the runs before continuing."
            )
        if not members:
            raise ConfigurationError(
                f"Repeat group '{repeat_group_id}' has no member runs to take its configuration "
                "from; it cannot be resumed."
            )
        if len(members) < planned or not all(_is_finished(m) for m in members):
            # Checked for all of them first, so a group is never continued halfway.
            _check_resume_settings(members, provider)
            self._check_judge_instructions(members, judge_api_key_env)
        template = members[0]
        template_config = execution_config_from_record(template, provider)
        if max_cost is None:
            max_cost = (self._limit_of_group(template) or {}).get("limit")
        if max_cost is not None:
            template_config = replace(template_config, max_cost=max_cost)
        if spend_guard is None and any(not by_index.get(i) or not _is_finished(by_index[i][0]) for i in range(planned)):
            _check_judges_are_limited(
                template,
                evaluation_config_from_record(template, judge_api_key_env=judge_api_key_env),
                template_config,
                provider,
                DatasetLoader.load(template.dataset_path),
            )
            spend_guard = self._guard_for_resume(template.run_id, template_config)
        lineages = {
            i: RunLineage.for_repetition(
                repeat_group_id,
                i,
                planned,
                generation_base_seed=template.lineage.get("generation_base_seed"),
                experiment_id=template.lineage.get("experiment_id"),
                parent_experiment_id=template.lineage.get("parent_experiment_id"),
                variant=template.variant,
                looks=template.lineage.get("looks"),
            )
            for i in range(planned) if not by_index.get(i)
        }
        unfinished = [by_index[i][0] for i in range(planned) if by_index.get(i) and not _is_finished(by_index[i][0])]
        if unfinished or lineages:
            self._prepare_resume(
                unfinished, provider, cache, judge_api_key_env, on_plan, template, list(lineages.values())
            )
        records: list[ExperimentRecord] = []
        evaluations: list[EvaluationResult] = []
        perfs: list[PerformanceReport] = []
        for rep_index in range(planned):
            existing = by_index.get(rep_index)
            if existing:
                rec, ev, perf = self.resume_run(
                    existing[0].run_id, provider=provider, cache=cache, judge_api_key_env=judge_api_key_env,
                    max_cost=max_cost, spend_guard=spend_guard, judge_pace=judge_pace,
                )
            else:
                rec, ev, perf = self.execute_and_record(
                    dataset=DatasetLoader.load(template.dataset_path),
                    provider=provider,
                    evaluation_config=with_judge_pace(
                        evaluation_config_from_record(template, judge_api_key_env=judge_api_key_env), judge_pace or {}
                    ),
                    execution_config=template_config,
                    cache=cache,
                    lineage=lineages[rep_index],
                    spend_guard=spend_guard,
                    stored_metric_configuration=dict(template.metric_configuration),
                )
            records.append(rec)
            evaluations.append(ev)
            perfs.append(perf)
            if stop_requested() or (spend_guard is not None and spend_guard.stopped) or judge_failure(ev):
                break
        final_index = self.rebuild_group_index(repeat_group_id)
        return RepeatGroupResult(
            repeat_group_id,
            planned,
            records,
            evaluations,
            perfs,
            str(self._group_index_path(repeat_group_id)),
            warnings=list(final_index.get("rebuild_warnings", [])),
        )

    def _check_judge_instructions(self, members: list[ExperimentRecord], judge_api_key_env: str | None) -> None:
        """Refuse to add to a group whose finished runs were marked under other instructions for the judge."""
        from openbench.missing_marks import check_same_instructions

        for member in filter(_is_finished, members):
            config = evaluation_config_from_record(member, judge_api_key_env=judge_api_key_env)
            check_same_instructions(Evaluator(config=config).metrics, self.load_evaluation(member.run_id), member.run_id)

    def verify_group(self, repeat_group_id: str) -> dict[str, Any]:
        """Verify every member run and the group's lineage consistency (read-only)."""
        validate_repeat_group_id(repeat_group_id)
        members = self._scan_group_members(repeat_group_id)
        stored = self._read_group_index(repeat_group_id)
        problems: list[str] = []
        warnings: list[str] = []
        if not members:
            problems.append("No member runs carry this repeat_group_id in their lineage.")
        member_checks = []
        for m in members:
            check = RunIntegrityVerifier.verify_run_directory(Path(m.run_dir))
            member_checks.append(check.to_dict())
            if not check.valid:
                problems.append(f"Member {m.run_id} failed integrity verification.")
        indices = [m.repetition_index for m in members]
        if len(set(indices)) != len(indices):
            problems.append("Duplicate repetition indices in lineage.")
        counts = {int(m.lineage.get("repetition_count", 1)) for m in members}
        if len(counts) > 1:
            problems.append(f"Members disagree on repetition_count: {sorted(counts)}")
        for field_name in ("dataset_checksum", "model_name", "model_version", "model_provider"):
            values = {getattr(m, field_name) for m in members}
            if len(values) > 1:
                problems.append(f"Members disagree on {field_name}: {sorted(map(str, values))}")
        eval_checksums = {compute_dict_sha256(m.metric_configuration) for m in members}
        if len(eval_checksums) > 1:
            filled_in = [] if problems else _filled_in_by_older_resume(members)
            if filled_in:
                names = ", ".join(f"{m.run_id} (#{m.repetition_index})" for m in filled_in)
                warnings.append(
                    f"Filled in or finished later by an older `openbench runs resume`: {names}. It stored "
                    "the list of items as a filter; the items and all other settings match the group."
                )
            else:
                problems.append("Members disagree on the evaluation configuration.")
        planned = max(counts) if counts else (stored or {}).get("planned_repetitions", 0)
        missing = [i for i in range(int(planned or 0)) if i not in set(indices)]
        if missing:
            warnings.append(f"Missing repetition indices: {missing}")
        incomplete = [m.run_id for m in members if m.status != "completed"]
        if incomplete:
            warnings.append(f"Members not completed: {incomplete}")
        if stored is None:
            warnings.append("Group index file is missing; it can be rebuilt from lineage.")
        else:
            recomputed = compute_dict_sha256(
                {
                    "checksums": [
                        compute_file_sha256(Path(m.run_dir) / "reproducibility.json")
                        if (Path(m.run_dir) / "reproducibility.json").exists()
                        else ""
                        for m in members
                    ]
                }
            )
            if stored.get("members_reproducibility_sha256") != recomputed:
                warnings.append(
                    "Group index is stale relative to member reproducibility.json files; "
                    "lineage is authoritative (rebuild the index to refresh it)."
                )
        return {
            "repeat_group_id": repeat_group_id,
            "valid": not problems,
            "planned_repetitions": planned,
            "member_count": len(members),
            "problems": problems,
            "warnings": warnings,
            "members": member_checks,
            "integrity_disclaimer": (
                "SHA-256 checksums verify file integrity relative to recorded checksums; they "
                "do not prove that results are factually correct or authentic."
            ),
        }

    @staticmethod
    def _load_record_from_dir(run_dir: Path) -> ExperimentRecord:
        cfg_file = run_dir / "config.json"
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
        except ValueError as exc:  # not JSON, or not even text
            raise OpenBenchError(f"Malformed config.json in {run_dir}: {getattr(exc, 'msg', exc)}") from exc
        if not isinstance(data, dict):
            raise OpenBenchError(f"Malformed config.json in {run_dir}: expected a JSON object")

        raw_lineage = data.get("lineage")
        lineage = dict(raw_lineage) if isinstance(raw_lineage, dict) else legacy_lineage()

        try:
            return ExperimentManager._record_from_config(data, run_dir, lineage)
        except (KeyError, TypeError, ValueError) as exc:
            raise OpenBenchError(f"Malformed config.json in {run_dir}: {exc}") from exc

    @staticmethod
    def _record_from_config(
        data: dict[str, Any], run_dir: Path, lineage: dict[str, Any]
    ) -> ExperimentRecord:
        return ExperimentRecord(
            run_id=str(data["run_id"]),
            created_at=str(data["created_at"]),
            started_at=str(data["started_at"]),
            completed_at=data.get("completed_at"),
            status=str(data["status"]),
            execution_origin=str(data.get("execution_origin", "provider_executed")),
            dataset_identifier=str(data["dataset_identifier"]),
            dataset_path=from_stored(str(data["dataset_path"]), run_dir.parent),
            dataset_version=str(data.get("dataset_version", "0.2.0")),
            dataset_checksum=str(data.get("dataset_checksum", "unknown")),
            model_provider=str(data.get("model_provider", "unspecified")),
            model_name=str(data["model_name"]),
            model_version=str(data["model_version"]),
            is_mock_provider=bool(data.get("is_mock_provider", False)),
            metric_configuration=map_settings(
                dict(data.get("metric_configuration", {})), lambda path: from_stored(path, run_dir.parent)
            ),
            generation_configuration=dict(data.get("generation_configuration", {})),
            execution_configuration=_with_folders(
                dict(data.get("execution_configuration", {})), lambda path: from_stored(path, run_dir.parent)
            ),
            openbench_version=str(data.get("openbench_version", "0.3.0")),
            environment_metadata=dict(data.get("environment_metadata", {})),
            run_dir=str(run_dir),
            aggregate_scores=dict(data.get("aggregate_scores", {})),
            total_items=int(data.get("total_items", 0)),
            completed_items=int(data.get("completed_items", 0)),
            failed_items=int(data.get("failed_items", 0)),
            failure_info=dict(data.get("failure_info", {})),
            lineage=lineage,
        )


def _stored_record(record: ExperimentRecord, root: Path) -> dict[str, Any]:
    """What ``config.json`` holds of a run: no full paths, since people pass run folders on (v0.6.0)."""
    payload = record.to_dict()
    payload["run_dir"] = Path(record.run_dir).name
    payload["dataset_path"] = to_stored(record.dataset_path, root)
    payload["metric_configuration"] = map_settings(
        payload["metric_configuration"], lambda path: to_stored(path, root)
    )
    payload["execution_configuration"] = _with_folders(
        payload["execution_configuration"], lambda path: to_stored(path, root)
    )
    return payload


#: In a run's ``metric_configuration``: the longest reply that each judge was given (v0.6.1).
_JUDGE_ROOMS = "judge_max_tokens"
#: In a run's ``execution_configuration``: the folders of stored answers that it has used (v0.6.1).
_CACHE_FOLDERS = "cache_dirs"


def _with_folders(settings: dict[str, Any], change: Callable[[str], str]) -> dict[str, Any]:
    folders = settings.get(_CACHE_FOLDERS)
    return {**settings, _CACHE_FOLDERS: [change(str(one)) for one in folders]} if isinstance(folders, list) else settings


def _filled_in_by_older_resume(members: list[ExperimentRecord]) -> list[ExperimentRecord]:
    """Members that differ from their group only by the ID filter an older resume stored (v0.6.0).

    ``runs resume`` holds a run to the items it began with. Before v0.6.0 it stored them as if the
    user had set that ID filter. Such a filter is exactly the run's own list of items, which its
    lineage holds too. Returns an empty list if any other setting differs. The caller has checked
    that the members ran the same items: they agree on the dataset checksum.
    """

    def filters(rec: ExperimentRecord) -> dict[str, Any]:
        return rec.metric_configuration.get("filters") or {}

    def without_items(rec: ExperimentRecord) -> dict[str, Any]:
        kept = {k: v for k, v in filters(rec).items() if k not in ("selected_ids", "ids_file") and v is not None}
        return {**rec.metric_configuration, "filters": kept}

    if len({compute_dict_sha256(without_items(rec)) for rec in members}) != 1:
        return []
    filled_in, others = [], []
    for rec in members:
        listed = filters(rec).get("selected_ids")
        own_items = listed and not filters(rec).get("ids_file") and listed == rec.lineage.get("selected_record_ids")
        (filled_in if own_items else others).append(rec)
    if len({compute_dict_sha256(rec.metric_configuration) for rec in others}) > 1:
        return []
    return filled_in


def _guard_from_config(
    config: ExecutionConfig,
    *,
    already_spent: float = 0.0,
    already_assumed: float = 0.0,
    budget_id: str | None = None,
) -> SpendGuard | None:
    """The guard for ``config.max_cost``, or ``None`` without a limit."""
    if config.max_cost is None:
        return None
    if config.pricing is None:
        raise ConfigurationError("A cost limit (max_cost) needs token prices")
    return SpendGuard(
        config.max_cost,
        config.pricing.currency,
        already_spent=already_spent,
        already_assumed=already_assumed,
        budget_id=budget_id,
    )


class ResumeSettingsError(ConfigurationError):
    """A stored run can't be continued with the model settings it was started with (v0.6.0)."""


class OtherCacheError(ResumeSettingsError):
    """A run would get stored answers from a folder that it hasn't used before (v0.6.1)."""

    def __init__(self, run_id: str, used: Sequence[str], now: str | Path, found: int) -> None:
        from openbench.shell import command_line

        folder = next((one for one in reversed(used) if Path(one).is_dir()), used[-1])
        super().__init__(
            f"Run '{run_id}' used the stored answers in {shown_place(folder)}. {shown_place(str(Path(now).resolve()))} holds "
            f"{found} answer(s) that would go into it now. They can be from another day, or from before a setting changed, and "
            "the run would mix them without a word. Nothing was sent. To go on, name the folder that it used: "
            f"{command_line(['--cache-dir', folder])}"
        )


class CostNotKnownError(ResumeSettingsError):
    """A first cost limit can't count what a stored run used so far (v0.6.0)."""


def _check_resume_settings(records: list[ExperimentRecord], provider: BaseModelAdapter) -> None:
    """Refuse to continue runs with other ``extra_options`` or another reasoning effort than theirs.

    One run would otherwise hold answers from different settings, with nothing that shows it.
    """
    hidden = hidden_setting_names(
        {
            "extra_options": provider.generation_config.extra_options,
            "stop_sequences": provider.generation_config.stop_sequences,
            "system_prompt": getattr(provider, "system_prompt", None),
        }
    )
    if hidden:
        raise ResumeSettingsError(
            f"a run doesn't store settings that could hold a secret, and this one has some: {', '.join(hidden)}. "
            "The rest would be answered with other settings, so nothing was sent. Start a new run instead."
        )
    current = redact_sensitive_data(provider.reproducibility_metadata())
    for rec in records:
        stored = rec.generation_configuration
        for key, label in (("extra_options", "extra options"), ("reasoning_effort", "reasoning effort")):
            # Compared as JSON, which is how a run stores them.
            theirs, ours = (json.dumps(cfg.get(key) or None, sort_keys=True, default=str) for cfg in (stored, current))
            if theirs != ours:
                raise ResumeSettingsError(
                    f"run '{rec.run_id}' was made with other {label} than it would be continued with. "
                    "It would hold answers from both, so nothing was sent. Start a new run instead."
                )
        if stored.get("left_out"):
            provider.leave_out(stored["left_out"])
        elif rec.completed_items:
            provider.keep_settings()


class JudgeKeyVariableError(ConfigurationError):
    """A stored run can't say which environment variable holds its judge's API key (v0.6.0)."""


class JudgeNotLimitedError(ConfigurationError):
    """A run can't be resumed under a cost limit, because the limit can't count its judge (v0.6.0)."""


def _is_finished(rec: ExperimentRecord) -> bool:
    """Whether resuming the run has nothing left to do: every answer is there, and so are its scores."""
    return rec.status == "completed" and rec.failed_items == 0 and _has_scores(rec)


def _has_scores(rec: ExperimentRecord) -> bool:
    """Whether a run was stored whole. After a full disk, one of 0.6.0 and earlier may say so without being it."""
    for name in ("evaluation.json", "performance.json"):
        try:
            if not isinstance(json.loads((Path(rec.run_dir) / name).read_text(encoding="utf-8")), dict):
                return False
        except (OSError, ValueError):
            return False
    return True


def _stored_answers(rec: ExperimentRecord) -> dict[str, ResponseItem]:
    """The answers of a stored run, by task. None if the disk was full before they could be stored."""
    path = Path(rec.run_dir) / "responses.json"
    return dict(ResponseLoader.load_file(path).response_item_map) if path.exists() else {}


def _selected_tasks(record: ExperimentRecord) -> tuple[Dataset, Dataset]:
    """The tasks that a stored run is about, as they are in its file now, and everything in that file."""
    config = evaluation_config_from_record(record, check_judge_key=False)
    only_filters = Evaluator(config=replace(config, metric_names=["exact_match"], metric_options={}))
    dataset = DatasetLoader.load(record.dataset_path)
    return only_filters._apply_configured_filters(dataset), dataset


def tasks_since(record: ExperimentRecord) -> tuple[list[str], list[str]]:
    """The tasks of a run that aren't what they were when it began, and those that can't be checked, by ID (v0.6.1)."""
    tasks, dataset = _selected_tasks(record)
    then, now = (record.lineage or {}).get("record_content_sha256"), record_content_hashes(tasks.records)
    if isinstance(then, dict) and then:
        return [one for one in now if one in then and then[one] != now[one]], [one for one in now if one not in then]
    if record.dataset_checksum in (tasks.checksum, dataset.checksum):
        return [], []
    return [], list(now)


def sends_nothing(record: ExperimentRecord) -> bool:
    """Whether finishing a run needs no request at all: it has every answer, and no judge marks them (v0.6.1).

    Goes by the tasks themselves. The counts in a run folder from somebody else can say anything.
    """
    if _is_finished(record):
        return True
    if judge_metrics(list(record.metric_configuration.get("metric_names") or [])):
        return False
    try:
        tasks, _ = _selected_tasks(record)
        answers = _stored_answers(record)
    except (OpenBenchError, OSError):
        return False  # whoever asks next gets the error
    return all(task.id in answers for task in tasks.records)


def _check_judges_are_limited(
    rec: ExperimentRecord,
    evaluation_config: EvaluationConfig,
    execution_config: ExecutionConfig,
    provider: BaseModelAdapter,
    dataset: Dataset,
) -> None:
    """Refuse a first cost limit on a run whose judge it can't count, before any request.

    A run that was started under a limit was checked then, so it goes on with the same note.
    """
    pricing = execution_config.pricing
    if execution_config.max_cost is None or pricing is None:
        return
    evaluator = Evaluator(config=evaluation_config)
    records = evaluator._apply_configured_filters(dataset).records
    guard = SpendGuard(execution_config.max_cost, pricing.currency)
    for plan in judge_plans(
        evaluator.metrics, records, max_response_tokens=int(provider.generation_config.max_tokens)
    ):
        if not plan.calls or guard.covers(plan.pricing):
            continue
        reason = why_not_limited(plan)
        if (rec.execution_configuration or {}).get("max_cost") is None:
            raise JudgeNotLimitedError(
                f"--max-cost requires token prices for the judge too, in {pricing.currency}. It can't limit "
                f"{plan.judge}, because {reason}. A stored run keeps the prices it was started with, so resume it "
                "without --max-cost, or start a new run."
            )
        print(
            f"Note: --max-cost does not limit the judge of {plan.metric} with {plan.judge}, because {reason}. "
            "What it costs isn't in the amount used.",
            file=sys.stderr,
        )


def _with_judge_key_variable(config: EvaluationConfig, api_key_env: str | None) -> EvaluationConfig:
    """Put the judge's key variable back into a stored configuration, or refuse to go on.

    A run stores the name as ``[REDACTED]``. Sent like that, the judge gets no key and every call
    fails, after the model has been paid. A judge on this machine may need no key, so it goes on.
    """
    unnamed = {}
    for name in judge_metrics(config.metric_names):
        options = judge_options(config, name)
        if options.get("api_key_env") == "[REDACTED]":
            provider = str(options.get("provider") or "openai_compatible").strip().lower()
            unnamed[name] = (provider, options.get("endpoint"))
    if api_key_env is not None:
        api_key_env = api_key_env.strip()
        if not api_key_env:
            raise JudgeKeyVariableError("the judge's API key variable must have a name")
        if not unnamed:
            # A judge that got no key by itself, because its address isn't its provider's own.
            for name in judge_metrics(config.metric_names):
                options = judge_options(config, name)
                provider = str(options.get("provider") or "openai_compatible").strip().lower()
                if options.get("model") and no_key_note("", provider, options.get("endpoint"), option=""):
                    unnamed[name] = (provider, options.get("endpoint"))
        if not unnamed:
            raise JudgeKeyVariableError(
                "this run doesn't record that its judge had a key variable of its own, so there is "
                "none to name. Leave the option out."
            )
        if len(set(unnamed.values())) > 1:
            raise JudgeKeyVariableError(
                "this run used judges at different providers or endpoints, and one key variable can't "
                "be right for all of them. Start a new run instead; cached answers are used again."
            )
        # Set where the options are written: checklist_solved can take those of checklist.
        used = [judge_options(config, name) for name in unnamed]
        return replace(
            config,
            metric_options={
                name: {**options, "api_key_env": api_key_env} if options in used else options
                for name, options in config.metric_options.items()
            },
        )
    for name, (provider, endpoint) in unnamed.items():
        host = urlparse(str(endpoint)).hostname if endpoint else None
        if host in {"localhost", "127.0.0.1", "::1"} or (
            host is None and provider in {"openai_compatible", "openai", "openai-compatible"}
        ):
            continue
        raise JudgeKeyVariableError(
            f"the judge of '{name}' ({provider}{f' at {host}' if host else ''}) needs an API key, and "
            "the name of its variable is not stored with a run. Pass --judge-api-key-env NAME "
            "(judge_api_key_env in Python) with the variable you used."
        )
    return config


def evaluation_config_from_record(
    rec: ExperimentRecord, *, judge_api_key_env: str | None = None, check_judge_key: bool = True
) -> EvaluationConfig:
    """Rebuild the evaluation configuration of a stored run (for resumption; v0.4.0).

    Restores metric names, metric options, normalization and filters. For v0.4.0 runs the
    exact analysed record IDs from lineage are used, so a resumed run never widens its
    item set (v0.3.1 dropped ID filters, normalization and metric options on resume).

    ``judge_api_key_env`` (v0.6.0) names the variable with the judge's API key. Without it, a run
    whose hosted judge had one raises :class:`JudgeKeyVariableError`. A metric option from which a
    possible secret was cut can't be rebuilt and raises :class:`ResumeSettingsError`.
    """
    from openbench.metrics.normalization import NormalizationConfig

    cfg = rec.metric_configuration
    filters = cfg.get("filters") or {}
    selected = rec.lineage.get("selected_record_ids") if rec.lineage else None
    norm_raw = cfg.get("normalization")
    normalization = NormalizationConfig()
    if isinstance(norm_raw, dict):
        allowed = {k: v for k, v in norm_raw.items() if k in NormalizationConfig.__dataclass_fields__}
        normalization = NormalizationConfig(**allowed)
    metric_options = cfg.get("metric_options") or {}
    ids_file = None if selected else filters.get("ids_file")
    if ids_file and not Path(ids_file).exists():
        raise ConfigurationError(
            f"Run '{rec.run_id}' was evaluated with --ids-file '{ids_file}', which no longer "
            "exists; resuming would change the evaluated item set."
        )
    config = EvaluationConfig(
        metric_names=list(cfg.get("metric_names", ["exact_match", "accuracy", "keyword_coverage"])),
        normalization=normalization,
        strict_unknown_ids=bool(cfg.get("strict_unknown_ids", False)),
        metric_options={k: dict(v) for k, v in metric_options.items() if isinstance(v, dict)},
        categories=filters.get("categories"),
        difficulties=filters.get("difficulties"),
        tags=filters.get("tags"),
        languages=filters.get("languages"),
        selected_ids=list(selected) if selected else filters.get("selected_ids"),
        ids_file=ids_file,
        profile_name=cfg.get("profile_name"),
        save_item_metadata=cfg.get("save_item_metadata") is True,
    )
    config = with_stored_rooms(config, cfg.get(_JUDGE_ROOMS))
    # The key variable is put back below, and it changes no score.
    hidden = hidden_setting_names(
        {
            "metric_options": {
                name: {key: value for key, value in options.items() if key != "api_key_env"}
                for name, options in config.metric_options.items()
            }
        }
    )
    if hidden:
        raise ResumeSettingsError(
            f"a run doesn't store settings that could hold a secret, and this one has some: {', '.join(hidden)}. "
            "The run would be scored with other settings, so nothing was sent. Start a new run instead."
        )
    return _with_judge_key_variable(config, judge_api_key_env) if check_judge_key else config


def _stored_prices(rec: ExperimentRecord) -> PricingConfig | None:
    raw = rec.execution_configuration or {}
    if not isinstance(raw.get("pricing"), dict):
        return None
    source, source_file = stored_price_source(raw)
    return PricingConfig(
        prompt_cost_per_1k_tokens=float(raw["pricing"]["prompt_cost_per_1k_tokens"]),
        completion_cost_per_1k_tokens=float(raw["pricing"]["completion_cost_per_1k_tokens"]),
        currency=str(raw["pricing"].get("currency") or "USD"),
        source=source,
        source_file=source_file,
    )


def execution_config_from_record(
    rec: ExperimentRecord, provider: BaseModelAdapter
) -> ExecutionConfig:
    """Rebuild a stored run's execution configuration.

    Restores timeout, concurrency, retries, cache use, token estimation, privacy mode and,
    since v0.6.0, the token prices, the request-rate limit and the Retry-After cap, so a
    resumed run keeps its cost estimate and never runs faster than the limit it was given.
    """
    from openbench.execution import RetryPolicy

    raw = rec.execution_configuration or {}
    retry_raw = raw.get("retry_policy") or {}
    rate_raw = raw.get("max_requests_per_minute")
    try:
        retry = RetryPolicy(
            max_attempts=int(retry_raw.get("max_attempts", 3)),
            initial_backoff_seconds=float(retry_raw.get("initial_backoff_seconds", 0.05)),
            backoff_multiplier=float(retry_raw.get("backoff_multiplier", 2.0)),
            max_backoff_seconds=float(retry_raw.get("max_backoff_seconds", 2.0)),
            retry_on_timeouts=bool(retry_raw.get("retry_on_timeouts", True)),
        )
        return ExecutionConfig(
            timeout_seconds=float(raw.get("timeout_seconds", provider.timeout_seconds)),
            concurrency=int(raw.get("concurrency", 1)),
            retry_policy=retry,
            use_cache=bool(raw.get("use_cache", True)),
            estimate_missing_tokens=bool(raw.get("estimate_missing_tokens", False)),
            privacy_mode=bool(raw.get("privacy_mode", False)),
            pricing=_stored_prices(rec),
            max_requests_per_minute=float(rate_raw) if rate_raw is not None else None,
            max_retry_after_seconds=float(raw.get("max_retry_after_seconds", 60.0)),
            max_cost=float(raw["max_cost"]) if raw.get("max_cost") is not None else None,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"Stored execution configuration is invalid: {exc}") from exc


def judge_failure(evaluation: EvaluationResult) -> str | None:
    """Why the judge as a whole failed, as a sentence without its full stop, or ``None`` (v0.6.0).

    A judge that only left out some answers didn't fail.
    """
    details = (aggregate.details for aggregate in evaluation.aggregate_results.values())
    return next((str(found["judge_problem"]) for found in details if found.get("judge_problem")), None)


def first_run_error(record: ExperimentRecord) -> str | None:
    """Return the first failed request in a stored run's logs as ``[type] message``, or ``None``."""
    logs = Path(record.run_dir) / "logs.jsonl"
    try:
        for line in logs.read_text(encoding="utf-8").split("\n"):
            entry = json.loads(line) if line.strip() else {}
            if entry.get("event") == "failed":
                return f"[{entry.get('error_type')}] {entry.get('error_message')}"
    except (OSError, json.JSONDecodeError):
        return None
    return None
