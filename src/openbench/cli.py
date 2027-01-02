"""Command-Line Interface for OpenBench AI (v0.3.0 commands preserved; v0.4.0 additions)."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import sys
import threading
import webbrowser
from collections.abc import Iterable, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from openbench import __version__, commands
from openbench.adapters import (
    DEFAULT_ANTHROPIC_API_KEY_ENV,
    DEFAULT_ANTHROPIC_ENDPOINT,
    DEFAULT_API_KEY_ENV,
    DEFAULT_GEMINI_API_KEY_ENV,
    DEFAULT_GEMINI_ENDPOINT,
    DEFAULT_OLLAMA_ENDPOINT,
    DEFAULT_OPENAI_COMPATIBLE_ENDPOINT,
    PROVIDER_REGISTRY,
    GenerationConfig,
    create_provider,
    list_registered_providers,
)
from openbench.adapters.base import (
    REASONING_EFFORTS,
    check_names,
    find_provider,
    format_registered_providers,
    no_reasoning_effort_message,
    reasoning_effort_of,
    takes_reasoning_effort,
)
from openbench.adapters.openai_compatible import check_reasoning_effort_endpoint
from openbench.analytics import BenchmarkAnalytics
from openbench.cache import ResponseCache
from openbench.catalog import DatasetCatalog
from openbench.commands import _preferences_mark
from openbench.commands._overview import OverviewFormatter, group_commands
from openbench.comparison import ComparisonResult, ModelComparator
from openbench.configuration import ProfileLoader
from openbench.confirm import RESUME_YES_HELP, RUN_YES_HELP, keys_may_go, run_may_go_on
from openbench.dataset import Dataset, DatasetLoader, DatasetRecord
from openbench.evaluator import (
    DEFAULT_METRIC_NAMES,
    EvaluationConfig,
    EvaluationResult,
    Evaluator,
    ResponseLoader,
    right_refusals_note,
)
from openbench.exceptions import ConfigurationError, OpenBenchError
from openbench.execution import ExecutionConfig, RetryPolicy
from openbench.experiments import (
    ExperimentManager,
    JudgeKeyVariableError,
    JudgeNotLimitedError,
    ResumeSettingsError,
)
from openbench.fileread import read_text
from openbench.filewrite import write_text
from openbench.history import ResultHistoryStore
from openbench.interrupt import EXIT_CODE, end_program, finish_on_ctrl_c, stop_requested
from openbench.jsonread import read_json
from openbench.judge import CRITERIA_PRESETS
from openbench.judge_limit import MAX_COST_HELP
from openbench.judging import (
    CHECKLIST_METRICS,
    CostCeiling,
    JudgeOptionError,
    has_judge_prices,
    judge_key_notes,
    judge_metrics,
    judge_options,
    judge_plans,
    key_variable_for,
    no_key_note,
    pace_with_the_models,
    require_judge_model,
    takes_key_variable,
    why_not_limited,
    with_judge,
    with_judge_pace,
    with_judge_timeout,
)
from openbench.lineage import asked_settings, validate_run_id, validate_variant
from openbench.looks import planned_tasks, run_notes, side_by_side_note
from openbench.metrics import create_metric
from openbench.metrics.base import ROOM_FOR_A_JUDGE, JudgeCallPlan
from openbench.performance import (
    PricingConfig,
    ceiling_tokens,
    check_pricing_file_entries,
    format_cost_amount,
    is_counted_high,
    load_pricing_file,
    summarize_arm_performance,
)
from openbench.places import file_name
from openbench.reporting import ReportGenerator, escape_markdown_cell
from openbench.resume_plan import ResumePlan
from openbench.run_marks import (
    answers_without_marks,
    run_time,
    scored_answers,
    scores_text,
    with_counts,
)
from openbench.run_notice import RunNotice, goes_to, judges_of, may_cost, notice_of
from openbench.security import sanitize_error_message
from openbench.shell import command_line
from openbench.spend_guard import PAST_MAX_TOKENS, SpendGuard
from openbench.terminal import on_one_line, safe_terminal, write_every_character


def _slugify(value: str) -> str:
    """Create a filesystem-safe slug from a model name."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip()).strip("_").lower()
    return slug or "model"


def _version_string() -> str:
    """One-line version for bug reports: OpenBench, Python and platform (v0.5.0)."""
    import platform

    return f"openbench {__version__} (Python {platform.python_version()}, {platform.platform(terse=True)})"


class _SingleLineVersionAction(argparse.Action):
    """Print the version as-is, bypassing the help formatter that wraps to the terminal width (#109)."""

    def __init__(self, option_strings: Sequence[str], dest: str, **kwargs: Any) -> None:
        version = kwargs.pop("version", None)
        kwargs.setdefault("default", argparse.SUPPRESS)
        kwargs["nargs"] = 0
        super().__init__(option_strings, dest, **kwargs)
        self.version = version

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        version = self.version if self.version is not None else parser.version
        if version is not None:
            print(version)
        parser.exit(0)


def _examples(*lines: str) -> str:
    return "examples:\n" + "\n".join(f"  {line}" for line in lines)


_MIN_PYTHON_VERSION = (3, 10)
#: Optional extras that change what OpenBench can do. The module names are the ones
#: `importlib.util.find_spec` checks; nothing heavy is imported (#208).
_DOCTOR_EXTRAS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("config", ("yaml",), "YAML profiles"),
    ("metrics", ("jsonschema",), "JSON Schema checks in dataset audits"),
    ("huggingface", ("transformers", "torch"), "the Hugging Face adapter"),
    ("hub", ("datasets", "huggingface_hub"), "import-dataset from the Hugging Face Hub"),
    ("semantic", ("sentence_transformers",), "semantic near-duplicate checks"),
)


#: Names under which the OpenAI-compatible provider can be selected.
_OPENAI_COMPATIBLE_NAMES = frozenset({"openai_compatible", "openai", "openai-compatible"})
#: Providers that accept --system-prompt / --system-prompt-file.
_SYSTEM_PROMPT_PROVIDERS = _OPENAI_COMPATIBLE_NAMES | {"anthropic", "gemini"}


def _add_judge_arguments(parser: argparse.ArgumentParser) -> None:
    """The judge of llm_judge, checklist_solved and checklist, for `run` and `evaluate`."""
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        metavar="[PROVIDER=]NAME",
        help="v0.6.0: judge model for llm_judge, checklist_solved and checklist; overrides metric_options. "
        "The provider is openai_compatible, or the profile's, unless you write PROVIDER=NAME.",
    )
    parser.add_argument(
        "--judge-endpoint",
        type=str,
        default=None,
        metavar="URL",
        help="v0.6.0: endpoint of the judge model (default: the provider's own; for openai=NAME, OpenAI itself).",
    )
    parser.add_argument(
        "--judge-api-key-env",
        type=str,
        default=None,
        metavar="NAME",
        help="v0.6.0: environment variable holding the judge's API key (default: the provider's own "
        "variable, at the provider's own address or on this computer). The key itself is never stored.",
    )
    parser.add_argument(
        "--judge-max-tokens",
        type=int,
        default=None,
        metavar="N",
        help="v0.6.0: longest reply of the judge, in tokens (default: 4096). A judge that thinks before it answers "
        "can need more, and the highest cost shown goes down with less.",
    )
    parser.add_argument(
        "--pass-mark",
        type=float,
        default=None,
        metavar="SHARE",
        help="v0.6.0: share of a checklist's marks, from 0 to 1, that an answer needs to be solved (default: 0.7).",
    )


def _add_judge_timeout(parser: argparse.ArgumentParser) -> None:
    """For a command that asks a judge and no other model."""
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="v0.6.0: seconds to wait for each reply of the judge (default: 30).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the OpenBench AI CLI argument parser (preserving all v0.1.0 & v0.2.0 commands + v0.3.0 commands)."""
    parser = argparse.ArgumentParser(
        prog="openbench",
        description="Ask AI models the same tasks and see which one does better, or whether it is only luck.",
        epilog="'openbench COMMAND --help' explains one command. Docs: https://lakshaychhaba0001-sys.github.io/openbench-ai/",
        formatter_class=OverviewFormatter,
    )
    parser.add_argument(
        "--version",
        action=_SingleLineVersionAction,
        version=_version_string(),
        help="Show the OpenBench AI version and exit.",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="command")

    # 1. validate-dataset (v0.1.0 preserved)
    val_parser = subparsers.add_parser(
        "validate-dataset",
        help="Validate a JSONL dataset file or directory of JSONL files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench validate-dataset datasets/reasoning/sample.jsonl",
            "openbench validate-dataset datasets/reasoning --quality-checks --output audit.md",
        ),
    )
    val_parser.add_argument(
        "dataset_path",
        type=str,
        help="Path to a JSONL dataset file or directory.",
    )
    val_parser.add_argument(
        "--quality-checks",
        action="store_true",
        help="v0.4.0: also run the read-only dataset quality audit (exit 1 only for error findings).",
    )
    val_parser.add_argument(
        "--output", type=str, default=None,
        help="v0.4.0: with --quality-checks, write the audit report to this file.",
    )
    val_parser.add_argument(
        "--format", choices=["json", "markdown", "csv", "html"], default=None,
        help="v0.4.0: with --quality-checks, override the format inferred from --output "
             "(.md or .markdown for Markdown, .csv for CSV, .html or .htm for HTML, otherwise JSON). "
             "v0.6.0: HTML writes a self-contained audit.",
    )
    val_parser.add_argument("--near-duplicate-threshold", type=float, default=0.85, help="v0.4.0: DQ003 Jaccard threshold.")
    val_parser.add_argument("--metrics", nargs="+", default=None, help="v0.4.0: metric names to check (DQ008).")
    val_parser.add_argument(
        "--near-duplicate-method",
        choices=["lexical", "semantic"],
        default="lexical",
        help="v0.5.0: 'semantic' adds an embedding pass that finds paraphrases (needs the 'semantic' extra).",
    )
    val_parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2",
                            help="v0.5.0: local sentence-transformers model for --near-duplicate-method semantic.")
    val_parser.add_argument("--semantic-threshold", type=float, default=0.9, help="v0.5.0: cosine threshold for semantic DQ003.")

    # 2. evaluate (v0.1.0 & v0.2.0 preserved)
    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate one or more pre-generated model response files against a dataset or YAML profile.",
            formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            'openbench evaluate --dataset datasets/reasoning/sample.jsonl --responses examples/sample_responses.json',
            'openbench evaluate --dataset datasets/reasoning/sample.jsonl --responses examples/sample_responses.json --metrics exact_match f1 --output results/',
        ),
    )
    eval_parser.add_argument(
        "--dataset",
        required=False,
        type=str,
        help="Path to a JSONL dataset file or directory (required unless --config specifies dataset.path).",
    )
    eval_parser.add_argument(
        "--config",
        required=False,
        type=str,
        help="Path to a YAML evaluation configuration profile.",
    )
    eval_parser.add_argument(
        "--save-item-metadata",
        action="store_true",
        help="Retain additional dataset metadata in per-item results for custom --cluster-by paths.",
    )
    eval_parser.add_argument(
        "--responses",
        required=True,
        type=str,
        help="Path to a JSON file containing model responses.",
    )
    eval_parser.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        help="Space-separated list of metrics to compute (default: exact_match accuracy keyword_coverage, "
        "or checklist_solved checklist when every task has a checklist).",
    )
    _add_judge_arguments(eval_parser)
    _add_judge_timeout(eval_parser)
    eval_parser.add_argument("--yes", action="store_true", help=RUN_YES_HELP)
    eval_parser.add_argument(
        "--pricing-file",
        type=str,
        default=None,
        help="v0.6.0: read the judge model's token prices from a JSON file keyed by model name, for the "
        "estimate printed before the judge is called.",
    )
    eval_parser.add_argument("--max-cost", type=float, default=None, metavar="AMOUNT", help=MAX_COST_HELP)
    eval_parser.add_argument(
        "--category",
        nargs="+",
        default=None,
        help="Optional category filter(s) to apply to the dataset.",
    )
    eval_parser.add_argument(
        "--difficulty",
        nargs="+",
        default=None,
        help="Optional difficulty filter(s) (easy, medium, hard).",
    )
    eval_parser.add_argument(
        "--ids-file",
        required=False,
        default=None,
        type=str,
        help="Optional path to a file listing dataset record IDs to evaluate (like-for-like subset evaluation).",
    )
    eval_parser.add_argument(
        "--history-file",
        required=False,
        default=None,
        type=str,
        help="Optional path to local JSONL history file to record evaluation summary.",
    )
    eval_parser.add_argument(
        "--output",
        required=True,
        type=str,
        help=(
            "Output path for evaluation reports. With one model, .json, .md, .markdown, "
            "or .csv writes a report and its companion. Other paths are directories. "
            "A note is printed when a path with an extension is used as a directory."
        ),
    )
    eval_parser.add_argument(
        "--confidence-intervals",
        action="store_true",
        help="v0.4.0: add a 'statistics' block with percentile bootstrap CIs over items "
        "(output is unchanged without this flag).",
    )
    eval_parser.add_argument(
        "--confidence-level", type=float, default=0.95, help="v0.4.0: CI level for --confidence-intervals (default 0.95)."
    )
    eval_parser.add_argument(
        "--resamples", type=int, default=10_000, help="v0.4.0: bootstrap resamples for --confidence-intervals (default 10000)."
    )
    eval_parser.add_argument(
        "--seed", type=int, default=0, help="v0.4.0: statistical analysis seed for --confidence-intervals (default 0)."
    )

    # 3. compare (v0.1.0 preserved)
    cmp_parser = subparsers.add_parser(
        "compare",
        help="Compare two or more JSON evaluation result files.",
    )
    cmp_parser.add_argument(
        "--results",
        action="append",
        required=True,
        nargs="+",
        help="Paths to evaluation result JSON files (provide at least two files).",
    )
    cmp_parser.add_argument(
        "--output",
        required=True,
        type=str,
        help=(
            "Output path for comparison reports. .json and .csv write one report. "
            ".md and .markdown write a Markdown report and a JSON companion. "
            "Other paths are directories. "
            "A note is printed when a path with an extension is used as a directory."
        ),
    )

    # 4. list-datasets (v0.2.0 preserved)
    list_ds_parser = subparsers.add_parser(
        "list-datasets",
        help="List all built-in or directory JSONL datasets in the catalog.",
    )
    list_ds_parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="JSONL dataset file or directory to search (default: the datasets directory).",
    )
    list_ds_parser.add_argument(
        "--category", type=str, default=None, help="List datasets containing this category."
    )
    list_ds_parser.add_argument(
        "--difficulty", type=str, default=None, help="List datasets containing this difficulty."
    )
    list_ds_parser.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format (default: text)."
    )

    # 5. inspect-dataset (v0.2.0 preserved)
    inspect_ds_parser = subparsers.add_parser(
        "inspect-dataset",
        help="Inspect metadata, schema breakdown, and sample records of a dataset.",
    )
    inspect_ds_parser.add_argument("dataset_path", type=str, help="Dataset file or directory.")
    inspect_ds_parser.add_argument(
        "--category", type=str, default=None, help="Include only records in this category."
    )
    inspect_ds_parser.add_argument(
        "--difficulty", type=str, default=None, help="Include only records with this difficulty."
    )
    inspect_ds_parser.add_argument(
        "--samples", type=int, default=2, help="Maximum sample records to show (default: 2)."
    )
    inspect_ds_parser.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format (default: text)."
    )

    # 6. dataset-stats (v0.2.0 preserved)
    stats_ds_parser = subparsers.add_parser(
        "dataset-stats",
        help="Display detailed statistics for a dataset file or directory.",
    )
    stats_ds_parser.add_argument("dataset_path", type=str, help="Dataset file or directory.")
    stats_ds_parser.add_argument(
        "--category", type=str, default=None, help="Include only records in this category."
    )
    stats_ds_parser.add_argument(
        "--difficulty", type=str, default=None, help="Include only records with this difficulty."
    )
    stats_ds_parser.add_argument(
        "--format",
        choices=["text", "json", "markdown"],
        default="text",
        help="Output format (default: text).",
    )

    # 7. history (v0.2.0 preserved)
    history_parser = subparsers.add_parser(
        "history",
        help="List or inspect local historical evaluation runs.",
    )
    history_subparsers = history_parser.add_subparsers(dest="history_action")
    hist_list_parser = history_subparsers.add_parser("list")
    hist_list_parser.add_argument(
        "--store",
        type=str,
        default=None,
        help="Path to the history JSONL store (default: results/history.jsonl).",
    )
    hist_list_parser.add_argument(
        "--model", type=str, default=None, help="List only the runs that used this model."
    )
    hist_list_parser.add_argument(
        "--dataset", type=str, default=None, help="List only the runs that used this dataset."
    )
    hist_list_parser.add_argument(
        "--format",
        choices=["text", "json", "csv", "markdown"],
        default="text",
        help="Output format (default: text).",
    )

    hist_show_parser = history_subparsers.add_parser("show")
    hist_show_parser.add_argument(
        "evaluation_id", type=str, help="Evaluation ID to inspect (from 'openbench history list')."
    )
    hist_show_parser.add_argument(
        "--store",
        type=str,
        default=None,
        help="Path to the history JSONL store (default: results/history.jsonl).",
    )
    hist_show_parser.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format (default: text)."
    )

    hist_compare_parser = history_subparsers.add_parser(
        "compare",
        help="Show score changes between two recorded evaluations.",
    )
    hist_compare_parser.add_argument(
        "baseline_id", type=str, help="Baseline evaluation ID (from 'openbench history list')."
    )
    hist_compare_parser.add_argument(
        "latest_id", type=str, help="Latest evaluation ID (from 'openbench history list')."
    )
    hist_compare_parser.add_argument(
        "--store",
        type=str,
        default=None,
        help="Path to the history JSONL store (default: results/history.jsonl).",
    )
    hist_compare_parser.add_argument(
        "--format",
        choices=["text", "json", "markdown", "html"],
        default=None,
        help="Output format (v0.6.0: inferred from --output if omitted; default: text).",
    )
    hist_compare_parser.add_argument(
        "--output", type=str, default=None,
        help="v0.6.0: Write the comparison to this file instead of stdout.",
    )

    # 8. export (v0.2.0 preserved)
    export_parser = subparsers.add_parser(
        "export",
        help="Export an existing JSON evaluation or comparison result into CSV or Markdown.",
    )
    export_parser.add_argument(
        "--input",
        required=True,
        type=str,
        help="JSON evaluation or comparison result file to export.",
    )
    export_parser.add_argument(
        "--format",
        required=True,
        choices=["csv", "markdown", "json"],
        help="Format of the exported report.",
    )
    export_parser.add_argument(
        "--mode",
        choices=["individual", "aggregate"],
        default="individual",
        help=(
            "CSV rows of an evaluation result: one per item (individual) or one per metric "
            "(aggregate) (default: individual). Not used for other formats or comparisons."
        ),
    )
    export_parser.add_argument(
        "--output", required=True, type=str, help="Path of the report file to write."
    )

    # 9. run (v0.3.0 new: Execute a model provider on a dataset and record an experiment run)
    run_parser = subparsers.add_parser(
        "run",
        help="Execute a model provider against a dataset, evaluate metrics, and create a verifiable experiment run.",
            formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            'openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model demo',
            'openbench run --dataset datasets/reasoning/sample.jsonl --provider ollama --model llama3.2 --repetitions 3 --seed 7',
            'openbench run --dataset datasets/reasoning/sample.jsonl --provider openai_compatible --endpoint http://localhost:8000/v1 --model my-model',
        ),
    )
    run_parser.add_argument(
        "--config",
        required=False,
        type=str,
        help="Path to a YAML experiment configuration profile.",
    )
    run_parser.add_argument(
        "--dataset",
        required=False,
        type=str,
        help="Path to a JSONL dataset file or directory.",
    )
    run_parser.add_argument(
        "--save-item-metadata",
        action="store_true",
        help="Retain additional dataset metadata in per-item results for custom --cluster-by paths.",
    )
    run_parser.add_argument(
        "--provider",
        required=False,
        type=str,
        help="Model provider identifier (e.g. ollama, huggingface, mock).",
    )
    run_parser.add_argument(
        "--model",
        required=False,
        type=str,
        help="Model identifier (e.g. llama3.2, gpt2, mock-deterministic-v1).",
    )
    run_parser.add_argument(
        "--model-version",
        required=False,
        default=None,
        type=str,
        help="Model version or revision (default: latest or profile setting).",
    )
    run_parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="v0.6.0: generation temperature (>= 0); overrides generation.temperature.",
    )
    run_parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="v0.6.0: maximum generated tokens (>= 1); overrides generation.max_tokens.",
    )
    run_parser.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORTS,
        default=None,
        help="v0.6.0: how much a reasoning model should think, sent as reasoning_effort; openai_compatible only. "
        "Overrides reasoning_effort in generation.extra_options.",
    )
    run_parser.add_argument(
        "--endpoint",
        required=False,
        default=None,
        type=str,
        help="Optional provider HTTP endpoint (e.g. http://localhost:11434 for Ollama).",
    )
    run_parser.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        help="Metrics to evaluate (default: exact_match accuracy keyword_coverage, or checklist_solved "
        "checklist when every task has a checklist, or profile setting).",
    )
    _add_judge_arguments(run_parser)
    run_parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Number of concurrent model requests (default: 1).",
    )
    run_parser.add_argument(
        "--max-requests-per-minute",
        type=float,
        default=None,
        help="v0.5.0: limit provider requests per minute across all workers (for hosted APIs).",
    )
    run_parser.add_argument(
        "--api-key-env",
        type=str,
        default=None,
        help="v0.5.0: environment variable holding the API key for hosted HTTP providers "
        "(default: OPENAI_API_KEY for openai_compatible, ANTHROPIC_API_KEY for anthropic, "
        "GEMINI_API_KEY for gemini). The key itself is never stored.",
    )
    run_parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="v0.6.0: system prompt for openai_compatible, anthropic, or gemini; overrides provider.system_prompt.",
    )
    run_parser.add_argument(
        "--system-prompt-file",
        type=str,
        default=None,
        help="v0.6.0: read the system prompt from a UTF-8 file for openai_compatible, anthropic, or gemini; "
        "cannot be combined with --system-prompt.",
    )
    run_parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-request timeout in seconds (default: 30.0).",
    )
    run_parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Maximum retry attempts per item (default: 3).",
    )
    run_parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable deterministic response caching for this run.",
    )
    run_parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory for response cache (default: .openbench_cache).",
    )
    run_parser.add_argument(
        "--experiments-dir",
        type=str,
        default=None,
        help="Directory for storing experiment runs (default: experiments).",
    )
    run_parser.add_argument(
        "--prompt-cost-per-1k",
        type=float,
        default=None,
        help="v0.6.0: prompt token price per 1,000 tokens (>= 0); overrides performance.pricing.",
    )
    run_parser.add_argument(
        "--completion-cost-per-1k",
        type=float,
        default=None,
        help="v0.6.0: completion token price per 1,000 tokens (>= 0); overrides performance.pricing.",
    )
    run_parser.add_argument(
        "--currency",
        type=str,
        default=None,
        help="v0.6.0: currency code for CLI token pricing (default: USD); requires both cost flags.",
    )
    run_parser.add_argument(
        "--pricing-file",
        type=str,
        default=None,
        help="v0.6.0: read token prices for the model, and for a judge model, from a JSON file keyed by "
        "model name; the two cost flags override it for the model, and it overrides the profile's prices.",
    )
    run_parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="v0.6.0: refuse to start the run if the estimated cost ceiling of the model and its judge "
        "together exceeds this limit (in the run's pricing currency), and stop it before it would spend "
        "more; requires pricing.",
    )
    run_parser.add_argument(
        "--output",
        required=False,
        default=None,
        type=str,
        help="Optional output directory to also write top-level .json/.md/.csv reports.",
    )
    run_parser.add_argument(
        "--repetitions",
        type=int,
        default=None,
        help="v0.4.0: number of independent repetitions (>= 2 creates a repeat group; overrides "
        "options.repeat_count).",
    )
    run_parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        metavar="N",
        help="v0.6.0: run only the first N items (>= 1), in dataset order, after the profile's filters; "
        "all of them if fewer than N are left.",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="v0.6.0: load the dataset and print the planned requests, judge calls, cost ceiling, and who gets "
        "the tasks and which key, without calling a model or writing files.",
    )
    run_parser.add_argument("--yes", action="store_true", help=RUN_YES_HELP)
    run_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="v0.4.0: generation base seed (repetition i uses seed + i); overrides generation.seed.",
    )
    run_parser.add_argument(
        "--variant",
        type=str,
        default=None,
        metavar="NAME",
        help="v0.6.0: short name for this run's settings, for example terse-prompt or temp-0.7 (1 to 40 letters, "
        "digits, '.', '_' or '-'); comparisons show the run as MODEL [NAME]. It changes no request.",
    )
    run_parser.add_argument(
        "--experiment-id",
        type=str,
        default=None,
        help="v0.4.0: optional experiment ID recorded in run lineage.",
    )
    run_parser.add_argument(
        "--parent-experiment-id",
        type=str,
        default=None,
        help="v0.4.0: optional parent experiment ID recorded in run lineage.",
    )

    # 10. runs (v0.3.0 new: list, show, verify, resume, compare)
    runs_parser = subparsers.add_parser(
        "runs",
        help="Manage, inspect, verify, resume, and compare experiment runs.",
    )
    runs_subparsers = runs_parser.add_subparsers(dest="runs_action")

    runs_delete_p = runs_subparsers.add_parser("delete", help="Delete stored experiment runs.")
    runs_delete_p.add_argument("run_ids", nargs="+", metavar="RUN_ID", help="Run IDs to delete.")
    runs_delete_p.add_argument("--yes", action="store_true", help="Delete without interactive confirmation.")
    runs_delete_p.add_argument("--experiments-dir", type=str, default=None,
                               help="Directory holding the experiment runs (default: experiments).")

    runs_list_p = runs_subparsers.add_parser("list", help="List stored experiment runs.")
    runs_list_p.add_argument(
        "--experiments-dir", type=str, default=None, help="Directory holding the experiment runs (default: experiments)."
    )
    runs_list_p.add_argument(
        "--status", type=str, default=None, help="List only the runs with this status (for example completed or failed)."
    )
    runs_list_p.add_argument(
        "--provider", type=str, default=None, help="List only the runs made with this provider."
    )
    runs_list_p.add_argument("--model", type=str, default=None, help="List only the runs that used this model.")
    runs_list_p.add_argument("--dataset", type=str, default=None, help="List only the runs that used this dataset.")
    runs_list_p.add_argument(
        "--format",
        choices=["text", "json", "csv", "markdown"],
        default="text",
        help="Output format (default: text).",
    )
    runs_list_p.add_argument(
        "--group", type=str, default=None, help="v0.4.0: list only the runs of this repeat group."
    )
    runs_list_p.add_argument(
        "--wide",
        action="store_true",
        help="v0.5.0: print the full one-line-per-run format (all scores, origin, dataset).",
    )

    runs_show_p = runs_subparsers.add_parser("show", help="Inspect a specific experiment run.")
    runs_show_p.add_argument("run_id", type=str, help="Run ID to inspect (run_... or grp_...).")
    runs_show_p.add_argument(
        "--experiments-dir", type=str, default=None, help="Directory holding the experiment runs (default: experiments)."
    )
    runs_show_p.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format (default: text)."
    )
    runs_show_p.add_argument(
        "--item",
        type=str,
        default=None,
        metavar="TASK_ID",
        help="v0.6.0: show one task of the run: its prompt, answer and scores, and why each checklist "
        "point was kept or missed.",
    )

    runs_verify_p = runs_subparsers.add_parser(
        "verify",
        help="Verify cryptographic SHA-256 artifact checksums and provenance of a run.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench runs verify run_<id>",
            "openbench runs verify run_<id> --quality-checks --audit-output audit.md",
            "openbench runs verify grp_<id> --format json",
        ),
    )
    runs_verify_p.add_argument("run_id", type=str, help="Run ID to verify (run_... or grp_...).")
    runs_verify_p.add_argument(
        "--experiments-dir", type=str, default=None, help="Directory holding the experiment runs (default: experiments)."
    )
    runs_verify_p.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format (default: text)."
    )
    runs_verify_p.add_argument(
        "--quality-checks", action="store_true", help="v0.4.0: also run the experiment quality audit (EQ checks)."
    )
    runs_verify_p.add_argument(
        "--audit-output",
        type=str,
        default=None,
        help="v0.4.0: with --quality-checks, write the audit report here "
             "(.md or .markdown, .csv, .html or .htm, otherwise JSON). "
             "v0.6.0: HTML writes a self-contained audit.",
    )

    runs_resume_p = runs_subparsers.add_parser(
        "resume",
        help="Resume an interrupted or partial provider-executed experiment run.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench runs resume run_<id>",
            "openbench runs resume run_<id> --experiments-dir experiments",
            "openbench runs resume run_<id> --api-key-env MY_PROVIDER_KEY",
            "openbench runs resume run_<id> --missing-marks",
            "openbench runs resume run_<id> --judge-model PROVIDER=NAME",
        ),
    )
    runs_resume_p.add_argument("run_id", type=str, help="Run ID (run_...) or repeat group ID (grp_...) to resume.")
    runs_resume_p.add_argument(
        "--experiments-dir", type=str, default=None, help="Directory holding the experiment runs (default: experiments)."
    )
    runs_resume_p.add_argument(
        "--cache-dir", type=str, default=None, help="Directory for the response cache (default: .openbench_cache)."
    )
    runs_resume_p.add_argument(
        "--api-key-env",
        dest="key_env_name",
        type=str,
        default=None,
        help="v0.6.0: environment variable holding the API key for an openai_compatible or anthropic run. "
        "The name is not stored with a run, so it is required only when the stored endpoint is neither "
        "local nor the provider's own API host "
        "(default: OPENAI_API_KEY for openai_compatible, ANTHROPIC_API_KEY for anthropic).",
    )
    runs_resume_p.add_argument(
        "--judge-api-key-env",
        type=str,
        default=None,
        metavar="NAME",
        help="v0.6.0: environment variable holding the API key of the run's judge model. The name is not "
        "stored with a run, so it is required when the judge had a variable of its own and is not local.",
    )
    runs_resume_p.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="v0.6.0: new cost limit for the run, counting what it has already used (default: the limit it "
        "was started with, if any).",
    )
    runs_resume_p.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="v0.6.0: seconds to wait for each reply, of the model and of the judge (default: as the run was started).",
    )
    runs_resume_p.add_argument(
        "--missing-marks",
        action="store_true",
        help="v0.6.0: ask the run's judge again, but only about answers without a mark. The model isn't asked, and "
        "marks that are there stay. Also works for imported and pasted answers.",
    )
    runs_resume_p.add_argument(
        "--judge-model",
        default=None,
        metavar="NAME",
        help="v0.6.0: let another judge (NAME or PROVIDER=NAME) mark all answers of the run, and store that as a new "
        "run. The model isn't asked, and the first run stays. With --max-cost, the limit is for this judge.",
    )
    runs_resume_p.add_argument(
        "--judge-endpoint", default=None, help="v0.6.0: with --judge-model, the endpoint of that judge."
    )
    runs_resume_p.add_argument(
        "--pricing-file", default=None, help="v0.6.0: with --judge-model, read that judge's token prices from this JSON file."
    )
    runs_resume_p.add_argument("--yes", action="store_true", help=RESUME_YES_HELP)

    runs_compare_p = runs_subparsers.add_parser(
        "compare",
        help="Compare two or more experiment runs by their RUN_IDs.",
    )
    runs_compare_p.add_argument("run_ids", nargs="+", help="Two or more experiment run IDs.")
    runs_compare_p.add_argument(
        "--experiments-dir", type=str, default=None, help="Directory holding the experiment runs (default: experiments)."
    )
    runs_compare_p.add_argument(
        "--output",
        type=str,
        default=None,
        help="Write the comparison to this file (.json, .csv, .md, .html or .htm); default: print it.",
    )
    runs_compare_p.add_argument(
        "--format",
        choices=["text", "json", "markdown", "csv", "html"],
        default="text",
        help="Output format (default: infer from --output, otherwise text). "
             "v0.6.0: html writes a self-contained report with tokens and estimated cost.",
    )

    # v0.5.0: rank, plan, judge
    rank_parser = subparsers.add_parser(
        "rank",
        help="v0.5.0: rank several stored runs, repeat groups or evaluation files with uncertainty.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench rank --runs run_<a> run_<b> grp_<c> --metric exact_match --format markdown",
            "openbench rank --results a.json b.json c.json --metric f1 --output ranking.json",
        ),
    )
    rank_src = rank_parser.add_mutually_exclusive_group(required=True)
    rank_src.add_argument("--runs", nargs="+", default=None, help="Run IDs (run_...) or repeat group IDs (grp_...).")
    rank_src.add_argument("--results", nargs="+", default=None, help="Evaluation result JSON files.")
    rank_parser.add_argument("--metric", required=True, type=str, help="Metric name to rank runs by (e.g., exact_match).")
    rank_parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        metavar="ARM",
        help="Compare every other arm against this arm (ID or label); Holm correction over the k-1 comparisons.",
    )
    rank_parser.add_argument("--experiments-dir", type=str, default=None,
                             help="Directory of runs to rank (default: experiments).")
    rank_parser.add_argument("--ids-file", type=str, default=None,
                             help="Rank only the item IDs listed in this file: one ID per line, or a JSON array (default: every item).")
    rank_parser.add_argument("--alpha", type=float, default=0.05,
                             help="Significance level of the pairwise tests (default: 0.05).")
    rank_parser.add_argument("--confidence-level", type=float, default=0.95,
                             help="Confidence level of the intervals (default: 0.95).")
    rank_parser.add_argument("--resamples", type=int, default=10_000,
                             help="Bootstrap resamples for the intervals (default: 10000).")
    rank_parser.add_argument("--permutations", type=int, default=9_999,
                             help="Permutation draws for the pairwise tests (default: 9999).")
    rank_parser.add_argument("--seed", type=int, default=0,
                             help="Seed for the resampling (default: 0).")
    rank_parser.add_argument("--exploratory", action="store_true", help="Rank inputs that fail hard compatibility checks (descriptive only).")
    rank_parser.add_argument("--output", type=str, default=None,
                             help="Write the ranking to this file instead of stdout.")
    rank_parser.add_argument(
        "--format",
        choices=["json", "markdown", "csv", "html"],
        default=None,
        help="Report format. Default: chosen from the --output extension (.html/.htm, .json, .csv), otherwise markdown.",
    )

    plan_parser = subparsers.add_parser(
        "plan",
        help="v0.5.0: how many questions are needed to detect a difference (or what n can detect).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench plan --baseline-accuracy 0.7 --difference 0.05",
            "openbench plan --discordance 0.2 --difference 0.1 --power 0.9",
            "openbench plan --items 200 --baseline-accuracy 0.7       # smallest detectable difference",
            "openbench plan --pilot-runs run_<a> run_<b> --metric exact_match --difference 0.05",
            "openbench plan --continuous --sd-difference 0.3 --difference 0.05",
        ),
    )
    plan_parser.add_argument("--difference", type=float, default=None, help="Smallest difference worth detecting (metric units).")
    plan_parser.add_argument("--items", type=int, default=None, help="Reverse mode: report the smallest detectable difference at this n.")
    plan_parser.add_argument("--baseline-accuracy", type=float, default=None,
                             help="Accuracy of the baseline model as a share, for example 0.7.")
    plan_parser.add_argument("--discordance", type=float, default=None, help="Share of items where the two models disagree. Cannot be combined with --pilot-runs.")
    plan_parser.add_argument("--continuous", action="store_true", help="Plan for a continuous metric (sign-flip test).")
    plan_parser.add_argument("--sd-difference", type=float, default=None, help="SD of per-item differences (continuous).")
    plan_parser.add_argument(
        "--pilot-runs", nargs=2, default=None, metavar=("RUN_A", "RUN_B"),
        help="v0.6.0: estimate inputs from two stored runs or repeat groups.",
    )
    plan_parser.add_argument("--metric", type=str, default="exact_match", help="Metric for --pilot-runs (default exact_match).")
    plan_parser.add_argument("--experiments-dir", type=str, default=None,
                             help="Directory the --pilot-runs are read from (default: experiments).")
    plan_parser.add_argument("--alpha", type=float, default=0.05,
                             help="Significance level of the planned test (default: 0.05).")
    plan_parser.add_argument("--power", type=float, default=0.8,
                             help="Power the plan must reach (default: 0.8).")
    plan_parser.add_argument("--output", type=str, default=None,
                             help="Write the plan to this file instead of stdout.")
    plan_parser.add_argument("--format", choices=["json", "markdown", "csv", "html"], default=None,
                             help="Output format (default: by the ending of --output, else markdown).")

    judge_parser = subparsers.add_parser(
        "judge",
        help="v0.5.0: pairwise LLM-as-judge with order swapping and bias checks.",
        description=(
            "Show a judge model the answers of two runs to the same task and ask which one is better. To have a judge\n"
            "mark each answer against a checklist instead, name it with --judge-model in pick, paste, run or evaluate,\n"
            "or in the test file for openbench suite."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench judge --runs run_<a> run_<b> --judge-provider ollama --judge-model qwen2.5:7b --format markdown",
            "openbench judge --runs run_<a> run_<b> --judge-provider openai_compatible --judge-endpoint http://localhost:8000/v1 "
            "--judge-model judge --key prefs/tasks.key.json --annotations ann.jsonl",
        ),
    )
    judge_src = judge_parser.add_mutually_exclusive_group(required=True)
    judge_src.add_argument(
        "--runs", nargs=2, default=None, metavar=("RUN_A", "RUN_B"),
        help="Two stored run IDs to compare.",
    )
    judge_src.add_argument(
        "--results", nargs=2, default=None, metavar=("EVAL_A", "EVAL_B"),
        help="Two evaluation JSON files to compare.",
    )
    judge_parser.add_argument(
        "--judge-provider", required=True, type=str, help="Provider for the judge model.",
    )
    judge_parser.add_argument(
        "--judge-model", required=True, type=str, help="Model name to use for judging.",
    )
    judge_parser.add_argument(
        "--judge-endpoint", type=str, default=None,
        help="Override the judge provider's default endpoint URL.",
    )
    judge_parser.add_argument(
        "--api-key-env", type=str, default=None,
        help="Environment variable that holds the judge's API key (default: the provider's own variable, "
        "at the provider's own address or on this computer).",
    )
    criteria_group = judge_parser.add_mutually_exclusive_group()
    criteria_group.add_argument("--criteria", type=str, default=None, help="Text file with judging criteria (replaces the default).")
    criteria_group.add_argument("--criteria-preset", choices=sorted(CRITERIA_PRESETS), default=None,
                                help="Built-in criteria preset: " + ", ".join(sorted(CRITERIA_PRESETS)) + ".")
    judge_parser.add_argument("--show-reference", action="store_true", help="Show the reference answer to the judge.")
    judge_parser.add_argument("--dry-run", action="store_true",
                              help="v0.6.0: show pair and request counts without calling the judge or writing a report.")
    judge_parser.add_argument(
        "--pricing-file", metavar="FILE",
        help="v0.6.0: use the judge model's prices from this JSON file to estimate a cost "
        "ceiling before the first request, or only that with --dry-run.",
    )
    judge_parser.add_argument("--max-cost", type=float, default=None, metavar="AMOUNT", help=MAX_COST_HELP)
    judge_parser.add_argument("--limit", type=_positive_int, default=None, metavar="N",
                              help="v0.6.0: judge at most N matched pairs in record ID order.")
    judge_parser.add_argument(
        "--experiments-dir", type=str, default=None,
        help="Directory holding the runs named by --runs (default: experiments).",
    )
    judge_parser.add_argument("--cache-dir", type=str, default=None,
                              help="Directory of cached judge responses (default: .openbench_cache in the current directory).")
    judge_parser.add_argument("--no-cache", action="store_true",
                              help="Do not read or write the judge response cache.")
    judge_parser.add_argument(
        "--concurrency", type=int, default=1,
        help="Maximum concurrent judge requests (default: 1).",
    )
    judge_parser.add_argument(
        "--max-requests-per-minute", type=float, default=None,
        help="Rate limit for judge requests per minute (default: no limit).",
    )
    judge_parser.add_argument(
        "--timeout", type=float, default=60.0,
        help="Timeout in seconds for each judge request (default: 60).",
    )
    judge_parser.add_argument(
        "--max-tokens", type=_positive_int, default=ROOM_FOR_A_JUDGE, metavar="N",
        help="v0.6.0: longest reply of the judge, in tokens (default: %(default)s). A judge that thinks before it answers "
        "can need more, and the highest cost shown goes down with less.",
    )
    judge_parser.add_argument("--key", type=str, default=None, help="Preference task key for agreement with people.")
    judge_parser.add_argument("--annotations", nargs="+", default=None, help="Validated human annotation files for that key.")
    judge_parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for the analysis (default: 0).",
    )
    judge_parser.add_argument(
        "--resamples", type=int, default=10_000,
        help="Number of bootstrap resamples for confidence intervals (default: 10000).",
    )
    judge_parser.add_argument(
        "--output", type=str, default=None, help="Write the report to this file instead of stdout.",
    )
    judge_parser.add_argument(
        "--format", choices=["json", "markdown", "csv", "html"], default=None,
        help="Judge report format. Defaults to Markdown unless --output ends in .json, .csv, .html or .htm.",
    )

    # v0.5.0: benchmarks and reports
    imp_parser = subparsers.add_parser(
        "import-dataset",
        help="v0.5.0: convert a local file or a Hugging Face Hub split to OpenBench JSONL.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench import-dataset mmlu_math.csv --format mcq-csv --category math --license MIT --output datasets/mmlu_math.jsonl",
            "openbench import-dataset qa.jsonl --format qa-jsonl --category trivia --question-field q --answer-field a --output trivia.jsonl",
        ),
    )
    import_source = imp_parser.add_mutually_exclusive_group(required=True)
    import_source.add_argument(
        "input", nargs="?",
        help="Local JSONL, CSV or JSON file. Give either this file or --hub-dataset.",
    )
    import_source.add_argument(
        "--hub-dataset", metavar="NAME",
        help="v0.6.0: Hugging Face dataset ID. Requires --split and openbench-ai[hub].",
    )
    imp_parser.add_argument(
        "--split", help="v0.6.0: Split to read from --hub-dataset, for example test.",
    )
    imp_parser.add_argument(
        "--config", help="v0.6.0: Named configuration if the Hub dataset has several.",
    )
    imp_parser.add_argument(
        "--revision", help="v0.6.0: Branch, tag or commit of --hub-dataset (default: main).",
    )
    imp_parser.add_argument(
        "--format",
        required=True,
        choices=["qa-jsonl", "qa-csv", "qa-json", "mcq-jsonl", "mcq-csv", "mcq-json"],
        dest="import_format",
        help=(
            "Layout of the input: question/answer pairs (qa-*) or multiple choice (mcq-*), "
            "as JSON lines, CSV with a header row, or one JSON file."
        ),
    )
    imp_parser.add_argument(
        "--category",
        required=True,
        type=str,
        help="Category written on every record; also the ID prefix unless --id-prefix is set.",
    )
    imp_parser.add_argument(
        "--output",
        required=True,
        type=str,
        help="Path of the JSONL dataset to write (an existing file needs --overwrite).",
    )
    imp_parser.add_argument(
        "--id-prefix",
        type=str,
        default=None,
        help="Prefix of the record IDs (default: the category).",
    )
    imp_parser.add_argument("--source", type=str, default=None, help="Where the benchmark comes from (recorded in metadata).")
    imp_parser.add_argument("--license", type=str, default=None, dest="license_name", help="The benchmark's licence (recorded in metadata).")
    imp_parser.add_argument(
        "--difficulty",
        choices=["easy", "medium", "hard"],
        default=None,
        help="Difficulty recorded in every record's metadata (default: none).",
    )
    imp_parser.add_argument(
        "--question-field",
        type=str,
        default="question",
        help="Input field or column that holds the question (default: question).",
    )
    imp_parser.add_argument(
        "--answer-field",
        type=str,
        default="answer",
        help=(
            "Input field or column that holds the answer; for multiple choice a letter, "
            "a 0-based index or the text of the right choice (default: answer)."
        ),
    )
    imp_parser.add_argument(
        "--id-field",
        type=str,
        default="id",
        help=(
            "Input field or column with each row's own ID, used after the prefix; rows without "
            "one are numbered by position (default: id)."
        ),
    )
    imp_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the --output file if it already exists.",
    )

    cont_parser = subparsers.add_parser(
        "audit-contamination",
        help="v0.5.0: read-only check of word n-gram overlap between a dataset and a reference corpus.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench audit-contamination datasets/reasoning/sample.jsonl --corpus my_finetune_data/ --format markdown",
            "openbench audit-contamination my.jsonl --corpus public_benchmark.jsonl --ngram 8 --threshold 0.3 --output contamination.json",
        ),
    )
    cont_parser.add_argument(
        "dataset_path",
        type=str,
        help="Dataset file or directory to audit.",
    )
    cont_parser.add_argument("--corpus", required=True, type=str, help="A text, Markdown, JSON, JSONL or CSV file, or a directory of them.")
    cont_parser.add_argument(
        "--ngram",
        type=int,
        default=13,
        help="Length in words of the n-grams compared with the corpus (default: 13; at least 2).",
    )
    cont_parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help=(
            "Flag a record when the share of a field's n-grams found in the corpus reaches "
            "this value, in (0, 1] (default: 0.5)."
        ),
    )
    cont_parser.add_argument(
        "--min-words",
        type=int,
        default=8,
        help=(
            "Fields with fewer words than this are skipped; shorter than --ngram but at least "
            "this long are checked with n-grams of their own length (default: 8)."
        ),
    )
    cont_parser.add_argument(
        "--fields",
        nargs="+",
        choices=["prompt", "expected_answer"],
        default=["prompt", "expected_answer"],
        help="Dataset fields to check for n-gram overlap (default: prompt expected_answer).",
    )
    cont_parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Write the audit report to this file instead of printing it; without --format, "
            "a .json or .csv name picks that format."
        ),
    )
    cont_parser.add_argument(
        "--format", choices=["json", "markdown", "csv"], default=None,
        help="Audit report format. Defaults to Markdown unless --output ends in .json or .csv.",
    )

    card_parser = subparsers.add_parser(
        "dataset-card",
        help="v0.5.0: generate a dataset card (facts computed from the data, author sections left as TODO).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench dataset-card datasets/reasoning/sample.jsonl",
            "openbench dataset-card datasets/reasoning/sample.jsonl --format html --output dataset-card.html",
        ),
    )
    card_parser.add_argument("dataset_path", type=str,
                             help="Dataset file to describe, for example a .jsonl or .csv task file.")
    card_parser.add_argument(
        "--format",
        choices=["markdown", "json", "html"],
        default=None,
        help="Card format. Default: chosen from the --output extension (.html/.htm, .json), otherwise markdown.",
    )
    card_parser.add_argument("--output", type=str, default=None,
                             help="Write the card to this file instead of stdout (default: stdout).")

    serve_parser = subparsers.add_parser(
        "serve",
        help="v0.5.0: read-only local web dashboard for runs, repeat groups and saved reports.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples("openbench serve --experiments-dir experiments --reports-dir reports", "openbench serve --port 9000"),
    )
    serve_parser.add_argument("--experiments-dir", type=str, default="experiments",
                              help="Directory of runs to read (default: experiments).")
    serve_parser.add_argument("--reports-dir", type=str, default=None, help="Directory of saved .json/.html analysis reports.")
    serve_parser.add_argument("--host", type=str, default="127.0.0.1",
                              help="Address to listen on (default: 127.0.0.1, loopback only).")
    serve_parser.add_argument("--port", type=_port, default=8765,
                              help="Port to listen on (default: 8765; 0 picks a free port).")
    serve_parser.add_argument("--allow-remote", action="store_true", help="Allow listening on a non-loopback address (exposes your results), "
                              "and answer under any name. Without it, only localhost and 127.0.0.1 or ::1 get an answer.")
    serve_parser.add_argument("--open", action="store_true", help="Open the dashboard in your default browser.")
    # v0.5.0: metrics and plugins listings
    met_parser = subparsers.add_parser("metrics", help="v0.5.0: list built-in and plugin metrics.")
    met_sub = met_parser.add_subparsers(dest="metrics_action")
    met_list = met_sub.add_parser("list", help="List registered metrics and where they come from.")
    met_list.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format (default: text)."
    )
    plug_parser = subparsers.add_parser("plugins", help="v0.5.0: list installed OpenBench plugins.")
    plug_sub = plug_parser.add_subparsers(dest="plugins_action")
    plug_list = plug_sub.add_parser("list", help="Discover and list installed plugins (this imports them).")
    plug_list.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format (default: text)."
    )

    # 11. providers (v0.3.0 new: list, check)
    prov_parser = subparsers.add_parser(
        "providers",
        help="List registered model providers or check provider connectivity.",
    )
    prov_subparsers = prov_parser.add_subparsers(dest="providers_action")

    prov_list_p = prov_subparsers.add_parser("list", help="List all registered model provider adapters.")
    prov_list_p.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format (default: text)."
    )

    prov_check_p = prov_subparsers.add_parser("check", help="Check connectivity/availability of a provider.")
    prov_check_p.add_argument("provider_name", type=str, help="Provider name (e.g. ollama, huggingface, mock).")
    prov_check_p.add_argument(
        "--model", type=str, default=None, help="Model identifier to check (default: provider-specific)."
    )
    prov_check_p.add_argument(
        "--endpoint",
        type=str,
        default=None,
        help="Optional provider HTTP endpoint (e.g. http://localhost:11434 for Ollama).",
    )
    prov_check_p.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format (default: text)."
    )

    # 11b. doctor (v0.6.0 new: offline environment checks)
    doctor_parser = subparsers.add_parser(
        "doctor",
        help="v0.6.0: check Python, optional extras, the API key variable, the experiments folder and an optional pricing file offline; print fixes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench doctor",
            "openbench doctor --provider anthropic",
            "openbench doctor --api-key-env MY_PROVIDER_KEY",
            "openbench doctor --format json",
        ),
    )
    doctor_parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="v0.6.0: provider whose default API key variable should be checked. Hosted providers "
        "require a key; --api-key-env overrides the provider default.",
    )
    doctor_parser.add_argument(
        "--api-key-env",
        dest="env_var_name",
        type=str,
        default=None,
        help="v0.6.0: environment variable that should hold the provider API key "
        "(default: provider-specific, or OPENAI_API_KEY without --provider). "
        "Only its presence is reported, never its value. "
        "A missing key fails the check when this option or a hosted --provider is given.",
    )

    doctor_parser.add_argument(
        "--experiments-dir",
        type=str,
        default="experiments",
        help="v0.6.0: directory where experiment runs are stored (default: experiments).",
    )
    doctor_parser.add_argument(
        "--pricing-file",
        type=str,
        default=None,
        help="v0.6.0: validate a JSON pricing file offline; without --model, every entry "
        "in the file is checked.",
    )
    doctor_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="v0.6.0: model entry to validate in --pricing-file (default: every entry).",
    )

    doctor_parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="v0.6.0: output format (default: text).",
    )

    # 12. cache (v0.3.0 new: clear, stats)
    cache_parser = subparsers.add_parser(
        "cache",
        help="Manage or clear the deterministic response cache.",
    )
    cache_subparsers = cache_parser.add_subparsers(dest="cache_action")

    cache_clear_p = cache_subparsers.add_parser("clear", help="Clear all cached responses.")
    cache_clear_p.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Response cache directory (default: .openbench_cache in the current directory).",
    )

    cache_prune_p = cache_subparsers.add_parser(
        "prune",
        help="Remove cached responses matching an age, provider, and/or model filter.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench cache prune --older-than 30 --dry-run",
            "openbench cache prune --model gpt-4o --dry-run",
            "openbench cache prune --provider openai --older-than 30 --cache-dir .openbench_cache",
        ),
    )
    cache_prune_p.add_argument(
        "--older-than",
        type=_positive_int,
        default=None,
        metavar="DAYS",
        help="Remove entries cached more than DAYS days ago (a positive integer).",
    )
    cache_prune_p.add_argument(
        "--provider",
        type=str,
        default=None,
        metavar="NAME",
        help="Remove entries belonging to provider NAME.",
    )
    cache_prune_p.add_argument(
        "--model",
        type=str,
        default=None,
        metavar="NAME",
        help="Remove entries belonging to model NAME.",
    )
    cache_prune_p.add_argument("--dry-run", action="store_true", help="Only report what would be removed.")
    cache_prune_p.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Response cache directory (default: .openbench_cache in the current directory).",
    )

    cache_stats_p = cache_subparsers.add_parser(
        "stats",
        help="Show what is in the cache: entries per provider and model, and how old they are.",
    )
    cache_stats_p.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Response cache directory (default: .openbench_cache in the current directory).",
    )
    cache_stats_p.add_argument("--format", choices=["json", "text"], default="json", help="Output format (default: json).")

    # 13. analyze (v0.4.0 new: paired comparison / repeated-run variability of stored results)
    ana_parser = subparsers.add_parser(
        "analyze",
        help="v0.4.0: statistically compare stored runs, repeat groups or evaluation files "
        "(no provider calls), or analyse one repeat group's variability.",
            formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            'openbench analyze --runs run_<baseline> grp_<challenger> --format markdown --output comparison.md',
            'openbench analyze --runs grp_<id>    # variability of one repeat group',
            'openbench analyze --results eval_a.json eval_b.json --metrics exact_match --equivalence-margin 0.05',
        ),
    )
    ana_src = ana_parser.add_mutually_exclusive_group(required=True)
    ana_src.add_argument("--runs", nargs="+", default=None, help="Run IDs (run_...) or repeat group IDs (grp_...).")
    ana_src.add_argument("--results", nargs="+", default=None, help="Evaluation result JSON files.")
    ana_parser.add_argument(
        "--experiments-dir", type=str, default=None,
        help="Directory holding the stored runs (default: experiments).",
    )
    ana_parser.add_argument(
        "--metrics", nargs="+", default=None,
        help="Metric names to compare (default: all metrics shared by the inputs).",
    )
    ana_parser.add_argument("--baseline", type=str, default=None, help="Arm ID or model name of the baseline.")
    ana_parser.add_argument("--ids-file", type=str, default=None, help="Restrict the analysis to these record IDs.")
    ana_parser.add_argument(
        "--confidence-level", type=float, default=0.95,
        help="Confidence level for bootstrap intervals (default: 0.95).",
    )
    ana_parser.add_argument(
        "--resamples", type=int, default=10_000,
        help="Number of bootstrap resamples (default: 10000).",
    )
    ana_parser.add_argument(
        "--permutations", type=int, default=9_999,
        help="Number of random sign flips to sample for permutation tests (default: 9999).",
    )
    ana_parser.add_argument("--seed", type=int, default=0, help="Statistical analysis seed (default 0).")
    ana_parser.add_argument(
        "--missing-policy", choices=["complete_case", "missing_as_failure"], default="complete_case",
        help="Use items that both arms have an answer for (complete_case, default) or score missing "
        "ones as zero (missing_as_failure). Refused and empty answers count as zero in both.",
    )
    ana_parser.add_argument(
        "--correction", choices=["holm", "bh", "none"], default="holm",
        help="Adjust difference-test p-values with holm for family-wise error, bh for false "
        "discovery rate, or none for no adjustment (default: holm).",
    )
    ana_parser.add_argument(
        "--min-practical-difference", type=float, default=None,
        help="Threshold in metric units for interpreting practical importance (default: "
        "unset).",
    )
    ana_parser.add_argument("--equivalence-margin", type=float, default=None, help="Pre-specified TOST margin (metric units).")
    ana_parser.add_argument(
        "--alpha", type=float, default=0.05,
        help="Significance level for hypothesis tests (default: 0.05).",
    )
    ana_parser.add_argument(
        "--continuous-equivalence",
        choices=["descriptive", "empirical_bernstein"],
        default="descriptive",
        help="v0.5.0: equivalence method for continuous metrics. 'empirical_bernstein' can establish "
        "equivalence (finite-sample guarantee, needs many items); 'descriptive' reports v0.4.0 values only.",
    )
    ana_parser.add_argument(
        "--stratified-bootstrap", action="store_true",
        help="Resample items within each category during bootstrap (default: off).",
    )
    ana_parser.add_argument(
        "--cluster-by", metavar="METADATA_PATH",
        help="Resample and sign-flip whole groups in paired comparisons (e.g. metadata.cluster_id). "
        "Items without an ID each form their own group. Incompatible with --stratified-bootstrap, "
        "--stratum-tests and --equivalence-margin.",
    )
    ana_parser.add_argument(
        "--stratum-tests", action="store_true",
        help="Run tests by category and difficulty instead of only reporting summaries "
        "(default: off).",
    )
    ana_parser.add_argument("--exploratory", action="store_true", help="Descriptive-only comparison of incompatible inputs.")
    ana_parser.add_argument(
        "--exploratory-reason", type=str, default=None,
        help="Explain why incompatible inputs are being compared (required with "
        "--exploratory).",
    )
    ana_parser.add_argument(
        "--output", type=str, default=None,
        help="Write the analysis report to this path (default: stdout).",
    )
    ana_parser.add_argument(
        "--format", choices=["json", "markdown", "csv", "html"], default=None,
        help="Report format. If omitted, infer it from --output (.html, .htm, .md, .markdown, "
        ".csv, or .json). Other extensions and stdout default to JSON.",
    )

    # 14. preferences (v0.4.0 new: create, validate, analyze; mark is in commands/_preferences_mark.py)
    pref_parser = subparsers.add_parser(
        "preferences",
        help="v0.4.0: local blinded pairwise human preference evaluation.",
    )
    pref_sub = pref_parser.add_subparsers(dest="preferences_action")
    pc = pref_sub.add_parser(
        "create",
        help="Create blind A/B tasks (tasks.jsonl) and a separate key file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            'openbench preferences create --runs run_<a> run_<b> --output prefs/',
            'openbench preferences create --results eval_a.json eval_b.json --output prefs/ --csv --show-reference',
        ),
    )
    pc_src = pc.add_mutually_exclusive_group(required=True)
    pc_src.add_argument(
        "--runs", nargs=2, default=None, metavar=("RUN_A", "RUN_B"),
        help="Two run IDs to pair, looked up under --experiments-dir.",
    )
    pc_src.add_argument(
        "--results", nargs=2, default=None, metavar=("EVAL_A", "EVAL_B"),
        help="Two evaluation result files to compare.",
    )
    pc.add_argument(
        "--experiments-dir", type=str, default=None,
        help="Directory holding the runs named by --runs (default: experiments).",
    )
    pc.add_argument(
        "--seed", type=int, default=None,
        help="Seed for the order of the two answers (default: a random one that only the key file holds, or the seed "
        "of the key that --overwrite replaces). Anyone who knows the seed can work out the order.",
    )
    pc.add_argument("--output", required=True, type=str, help="Output directory for tasks.jsonl.")
    pc.add_argument("--key-output", type=str, default=None, help="Key file path (default OUTPUT/tasks.key.json).")
    pc.add_argument("--rubric", type=str, default=None, help="JSON rubric file.")
    pc.add_argument("--show-reference", action="store_true", help="Include reference answers in tasks.")
    pc.add_argument("--csv", action="store_true", help="Also write tasks.csv.")
    pc.add_argument("--overwrite", action="store_true", help="Allow overwriting existing task files.")
    _preferences_mark.register(pref_sub)
    pv = pref_sub.add_parser(
        "validate",
        help="Validate completed annotation files against a task key.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench preferences validate --key prefs/tasks.key.json --annotations prefs/annotations.jsonl",
            "openbench preferences validate --key prefs/tasks.key.json --annotations annotator_a.jsonl annotator_b.jsonl --format json",
        ),
    )
    pv.add_argument(
        "--key", required=True, type=str,
        help="Preference task key for agreement with people.",
    )
    pv.add_argument(
        "--annotations", required=True, nargs="+",
        help="Annotation files to check against the key.",
    )
    pv.add_argument("--annotators", type=str, default=None, help="Optional roster file (one annotator ID per line).")
    pv.add_argument(
        "--format", choices=["text", "json"], default="text",
        help="Output format (default: text).",
    )
    pa = pref_sub.add_parser(
        "analyze",
        help="Analyse validated annotations (win rates, agreement, optional Elo).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_examples(
            "openbench preferences analyze --key prefs/tasks.key.json --annotations prefs/annotations.jsonl",
            "openbench preferences analyze --key prefs/tasks.key.json --annotations prefs/annotations.jsonl --elo --output preference-report.md",
        ),
    )
    pa.add_argument(
        "--key", required=True, nargs="+",
        help="One or more preference task key files; several pairs are analysed together.",
    )
    pa.add_argument(
        "--annotations", required=True, nargs="+",
        help="Validated human annotation files for that key.",
    )
    pa.add_argument(
        "--annotators", type=str, default=None,
        help="Optional roster file (one annotator ID per line).",
    )
    pa.add_argument(
        "--seed", type=int, default=0,
        help="Bootstrap resampling seed (default: 0).",
    )
    pa.add_argument(
        "--confidence-level", type=float, default=0.95,
        help="Confidence interval level between 0.5 and 0.999 (default: 0.95).",
    )
    pa.add_argument(
        "--resamples", type=int, default=10_000,
        help="Number of bootstrap resamples (default: 10000).",
    )
    pa.add_argument("--elo", action="store_true", help="Also report Elo ratings (relative; see limitations).")
    pa.add_argument(
        "--ratings",
        choices=["bradley-terry"],
        default=None,
        help="v0.6.0: include maximum-likelihood Bradley-Terry ratings in JSON, Markdown and HTML "
        "(not CSV). Ties count as half a win.",
    )
    pa.add_argument(
        "--compare-metric",
        type=str,
        default=None,
        help="v0.5.0: report how often this metric picks the same winner as the human majority.",
    )
    pa.add_argument("--experiments-dir", type=str, default=None, help="v0.5.0: where the key's runs are stored.")
    pa.add_argument(
        "--metric-results",
        nargs=2,
        default=None,
        metavar=("EVAL_A", "EVAL_B"),
        help="v0.5.0: evaluation files for models A and B when the key was built from --results.",
    )
    pa.add_argument(
        "--output", type=str, default=None,
        help="Write the report to this file instead of stdout.",
    )
    pa.add_argument(
        "--format", choices=["json", "markdown", "csv", "html"], default=None,
        help="Report format. If omitted, infer it from --output (.md, .markdown, .csv, .json, "
        ".html or .htm). Stdout and filenames without a recognized extension default to JSON. "
        "v0.6.0: HTML writes a self-contained, unblinded report.",
    )

    # v0.6.0: commands with a file of their own in openbench/commands/
    commands.register_all(subparsers)
    group_commands(parser, subparsers)

    return parser


#: Default key variable *names* that ``doctor`` checks, per provider. They are written out as
#: literals so that ``doctor`` only ever handles and prints a variable name, which keeps static
#: analysis from treating the printed check as a secret. ``tests/test_doctor.py`` keeps them in
#: step with ``_default_api_key_env``.
_DOCTOR_DEFAULT_VARIABLE_NAMES: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    **{name: "OPENAI_API_KEY" for name in _OPENAI_COMPATIBLE_NAMES},
}
_DOCTOR_FALLBACK_VARIABLE_NAME = "OPENAI_API_KEY"


def _default_api_key_env(provider: str) -> str | None:
    """Return the default environment variable for a hosted provider."""
    key = provider.strip().lower()
    if key == "anthropic":
        return DEFAULT_ANTHROPIC_API_KEY_ENV
    if key == "gemini":
        return DEFAULT_GEMINI_API_KEY_ENV
    if key in _OPENAI_COMPATIBLE_NAMES:
        return DEFAULT_API_KEY_ENV
    return None


def _instantiate_provider_from_args_or_profile(
    provider_name: str,
    model_name: str,
    model_version: str,
    endpoint: str | None,
    gen_cfg: GenerationConfig,
    timeout_seconds: float,
    extra_prov_cfg: dict[str, Any],
):
    key = provider_name.strip().lower()
    if key == "ollama":
        return create_provider(
            "ollama",
            model_name=model_name,
            model_version=model_version,
            endpoint=endpoint or extra_prov_cfg.get("endpoint", DEFAULT_OLLAMA_ENDPOINT),
            generation_config=gen_cfg,
            timeout_seconds=timeout_seconds,
            allow_remote_http=bool(extra_prov_cfg.get("allow_remote_http", False)),
        )
    default_key_env = _default_api_key_env(key)
    if default_key_env is not None:
        api_key_env = extra_prov_cfg.get("api_key_env", default_key_env)
        if api_key_env == "[REDACTED]":  # stored runs never keep the variable name
            api_key_env = default_key_env
        if key == "anthropic":
            default_endpoint = DEFAULT_ANTHROPIC_ENDPOINT
            adapter = "anthropic"
        elif key == "gemini":
            default_endpoint = DEFAULT_GEMINI_ENDPOINT
            adapter = "gemini"
        else:
            default_endpoint = DEFAULT_OPENAI_COMPATIBLE_ENDPOINT
            adapter = "openai_compatible"
        return create_provider(
            adapter,
            model_name=model_name,
            model_version=model_version,
            endpoint=endpoint or extra_prov_cfg.get("endpoint", default_endpoint),
            api_key_env=api_key_env,
            system_prompt=extra_prov_cfg.get("system_prompt"),
            generation_config=gen_cfg,
            timeout_seconds=timeout_seconds,
            allow_remote_http=bool(extra_prov_cfg.get("allow_remote_http", False)),
        )
    if key in {"huggingface", "huggingface_transformers", "hf"}:
        return create_provider(
            "huggingface_transformers",
            model_id=model_name,
            revision=model_version,
            allow_download=bool(extra_prov_cfg.get("allow_download", False)),
            device=str(extra_prov_cfg.get("device", "cpu")),
            max_new_tokens=gen_cfg.max_tokens,
            temperature=gen_cfg.temperature,
            generation_config=gen_cfg,
            timeout_seconds=timeout_seconds,
        )
    if key == "mock":
        return create_provider(
            "mock",
            model_name=model_name,
            model_version=model_version,
            use_expected_answer=bool(extra_prov_cfg.get("use_expected_answer", True)),
            simulated_latency_ms=float(extra_prov_cfg.get("simulated_latency_ms", 2.0)),
            generation_config=gen_cfg,
            timeout_seconds=timeout_seconds,
        )
    return create_provider(
        key,
        model_name=model_name,
        model_version=model_version,
        generation_config=gen_cfg,
        timeout_seconds=timeout_seconds,
    )


def _handle_validate_dataset(dataset_path: str) -> int:
    dataset = DatasetLoader.load(dataset_path)
    summary = dataset.summary()
    categories_str = ", ".join(
        f"{on_one_line(cat)}: {cnt}" for cat, cnt in summary["categories"].items()
    )
    from openbench.taskfolder import describe_task_folder

    lines = describe_task_folder(dataset)
    if lines:  # a folder of text files holds tasks, and its records have no categories of their own
        print(f"Valid: '{dataset.name}' ({len(dataset)} task{'' if len(dataset) == 1 else 's'})")
    else:
        print(f"Dataset valid: '{dataset.name}' ({len(dataset)} records; categories: {categories_str})")
    for line in lines:
        print(line)
    _print_where_refusing_is_right(dataset)
    return 0


def _print_where_refusing_is_right(dataset: Dataset) -> None:
    """Say how many tasks count a refusal as solved. In a file from somebody else, that is easy to miss (v0.6.1)."""
    if count := sum(record.refusal_is_right for record in dataset.records):
        print(f"In {count} of {len(dataset)} tasks, refusing is right: a refusal or a block without words counts as solved.")


def _print_audit_summary(report_dict: dict[str, Any], label: str) -> None:
    summary = report_dict["summary"]
    print(f"Quality audit [{label}]: {summary['errors']} error(s), {summary['warnings']} warning(s), {summary['info']} info")
    for f in report_dict["findings"]:
        ids = ", ".join(f["record_ids"][:5] or f["run_ids"][:5])
        more = "" if len(f["record_ids"]) <= 5 else f" (+{len(f['record_ids']) - 5} more)"
        cls = f" [{f['classification']}]" if f.get("classification") else ""
        print(f"  {f['severity'].upper():7} {f['check_id']:6} {f['message']}{cls} {('(' + ids + more + ')') if ids else ''}".rstrip())


def _handle_dataset_audit(args: argparse.Namespace) -> int:
    """`validate-dataset PATH --quality-checks` (v0.4.0). Read-only."""
    from openbench.quality import DatasetAuditor
    from openbench.reporting_v040 import render_audit
    from openbench.security import validate_safe_output_path

    embedder = None
    if getattr(args, "near_duplicate_method", "lexical") == "semantic":
        from openbench.metrics.semantic_similarity import HuggingFaceEmbeddingProvider

        try:
            embedder = HuggingFaceEmbeddingProvider(model_id=args.embedding_model)
            embedder._load_model()  # fail early, before the audit starts
        except Exception as exc:  # missing optional dependency or model
            print(
                f"Error: semantic near-duplicate detection needs the 'semantic' extra "
                f'(pip install "openbench-ai[semantic]") and a local model: {sanitize_error_message(str(exc))}',
                file=sys.stderr,
            )
            return 2
    report = DatasetAuditor(
        near_duplicate_threshold=args.near_duplicate_threshold, metrics=args.metrics,
        embedding_provider=embedder, semantic_threshold=getattr(args, "semantic_threshold", 0.9),
    ).audit(args.dataset_path)
    payload = report.to_dict()
    try:
        dataset = DatasetLoader.load(args.dataset_path)
        print(f"Dataset loads: '{dataset.name}' ({len(dataset)} records)")
    except OpenBenchError as exc:
        print(f"Dataset does not load: {exc}", file=sys.stderr)
    _print_audit_summary(payload, args.dataset_path)
    if args.output:
        output_format = args.format or _format_from_output_extension(
            args.output, ("json", "markdown", "csv", "html"), default="json",
        )
        out = validate_safe_output_path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_text(out, render_audit(payload, output_format))
        print(f"Audit report ({output_format}) written to: {out}")
    return report.exit_code


_NO_PRICES = "The cost isn't known, because no prices were given (--pricing-file)."
_NO_LIMIT = f"{_NO_PRICES} So no cost limit can hold."


def _may_start(notice: RunNotice, *, yes: bool, priced: bool, no_price: str = _NO_PRICES) -> bool:
    """Say on standard error who gets what. ``False`` when someone doesn't want a profile's key to go there."""
    if notice.may_cost and not priced:
        print(no_price, file=sys.stderr, flush=True)
    for line in notice.lines() if notice.leaves_this_computer else notice.stored:
        print(line, file=sys.stderr, flush=True)
    # A script goes on, because profiles like this worked in one before.
    return keys_may_go(notice.keys_to_confirm, "profile", yes=yes, scripts_too=False)


def _handle_evaluate(args: argparse.Namespace) -> int:
    from openbench import judge_limit

    profile = None
    output_formats = ["json", "markdown"]

    if args.config:
        profile = ProfileLoader.load_file(args.config)
        output_formats = list(profile.output_formats)

    dataset_path = args.dataset or (profile.dataset_path if profile else None)
    if not dataset_path:
        print(
            "Error: Either --dataset or a --config profile specifying dataset.path is required.",
            file=sys.stderr,
        )
        return 2

    if profile is not None:
        config = profile.to_evaluation_config(override_metrics=args.metrics)
        if args.category:
            config.categories = list(args.category)
        if args.difficulty:
            config.difficulties = list(args.difficulty)
        if getattr(args, "ids_file", None):
            config.ids_file = args.ids_file
    else:
        metric_names = list(args.metrics) if args.metrics else list(DEFAULT_METRIC_NAMES)
        config = EvaluationConfig(
            metric_names=metric_names,
            categories=list(args.category) if args.category else None,
            difficulties=list(args.difficulty) if args.difficulty else None,
            ids_file=getattr(args, "ids_file", None),
        )

    if getattr(args, "save_item_metadata", False):
        config.save_item_metadata = True
    dataset = DatasetLoader.load(dataset_path)
    try:
        config = _with_judge_arguments(
            args, config, dataset, metrics_named=bool(args.metrics) or (profile is not None and profile.names_metrics)
        )
        if args.pricing_file is not None and not judge_metrics(config.metric_names):
            raise JudgeOptionError("--pricing-file gives the judge's prices here, and no selected metric uses a judge.")
        if args.max_cost is not None and not judge_metrics(config.metric_names):
            raise JudgeOptionError("--max-cost limits what a judge can cost, and no selected metric uses one.")
        judge_limit.check_max_cost(args.max_cost)
    except (JudgeOptionError, judge_limit.JudgeLimitError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    response_sets = ResponseLoader.load_all(args.responses)
    notice = judges_of(
        config, from_profile=args.judge_endpoint is None and args.judge_api_key_env is None,
        tasks=str(dataset_path), answers=str(args.responses),
    )
    evaluator = Evaluator(config=config)
    guard = None
    if judge_metrics(config.metric_names):
        plans = judge_limit.plans_for(evaluator, dataset, response_sets)
        most, without_price = judge_limit.most_of(plans), [plan.judge for plan in plans if plan.pricing is None]
        try:
            guard = judge_limit.guard_for(most, args.max_cost, without_price=without_price)
        except judge_limit.JudgeLimitError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        said = judge_limit.said_before(guard, most, given=args.max_cost is not None, without_price=without_price)
        if said is not None:
            amounts = " and ".join(f"{format_cost_amount(round(amount, 6))} {currency}" for currency, amount in most.items())
            print(f"The judge can cost up to {amounts} at your prices. {said}", file=sys.stderr, flush=True)
    if not _may_start(notice, yes=args.yes, priced=has_judge_prices(config), no_price=_NO_LIMIT):
        return 2
    if guard is not None:
        evaluator = Evaluator(config=config, spend_guard=guard)
    results = evaluator.evaluate_multiple(dataset, response_sets)
    for line in judge_limit.said_after(guard):
        print(line, file=sys.stderr)
    exit_code = 1 if guard is not None and guard.stopped else 0

    if getattr(args, "confidence_intervals", False):
        from openbench.evalstats import compute_evaluation_statistics

        for res in results:
            res.statistics = compute_evaluation_statistics(
                res,
                confidence_level=args.confidence_level,
                resamples=args.resamples,
                analysis_seed=args.seed,
            )

    for res in results:
        for warning_msg in res.warnings:
            print(f"Warning [{res.model_name}]: {warning_msg}", file=sys.stderr)

    out_path = Path(args.output)
    suffix = out_path.suffix.lower()
    file_suffixes = {".json", ".md", ".markdown", ".csv"}
    is_single_file = suffix in file_suffixes and len(results) == 1

    history_store: ResultHistoryStore | None = None
    if args.history_file:
        history_store = ResultHistoryStore(args.history_file)
    elif profile and profile.record_history:
        base_hist_dir = out_path.parent if is_single_file else out_path
        history_store = ResultHistoryStore(base_hist_dir / "history.jsonl")

    if is_single_file:
        res = results[0]
        if suffix == ".json":
            ReportGenerator.save_json(res, out_path)
            md_companion = out_path.with_suffix(".md")
            ReportGenerator.save_markdown(res, md_companion)
            if history_store:
                history_store.record(res, report_path=out_path)
            print(f"Saved evaluation reports: {out_path}, {md_companion}")
        elif suffix in {".md", ".markdown"}:
            ReportGenerator.save_markdown(res, out_path)
            json_companion = out_path.with_suffix(".json")
            ReportGenerator.save_json(res, json_companion)
            if history_store:
                history_store.record(res, report_path=json_companion)
            print(f"Saved evaluation reports: {out_path}, {json_companion}")
        else:
            ReportGenerator.save_csv(res, out_path)
            json_companion = out_path.with_suffix(".json")
            ReportGenerator.save_json(res, json_companion)
            if history_store:
                history_store.record(res, report_path=json_companion)
            print(f"Saved evaluation reports: {out_path}, {json_companion}")
        return exit_code

    out_dir = out_path
    out_dir.mkdir(parents=True, exist_ok=True)
    if suffix:
        reason = (
            f"{out_path.suffix!r} is an unsupported extension"
            if suffix not in file_suffixes
            else "more than one model was evaluated"
        )
        print(
            f"Note: Using --output {out_dir} as a directory because {reason}. "
            "Single-file output requires one model and a .json, .md, .markdown, or .csv extension.",
            file=sys.stderr,
        )

    written_files: list[str] = []
    for res in results:
        slug = _slugify(res.model_name)
        json_file = out_dir / f"{slug}.json"
        md_file = out_dir / f"{slug}.md"
        csv_file = out_dir / f"{slug}.csv"

        if "json" in output_formats:
            ReportGenerator.save_json(res, json_file)
            written_files.append(str(json_file))
        if "markdown" in output_formats:
            ReportGenerator.save_markdown(res, md_file)
            written_files.append(str(md_file))
        if "csv" in output_formats:
            ReportGenerator.save_csv(res, csv_file)
            written_files.append(str(csv_file))

        if history_store:
            history_store.record(res, report_path=json_file if "json" in output_formats else None)

    print(
        f"Evaluated {len(results)} model(s) on '{dataset.name}' ({len(results[0].individual_results)} items). "
        f"Reports written to: {', '.join(written_files)}"
    )
    return exit_code


def _handle_compare(results_args: list[list[str]], output_arg: str) -> int:
    flat_paths: list[str] = [p for group in results_args for p in group]
    if len(flat_paths) < 2:
        print(
            "Error: At least two result files must be provided via --results for comparison.",
            file=sys.stderr,
        )
        return 2

    eval_results: list[EvaluationResult] = []
    for path_str in flat_paths:
        target = Path(path_str)
        if not target.exists():
            raise FileNotFoundError(f"Evaluation result file does not exist: {target}")
        raw_text = read_text(target)
        try:
            payload = read_json(raw_text)
        except json.JSONDecodeError as exc:
            raise OpenBenchError(
                f"Malformed JSON in result file {target}: {exc.msg}"
            ) from exc
        if not isinstance(payload, dict):
            raise OpenBenchError(f"{target} holds no evaluation result")
        eval_results.append(EvaluationResult.from_dict(payload))

    comparison = ModelComparator.compare(eval_results)
    out_path = Path(output_arg)
    suffix = out_path.suffix.lower()

    if suffix == ".json":
        ReportGenerator.save_json(comparison, out_path)
        print(f"Comparison JSON report written to: {out_path}")
    elif suffix == ".csv":
        ReportGenerator.save_csv(comparison, out_path)
        print(f"Comparison CSV report written to: {out_path}")
    elif suffix in {".md", ".markdown"}:
        ReportGenerator.save_markdown(comparison, out_path)
        json_companion = out_path.with_suffix(".json")
        ReportGenerator.save_json(comparison, json_companion)
        print(f"Comparison reports written to: {out_path}, {json_companion}")
    else:
        out_path.mkdir(parents=True, exist_ok=True)
        if suffix:
            print(
                f"Note: Using --output {out_path} as a directory because "
                f"{out_path.suffix!r} is an unsupported extension. "
                "Single-file output requires a .json, .md, .markdown, or .csv extension.",
                file=sys.stderr,
            )
        md_file = out_path / "comparison.md"
        json_file = out_path / "comparison.json"
        ReportGenerator.save_markdown(comparison, md_file)
        ReportGenerator.save_json(comparison, json_file)
        print(f"Comparison reports written to: {md_file}, {json_file}")

    return 0


def _handle_list_datasets(args: argparse.Namespace) -> int:
    catalog = DatasetCatalog(args.path)
    entries = catalog.list_datasets(category=args.category, difficulty=args.difficulty)
    if args.format == "json":
        print(json.dumps([e.to_dict() for e in entries], indent=2))
        return 0

    total_records = sum(e.total_records for e in entries)
    print(f"Found {len(entries)} dataset(s) ({total_records} total records):")
    for entry in entries:
        cats = ", ".join(f"{k}:{v}" for k, v in entry.categories.items())
        diffs = ", ".join(f"{k}:{v}" for k, v in entry.difficulties.items())
        print(
            f"  - {entry.name} (v{entry.version}): {entry.total_records} records "
            f"[categories: {cats}] [difficulties: {diffs}] ({entry.relative_path})"
        )
    return 0


def _handle_inspect_dataset(args: argparse.Namespace) -> int:
    info = DatasetCatalog.inspect_dataset(
        args.dataset_path,
        category=args.category,
        difficulty=args.difficulty,
        sample_limit=args.samples,
    )
    if args.format == "json":
        print(json.dumps(info, indent=2))
        return 0

    print(f"Dataset Inspection: {info['name']} (v{info['version']})")
    print(f"  Source Path   : {info['source_path']}")
    print(f"  SHA-256       : {info['checksum']}")
    print(f"  Total Records : {info['total_records']}")
    print(f"  Categories    : {info['categories']}")
    print(f"  Difficulties  : {info['difficulties']}")
    print(f"  Languages     : {info['languages']}")
    if info["sample_records"]:
        print(f"  Sample Records ({len(info['sample_records'])}):")
        for sample in info["sample_records"]:
            print(f"    * [{on_one_line(sample['id'])}] ({on_one_line(sample['category'])}): {sample['prompt']}")
    return 0


def _print_dataset_stats_markdown(stats: dict[str, Any]) -> None:
    from openbench.reporting_v040 import report_doc_markdown

    print(f"# Dataset Statistics: {escape_markdown_cell(stats['name'])} "
          f"(v{escape_markdown_cell(stats['version'])})")
    print()
    print(f"- Files Count: {stats['files_count']}")
    print(f"- Total Records: {stats['total_records']}")
    print(f"- SHA-256 Checksum: {escape_markdown_cell(stats['checksum'])}")
    print()
    for title, singular, key in (("Categories", "Category", "categories"),
                                 ("Difficulties", "Difficulty", "difficulties"),
                                 ("Languages", "Language", "languages")):
        print(f"## {title}")
        print()
        print(f"| {singular} | Records |")
        print("| --- | --- |")
        for name, count in sorted(stats[key].items()):
            print(f"| {escape_markdown_cell(name)} | {count} |")
        print()
    print("## Lengths (characters)")
    print()
    print("| Field | Min | Max | Avg |")
    print("| --- | --- | --- | --- |")
    prompt = stats["prompt_char_length"]
    answer = stats["expected_answer_char_length"]
    print(f"| Prompt | {prompt['min']} | {prompt['max']} | {prompt['avg']} |")
    print(f"| Answer | {answer['min']} | {answer['max']} | {answer['avg']} |")
    print()
    print(report_doc_markdown())


def _handle_dataset_stats(args: argparse.Namespace) -> int:
    stats = DatasetCatalog.compute_stats(
        args.dataset_path,
        category=args.category,
        difficulty=args.difficulty,
    )
    if args.format == "json":
        print(json.dumps(stats, indent=2))
        return 0
    if args.format == "markdown":
        _print_dataset_stats_markdown(stats)
        return 0

    print(f"Dataset Statistics: {stats['name']} (v{stats['version']})")
    print(f"  Files Count      : {stats['files_count']}")
    print(f"  Total Records    : {stats['total_records']}")
    print(f"  SHA-256 Checksum : {stats['checksum']}")
    print(f"  Categories       : {stats['categories']}")
    print(f"  Difficulties     : {stats['difficulties']}")
    print(f"  Languages        : {stats['languages']}")
    print(f"  Prompt Length    : {stats['prompt_char_length']}")
    print(f"  Answer Length    : {stats['expected_answer_char_length']}")
    return 0


def _print_history_export(entries: list[Any], *, output_format: str) -> None:
    metrics = sorted({metric for e in entries for metric in e.result_summary})
    header = ["evaluation_id", "timestamp", "model", "model_version", "dataset", *metrics]
    rows = [
        [e.evaluation_id, e.timestamp, e.model_name, e.model_version, e.dataset_name]
        + [
            f"{e.result_summary[m]:.4f}" if m in e.result_summary else ""
            for m in metrics
        ]
        for e in entries
    ]
    if output_format == "csv":
        from openbench.security import csv_safe

        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow([csv_safe(cell) for cell in header])
        writer.writerows([csv_safe(cell) for cell in row] for row in rows)
        return

    print("| " + " | ".join(escape_markdown_cell(cell) for cell in header) + " |")
    print("| " + " | ".join("---" for _ in header) + " |")
    for row in rows:
        print("| " + " | ".join(escape_markdown_cell(cell) for cell in row) + " |")


_HISTORY_COMPARE_NOTE = (
    "This is a descriptive difference between two recorded results, not a significance test. "
    "Use `openbench analyze` for a paired comparison."
)


def _render_history_compare(baseline: Any, latest: Any, *, output_format: str) -> str:
    from openbench.compare_notes import history_notes
    from openbench.security import redact_sensitive_data

    shared = [m for m in baseline.result_summary if m in latest.result_summary]
    rows = [
        (
            m,
            baseline.result_summary[m],
            latest.result_summary[m],
            round(latest.result_summary[m] - baseline.result_summary[m], 6),
        )
        for m in shared
    ]
    only_baseline = {m: v for m, v in baseline.result_summary.items() if m not in latest.result_summary}
    only_latest = {m: v for m, v in latest.result_summary.items() if m not in baseline.result_summary}
    warnings = redact_sensitive_data(history_notes(baseline, latest))

    if output_format in ("json", "html"):
        payload = {
            "baseline": baseline.to_dict(),
            "latest": latest.to_dict(),
            "metrics": [
                {"metric": m, "baseline": b, "latest": n, "change": c} for m, b, n, c in rows
            ],
            "only_in_baseline": only_baseline,
            "only_in_latest": only_latest,
            "note": _HISTORY_COMPARE_NOTE,
        }
        if warnings:
            payload["warnings"] = warnings
        if output_format == "html":
            from openbench.html_report import render_history_compare_html

            return render_history_compare_html(payload)
        return json.dumps(payload, indent=2) + "\n"

    if output_format == "markdown":
        lines = [
            f"# History comparison: {escape_markdown_cell(baseline.evaluation_id)} to "
            f"{escape_markdown_cell(latest.evaluation_id)}",
            "",
            f"- Baseline: {escape_markdown_cell(baseline.evaluation_id)} "
            f"({escape_markdown_cell(baseline.model_name)}, dataset {escape_markdown_cell(baseline.dataset_name)})",
            f"- Latest: {escape_markdown_cell(latest.evaluation_id)} "
            f"({escape_markdown_cell(latest.model_name)}, dataset {escape_markdown_cell(latest.dataset_name)})",
            "",
            *(line for w in warnings for line in (f"**Warning:** {escape_markdown_cell(w)}", "")),
            "| Metric | Baseline | Latest | Change |",
            "| --- | --- | --- | --- |",
        ]
        for m, b, n, c in rows:
            lines.append(f"| {escape_markdown_cell(m)} | {b:.4f} | {n:.4f} | {c:+.4f} |")
        if only_baseline:
            lines.append("")
            lines.append("Only in the baseline (no change shown): "
                         + ", ".join(f"{escape_markdown_cell(m)} = {v:.4f}" for m, v in only_baseline.items()))
        if only_latest:
            lines.append("")
            lines.append("Only in the latest (no change shown): "
                         + ", ".join(f"{escape_markdown_cell(m)} = {v:.4f}" for m, v in only_latest.items()))
        lines.extend(["", f"_{_HISTORY_COMPARE_NOTE}_"])
        return "\n".join(lines) + "\n"

    lines = [
        f"History comparison: {baseline.evaluation_id} -> {latest.evaluation_id}",
        f"  Baseline : {baseline.evaluation_id} | {baseline.model_name} | dataset={baseline.dataset_name}",
        f"  Latest   : {latest.evaluation_id} | {latest.model_name} | dataset={latest.dataset_name}",
        *(f"  Warning  : {w}" for w in warnings),
    ]
    if rows:
        lines.append("  Metrics  :")
        for m, b, n, c in rows:
            lines.append(f"    {m}: baseline={b:.4f} latest={n:.4f} change={c:+.4f}")
    else:
        lines.append("  Metrics  : none in common")
    if only_baseline:
        lines.append("  Only in baseline: " + ", ".join(f"{m}={v:.4f}" for m, v in only_baseline.items()))
    if only_latest:
        lines.append("  Only in latest  : " + ", ".join(f"{m}={v:.4f}" for m, v in only_latest.items()))
    lines.append(f"  Note: {_HISTORY_COMPARE_NOTE}")
    return "\n".join(lines) + "\n"


def _handle_history(args: argparse.Namespace) -> int:
    if not args.history_action:
        print("Error: Specify a history action ('list', 'show' or 'compare').", file=sys.stderr)
        return 2

    store = ResultHistoryStore(args.store)
    if args.history_action == "list":
        entries = store.list_entries(model_name=args.model, dataset_name=args.dataset)
        if args.format == "json":
            print(json.dumps([e.to_dict() for e in entries], indent=2))
            return 0
        if args.format in ("csv", "markdown"):
            _print_history_export(entries, output_format=args.format)
            return 0
        if not entries:
            print("No historical evaluation runs found.")
            return 0
        print(f"Recorded Evaluation Runs ({len(entries)}):")
        for e in entries:
            scores_str = ", ".join(f"{k}={v:.4f}" for k, v in e.result_summary.items())
            print(
                f"  - {e.evaluation_id} | {e.timestamp} | {e.model_name} (v{e.model_version}) "
                f"| dataset={e.dataset_name} | {scores_str}"
            )
        return 0

    if args.history_action == "show":
        try:
            entry = store.get_entry(args.evaluation_id)
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if args.format == "json":
            print(json.dumps(entry.to_dict(), indent=2))
            return 0
        print(f"Evaluation Run: {entry.evaluation_id}")
        print(f"  Timestamp     : {entry.timestamp}")
        print(f"  Model         : {entry.model_name} (v{entry.model_version})")
        print(f"  Dataset       : {entry.dataset_name} (v{entry.dataset_version})")
        print(f"  Checksum      : {entry.dataset_checksum}")
        print(f"  Evaluated     : {entry.evaluated_items} / {entry.total_items} (missing: {entry.missing_responses_count})")
        print(f"  Scores        : {entry.result_summary}")
        if entry.report_path:
            print(f"  Report Path   : {entry.report_path}")
        return 0

    if args.history_action == "compare":
        try:
            baseline = store.get_entry(args.baseline_id)
            latest = store.get_entry(args.latest_id)
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        output_format = args.format or _format_from_output_extension(
            args.output, ("text", "json", "markdown", "html"), default="text",
        )
        report = _render_history_compare(baseline, latest, output_format=output_format)
        _write_or_print(report, args.output, f"History comparison ({output_format})")
        return 0

    return 2


def _handle_export(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input result file does not exist: {in_path}")

    raw_text = read_text(in_path)
    try:
        payload = read_json(raw_text)
    except json.JSONDecodeError as exc:
        raise OpenBenchError(f"Malformed JSON in {in_path}: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise OpenBenchError(f"{in_path} holds no evaluation or comparison result")

    out_path = Path(args.output)
    if "models" in payload and "highest_by_metric" in payload:
        from openbench.comparison import MetricLeader, ModelComparisonEntry

        entries = [
            ModelComparisonEntry(
                model_name=m["model_name"],
                model_version=m["model_version"],
                dataset_name=m.get("dataset_name", "unknown"),
                total_dataset_items=int(m.get("total_dataset_items", 0)),
                evaluated_items=int(m.get("evaluated_items", 0)),
                missing_responses_count=int(m.get("missing_responses_count", 0)),
                exact_match_score=m.get("exact_match"),
                accuracy_score=m.get("accuracy"),
                keyword_coverage_score=m.get("keyword_coverage"),
                metric_scores=dict(m.get("metric_scores", {})),
                weighted_score=m.get("weighted_score"),
                checklist_points=m.get("checklist_points"),
            )
            for m in payload["models"]
        ]
        leaders = {
            k: MetricLeader(
                metric_name=v["metric_name"],
                highest_score=float(v["highest_score"]),
                leading_models=list(v["leading_models"]),
                runner_up_score=v.get("runner_up_score"),
                score_margin=float(v.get("score_margin", 0.0)),
            )
            for k, v in payload.get("highest_by_metric", {}).items()
        }
        target_obj: EvaluationResult | ComparisonResult = ComparisonResult(
            comparison_timestamp=str(payload.get("comparison_timestamp", "")),
            dataset_name=str(payload.get("dataset_name", "unknown")),
            total_dataset_items=int(payload.get("total_dataset_items", 0)),
            models=entries,
            metrics_compared=list(payload.get("metrics_compared", [])),
            highest_by_metric=leaders,
            warnings=list(payload.get("warnings", [])),
            methodology_note=str(payload.get("methodology_note", "")),
            weights_used=payload.get("weights_used"),
        )
    else:
        target_obj = EvaluationResult.from_dict(payload)

    if args.format == "csv":
        ReportGenerator.save_csv(target_obj, out_path, mode=args.mode)
    elif args.format == "markdown":
        ReportGenerator.save_markdown(target_obj, out_path)
    else:
        ReportGenerator.save_json(target_obj, out_path)

    print(f"Exported {args.format.upper()} report to: {out_path}")
    return 0


def _build_run_eval_config(
    profile: Any,
    metrics: list[str] | None,
) -> EvaluationConfig:
    if profile is not None:
        return profile.to_evaluation_config(override_metrics=metrics)
    return EvaluationConfig(metric_names=list(metrics) if metrics else list(DEFAULT_METRIC_NAMES))


def _select_run_items(
    dataset: Dataset, eval_cfg: EvaluationConfig, *, limit: int | None = None
) -> tuple[Dataset, EvaluationConfig]:
    """Return the items a run sends, and the evaluation config to run exactly those items with.

    The configured filters come first, then the limit. The dry run, the cost ceiling and a
    limited real run all select their items here.
    """
    # The stand-in metric keeps the selected metrics (and a judge provider) from being created here.
    evaluator = Evaluator(config=eval_cfg, metrics=[create_metric("accuracy")])
    selected = evaluator._apply_configured_filters(dataset)
    if limit is None:
        return selected, eval_cfg
    selected = selected.head(limit)
    _, id_filter, _ = evaluator._resolve_id_filter(dataset)
    if id_filter is not None:
        # The run checks its ID list against the items it is given, so a listed ID past the limit
        # would look unknown. IDs that really are unknown stay, to be reported as usual.
        kept_ids = [record.id for record in selected]
        eval_cfg = replace(
            eval_cfg, ids_file=None, selected_ids=kept_ids + id_filter["unknown_filter_ids"]
        )
    return selected, eval_cfg


def _with_judge_arguments(
    args: argparse.Namespace, config: EvaluationConfig, dataset: Dataset, *, metrics_named: bool,
    models_timeout: float | None = None,
) -> EvaluationConfig:
    """Apply the judge options of `run` and `evaluate`, and choose the metrics if nobody named any.

    ``models_timeout`` is how long `run` waits for the model. Without it, ``--timeout`` is the judge's.
    """
    by_default = False
    if not metrics_named:
        items, _ = _select_run_items(dataset, config)
        if len(items) and all(record.checklist for record in items):
            config = replace(config, metric_names=list(CHECKLIST_METRICS))
            by_default = True
    config = with_judge(
        config,
        model=args.judge_model,
        endpoint=args.judge_endpoint,
        api_key_env=args.judge_api_key_env,
        pass_mark=args.pass_mark,
        max_tokens=args.judge_max_tokens,
        pricing_file=args.pricing_file,
    )
    if models_timeout is not None:
        config = with_judge_pace(config, pace_with_the_models(models_timeout), keep_own=True)
    else:
        config = with_judge_timeout(config, args.timeout)
    require_judge_model(config, chosen_by_default=by_default)
    for note in judge_key_notes(config):
        print(f"Note: {note}", file=sys.stderr)
    return config


def _estimate_model_cost(
    dataset: Any,
    *,
    pricing: PricingConfig,
    repeat_count: int,
    max_tokens: int,
    provider_name: str,
    prov_cfg: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """The most the model's own requests can cost, and how its prompt tokens were counted."""
    total_requests = len(dataset) * repeat_count
    prompt_tokens = (
        sum(ceiling_tokens(record.prompt) for record in dataset) * repeat_count
    )
    # A system prompt is sent with every request (openai_compatible / anthropic / gemini).
    system_text = (
        prov_cfg.get("system_prompt")
        if str(provider_name).strip().lower() in _SYSTEM_PROMPT_PROVIDERS
        else None
    )
    prompt_note = "prompt tokens estimated locally"
    if system_text:
        prompt_tokens += ceiling_tokens(str(system_text)) * total_requests
        prompt_note += ", system prompt included"
    return pricing.estimate_cost(prompt_tokens, total_requests * max_tokens), prompt_note


def _plan_run_judges(
    config: EvaluationConfig, dataset: Dataset, *, max_tokens: int, repeat_count: int, dry_run: bool
) -> list[JudgeCallPlan]:
    """Check that the metrics can score the items, and return the judge calls the run would make.

    A dry run doesn't create an ``llm_judge`` without prices, because it only counts its calls. So
    it still works before that judge is set up, and says what is missing.
    """
    plans = []
    if dry_run:
        for name in judge_metrics(config.metric_names):
            options = judge_options(config, name)
            if name.strip().lower() in CHECKLIST_METRICS or any(
                options.get(price) is not None for price in ("prompt_cost_per_1k_tokens", "completion_cost_per_1k_tokens")
            ):
                continue
            items, _ = _select_run_items(dataset, config)
            label = (
                f"{options.get('provider', 'openai_compatible')}/{options['model']}"
                if options.get("model")
                else "metric_options.llm_judge.model is not set; a real run requires it"
            )
            plans.append(JudgeCallPlan(name.strip().lower(), label, len(items) * repeat_count, 0, 0, None))
            config = replace(config, metric_names=[other for other in config.metric_names if other != name])
        if not config.metric_names:
            return plans
    evaluator = Evaluator(config=config)
    evaluator.check_dataset(dataset)
    items, _ = _select_run_items(dataset, config)
    return plans + judge_plans(
        evaluator.metrics, items.records, max_response_tokens=max_tokens, repetitions=repeat_count
    )


def _read_system_prompt_file(path: str) -> str:
    """Return the text of a system prompt file without its last line break, for `run` and `pick`."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigurationError(f"system prompt file not found: {path}") from None
    except UnicodeDecodeError:
        raise ConfigurationError(f"system prompt file is not valid UTF-8: {path}") from None
    except OSError as exc:
        raise ConfigurationError(f"cannot read system prompt file {path}: {exc}") from exc
    text = text[:-2] if text.endswith("\r\n") else text.removesuffix("\n")
    if not text.strip():
        raise ConfigurationError(f"system prompt file is empty: {path}")
    return text


def _handle_run(args: argparse.Namespace) -> int:
    """Execute `openbench run` via ExecutionEngine and ExperimentManager."""
    temperature = getattr(args, "temperature", None)
    max_tokens = getattr(args, "max_tokens", None)
    max_cost = getattr(args, "max_cost", None)
    variant = getattr(args, "variant", None)
    try:
        validate_variant(variant)
    except ConfigurationError as exc:
        print(f"Error: {exc}.", file=sys.stderr)
        return 2
    if temperature is not None and (not math.isfinite(temperature) or temperature < 0):
        print("Error: --temperature must be a finite number >= 0.", file=sys.stderr)
        return 2
    if max_tokens is not None and max_tokens < 1:
        print("Error: --max-tokens must be >= 1.", file=sys.stderr)
        return 2
    if max_cost is not None and (not math.isfinite(max_cost) or max_cost < 0):
        print("Error: --max-cost must be a finite number of 0 or more.", file=sys.stderr)
        return 2

    prompt_cost = getattr(args, "prompt_cost_per_1k", None)
    completion_cost = getattr(args, "completion_cost_per_1k", None)
    currency = getattr(args, "currency", None)
    cli_pricing: PricingConfig | None = None
    if (prompt_cost is None) != (completion_cost is None):
        print(
            "Error: Specify both --prompt-cost-per-1k and --completion-cost-per-1k together.",
            file=sys.stderr,
        )
        return 2
    if prompt_cost is not None and completion_cost is not None:
        if not math.isfinite(prompt_cost) or not math.isfinite(completion_cost):
            print("Error: Token pricing rates must be finite numbers >= 0.", file=sys.stderr)
            return 2
        curr = (currency if currency is not None else "USD").strip()
        if not curr:
            print("Error: --currency must be a non-empty string.", file=sys.stderr)
            return 2
        try:
            cli_pricing = PricingConfig(
                prompt_cost_per_1k_tokens=prompt_cost,
                completion_cost_per_1k_tokens=completion_cost,
                currency=curr,
                source="cli_flags",
            )
        except ConfigurationError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    elif currency is not None:
        print(
            "Error: --currency requires both --prompt-cost-per-1k and --completion-cost-per-1k.",
            file=sys.stderr,
        )
        return 2

    profile = ProfileLoader.load_file(args.config) if args.config else None

    dataset_path = args.dataset or (profile.dataset_path if profile else None)
    if not dataset_path:
        print(
            "Error: Specify --dataset or provide a --config profile with dataset.path.",
            file=sys.stderr,
        )
        return 2

    prov_cfg = dict(profile.provider_config) if profile else {}
    if getattr(args, "api_key_env", None):
        prov_cfg["api_key_env"] = args.api_key_env
    provider_name = args.provider or prov_cfg.get("name")
    if not provider_name:
        print(
            "Error: Specify --provider (e.g. ollama, huggingface, mock) or set provider.name in --config.",
            file=sys.stderr,
        )
        return 2

    reasoning_effort = getattr(args, "reasoning_effort", None)
    if reasoning_effort is not None:
        takes_it = takes_reasoning_effort(str(provider_name))
        if not takes_it and str(provider_name).strip().lower() in PROVIDER_REGISTRY:
            print(f"Error: --reasoning-effort: {no_reasoning_effort_message(str(provider_name))}.", file=sys.stderr)
            return 2
        try:
            check_reasoning_effort_endpoint(args.endpoint or prov_cfg.get("endpoint"))
        except ConfigurationError as exc:
            print(f"Error: --reasoning-effort: {exc}.", file=sys.stderr)
            return 2

    system_prompt = getattr(args, "system_prompt", None)
    system_prompt_file = getattr(args, "system_prompt_file", None)
    if system_prompt is not None and system_prompt_file is not None:
        print(
            "Error: --system-prompt and --system-prompt-file cannot be used together.",
            file=sys.stderr,
        )
        return 2
    if system_prompt is not None:
        if str(provider_name).strip().lower() not in _SYSTEM_PROMPT_PROVIDERS:
            print(
                "Error: --system-prompt is only supported for the openai_compatible, anthropic, and gemini providers.",
                file=sys.stderr,
            )
            return 2
        prov_cfg["system_prompt"] = system_prompt
    if system_prompt_file is not None:
        if str(provider_name).strip().lower() not in _SYSTEM_PROMPT_PROVIDERS:
            print(
                "Error: --system-prompt-file is only supported for the openai_compatible, anthropic, and gemini providers.",
                file=sys.stderr,
            )
            return 2
        try:
            prov_cfg["system_prompt"] = _read_system_prompt_file(system_prompt_file)
        except ConfigurationError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    model_name = args.model or prov_cfg.get("model")
    if not model_name:
        print(
            "Error: Specify --model or set provider.model in --config.",
            file=sys.stderr,
        )
        return 2

    model_version = (
        args.model_version
        or prov_cfg.get("model_version")
        or prov_cfg.get("revision")
        or "1.0"
    )
    check_names(provider=str(provider_name), model_name=str(model_name), model_version=str(model_version))

    # v0.6.0: a profile may come from someone else, so its address gets no key that was meant for another one.
    named_address = args.endpoint or prov_cfg.get("endpoint")
    if args.endpoint is None and named_address and takes_key_variable(str(provider_name)):
        given = prov_cfg.get("api_key_env")
        prov_cfg["api_key_env"] = key_variable_for(str(provider_name), named_address, given)
        note = no_key_note(
            f"the model {model_name}", str(provider_name), named_address, given,
            option="--api-key-env, or with provider.api_key_env in the profile",
        )
        if note:
            print(f"Note: {note}", file=sys.stderr)

    # v0.6.0: prices from a JSON file, used only when the two cost flags are absent.
    pricing_file = getattr(args, "pricing_file", None)
    file_pricing: PricingConfig | None = None
    if pricing_file is not None and cli_pricing is None:
        try:
            file_pricing = load_pricing_file(pricing_file, str(model_name))
        except ConfigurationError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    gen_cfg = profile.generation_config if profile else GenerationConfig()
    if temperature is not None:
        gen_cfg = replace(gen_cfg, temperature=temperature)
    if max_tokens is not None:
        gen_cfg = replace(gen_cfg, max_tokens=max_tokens)
    if reasoning_effort is not None:
        # The profile's own value goes, so that the run stores the one that was sent and no other.
        extra = {k: v for k, v in gen_cfg.extra_options.items() if k != "reasoning_effort"}
        gen_cfg = replace(gen_cfg, reasoning_effort=reasoning_effort, extra_options=extra)

    base_exec = profile.execution_config if profile else ExecutionConfig()
    timeout_sec = args.timeout if args.timeout is not None else base_exec.timeout_seconds
    concurrency = args.concurrency if args.concurrency is not None else base_exec.concurrency
    max_attempts = (
        args.max_attempts
        if args.max_attempts is not None
        else base_exec.retry_policy.max_attempts
    )
    use_cache = False if args.no_cache else base_exec.use_cache

    retry_policy = RetryPolicy(
        max_attempts=max_attempts,
        initial_backoff_seconds=base_exec.retry_policy.initial_backoff_seconds,
        backoff_multiplier=base_exec.retry_policy.backoff_multiplier,
        max_backoff_seconds=base_exec.retry_policy.max_backoff_seconds,
        retry_on_timeouts=base_exec.retry_policy.retry_on_timeouts,
    )
    exec_cfg = ExecutionConfig(
        timeout_seconds=timeout_sec,
        concurrency=concurrency,
        retry_policy=retry_policy,
        use_cache=use_cache,
        estimate_missing_tokens=base_exec.estimate_missing_tokens,
        privacy_mode=base_exec.privacy_mode,
        pricing=(
            cli_pricing
            if cli_pricing is not None
            else (file_pricing if file_pricing is not None else base_exec.pricing)
        ),
        max_requests_per_minute=(
            args.max_requests_per_minute
            if getattr(args, "max_requests_per_minute", None) is not None
            else base_exec.max_requests_per_minute
        ),
        max_retry_after_seconds=base_exec.max_retry_after_seconds,
    )

    repeat_count = profile.repeat_count if profile else 1
    if getattr(args, "repetitions", None) is not None:
        if args.repetitions < 1:
            print("Error: --repetitions must be >= 1.", file=sys.stderr)
            return 2
        repeat_count = args.repetitions

    if max_cost is not None and exec_cfg.pricing is None:
        print(
            "Error: --max-cost requires token prices (--prompt-cost-per-1k and "
            "--completion-cost-per-1k, --pricing-file, or performance.pricing).",
            file=sys.stderr,
        )
        return 2

    dry_run = bool(getattr(args, "dry_run", False))
    eval_cfg = _build_run_eval_config(profile, args.metrics)
    if getattr(args, "save_item_metadata", False):
        eval_cfg.save_item_metadata = True
    dataset = DatasetLoader.load(dataset_path)
    try:
        eval_cfg = _with_judge_arguments(
            args, eval_cfg, dataset, metrics_named=bool(args.metrics) or (profile is not None and profile.names_metrics),
            models_timeout=timeout_sec,
        )
    except JudgeOptionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    limit = getattr(args, "limit", None)
    items, limited_cfg = _select_run_items(dataset, eval_cfg, limit=limit)
    if limit is not None:
        dataset, eval_cfg = items, limited_cfg

    find_provider(str(provider_name))
    ceiling = CostCeiling(None)
    if dry_run or exec_cfg.pricing is not None or has_judge_prices(eval_cfg):
        model_cost: dict[str, Any] | None = None
        note = ""
        if exec_cfg.pricing is not None:
            model_cost, note = _estimate_model_cost(
                items,
                pricing=exec_cfg.pricing,
                repeat_count=repeat_count,
                max_tokens=gen_cfg.max_tokens,
                provider_name=str(provider_name),
                prov_cfg=prov_cfg,
            )
        ceiling = CostCeiling(
            model_cost,
            note,
            _plan_run_judges(
                eval_cfg, dataset, max_tokens=gen_cfg.max_tokens, repeat_count=repeat_count, dry_run=dry_run
            ),
        )

    if max_cost is not None:
        for plan in ceiling.not_counted:
            reason = why_not_limited(plan)
            # A profile's llm_judge could always run like this under a limit, so it still can.
            if plan.metric != "llm_judge" or args.judge_model is not None:
                print(
                    f"Error: --max-cost requires token prices for the judge too, in {ceiling.currency}. It can't "
                    f"limit {plan.judge}, because {reason}. Give them in --pricing-file or in its metric_options.",
                    file=sys.stderr,
                )
                return 2
            print(
                f"Note: --max-cost does not limit the judge of {plan.metric} (up to {plan.calls} call(s) "
                f"with {plan.judge}), because {reason}.",
                file=sys.stderr,
            )

    high_side_note = (
        "The prompts are counted on the high side for this language, and newer models often need far "
        "fewer tokens. If you know that yours does, you can raise the limit."
        if max_cost is not None and not ceiling.within(max_cost) and is_counted_high(record.prompt for record in items)
        else ""
    )
    notice = notice_of(
        tasks=str(dataset_path), provider=str(provider_name), model=str(model_name), endpoint=named_address,
        settings=prov_cfg,
        prompt_from=(
            None if str(provider_name).strip().lower() not in _SYSTEM_PROMPT_PROVIDERS
            else f"in {system_prompt_file}" if system_prompt_file is not None
            else "from --system-prompt" if system_prompt is not None else "in the profile"
        ),
        evaluation=eval_cfg,
        answers_from=profile.cache_dir if profile and use_cache and not args.cache_dir else None,
        key_from_profile=args.endpoint is None and not getattr(args, "api_key_env", None),
        judge_from_profile=args.judge_endpoint is None and args.judge_api_key_env is None,
    )
    if dry_run:
        print("Dry run summary:")
        print(f"Provider: {provider_name}")
        print(f"Model: {model_name}")
        if variant:
            print(f"Variant: {variant}")
        effort = reasoning_effort_of(str(provider_name), gen_cfg.to_dict())
        if effort is not None:
            print(f"Reasoning effort: {effort}")
        print(f"Dataset: {dataset_path}")
        print(f"Items: {len(items)}")
        print(f"Repetitions: {repeat_count}")
        print(f"Total requests: {len(items) * repeat_count}")
        for plan in ceiling.judges:
            print(f"Judge calls ({plan.metric}): up to {plan.calls} ({plan.judge})")
        for line in ceiling.lines():
            print(line)
        if max_cost is not None:
            verdict = (
                "within limit (would pass)" if ceiling.within(max_cost) else "exceeds limit (would fail)"
            )
            print(
                f"Max cost check: {format_cost_amount(ceiling.total)} {ceiling.currency} "
                f"vs --max-cost {format_cost_amount(max_cost)} {ceiling.currency}: "
                f"{verdict}"
            )
            if high_side_note:
                print(high_side_note)
        for line in notice.lines():
            print(line)
        if notice.keys_to_confirm:
            print(
                "At a terminal, a real run asks first, because the profile sends a key to an address that isn't the "
                f"provider's own: {'; '.join(notice.keys_to_confirm)}."
            )
        print("No model requests were made. Cached answers are not looked up, so the real number can be lower.")
        return 0

    if max_cost is not None and not ceiling.within(max_cost):
        print(
            f"Error: estimated cost ceiling {format_cost_amount(ceiling.total)} {ceiling.currency} "
            f"exceeds --max-cost {format_cost_amount(max_cost)} {ceiling.currency} "
            f"({ceiling.basis()}).",
            file=sys.stderr,
        )
        if high_side_note:
            print(high_side_note, file=sys.stderr)
        return 2
    # On standard error and before the first request, so nothing is spent or sent before it was shown.
    for line in ceiling.lines():
        print(line, file=sys.stderr, flush=True)
    if not _may_start(notice, yes=args.yes, priced=exec_cfg.pricing is not None):
        return 2

    if max_cost is not None:
        exec_cfg = replace(exec_cfg, max_cost=max_cost)

    provider = _instantiate_provider_from_args_or_profile(
        provider_name=str(provider_name),
        model_name=str(model_name),
        model_version=str(model_version),
        endpoint=args.endpoint,
        gen_cfg=gen_cfg,
        timeout_seconds=timeout_sec,
        extra_prov_cfg=prov_cfg,
    )

    cache_dir = args.cache_dir or (profile.cache_dir if profile else None)
    cache = ResponseCache(cache_dir=cache_dir, enabled=use_cache)

    exp_dir = args.experiments_dir or (profile.experiments_dir if profile else None)
    manager = ExperimentManager(experiments_root=exp_dir)

    base_seed = args.seed if getattr(args, "seed", None) is not None else gen_cfg.seed
    unmarked: list[bool] = []

    def _report(rec) -> None:
        group_note = (
            f" [group {rec.repeat_group_id} repetition {rec.repetition_index + 1}/{repeat_count}]"
            if rec.repeat_group_id
            else ""
        )
        print(
            f"Run '{rec.run_id}' [{rec.status}]{group_note}: {rec.completed_items}/{rec.total_items} completed "
            f"(provider={rec.model_provider}, model={rec.model_label}, scores={scores_text(rec)}) -> {rec.run_dir}"
        )
        _print_first_error(rec)
        _print_answer_notes(manager, rec)
        unmarked.append(_print_unmarked(manager, rec))

    guard = SpendGuard(max_cost, exec_cfg.pricing.currency) if exec_cfg.pricing is not None else None
    with finish_on_ctrl_c() as stop:
        group = manager.execute_repeated(
            dataset=dataset,
            provider=provider,
            repetitions=repeat_count,
            generation_base_seed=base_seed,
            evaluation_config=eval_cfg,
            execution_config=exec_cfg,
            cache=cache,
            experiment_id=getattr(args, "experiment_id", None),
            parent_experiment_id=getattr(args, "parent_experiment_id", None),
            on_repetition=_report,
            spend_guard=guard,
            variant=variant,
        )
    run_records = group.records
    eval_results = group.evaluations
    if group.repeat_group_id:
        print(
            f"Repeat group '{group.repeat_group_id}': {group.completed_repetitions}/{group.planned_repetitions} "
            f"repetitions completed; index: {group.index_path}"
        )
    seed_status = run_records[0].lineage.get("seed_status")
    if seed_status and seed_status != "not_supplied":
        print(f"Generation seed status: {seed_status} (a seed does not guarantee deterministic output)")

    if len(eval_results) > 1:  # a cost limit can stop the run after the first repetition
        variance_summary = BenchmarkAnalytics.analyze_repeated_runs(eval_results)
        var_file = Path(run_records[-1].run_dir) / "repeated_runs_analysis.json"
        write_text(var_file, json.dumps(variance_summary, indent=2) + "\n")
        print(f"Repeated-run variance analysis (n={len(eval_results)}) saved to: {var_file}")

    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        last_eval = eval_results[-1]
        slug = _slugify(last_eval.model_name)
        ReportGenerator.save_json(last_eval, out_dir / f"{slug}.json")
        ReportGenerator.save_markdown(last_eval, out_dir / f"{slug}.md")

    if guard is not None and not guard.stopped:
        judges = [plan.judge for plan in ceiling.judges if plan.calls and not guard.covers(plan.pricing)]
        print(guard.cost_line(without=list(dict.fromkeys(f"the judge {judge}" for judge in judges))), file=sys.stderr)
    judge_key = args.judge_api_key_env or next(
        (o["api_key_env"] for o in (eval_cfg.metric_options or {}).values() if o.get("api_key_env")), None
    )
    again = _resume_options(
        key=prov_cfg.get("api_key_env"), judge_key=judge_key, cache_dir=cache_dir if use_cache else None, experiments_dir=exp_dir,
    )
    if stop.requested and _print_interrupted(run_records, repeat_count, group.repeat_group_id, again):
        return EXIT_CODE
    _print_cost_limit(run_records, group.performance_reports, group.repeat_group_id, again)
    if any(unmarked):
        _print_ask_judge_again(
            manager, group.repeat_group_id or run_records[-1].run_id, group.performance_reports, judge_key, exp_dir,
            rest=len(run_records) < repeat_count,
        )
        return 1
    return 0 if all(r.status == "completed" for r in run_records) else 1


def _options_of_resume(args: argparse.Namespace) -> list[str]:
    return _resume_options(
        key=args.key_env_name, judge_key=args.judge_api_key_env, timeout=args.timeout, cache_dir=args.cache_dir,
        experiments_dir=args.experiments_dir,
    )


def _pace_of_resume(args: argparse.Namespace, provider: Any) -> dict[str, Any] | None:
    """Give the model the time of ``--timeout``, and return the same for the judge."""
    if args.timeout is None:
        return None
    provider.timeout_seconds = float(args.timeout)
    return {"timeout_seconds": float(args.timeout)}


def _print_answer_notes(manager: ExperimentManager, record: Any) -> None:
    """Say on standard error how many answers of a run have no text, or reached the limit of output tokens."""
    from openbench.evaluator import EMPTY_COUNTS, cut_off_note, empty_note, number_notes

    with suppress(OpenBenchError):
        items = manager.load_evaluation(record.run_id).individual_results
        for note in (
            empty_note(items, called=EMPTY_COUNTS), cut_off_note(items, (record.generation_configuration or {}).get("max_tokens")),
            *number_notes(items),
        ):
            if note:
                print(f"  {note}", file=sys.stderr)


def _print_first_error(record: Any) -> None:
    """Say on standard error why answers of a run are missing."""
    if not record.failed_items:
        return
    from openbench.experiments import first_run_error

    reason = first_run_error(record)
    if reason:
        print(f"  {record.failed_items} item(s) failed. First error: {reason}", file=sys.stderr)


def _print_unmarked(manager: ExperimentManager, record: Any) -> bool:
    """Say on standard error how many answers have no mark, and why. ``False`` if a mark isn't missing.

    After Ctrl+C the message about the stop says it, and what is missing isn't a fault.
    """
    missing = answers_without_marks(scored_answers(record))
    if missing is None or stop_requested():
        return False
    limit = manager.load_performance(record.run_id).get("cost_limit")
    if isinstance(limit, dict) and limit.get("stopped"):
        why = ": the cost limit stopped the judge."
    elif missing.first_error:
        why = f". First error: {missing.first_error}"
    else:
        why = ": the judge gave no clear result."
    print(f"  {missing.left_out} answered but not scored{why}", file=sys.stderr)
    return True


def _print_ask_judge_again(
    manager: ExperimentManager, run_or_group_id: str, reports: Sequence[Any], judge_key: str | None, experiments_dir: str | None,
    *, rest: bool = False, timeout: float | None = None,
) -> None:
    """``rest``: the judge failed before the last repetition, so the whole group has to go on.

    ``timeout`` is one that was given on resume. The run doesn't store it.
    """
    if reports and (reports[-1].cost_limit or {}).get("stopped"):
        return  # _print_cost_limit said how to go on
    from openbench.commands._missing_marks import other_marks_lines
    from openbench.missing_marks import asking_again_can_help

    if not rest and not asking_again_can_help(manager, run_or_group_id):
        print("\n".join(other_marks_lines([run_or_group_id], experiments_dir)), file=sys.stderr)
        return
    command = ["openbench", "runs", "resume", run_or_group_id, *([] if rest else ["--missing-marks"])]
    command += ["--judge-api-key-env", str(judge_key)] if judge_key else []
    command += ["--timeout", f"{timeout:g}"] if timeout is not None else []
    command += ["--experiments-dir", str(experiments_dir)] if experiments_dir else []
    what = "To go on once the judge works" if rest else "To ask the judge for the missing marks"
    print(f"{what}: {command_line(command)}", file=sys.stderr)


def _resume_options(
    *, key: str | None, judge_key: str | None, cache_dir: str | Path | None, experiments_dir: str | Path | None,
    timeout: float | None = None,
) -> list[str]:
    """What ``runs resume`` has to be told again, because a run doesn't store it (v0.6.1)."""
    return [
        word for option, value in (
            ("--api-key-env", key), ("--judge-api-key-env", judge_key),
            ("--timeout", None if timeout is None else f"{timeout:g}"),
            ("--cache-dir", cache_dir), ("--experiments-dir", experiments_dir),
        ) if value for word in (option, str(value))
    ]


def _print_interrupted(records: Sequence[Any], repetitions: int, group_id: str | None, options: Sequence[str]) -> bool:
    """After Ctrl+C, say on standard error what is stored and how to go on. ``False`` if nothing is missing."""
    if len(records) == repetitions and all(record.status == "completed" for record in records):
        return False
    identifier = group_id or records[-1].run_id
    answered = sum(record.completed_items for record in records)
    asked = records[0].total_items * repetitions
    marks = ", but not all of them are marked" if answered == asked else ""
    print(f"Stopped. {answered} of {asked} answers are stored in {identifier}{marks}.", file=sys.stderr)
    print(
        ("To go on without paying for them again: " if answered else "To go on: ")
        + command_line(["openbench", "runs", "resume", identifier, *options]), file=sys.stderr,
    )
    return True


def _print_cost_limit(records: Sequence[Any], reports: Sequence[Any], group_id: str | None, options: Sequence[str]) -> None:
    """Say on standard error that the cost limit stopped a run, what was used and how to go on."""
    if not reports or not (reports[-1].cost_limit or {}).get("stopped"):
        return
    spend = reports[-1].cost_limit
    used, limit, assumed = (format_cost_amount(round(spend[key], 6)) for key in ("used_in_all", "limit", "counted_at_most"))
    print(f"Stopped by --max-cost: {spend['stopped']}.", file=sys.stderr)
    line = f"  Used: {used} of {limit} {spend['currency']}."
    if spend["counted_at_most"]:
        line += (
            f" Of that, {assumed} is counted at the most it can be, for failed attempts and answers without token counts."
        )
    print(line, file=sys.stderr)
    kept = f"  {records[-1].completed_items} of {records[-1].total_items} answers are kept."
    if PAST_MAX_TOKENS in spend["stopped"]:
        advice = (
            "A higher limit won't help, because every new answer can be too long again. Start a new run with a "
            "higher max_tokens for this model, or without --max-cost."
        )
    else:
        command = command_line(["openbench", "runs", "resume", group_id or records[-1].run_id, "--max-cost", "LIMIT", *options])
        advice = f"To go on: {command}, with a limit that includes what was used."
    print(f"{kept} {advice}", file=sys.stderr)


def _truncate(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(width - 1, 1)] + "…"


_RUNS_COMPACT_HEADER = ("RUN ID", "STATUS", "MODEL", "ITEMS", "SCORE", "GROUP")
_RUNS_WIDE_FIELDS = ("RUN ID", "STATUS", "ORIGIN", "MODEL", "DATASET", "ITEMS")


def _run_list_row(run: Any, *, wide: bool = False) -> tuple[str, ...]:
    model = f"{run.model_provider}:{run.model_name}"
    items = f"{run.completed_items}/{run.total_items}"
    planned = planned_tasks(run)
    if planned:
        items += f" of {planned}"
    group = f"{run.repeat_group_id}#{run.repetition_index}" if run.repeat_group_id else "-"
    if wide:
        if run.is_mock_provider:
            model += " [MOCK]"
        return (
            run.run_id, str(run.status), str(run.execution_origin), model,
            str(run.dataset_identifier), items, scores_text(run), group,
        )

    if run.is_mock_provider:
        model += " [mock]"
    score = "-"
    if run.aggregate_scores:
        first = min(run.aggregate_scores)
        value = run.aggregate_scores[first]
        value = f"{value:.3f}" if isinstance(value, (int, float)) else value
        counts = scored_answers(run)
        if first in counts:
            value = counts[first].text(value)
        score = f"{first}={value}"
    return run.run_id, str(run.status), model, items, score, group


def _compact_runs_table(runs: list[Any]) -> list[str]:
    """Aligned table for `openbench runs list` that fits in about 120 columns (v0.5.0)."""
    header = (_RUNS_COMPACT_HEADER[0], "DATE", *_RUNS_COMPACT_HEADER[1:])
    rows = []
    for run in runs:
        run_id, status, model, items, score, group = _run_list_row(run)
        name, sign, count = score.partition(" (")  # how many answers a score rests on is never cut off
        rows.append(
            (run_id, run_time(run)[:10], status, _truncate(model, 34), items, _truncate(name, 26) + sign + count, group)
        )
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(header)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = ["  " + fmt.format(*header).rstrip()]
    lines.extend("  " + fmt.format(*row).rstrip() for row in rows)
    lines.append("  (SCORE shows the first metric alphabetically; use --wide or --format json for all scores.)")
    if any(planned_tasks(run) for run in runs):
        lines.append("  (ITEMS with \"of N\": from a test with planned early looks, which only asks as many of its N tasks as it needs.)")
    return lines


def _wide_run_export_row(run: Any, metrics: Sequence[str]) -> tuple[str | float, ...]:
    *fields, _, group = _run_list_row(run, wide=True)
    scores = dict(run.aggregate_scores or {})
    for metric, count in scored_answers(run).items():
        if not count.scored:
            scores[metric] = ""  # a number would read as a score of 0
    return (*fields, *(scores.get(metric, "") for metric in metrics), group)


def _print_runs_export(runs: list[Any], *, output_format: str, wide: bool) -> None:
    if wide:
        metrics = sorted({metric for run in runs for metric in (run.aggregate_scores or {})})
        header = (*_RUNS_WIDE_FIELDS, *metrics, "GROUP")
        rows = (_wide_run_export_row(run, metrics) for run in runs)
        if any(run.variant for run in runs):
            header = (*header, "VARIANT")
            rows = ((*_wide_run_export_row(run, metrics), run.variant or "-") for run in runs)
    else:
        header = _RUNS_COMPACT_HEADER
        rows = (_run_list_row(run) for run in runs)

    if output_format == "csv":
        from openbench.security import csv_safe

        quoting = csv.QUOTE_NONNUMERIC if wide else csv.QUOTE_ALL
        writer = csv.writer(sys.stdout, lineterminator="\n", quoting=quoting)
        writer.writerow([csv_safe(cell) for cell in header])
        writer.writerows(tuple("-" if cell == "-" else csv_safe(cell) for cell in row) for row in rows)
        return

    print("| " + " | ".join(escape_markdown_cell(cell) for cell in header) + " |")
    print("| " + " | ".join("---" for _ in header) + " |")
    for row in rows:
        print("| " + " | ".join(escape_markdown_cell(cell) for cell in row) + " |")


def _performance_lines(perf: Any) -> tuple[str, str]:
    """Token and cost text for `runs show` and `runs compare`.

    The text comes from the shared formatter; the cost also says where its prices and tokens
    came from (v0.6.0).
    """
    from openbench.performance import format_cost_origin, format_performance_lines

    tokens, cost = format_performance_lines(perf)
    origin = format_cost_origin(perf)
    if origin and tokens != "unavailable":
        cost += f" ({origin})"
    return tokens, cost


def _latency_line(perf: Any) -> str:
    """Median and 95th-percentile request latency text for `runs show`.

    Reads the values with the same helper as `runs compare`, so both commands agree.
    """
    from openbench.performance import extract_run_latency_and_cost_per_item

    stats = extract_run_latency_and_cost_per_item(perf, 0)
    if stats["median_latency_ms"] is None and stats["p95_latency_ms"] is None:
        return "unavailable"
    return f"median {stats['median_latency_text']}, p95 {stats['p95_latency_text']}"


def _handle_runs(args: argparse.Namespace) -> int:
    """Execute `openbench runs list|show|verify|resume|compare`."""
    if not args.runs_action:
        print("Error: Specify a runs subcommand (list, show, verify, resume, compare, delete).", file=sys.stderr)
        return 2

    manager = ExperimentManager(experiments_root=getattr(args, "experiments_dir", None))

    if args.runs_action == "delete":
        try:
            records = [manager.validate_run_for_deletion(run_id) for run_id in args.run_ids]
            paths = [manager._run_dir(run_id) for run_id in args.run_ids]
            if len({os.path.normcase(str(path.absolute())) for path in paths}) != len(paths):
                raise ValueError("Each run may be specified only once")
        except (KeyError, ValueError, OpenBenchError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print("Runs to delete:")
        for path in paths:
            print(f"  {path.name}")
        if not args.yes:
            if not sys.stdin.isatty():
                print("Error: non-interactive deletion requires --yes.", file=sys.stderr)
                return 1
            try:
                answer = input("Delete these runs? [y/N] ").strip().lower()
            except EOFError:
                answer = ""
            if answer not in {"y", "yes"}:
                print("Deletion cancelled.")
                return 0
        try:
            for run_id in args.run_ids:
                manager.delete_run(run_id)
        except (KeyError, ValueError, OpenBenchError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Deleted {len(records)} run(s).")
        return 0

    if args.runs_action == "resume" and args.max_cost is not None and not (
        math.isfinite(args.max_cost) and args.max_cost >= 0
    ):
        print("Error: --max-cost must be a finite number of 0 or more.", file=sys.stderr)
        return 2
    if args.runs_action == "resume" and args.timeout is not None and not (
        math.isfinite(args.timeout) and args.timeout > 0
    ):
        print("Error: --timeout must be a number of seconds above 0.", file=sys.stderr)
        return 2

    if args.runs_action == "resume" and (args.missing_marks or args.judge_model or args.judge_endpoint or args.pricing_file):
        from openbench.commands._missing_marks import handle

        return handle(args, manager)

    if args.runs_action == "show" and args.item is not None:
        from openbench.commands._run_item import show_item

        return show_item(args, manager)

    from openbench.lineage import is_repeat_group_id

    run_id_arg = getattr(args, "run_id", None)
    if run_id_arg and is_repeat_group_id(run_id_arg) and args.runs_action in {"show", "verify", "resume"}:
        return _handle_group_action(args, manager)

    if args.runs_action == "list":
        runs = manager.list_runs(
            status=args.status, provider=args.provider, model=getattr(args, "model", None),
            repeat_group_id=getattr(args, "group", None), dataset=getattr(args, "dataset", None),
        )
        if args.format == "json":
            print(json.dumps([with_counts(r) for r in runs], indent=2))
            return 0
        wide = getattr(args, "wide", False)
        if args.format in {"csv", "markdown"}:
            _print_runs_export(runs, output_format=args.format, wide=wide)
            return 0
        if not runs:
            print("No experiment runs found.")
            return 0
        print(f"Experiment Runs ({len(runs)}):")
        if wide:
            for r in runs:
                run_id, status, origin, model, dataset, items, scores, group = _run_list_row(r, wide=True)
                group_tag = f" | group={group}" if r.repeat_group_id else ""
                if r.variant:
                    group_tag += f" | variant={r.variant}"
                print(
                    f"  - {run_id} | {status} | origin={origin} | "
                    f"{model} | dataset={dataset} ({items}) | scores={scores} | date={run_time(r)}{group_tag}"
                )
            return 0
        for line in _compact_runs_table(runs):
            print(line)
        return 0

    if args.runs_action == "show":
        try:
            details = manager.inspect_run(args.run_id)
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        record = manager.load_run_record(args.run_id)
        if args.format == "json":
            print(json.dumps({**details, "experiment": with_counts(record)}, indent=2))
            return 0
        exp = details["experiment"]
        integ = details["integrity"]
        print(f"Experiment Run: {exp['run_id']} ({exp['status']})")
        print(f"  Date          : {run_time(record)}")
        print(f"  Origin        : {exp['execution_origin']}")
        print(f"  Provider      : {exp['model_provider']} (is_mock={exp['is_mock_provider']})")
        print(f"  Model         : {exp['model_name']} (v{exp['model_version']})")
        variant = manager.run_variant(args.run_id)
        if variant:
            print(f"  Variant       : {variant}")
        effort = reasoning_effort_of(exp["model_provider"], exp["generation_configuration"])
        if effort is not None:
            print(f"  Effort        : {effort} (reasoning_effort)")
        print(f"  Dataset       : {exp['dataset_identifier']} (checksum={exp['dataset_checksum']})")
        print(f"  Items         : {exp['completed_items']} / {exp['total_items']} completed ({exp['failed_items']} failed)")
        looks = (exp.get("lineage") or {}).get("looks")
        if looks:
            for title, sentence in zip(("Early looks   :", " " * 15), run_notes(looks, exp["total_items"]), strict=True):
                print(f"  {title} {sentence}")
        tokens_line, cost_line = _performance_lines(details.get("performance"))
        print(f"  Tokens        : {tokens_line}")
        print(f"  Est. cost     : {cost_line}")
        spend = (details.get("performance") or {}).get("cost_limit")
        if isinstance(spend, dict):
            stopped = " (stopped the run)" if spend.get("stopped") else ""
            used = format_cost_amount(round(float(spend.get("used_in_all") or 0.0), 6))
            print(f"  Cost limit    : {used} of {format_cost_amount(spend.get('limit'))} {spend.get('currency')} used{stopped}")
        print(f"  Latency       : {_latency_line(details.get('performance'))}")
        print(f"  Scores        : {scores_text(record)}")
        with suppress(OpenBenchError):
            for note in right_refusals_note(manager.load_evaluation(record.run_id).individual_results):
                print(f"  Refusals      : {note}")
        print(f"  Integrity     : {'VALID' if integ['valid'] else 'INVALID'}")
        print(f"  Run Directory : {exp['run_dir']}")
        return 0

    if args.runs_action == "verify":
        try:
            check = manager.verify_run(args.run_id)
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if getattr(args, "quality_checks", False):
            return _verify_with_audit(args, manager, check.to_dict(), check.valid)
        if getattr(args, "audit_output", None):
            print(
                "Note: --audit-output only applies with --quality-checks; no audit was written.",
                file=sys.stderr,
            )
        if args.format == "json":
            print(json.dumps(check.to_dict(), indent=2))
            return 0 if check.valid else 1
        status_label = "VALID" if check.valid else "INVALID"
        print(
            f"Run Integrity Verification [{check.run_id}]: {status_label} "
            f"(origin={check.execution_origin}, schema={check.schema_version})"
        )
        if check.missing_artifacts:
            print(f"  Missing Artifacts      : {check.missing_artifacts}")
        if check.changed_artifacts:
            print(f"  Changed Artifacts      : {check.changed_artifacts}")
        if check.inconsistent_metadata:
            print(f"  Inconsistent Metadata  : {check.inconsistent_metadata}")
        for w in check.warnings:
            print(f"  Note: {w}")
        return 0 if check.valid else 1

    if args.runs_action == "resume":
        try:
            info = manager.inspect_run(args.run_id)["experiment"]
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        try:
            provider = _provider_from_stored_run(info, getattr(args, "key_env_name", None))
        except _ResumeKeyVariableError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        pace = _pace_of_resume(args, provider)
        cache = ResponseCache(cache_dir=args.cache_dir, enabled=_stored_use_cache(info))
        if not _may_resume([manager.load_run_record(args.run_id)], provider, args):
            return 2
        _print_judge_key_notes(info, args)
        try:
            with finish_on_ctrl_c() as stop:
                rec, _, perf = manager.resume_run(
                    args.run_id, provider=provider, cache=cache, judge_api_key_env=args.judge_api_key_env,
                    max_cost=args.max_cost, judge_pace=pace, on_plan=_print_resume_plan,
                )
        except (JudgeKeyVariableError, JudgeNotLimitedError, ResumeSettingsError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        print(
            f"Resumed run '{rec.run_id}' -> status={rec.status} "
            f"({rec.completed_items}/{rec.total_items} completed, scores={scores_text(rec)})"
        )
        _print_first_error(rec)
        _print_answer_notes(manager, rec)
        unmarked = _print_unmarked(manager, rec)
        again = _options_of_resume(args)
        if stop.requested and _print_interrupted([rec], 1, None, again):
            return EXIT_CODE
        _print_cost_limit([rec], [perf], None, again)
        if unmarked:
            _print_ask_judge_again(
                manager, rec.run_id, [perf], args.judge_api_key_env, args.experiments_dir, timeout=args.timeout
            )
            return 1
        return 0 if rec.status == "completed" else 1

    if args.runs_action == "compare":
        if len(args.run_ids) < 2:
            print("Error: Provide at least two RUN_IDs to compare.", file=sys.stderr)
            return 2
        try:
            comparison = manager.compare_runs(args.run_ids)
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        report_format = args.format
        if report_format == "text" and args.output:
            report_format = _format_from_output_extension(
                args.output, ("markdown", "json", "csv", "html"),
            )

        from openbench.performance import (
            extract_run_latency_and_cost_per_item,
            price_source_columns,
        )

        run_perf_rows: list[tuple[str, str, str, dict[str, Any]]] = []
        for rid, model in zip(args.run_ids, comparison.models, strict=True):
            perf_data = manager.load_performance(rid)
            tokens_line, cost_line = _performance_lines(perf_data)
            stats = extract_run_latency_and_cost_per_item(perf_data, model.evaluated_items)
            stats.update(price_source_columns(perf_data))
            stats["variant"] = manager.run_variant(rid)
            run_perf_rows.append((rid, tokens_line, cost_line, stats))

        if report_format == "html":
            from openbench.html_report import render_run_comparison_html

            usage = [
                (
                    rid,
                    tokens_line,
                    cost_line,
                    stats["cost_per_item_text"],
                    stats["median_latency_text"],
                    stats["p95_latency_text"],
                )
                for rid, tokens_line, cost_line, stats in run_perf_rows
            ]
            report = render_run_comparison_html(comparison, usage)
            _write_or_print(report, args.output, "Run comparison (html)")
            return 0

        if report_format == "json":
            payload = json.loads(ReportGenerator.to_json(comparison))
            for (rid, _, _, stats), entry in zip(run_perf_rows, payload["models"], strict=True):
                entry["run_id"] = rid
                if stats["variant"]:
                    entry["variant"] = stats["variant"]
                entry["median_latency_ms"] = stats["median_latency_ms"]
                entry["p95_latency_ms"] = stats["p95_latency_ms"]
                entry["cost_per_item"] = stats["cost_per_item"]
                if stats["currency"]:
                    entry["cost_per_item_currency"] = stats["currency"]
                entry["price_source"] = stats["price_source"]
                entry["price_source_file"] = stats["price_source_file"]
            json_report = json.dumps(payload, indent=2, sort_keys=False) + "\n"
            if args.output:
                out_p = Path(args.output)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                write_text(out_p, json_report)
                print(f"Saved run comparison report to: {out_p}")
            else:
                print(json_report, end="")
            return 0

        if report_format == "csv":
            import csv as _csv
            import io as _io

            from openbench.compare_notes import unfair_notes
            from openbench.security import csv_safe

            base_csv = ReportGenerator.to_csv(comparison)
            reader = _csv.reader(_io.StringIO(base_csv))
            rows_in = list(reader)
            # The note of an unfair comparison stays the last column, so the others keep their places.
            notes = [[row.pop()] if unfair_notes(comparison.warnings) else [] for row in rows_in]
            buf = _io.StringIO()
            writer = _csv.writer(buf)
            if rows_in:
                writer.writerow([
                    *rows_in[0],
                    "cost_per_item",
                    "cost_per_item_currency",
                    "median_latency_ms",
                    "p95_latency_ms",
                    "price_source",
                    "price_source_file",
                    *notes[0],
                ])
                for base_row, note, (_, _, _, stats) in zip(rows_in[1:], notes[1:], run_perf_rows, strict=True):
                    extra = [
                        csv_safe(stats["cost_per_item_csv"]),
                        csv_safe(stats["cost_per_item_currency_csv"]),
                        csv_safe(stats["median_latency_csv"]),
                        csv_safe(stats["p95_latency_csv"]),
                        csv_safe(stats["price_source"] or "n/a"),
                        csv_safe(stats["price_source_file"] or "n/a"),
                    ]
                    writer.writerow([*base_row, *extra, *note])
            csv_report = buf.getvalue()
            if args.output:
                out_p = Path(args.output)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                write_text(out_p, csv_report, newline="")
                print(f"Saved run comparison report to: {out_p}")
            else:
                sys.stdout.write(csv_report.replace("\r\n", "\n"))
            return 0

        perf_section_lines = ["## Tokens and estimated cost", ""]
        for (rid, tokens_line, cost_line, stats), entry in zip(run_perf_rows, comparison.models, strict=True):
            named = f" ({escape_markdown_cell(entry.model_name)})" if stats["variant"] else ""
            perf_section_lines.append(
                f"- `{rid}`{named}: Tokens: {tokens_line} | Estimated cost: {cost_line}"
                f" | Cost/item: {stats['cost_per_item_text']}"
                f" | Median latency: {stats['median_latency_text']}"
                f" | p95 latency: {stats['p95_latency_text']}"
            )
        md_report = ReportGenerator.comparison_to_markdown(comparison) + "\n" + "\n".join(perf_section_lines) + "\n"
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            write_text(out_p, md_report)
            print(f"Saved run comparison report to: {out_p}")
        else:
            print(md_report, end="")
        return 0

    return 2


def _generation_config_from_stored(gen: dict[str, Any]) -> GenerationConfig:
    """Rebuild a GenerationConfig from a stored (redacted) generation configuration."""
    gen = asked_settings(gen)  # what the model didn't take is left out again before the first request
    stops = gen.get("stop_sequences")
    seed = gen.get("seed")
    effort = gen.get("reasoning_effort")
    options = gen.get("extra_options")
    return GenerationConfig(
        temperature=float(gen.get("temperature", 0.0)),
        max_tokens=int(gen.get("max_tokens", 256)),
        top_p=float(gen.get("top_p", 1.0)),
        seed=int(seed) if isinstance(seed, int) and not isinstance(seed, bool) else None,
        stop_sequences=[str(x) for x in stops] if isinstance(stops, list) else [],
        stream=bool(gen.get("stream", False)),
        # A secret in them is stored as "[REDACTED]"; the manager refuses to continue with that.
        extra_options=dict(options) if isinstance(options, dict) else {},
        reasoning_effort=str(effort) if effort is not None else None,
    )


class _ResumeKeyVariableError(ConfigurationError):
    """`runs resume` cannot tell which environment variable holds the run's API key."""


def _resume_key_variable(info: dict[str, Any], key_env_name: str | None) -> str | None:
    """Return the key variable name to use when resuming a stored run, or None to keep the default.

    A run does not store the name of its key variable. For a remote endpoint, falling back to
    the default variable could send that key to a different provider, so the name must be given.
    """
    if key_env_name is not None:
        key_env_name = key_env_name.strip()
        if not key_env_name:
            raise _ResumeKeyVariableError("--api-key-env must name an environment variable.")
    provider_key = str(info.get("model_provider", "")).strip().lower()
    default_var = _default_api_key_env(provider_key)
    if default_var is None:
        return None
    if key_env_name is not None:
        return key_env_name
    endpoint = (info.get("generation_configuration") or {}).get("endpoint")
    if key_variable_for(provider_key, endpoint) is not None:
        return None
    host = urlparse(str(endpoint)).hostname
    raise _ResumeKeyVariableError(
        f"this run used the remote endpoint host '{host}', and the name of its API key variable "
        "is not stored with a run. Pass --api-key-env NAME (for example --api-key-env "
        f"{default_var} if that is the variable you used) so the right key is sent. "
        "If the server needs no key, any name that isn't set will do."
    )


def _provider_from_stored_run(info: dict[str, Any], key_env_name: str | None = None):
    gen = dict(info.get("generation_configuration") or {})
    variable = _resume_key_variable(info, key_env_name)
    if variable is not None:
        gen["api_key_env"] = variable
    return _instantiate_provider_from_args_or_profile(
        provider_name=info["model_provider"],
        model_name=info["model_name"],
        model_version=info["model_version"],
        endpoint=gen.get("endpoint"),
        gen_cfg=_generation_config_from_stored(gen),
        timeout_seconds=float((info.get("execution_configuration") or {}).get("timeout_seconds", 30.0)),
        extra_prov_cfg=gen,
    )


def _may_resume(records: Sequence[Any], provider: Any, args: argparse.Namespace, *, missing: bool = False) -> bool:
    """Say who gets the tasks of a stored run, and ask first if it may be from somebody else (v0.6.1).

    ``provider`` is the model as it will be asked. ``None`` when only the judge is. ``missing`` says that whole
    repetitions of a group are still to be asked. They follow its first run. In a folder from somebody else, each
    run of a group can name another file and another judge, so each is looked at.
    """
    from openbench.experiments import evaluation_config_from_record, sends_nothing, tasks_since
    from openbench.own_runs import started_here

    for record in records:
        # A group goes on by the IDs of its runs, so the ID has to lead to the folder that is looked at here.
        # Not by comparing names: run_ab and run_AB are two folders on one computer and the same on another.
        folder = Path(record.run_dir)
        try:
            same = (folder.parent / validate_run_id(record.run_id)).samefile(folder)
        except (OSError, ConfigurationError):
            same = False
        if not same:
            print(f"Error: the folder {folder.name} says that it is run '{record.run_id}'. Nothing was sent.", file=sys.stderr)
            return False
    first = records[0]  # the whole group asks the model of its first run, whatever the others name
    if provider is not None:
        records = [record for number, record in enumerate(records) if not sends_nothing(record) or missing and number == 0]
    own = all(started_here(record.run_dir) for record in (*records, *([first] if records else ())))
    notices: dict[RunNotice, None] = {}
    changed: dict[str, None] = {}
    unknown: dict[str, None] = {}
    files: dict[str, None] = {}
    try:
        for record in records:
            evaluation = evaluation_config_from_record(record, judge_api_key_env=args.judge_api_key_env)
            notices[judges_of(evaluation, from_profile=False, tasks=record.dataset_path, answers=args.run_id) if provider is None
                    else notice_of(
                tasks=record.dataset_path, provider=first.model_provider, model=first.model_name,
                endpoint=first.generation_configuration.get("endpoint"),
                settings={key: getattr(provider, name, None) for key, name in (("system_prompt", "system_prompt"), ("api_key_env", "_api_key_env"))},
                prompt_from="of the run", evaluation=evaluation, answers_from=None, key_from_profile=False, judge_from_profile=False,
            )] = None
            others, not_known = tasks_since(record)
            changed.update(dict.fromkeys(others))
            unknown.update(dict.fromkeys(not_known))
            files.update(dict.fromkeys([record.dataset_path] if others or not_known else []))
    except (OpenBenchError, OSError) as exc:
        if own:
            return True  # the command needs all of this too, so it stops with its own message before it sends anything
        print(f"Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return False
    leaves = any(notice.leaves_this_computer for notice in notices)
    for notice in notices if leaves else ():
        print("\n".join(notice.lines()), file=sys.stderr, flush=True)
    unsure = None
    if changed:
        unsure = (
            f"{len(changed)} of the tasks in {' and '.join(files)} {'is' if len(changed) == 1 else 'are'} not what the run "
            f"began with: {', '.join(list(changed)[:5])}{', ...' if len(changed) > 5 else ''}. Old and new would stand side by side in it."
        )
    elif unknown:
        unsure = f"The tasks in {' and '.join(files)} can't be checked, because the run doesn't say what it began with."
    if own or not leaves:
        if changed:
            print(f"Note: {unsure} A new run keeps them apart.", file=sys.stderr, flush=True)
        return True
    return run_may_go_on(unsure, yes=args.yes)


def _print_judge_key_notes(info: dict[str, Any], args: argparse.Namespace) -> None:
    """Say before a resumed run which of its judges get no API key, unless one was named now."""
    stored = info.get("metric_configuration") or {}
    options = {k: v for k, v in (stored.get("metric_options") or {}).items() if isinstance(v, dict)}
    if args.judge_api_key_env is None:
        config = EvaluationConfig(metric_names=list(stored.get("metric_names") or []), metric_options=options)
        for note in judge_key_notes(config):
            print(f"Note: {note}", file=sys.stderr)


def _print_resume_plan(plan: ResumePlan) -> None:
    """Say what is left to ask and to pay, on standard error and before the first request."""
    for line in plan.lines():
        print(line, file=sys.stderr, flush=True)


def _stored_use_cache(info: dict[str, Any]) -> bool:
    """v0.4.0 runs honour their recorded cache setting on resume; v0.3.x runs keep using the cache."""
    lineage = info.get("lineage") or {}
    if lineage.get("looks"):
        return False  # a test with early looks takes no answers from elsewhere
    if lineage and not lineage.get("legacy_run"):
        return bool((info.get("execution_configuration") or {}).get("use_cache", True))
    return True


def _handle_group_action(args: argparse.Namespace, manager: ExperimentManager) -> int:
    """`runs show|verify|resume grp_...` (v0.4.0 repeat groups)."""
    group_id = args.run_id
    if args.runs_action == "show":
        try:
            group = manager.load_group(group_id)
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        payload = {
            "index": group["index"],
            "members": [with_counts(m) for m in group["members"]],
        }
        if args.format == "json":
            print(json.dumps(payload, indent=2))
            return 0
        idx = group["index"]
        print(f"Repeat Group: {group_id} ({idx['status']})")
        print(f"  Repetitions   : {idx['completed_repetitions']} completed / {idx['planned_repetitions']} planned")
        if group["members"]:
            print(f"  Date          : {run_time(group['members'][0])}")
        print(f"  Experiment ID : {idx.get('experiment_id')}")
        if group["members"] and group["members"][0].variant:
            print(f"  Variant       : {group['members'][0].variant}")
        print(f"  Base seed     : {idx.get('generation_base_seed')}")
        looks = group["members"][0].lineage.get("looks") if group["members"] else None
        if looks:
            asked = max(member.total_items for member in group["members"])
            for title, sentence in zip(("Early looks   :", " " * 15), run_notes(looks, asked), strict=True):
                print(f"  {title} {sentence}")
        for m in group["members"]:
            print(
                f"  - #{m.repetition_index} {m.run_id} [{m.status}] seed={m.lineage.get('repetition_seed')} "
                f"seed_status={m.lineage.get('seed_status')} scores={scores_text(m)}"
            )
        if idx.get("missing_repetition_indices"):
            print(f"  Missing repetitions: {idx['missing_repetition_indices']}")
        for w in idx.get("rebuild_warnings", []):
            print(f"  Warning: {w}")
        return 0
    if args.runs_action == "verify":
        result = manager.verify_group(group_id)
        if getattr(args, "quality_checks", False):
            return _verify_with_audit(args, manager, result, result["valid"], group=True)
        if getattr(args, "audit_output", None):
            print(
                "Note: --audit-output only applies with --quality-checks; no audit was written.",
                file=sys.stderr,
            )
        if args.format == "json":
            print(json.dumps(result, indent=2))
            return 0 if result["valid"] else 1
        print(
            f"Repeat Group Verification [{group_id}]: {'VALID' if result['valid'] else 'INVALID'} "
            f"({result['member_count']} member(s), {result['planned_repetitions']} planned)"
        )
        for problem in result["problems"]:
            print(f"  Problem: {problem}")
        for w in result["warnings"]:
            print(f"  Note: {w}")
        return 0 if result["valid"] else 1
    # resume
    try:
        group = manager.load_group(group_id)
    except KeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not group["members"]:
        print(f"Error: repeat group '{group_id}' has no member runs to resume from.", file=sys.stderr)
        return 1
    info = group["members"][0].to_dict()
    try:
        provider = _provider_from_stored_run(info, getattr(args, "key_env_name", None))
    except _ResumeKeyVariableError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    pace = _pace_of_resume(args, provider)
    cache = ResponseCache(cache_dir=args.cache_dir, enabled=_stored_use_cache(info))
    if not _may_resume(group["members"], provider, args, missing=bool(group["index"].get("missing_repetition_indices"))):
        return 2
    _print_judge_key_notes(info, args)
    try:
        with finish_on_ctrl_c() as stop:
            result = manager.resume_group(
                group_id, provider=provider, cache=cache, judge_api_key_env=args.judge_api_key_env,
                max_cost=args.max_cost, judge_pace=pace, on_plan=_print_resume_plan,
            )
    except (JudgeKeyVariableError, JudgeNotLimitedError, ResumeSettingsError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    unmarked = []
    for rec in result.records:
        print(f"  - #{rec.repetition_index} {rec.run_id} [{rec.status}] scores={scores_text(rec)}")
        _print_first_error(rec)
        _print_answer_notes(manager, rec)
        unmarked.append(_print_unmarked(manager, rec))
    print(
        f"Resumed repeat group '{group_id}': {result.completed_repetitions}/{result.planned_repetitions} "
        "repetitions completed"
    )
    again = _options_of_resume(args)
    if stop.requested and _print_interrupted(result.records, result.planned_repetitions, group_id, again):
        return EXIT_CODE
    _print_cost_limit(result.records, result.performance_reports, group_id, again)
    if any(unmarked):
        _print_ask_judge_again(
            manager, group_id, result.performance_reports, args.judge_api_key_env, args.experiments_dir,
            rest=len(result.records) < result.planned_repetitions, timeout=args.timeout,
        )
        return 1
    return 0 if result.is_complete else 1


def _verify_with_audit(args: argparse.Namespace, manager: ExperimentManager, check: dict[str, Any], valid: bool, group: bool = False) -> int:
    """`runs verify ... --quality-checks` (v0.4.0): integrity plus EQ audit; read-only."""
    from openbench.quality import ExperimentAuditor
    from openbench.reporting_v040 import render_audit
    from openbench.security import validate_safe_output_path

    auditor = ExperimentAuditor(manager)
    report = auditor.audit_group(args.run_id) if group else auditor.audit_run(args.run_id)
    payload = report.to_dict()
    if args.format == "json":
        print(json.dumps({"integrity": check, "quality_audit": payload}, indent=2))
    else:
        print(f"Integrity [{args.run_id}]: {'VALID' if valid else 'INVALID'}")
        if group:
            for note in check["warnings"]:
                print(f"  Note: {note}")
        _print_audit_summary(payload, args.run_id)
    if args.audit_output:
        audit_format = _format_from_output_extension(
            args.audit_output, ("json", "markdown", "csv", "html"), default="json",
        )
        out = validate_safe_output_path(args.audit_output)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_text(out, render_audit(payload, audit_format))
        stream = sys.stderr if args.format == "json" else sys.stdout
        print(f"Audit report ({audit_format}) written to: {out}", file=stream)
    return 0 if valid and report.exit_code == 0 else 1


def _handle_analyze(args: argparse.Namespace) -> int:
    """`openbench analyze` (v0.4.0): paired comparison or repeated-run variability; no provider calls."""
    from openbench.dataset import load_ids_file
    from openbench.gaps import joined_warnings
    from openbench.paired import ComparisonArm, ComparisonPolicy, PairedComparisonEngine
    from openbench.reporting_v040 import render_analysis
    from openbench.security import redact_sensitive_data, validate_safe_output_path
    from openbench.stats import decompose_variability

    if args.exploratory_reason and not args.exploratory:
        print("Error: --exploratory-reason requires --exploratory.", file=sys.stderr)
        return 2
    if args.exploratory and not (args.exploratory_reason and args.exploratory_reason.strip()):
        print("Error: --exploratory requires a non-empty --exploratory-reason.", file=sys.stderr)
        return 2

    arms = []
    if args.runs:
        manager = ExperimentManager(experiments_root=args.experiments_dir)
        for identifier in args.runs:
            try:
                arms.append(ComparisonArm.from_experiments(manager, identifier))
            except KeyError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
    else:
        for path in args.results:
            arms.append(ComparisonArm.from_evaluation_file(path))
        labels = [a.arm_id for a in arms]
        if len(set(labels)) != len(labels):
            for i, arm in enumerate(arms):
                arm.arm_id = f"{arm.arm_id}#{i + 1}"

    selected = None
    if args.ids_file:
        selected = tuple(load_ids_file(args.ids_file).selected_ids)

    if len(arms) == 1:
        arm = arms[0]
        if args.cluster_by is not None:
            print("Error: --cluster-by requires at least two arms for a paired comparison.", file=sys.stderr)
            return 2
        if arm.repetitions < 2:
            print(
                "Error: analyze needs at least two arms to compare, or one repeat group "
                "(grp_...) for a variability analysis.",
                file=sys.stderr,
            )
            return 2
        payload = decompose_variability(
            arm.evaluations,
            args.metrics,
            analysis_seed=args.seed,
            confidence_level=args.confidence_level,
            resamples=args.resamples,
            arm_label=arm.arm_id,
        )
        payload["arm"] = arm.summary()
        payload["provider_calls"] = 0
    else:
        from openbench.cost_difference import EXPLORATORY, GROUPED, cost_differences

        policy = ComparisonPolicy(
            missing_policy=args.missing_policy,
            correction=args.correction,
            confidence_level=args.confidence_level,
            resamples=args.resamples,
            permutations=args.permutations,
            analysis_seed=args.seed,
            alpha=args.alpha,
            min_practical_difference=args.min_practical_difference,
            equivalence_margin=args.equivalence_margin,
            stratified_bootstrap=args.stratified_bootstrap,
            stratum_tests=args.stratum_tests,
            exploratory=args.exploratory,
            exploratory_reason=args.exploratory_reason,
            baseline=args.baseline,
            selected_ids=selected,
            continuous_equivalence=getattr(args, "continuous_equivalence", "descriptive"),
            cluster_by=args.cluster_by,
        )
        result = PairedComparisonEngine().compare(arms, args.metrics, policy)
        payload = result.to_dict()
        if args.runs:
            # Display only: keep performance out of the statistical inputs and analysis ID.
            for summary in payload["arms"]:
                records = (manager.load_performance(run_id) for run_id in summary["run_ids"])
                summary.update(summarize_arm_performance(records))
            payload["cost_differences"] = cost_differences(
                arms, manager, [(pair["baseline"], pair["challenger"]) for pair in payload["pairs"]],
                selected=selected, confidence_level=args.confidence_level, resamples=args.resamples,
                analysis_seed=args.seed,
                no_range_because=EXPLORATORY if args.exploratory else GROUPED if args.cluster_by else None,
            )
        payload["variability"] = {
            arm.arm_id: decompose_variability(
                arm.evaluations,
                args.metrics,
                analysis_seed=args.seed,
                confidence_level=args.confidence_level,
                resamples=args.resamples,
                arm_label=arm.arm_id,
            )
            for arm in arms
            if arm.repetitions >= 2 and args.cluster_by is None
        }
        if args.cluster_by is not None and any(arm.repetitions >= 2 for arm in arms):
            payload["limitations"].append(
                "The separate repeated-run variability analysis uses item-level resampling and "
                "is omitted from clustered comparisons. Analyze a repeat group on its own to see it."
            )

    payload = redact_sensitive_data(payload)
    output_format = args.format or _format_from_output_extension(
        args.output, ("json", "markdown", "csv", "html"), default="json",
    )
    if output_format == "html":
        from openbench.html_report import render_html

        text = render_html(payload)
    else:
        text = render_analysis(payload, output_format)
    if args.output is not None or output_format != "markdown":
        for note in joined_warnings(payload.get("comparisons") or []):
            print(f"Warning: {note}", file=sys.stderr)
    if args.output:
        out = validate_safe_output_path(args.output)
        for parent in out.resolve().parents:
            if parent.name.startswith("run_") and (parent / "reproducibility.json").exists():
                print("Error: analyses are never written into run directories; choose another --output.", file=sys.stderr)
                return 2
        out.parent.mkdir(parents=True, exist_ok=True)
        write_text(out, text)
        print(f"Analysis ({payload.get('analysis')}, {output_format}) written to: {out}")
        if payload.get("analysis_mode") == "exploratory":
            print(f"Warning: {payload.get('banner')}", file=sys.stderr)
    else:
        print(text)
    return 0


def _read_roster(path: str | None) -> list[str] | None:
    if not path:
        return None
    lines = read_text(path).splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def _metric_human_agreement(args: argparse.Namespace, keys: list[dict[str, Any]], annotations: list[Any]) -> dict[str, Any]:
    """v0.5.0 (#46): agreement between a metric's per-task preference and the human majority."""
    from openbench.agreement import agreement_report, metric_preference
    from openbench.itemscores import collect_item_scores
    from openbench.paired import ComparisonArm
    from openbench.preferences import MODEL_SPACE

    metric = args.compare_metric
    tasks = {t["task_id"]: t for k in keys for t in k["tasks"]}
    evals: dict[str, Any] = {}
    for key in keys:
        for side_index, side in enumerate(("A", "B")):
            source_id = key["models"][side]["source_id"]
            if source_id in evals:
                continue
            if args.metric_results:
                if len(keys) != 1:
                    raise OpenBenchError("--metric-results supports a single key; use runs for several keys")
                evals[source_id] = ComparisonArm.from_evaluation_file(args.metric_results[side_index]).evaluations
            else:
                manager = ExperimentManager(experiments_root=args.experiments_dir)
                evals[source_id] = [manager.load_evaluation(source_id)]
    scores = {sid: collect_item_scores(ev, metric) for sid, ev in evals.items()}
    human: dict[str, list[str]] = {}
    for a in annotations:
        task = tasks[a.task_id]
        human.setdefault(a.task_id, []).append(MODEL_SPACE[task["display_order"]].get(a.outcome, a.outcome))
    automatic: dict[str, str | None] = {}
    categories: dict[str, str] = {}
    for tid, task in tasks.items():
        obs_a = scores[task["model_a_id"]].get(task["record_id"])
        obs_b = scores[task["model_b_id"]].get(task["record_id"])
        automatic[tid] = metric_preference(obs_a.mean if obs_a else None, obs_b.mean if obs_b else None)
        categories[tid] = task.get("category", "unknown")
    return agreement_report(
        human, automatic, categories=categories, automatic_name=f"metric:{metric}",
        analysis_seed=args.seed, confidence_level=args.confidence_level, resamples=args.resamples,
    )


def _handle_preferences(args: argparse.Namespace) -> int:
    """`openbench preferences create|mark|validate|analyze` (v0.4.0; mark in v0.6.0)."""
    from openbench import preferences as prefs
    from openbench.reporting_v040 import render_preferences
    from openbench.security import validate_safe_output_path

    action = getattr(args, "preferences_action", None)
    if not action:
        print("Error: Specify a preferences subcommand (create, mark, validate, analyze).", file=sys.stderr)
        return 2
    if action == "mark":
        return _preferences_mark.handle(args)
    if action == "create":
        sources = []
        with_looks: list[str] = []
        if args.runs:
            manager = ExperimentManager(experiments_root=args.experiments_dir)
            for rid in args.runs:
                try:
                    rec = manager.load_run_record(rid)
                    ev = manager.load_evaluation(rid)
                except KeyError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    return 1
                sources.append(prefs.PreferenceSource.from_evaluation(rec.run_id, ev))
                if (ev.config or {}).get("looks"):
                    with_looks.append(rid)
        else:
            from openbench.paired import ComparisonArm

            for path in args.results:
                ev = ComparisonArm.from_evaluation_file(path).evaluations[0]
                sources.append(prefs.PreferenceSource.from_evaluation(Path(path).stem, ev))
                if (ev.config or {}).get("looks"):
                    with_looks.append(Path(path).stem)
            if sources[0].source_id == sources[1].source_id:
                sources[0].source_id += "#1"
                sources[1].source_id += "#2"
        rubric, instructions = ([], None)
        if args.rubric:
            rubric, instructions = prefs.load_rubric(args.rubric)
        seed = args.seed
        if seed is None:
            seed = prefs.choose_seed(args.key_output or Path(args.output) / prefs.KEY_FILE, overwrite=args.overwrite)
        builder = prefs.PreferenceTaskBuilder(seed, rubric, instructions, args.show_reference)
        task_set = builder.build(sources[0], sources[1])
        written = prefs.write_task_set(task_set, args.output, args.key_output, write_csv=args.csv, overwrite=args.overwrite)
        print(f"Created {len(task_set.tasks)} blind task(s): {written['tasks']}")
        print(f"Unblinded key (keep away from annotators): {written['key']}")
        print("Next, each person chooses the better answer of every pair, under a short name of their own:")
        print(f"  {_preferences_mark.command(args.output, 'me')}")
        if with_looks:
            print(f"Warning: {side_by_side_note(with_looks)}", file=sys.stderr)
        for w in task_set.leakage_warnings:
            print(f"Warning: possible identity leak in task text ({len(w['task_ids'])} task(s)): {', '.join(w['task_ids'][:10])}", file=sys.stderr)
        return 0

    roster = _read_roster(getattr(args, "annotators", None))
    if action == "validate":
        key = prefs.load_key(args.key)
        report = prefs.AnnotationImporter(key, annotator_roster=roster).load(args.annotations)
        if args.format == "json":
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(f"Annotation validation: {'VALID' if report.valid else 'INVALID'} ({report.records_read} record(s) read)")
            for e in report.errors:
                print(f"  Error [{e['code']}] {e.get('file', '')}:{e.get('line')}: {e['message']}")
            for w in report.warnings:
                print(f"  Warning [{w['code']}] line {w.get('line')}: {w['message']}")
        return 0 if report.valid else 1

    keys = [prefs.load_key(k) for k in args.key]
    merged = {"tasks": [t for k in keys for t in k["tasks"]], "creation_parameters": keys[0].get("creation_parameters", {})}
    report = prefs.AnnotationImporter(merged, annotator_roster=roster).load(args.annotations)
    if not report.valid:
        print(f"Error: {len(report.errors)} annotation error(s); run 'preferences validate' for details.", file=sys.stderr)
        for e in report.errors[:20]:
            print(f"  [{e['code']}] {e.get('file', '')}:{e.get('line')}: {e['message']}", file=sys.stderr)
        return 1
    analysis = prefs.PreferenceAnalyzer(keys, analysis_seed=args.seed, confidence_level=args.confidence_level,
                                        resamples=args.resamples).analyze(report.annotations, elo=args.elo,
                                                                          ratings=getattr(args, "ratings", None))
    analysis["validation_warnings"] = report.warnings
    if getattr(args, "compare_metric", None):
        try:
            analysis["metric_agreement"] = _metric_human_agreement(args, keys, report.annotations)
        except (KeyError, OpenBenchError, FileNotFoundError) as exc:
            print(f"Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
            return 1
    from openbench.integrity import compute_file_sha256

    analysis["provenance"]["inputs"] += [
        {"annotation_file": file_name(str(a)), "sha256": compute_file_sha256(a)} for a in args.annotations
    ] + [{"key_file": file_name(str(k)), "sha256": compute_file_sha256(k)} for k in args.key]
    output_format = args.format or _format_from_output_extension(
        args.output, ("json", "markdown", "csv", "html"), default="json",
    )
    text = render_preferences(analysis, output_format)
    if args.output:
        out = validate_safe_output_path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_text(out, text)
        print(f"Preference analysis ({output_format}) written to: {out}")
    else:
        print(text)
    return 0


def _handle_providers(args: argparse.Namespace) -> int:
    """Execute `openbench providers list|check`."""
    if not args.providers_action:
        print("Error: Specify a providers subcommand ('list' or 'check').", file=sys.stderr)
        return 2

    if args.providers_action == "list":
        providers = list_registered_providers()
        if args.format == "json":
            print(json.dumps(providers, indent=2))
            return 0
        print(f"Registered Model Providers ({len(providers)}):")
        for p in providers:
            flags = []
            if p["is_mock"]:
                flags.append("mock")
            if p["is_experimental"]:
                flags.append("experimental")
            source = p.get("source")
            if isinstance(source, dict):
                flags.append(f"plugin: {source.get('distribution') or source.get('entry_point')}")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            aliases = f" (aliases: {', '.join(p['aliases'])})" if p["aliases"] else ""
            print(f"  - {p['provider_name']}{aliases}{flag_str}: {p['description']}")
        return 0

    if args.providers_action == "check":
        p_name = args.provider_name.strip().lower()
        default_model = args.model or ("llama3.2" if p_name == "ollama" else "test-model")
        provider = _instantiate_provider_from_args_or_profile(
            provider_name=p_name,
            model_name=default_model,
            model_version="latest",
            endpoint=args.endpoint,
            gen_cfg=GenerationConfig(),
            timeout_seconds=5.0,
            extra_prov_cfg={},
        )
        health = provider.check_connection()
        if args.format == "json":
            print(json.dumps(health.to_dict(), indent=2))
            return 0 if health.available else 1
        state = "AVAILABLE" if health.available else "UNAVAILABLE"
        print(f"Provider Check [{health.provider_name}]: {state} — {health.message}")
        return 0 if health.available else 1

    return 2


def _module_available(module: str) -> bool:
    """Return whether a module can be found without importing it (v0.6.0)."""
    try:
        return importlib.util.find_spec(module) is not None
    except (AttributeError, ImportError, ValueError):
        return False


_DOCTOR_PRICING_FILE_FIX = (
    "See docs/performance_monitoring.md"
    "#prices-for-several-models-in-one-file and correct the pricing file."
)


def _doctor_pricing_file_check(pricing_file: str, pricing_model: str | None) -> dict[str, str | None]:
    """Build the doctor `pricing_file` check for one model, or for every entry (#447)."""
    if pricing_model:
        try:
            load_pricing_file(pricing_file, pricing_model)
        except ConfigurationError as exc:
            return {
                "name": "pricing_file",
                "status": "fail",
                "detail": str(exc),
                "fix": _DOCTOR_PRICING_FILE_FIX,
            }
        return {
            "name": "pricing_file",
            "status": "ok",
            "detail": f"Pricing file {pricing_file}: valid for model {pricing_model!r}.",
            "fix": None,
        }

    # No --model: check every entry through performance.py, so the rules stay
    # in one place. A file-level problem (a repeated key, say) raises once and
    # is reported as a single failing check, not once per entry.
    try:
        results = check_pricing_file_entries(pricing_file)
    except ConfigurationError as exc:
        return {
            "name": "pricing_file",
            "status": "fail",
            "detail": str(exc),
            "fix": _DOCTOR_PRICING_FILE_FIX,
        }
    if not results:
        return {
            "name": "pricing_file",
            "status": "fail",
            "detail": f"Pricing file {pricing_file}: no entries to check; "
            "add at least one model entry.",
            "fix": _DOCTOR_PRICING_FILE_FIX,
        }

    failures = [f"{name!r}: {error}" for name, error in results if error is not None]
    total = len(results)
    valid = total - len(failures)
    noun = "entry" if total == 1 else "entries"
    if failures:
        return {
            "name": "pricing_file",
            "status": "fail",
            "detail": f"Pricing file {pricing_file}: {valid} of {total} {noun} valid. "
            f"Invalid: {'; '.join(failures)}",
            "fix": _DOCTOR_PRICING_FILE_FIX,
        }
    return {
        "name": "pricing_file",
        "status": "ok",
        "detail": f"Pricing file {pricing_file}: {valid} of {total} {noun} valid.",
        "fix": None,
    }


def _handle_doctor(args: argparse.Namespace) -> int:
    """Check the local environment offline and print a fix for every failed check (#208, #216)."""
    provider_name = getattr(args, "provider", None)
    provider = (provider_name or "").strip().lower()
    if provider_name is not None and provider not in PROVIDER_REGISTRY:
        from openbench.plugins import load_plugins

        load_plugins("providers")
        if provider not in PROVIDER_REGISTRY:
            print(
                f"Error: Unknown model provider '{provider_name}'. "
                f"Registered providers: {format_registered_providers()}",
                file=sys.stderr,
            )
            return 2

    pricing_file = getattr(args, "pricing_file", None)
    pricing_model = getattr(args, "model", None)

    # Only the *name* of the environment variable is handled and printed here, never its value.
    env_name = getattr(args, "env_var_name", None)
    default_name = _DOCTOR_DEFAULT_VARIABLE_NAMES.get(provider)
    key_required = env_name is not None or default_name is not None
    if env_name is None:
        env_name = default_name or _DOCTOR_FALLBACK_VARIABLE_NAME
    env_name = env_name.strip()
    if not env_name:
        print("Error: --api-key-env must name an environment variable.", file=sys.stderr)
        return 2

    version = sys.version_info
    python_version = f"{version[0]}.{version[1]}.{version[2]}"
    python_ok = (version[0], version[1]) >= _MIN_PYTHON_VERSION
    key_set = bool(os.environ.get(env_name))

    checks: list[dict[str, str | None]] = [
        {
            "name": "python",
            "status": "ok" if python_ok else "fail",
            "detail": (
                f"Python {python_version}: supported (requires >= 3.10)"
                if python_ok
                else f"Python {python_version}: too old (requires >= 3.10)"
            ),
            "fix": (
                None
                if python_ok
                else "install Python 3.10 or newer and recreate the virtual environment."
            ),
        }
    ]

    for extra, modules, purpose in _DOCTOR_EXTRAS:
        missing = [module for module in modules if not _module_available(module)]
        if missing:
            checks.append(
                {
                    "name": f"extra:{extra}",
                    "status": "info",
                    "detail": f"Optional extra '{extra}': missing {', '.join(missing)} ({purpose})",
                    "fix": f'python -m pip install "openbench-ai[{extra}]"',
                }
            )
        else:
            checks.append(
                {
                    "name": f"extra:{extra}",
                    "status": "ok",
                    "detail": f"Optional extra '{extra}': installed ({purpose})",
                    "fix": None,
                }
            )

    if key_set:
        checks.append(
            {
                "name": "api_key",
                "status": "ok",
                "detail": f"API key variable {env_name}: set",
                "fix": None,
            }
        )
    elif key_required:
        checks.append(
            {
                "name": "api_key",
                "status": "fail",
                "detail": f"API key variable {env_name}: not set",
                "fix": (
                    f"export {env_name}=... (or set it in your shell or CI), "
                    "or pass --api-key-env NAME for another variable."
                ),
            }
        )
    else:
        # Only reached for the default variable name, so the text is fixed.
        checks.append(
            {
                "name": "api_key",
                "status": "info",
                "detail": "API key variable OPENAI_API_KEY: not set (only needed for hosted providers)",
                "fix": (
                    "export OPENAI_API_KEY=... for a hosted provider, "
                    "or pass --api-key-env NAME to check another variable."
                ),
            }
        )
    experiments_dir = Path(getattr(args, "experiments_dir", "./experiments"))
    check_path = experiments_dir

    if check_path.exists():
        if not check_path.is_dir():
            experiments_status = "fail"
            experiments_detail = f"Experiments path {check_path} is not a directory."
            experiments_fix = "Choose another folder with --experiments-dir."
        else:
            writable = os.access(check_path, os.W_OK)
            experiments_status = "ok" if writable else "fail"
            experiments_detail = (
                f"Experiments directory {check_path} is writable."
                if writable
                else f"Experiments directory {check_path} is not writable."
            )
            experiments_fix = (
                None if writable else "Choose another folder with --experiments-dir."
            )
    else:
        while not check_path.exists() and check_path.parent != check_path:
            check_path = check_path.parent

        if not check_path.exists():
            experiments_status = "fail"
            experiments_detail = (
                f"Experiments directory {experiments_dir} does not exist "
                "and no existing parent directory was found."
            )
            experiments_fix = "Choose another folder with --experiments-dir."
        else:
            writable = check_path.is_dir() and os.access(check_path, os.W_OK)
            experiments_status = "ok" if writable else "fail"
            experiments_detail = (
                f"Experiments directory {experiments_dir} can be created."
                if writable
                else f"Parent directory {check_path} is not writable."
            )
            experiments_fix = (
                None if writable else "Choose another folder with --experiments-dir."
            )

    checks.append(
        {
            "name": "experiments_dir",
            "status": experiments_status,
            "detail": experiments_detail,
            "fix": experiments_fix,
        }
    )

    if pricing_file is not None:
        checks.append(_doctor_pricing_file_check(pricing_file, pricing_model))

    all_ok = all(check["status"] != "fail" for check in checks)

    if getattr(args, "format", "text") == "json":
        print(json.dumps({"checks": checks, "ok": all_ok}, indent=2))
    else:
        print("OpenBench doctor — offline environment checks (no network calls)")
        print()
        for check in checks:
            print(f"[{check['status']}] {check['detail']}")
            if check["fix"] is not None:
                print(f"       fix: {check['fix']}")
        print()
        print("Provider connectivity is not checked offline. To test one, run:")
        print("  openbench providers check PROVIDER --model MODEL")

    return 0 if all_ok else 1


def _port(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = -1
    if not 0 <= number <= 65535:
        raise argparse.ArgumentTypeError(f"{value!r} is not a port from 0 to 65535")
    return number


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a positive integer") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value!r} is not a positive integer")
    return number


def _write_or_print(text: str, output: str | None, label: str) -> None:
    from openbench.security import validate_safe_output_path

    if output:
        out = validate_safe_output_path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_text(out, text)
        print(f"{label} written to: {out}")
    else:
        print(text, end="" if text.endswith("\n") else "\n")


_OUTPUT_EXTENSION_FORMATS = {
    ".html": "html",
    ".htm": "html",
    ".json": "json",
    ".csv": "csv",
    ".md": "markdown",
    ".markdown": "markdown",
}


def _format_from_output_extension(
    output: str | None, supported: tuple[str, ...], *, default: str = "markdown",
) -> str:
    """Pick a supported report format from the --output extension or use the default."""
    suffix = Path(output).suffix.lower() if output else ""
    chosen = _OUTPUT_EXTENSION_FORMATS.get(suffix)
    return chosen if chosen in supported else default


def _load_arms(args: argparse.Namespace) -> list[Any]:
    from openbench.paired import ComparisonArm

    arms = []
    if getattr(args, "runs", None):
        manager = ExperimentManager(experiments_root=args.experiments_dir)
        for identifier in args.runs:
            arms.append(ComparisonArm.from_experiments(manager, identifier))
    else:
        for path in args.results:
            arms.append(ComparisonArm.from_evaluation_file(path))
        labels = [a.arm_id for a in arms]
        if len(set(labels)) != len(labels):
            for i, arm in enumerate(arms):
                arm.arm_id = f"{arm.arm_id}#{i + 1}"
    return arms


def _print_gap_warnings(warnings: list[dict[str, Any]], *, on_screen: bool) -> None:
    """Say in the terminal too that missing results could change a result, unless the page is printed there."""
    from openbench.reporting_v040 import split_warnings

    for note in split_warnings(warnings)[0] if not on_screen else []:
        print(f"Warning: {note}", file=sys.stderr)


def _handle_rank(args: argparse.Namespace) -> int:
    """`openbench rank` (v0.5.0): rank stored arms with uncertainty; no provider calls."""
    from openbench.dataset import load_ids_file
    from openbench.exceptions import BaselineSelectionError
    from openbench.ranking import rank_arms
    from openbench.reporting_v050 import render_ranking
    from openbench.security import redact_sensitive_data

    try:
        arms = _load_arms(args)
    except KeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    selected = tuple(load_ids_file(args.ids_file).selected_ids) if args.ids_file else None
    try:
        payload = rank_arms(
            arms, args.metric, alpha=args.alpha, confidence_level=args.confidence_level, resamples=args.resamples,
            permutations=args.permutations, analysis_seed=args.seed, selected_ids=selected,
            allow_incompatible=args.exploratory, baseline=args.baseline,
        )
    except BaselineSelectionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    rank_format = args.format or _format_from_output_extension(args.output, ("markdown", "json", "csv", "html"))
    if rank_format == "html":
        from openbench.html_report import render_html

        text = render_html(redact_sensitive_data(payload))
    else:
        text = render_ranking(redact_sensitive_data(payload), rank_format)
    _print_gap_warnings(redact_sensitive_data(payload["warnings"]), on_screen=args.output is None and rank_format == "markdown")
    _write_or_print(text, args.output, f"Ranking ({rank_format})")
    if payload.get("banner"):
        print(f"Warning: {payload['banner']}", file=sys.stderr)
    return 0


def _pilot_arms(args: argparse.Namespace) -> tuple[ExperimentManager, list[Any]]:
    """Load the two stored pilot arms, expanding repeat-group IDs."""
    from openbench.lineage import is_repeat_group_id
    from openbench.paired import ComparisonArm

    manager = ExperimentManager(experiments_root=args.experiments_dir)
    arms = []
    for identifier in args.pilot_runs:
        if is_repeat_group_id(identifier):
            arms.append(ComparisonArm.from_experiments(manager, identifier))
            continue
        try:
            arms.append(ComparisonArm.from_experiments(manager, identifier))
        except KeyError:
            # Older tests and imported pilot artifacts may have an evaluation.json without
            # the managed-run config. Preserve the historical single-file behavior.
            try:
                path = manager._run_dir(identifier) / "evaluation.json"
                arms.append(ComparisonArm.from_evaluation_file(path, arm_id=identifier))
            except FileNotFoundError as exc:
                raise KeyError(str(exc)) from exc
    return manager, arms


def _pilot_inputs(args: argparse.Namespace) -> dict[str, Any]:
    from openbench.itemscores import collect_item_scores, metric_score_kind, unsolved_score_of
    from openbench.stats._numeric import stdev

    manager, arms = _pilot_arms(args)
    if any((evaluation.config or {}).get("looks") for arm in arms for evaluation in arm.evaluations):
        raise OpenBenchError(
            "The pilot runs are from a test with planned early looks. When it stops early, it tends to show the lead "
            "larger than it is, so a plan based on it would ask for too few tasks. Use runs with all their tasks."
        )
    observations = [collect_item_scores(arm.evaluations, args.metric) for arm in arms]
    unsolved = unsolved_score_of(args.metric)
    pairs = [
        (a, b)
        for item_id in sorted(set(observations[0]) & set(observations[1]))
        # As in the comparison that is planned, a refused, empty or broken answer counts as not solved (v0.6.1).
        if (a := observations[0][item_id].score(unsolved)) is not None
        and (b := observations[1][item_id].score(unsolved)) is not None
    ]
    if len(pairs) < 2:
        raise OpenBenchError("The pilot runs share fewer than 2 scored items")
    kind = metric_score_kind(args.metric)
    out: dict[str, Any] = {
        "pilot_items": len(pairs),
        "pilot_runs": list(args.pilot_runs),
        "metric": args.metric,
        "score_kind": kind,
    }
    has_repeat_group = any(arm.source == "repeat_group" for arm in arms)
    if has_repeat_group:
        differences = [b - a for a, b in pairs]
        out.update(
            {
                "pilot_repetitions": [arm.repetitions for arm in arms],
                "planning_method": "paired_difference_sd",
                "repetition_assumption": (
                    "The full evaluation is assumed to use the same number of repetitions as the pilots."
                ),
                "sd_difference": stdev(differences),
            }
        )
    elif kind == "binary" and not args.continuous:
        n = len(pairs)
        out["p01"] = sum(1 for a, b in pairs if a == 0 and b == 1) / n
        out["p10"] = sum(1 for a, b in pairs if a == 1 and b == 0) / n
        out["baseline_accuracy"] = sum(a for a, _ in pairs) / n
    else:
        out["sd_difference"] = stdev([b - a for a, b in pairs])
    return out


def _pilot_plan_cost(args: argparse.Namespace, items: int | None) -> dict[str, Any]:
    """Estimate the cost of both planned runs from their stored pilot costs."""
    from openbench.performance import extract_run_latency_and_cost_per_item

    if items is None:
        return {"unknown_reason": "the planned item count is unavailable"}
    manager, arms = _pilot_arms(args)
    costs = []
    for run_id, arm in zip(args.pilot_runs, arms, strict=True):
        if arm.source == "repeat_group":
            total_cost = 0.0
            completed_items = 0
            currency = ""
            for record in arm.run_records:
                completed = record.get("completed_items")
                if not isinstance(completed, int) or isinstance(completed, bool) or completed <= 0:
                    return {"unknown_reason": f"completed item count unavailable for {run_id}"}
                stats = extract_run_latency_and_cost_per_item(
                    manager.load_performance(str(record["run_id"])), completed
                )
                if stats["cost_per_item"] is None or not stats["currency"]:
                    return {"unknown_reason": f"estimated cost or currency unavailable for {run_id}"}
                if currency and stats["currency"] != currency:
                    return {"unknown_reason": f"repeat group {run_id} uses different currencies"}
                currency = stats["currency"]
                total_cost += stats["cost_per_item"] * completed
                completed_items += completed
            if not completed_items:
                return {"unknown_reason": f"completed item count unavailable for {run_id}"}
            costs.append({"cost_per_item": total_cost / completed_items, "currency": currency})
            continue

        try:
            record = manager.load_run_record(run_id)
        except (KeyError, OpenBenchError):
            return {"unknown_reason": f"completed item count unavailable for {run_id}"}
        stats = extract_run_latency_and_cost_per_item(manager.load_performance(run_id), record.completed_items)
        if stats["cost_per_item"] is None or not stats["currency"]:
            return {"unknown_reason": f"estimated cost, currency or completed item count unavailable for {run_id}"}
        costs.append(stats)
    if costs[0]["currency"] != costs[1]["currency"]:
        return {"unknown_reason": "pilot runs use different currencies"}
    per_item = [cost["cost_per_item"] for cost in costs]
    return {
        "currency": costs[0]["currency"],
        "runs": [{"run_id": run_id, "cost_per_item": cost} for run_id, cost in zip(args.pilot_runs, per_item, strict=True)],
        "planned_items": items,
        "estimated_total_cost": sum(per_item) * items,
        "note": "Estimates use pilot token counts and user-supplied prices and may vary between runs.",
    }

def _handle_plan(args: argparse.Namespace) -> int:
    """`openbench plan` (v0.5.0): sample-size and power planning; no provider calls."""
    from openbench.reporting_v050 import render_plan
    from openbench.stats import power as pw

    if args.pilot_runs and args.discordance is not None:
        print(
            "Error: give --discordance or --pilot-runs, not both; "
            "the pilot estimate would replace the rate you typed.",
            file=sys.stderr,
        )
        return 2

    pilot: dict[str, Any] = {}
    if args.pilot_runs:
        try:
            pilot = _pilot_inputs(args)
        except (KeyError, OpenBenchError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    continuous = args.continuous or (pilot and "sd_difference" in pilot)
    discordance = args.discordance
    assumption = pilot.get("repetition_assumption", "discordance rate given")
    if "p01" in pilot:
        discordance = pilot["p01"] + pilot["p10"]
        assumption = "discordance rate estimated from the pilot runs"
    try:
        if args.items is not None:
            if continuous:
                sd = args.sd_difference or pilot.get("sd_difference")
                if not sd:
                    print("Error: --items with --continuous needs --sd-difference or --pilot-runs.", file=sys.stderr)
                    return 2
                payload = {"metric_kind": "continuous", "items": args.items, "sd_difference": sd, "alpha": args.alpha,
                           "target_power": args.power, "method": "normal_approximation",
                           "minimum_detectable_difference": pw.minimum_detectable_difference_continuous(args.items, sd_difference=sd, alpha=args.alpha, power=args.power)}
            else:
                if discordance is not None:
                    inputs = {"discordance": discordance}
                elif args.baseline_accuracy is not None:
                    inputs = {"baseline_accuracy": args.baseline_accuracy}
                    assumption = "independent errors (usually overstates disagreement, so the detectable difference is cautious)"
                else:
                    raise ValueError("--items needs --baseline-accuracy, --discordance or --pilot-runs.")
                difference = pw.minimum_detectable_difference_binary(
                    args.items, **inputs, alpha=args.alpha, power=args.power,
                )
                if discordance is not None and difference is None:
                    raise ValueError(f"Cannot reach target power {args.power} with {args.items} items "
                                     f"and discordance {discordance}.")
                payload = {"metric_kind": "binary", "test": "mcnemar_exact", "items": args.items,
                           **inputs, "alpha": args.alpha, "target_power": args.power,
                           "assumption": assumption, "minimum_detectable_difference": difference}
        else:
            if args.difference is None:
                print("Error: give --difference (the smallest difference worth detecting) or --items.", file=sys.stderr)
                return 2
            if continuous:
                sd = args.sd_difference or pilot.get("sd_difference")
                if not sd:
                    print("Error: --continuous needs --sd-difference or --pilot-runs.", file=sys.stderr)
                    return 2
                payload = pw.plan_continuous(delta=args.difference, sd_difference=sd, alpha=args.alpha, power=args.power)
            elif "p01" in pilot:
                payload = pw.plan_binary(delta=args.difference, discordance=max(discordance, abs(args.difference)), alpha=args.alpha, power=args.power)
                payload["assumption"] = assumption
            else:
                payload = pw.plan_binary(delta=args.difference, baseline_accuracy=args.baseline_accuracy,
                                         discordance=args.discordance, alpha=args.alpha, power=args.power)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if pilot:
        payload["pilot"] = pilot
        if pilot.get("repetition_assumption"):
            payload["assumption"] = assumption
        payload["cost"] = _pilot_plan_cost(args, payload.get("items_needed", payload.get("items")))
    payload["provider_calls"] = 0
    output_format = args.format or _format_from_output_extension(args.output, ("markdown", "json", "csv", "html"))
    _write_or_print(render_plan(payload, output_format), args.output, f"Plan ({output_format})")
    return 0


def _judge_criteria(args: argparse.Namespace) -> str:
    from openbench.judge import DEFAULT_CRITERIA

    if args.criteria_preset:
        return CRITERIA_PRESETS[args.criteria_preset]
    return read_text(args.criteria) if args.criteria else DEFAULT_CRITERIA


def _handle_judge(args: argparse.Namespace) -> int:
    """`openbench judge` (v0.5.0): pairwise LLM-as-judge with bias controls."""
    from openbench import judge_limit
    from openbench import preferences as prefs
    from openbench.agreement import agreement_report
    from openbench.judge import PairwiseJudge, eligible_record_ids, judge_records
    from openbench.reporting_v050 import render_judge
    from openbench.security import redact_sensitive_data

    pricing = None
    try:
        judge_limit.check_max_cost(args.max_cost)
        if args.pricing_file is not None:
            pricing = load_pricing_file(args.pricing_file, args.judge_model)
        elif args.max_cost is not None:
            judge_limit.guard_for({}, args.max_cost, without_price=[args.judge_model])
    except ConfigurationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    sources = []
    with_looks: list[str] = []
    if args.runs:
        manager = ExperimentManager(experiments_root=args.experiments_dir)
        for rid in args.runs:
            try:
                rec = manager.load_run_record(rid)
                ev = manager.load_evaluation(rid)
            except KeyError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            sources.append(prefs.PreferenceSource.from_evaluation(rec.run_id, ev))
            if (ev.config or {}).get("looks"):
                with_looks.append(rid)
    else:
        from openbench.paired import ComparisonArm

        for path in args.results:
            ev = ComparisonArm.from_evaluation_file(path).evaluations[0]
            sources.append(prefs.PreferenceSource.from_evaluation(Path(path).stem, ev))
            if (ev.config or {}).get("looks"):
                with_looks.append(Path(path).stem)
        if sources[0].source_id == sources[1].source_id:
            sources[0].source_id += "#1"
            sources[1].source_id += "#2"
    eligible = eligible_record_ids(sources[0], sources[1])
    selected = eligible[:args.limit] if args.limit is not None else eligible
    generation = GenerationConfig(temperature=0.0, max_tokens=args.max_tokens)
    requests = 2 * len(selected)

    def most(records: Iterable[DatasetRecord]) -> dict[str, float]:
        """The most that these requests can cost, by currency. Empty without prices."""
        tokens = [ceiling_tokens(record.prompt) for record in records]
        if pricing is None:
            return {}
        cost = pricing.estimate_cost(sum(tokens), len(tokens) * generation.max_tokens)
        return {pricing.currency: float(cost["estimated_total_cost"])}

    def in_words(cost: dict[str, float]) -> str:
        ((currency, amount),) = cost.items()
        return f"Estimated cost ceiling: {format_cost_amount(amount)} {currency} (local token counts and user-supplied prices)"

    given = args.max_cost is not None
    if args.dry_run:
        print(f"Pairs to judge: {len(selected)} of {len(eligible)} matched pairs")
        print(f"Judge requests: {requests} (two per pair)")
        if pricing is not None:
            all_of_it = most(judge_records(
                sources[0], sources[1], selected, criteria=_judge_criteria(args), show_reference=args.show_reference,
            ))
            print(in_words(all_of_it))
            try:
                print(judge_limit.said_before(judge_limit.guard_for(all_of_it, args.max_cost), all_of_it, given=given))
            except judge_limit.JudgeLimitError as exc:
                print(f"A real run would stop here: {exc}")
        return 0
    if not eligible:
        print("Error: No record has a valid response from both models; nothing to judge", file=sys.stderr)
        return 1
    extra = {"api_key_env": key_variable_for(args.judge_provider, args.judge_endpoint, args.api_key_env)}
    note = no_key_note(
        f"the judge {args.judge_model}", args.judge_provider, args.judge_endpoint, args.api_key_env, option="--api-key-env"
    )
    if note is not None:
        print(f"Note: {note}", file=sys.stderr)
    judge_adapter = _instantiate_provider_from_args_or_profile(
        provider_name=args.judge_provider, model_name=args.judge_model, model_version="latest",
        endpoint=args.judge_endpoint, gen_cfg=generation,
        timeout_seconds=args.timeout, extra_prov_cfg=extra,
    )
    judge_adapter.endpoint_option = "--judge-endpoint"
    criteria = _judge_criteria(args)
    exec_cfg = ExecutionConfig(timeout_seconds=args.timeout, concurrency=args.concurrency, use_cache=not args.no_cache,
                               max_requests_per_minute=args.max_requests_per_minute, pricing=pricing)
    cache = ResponseCache(cache_dir=args.cache_dir, enabled=not args.no_cache)
    judge = PairwiseJudge(judge_adapter, criteria=criteria, criteria_preset=args.criteria_preset,
                          show_reference=args.show_reference, execution_config=exec_cfg,
                          cache=cache, analysis_seed=args.seed, resamples=args.resamples)
    left = judge.requests_left(sources[0], sources[1], selected)
    how_many = f"Judge requests: {requests} (two per pair)" + (
        f", {requests - len(left)} of them free from the cache" if len(left) < requests else ""
    )
    if pricing is not None:
        # Before the first request, and on stderr: stdout can be the report.
        print(f"{how_many}. {in_words(most(left))}", file=sys.stderr, flush=True)
        try:
            judge.spend_guard = judge_limit.guard_for(most(left), args.max_cost)
        except judge_limit.JudgeLimitError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        print(judge_limit.said_before(judge.spend_guard, most(left), given=given), file=sys.stderr, flush=True)
    elif may_cost(goes_to(args.judge_provider, args.judge_endpoint, args.judge_model)):
        print(f"{how_many}. {_NO_LIMIT}", file=sys.stderr, flush=True)
    result = judge.judge_sources(sources[0], sources[1], record_ids=selected).to_dict()
    if with_looks:
        result["warnings"].append({"code": "planned_early_looks", "message": side_by_side_note(with_looks)})
    if args.limit is not None:
        result["pairs_available"] = len(eligible)
    if args.key or args.annotations:
        if not (args.key and args.annotations):
            print("Error: --key and --annotations must be given together.", file=sys.stderr)
            return 2
        key = prefs.load_key(args.key)
        ids = {key["models"]["A"]["source_id"], key["models"]["B"]["source_id"]}
        if ids != {sources[0].source_id, sources[1].source_id}:
            print("Error: the preference key was built from different runs than the ones judged.", file=sys.stderr)
            return 2
        swap = key["models"]["A"]["source_id"] != sources[0].source_id
        report = prefs.AnnotationImporter(key).load(args.annotations)
        if not report.valid:
            print("Error: annotations are invalid; run 'openbench preferences validate'.", file=sys.stderr)
            return 1
        tasks = {t["task_id"]: t for t in key["tasks"]}
        human: dict[str, list[str]] = {}
        for a in report.annotations:
            task = tasks[a.task_id]
            human.setdefault(task["record_id"], []).append(prefs.MODEL_SPACE[task["display_order"]].get(a.outcome, a.outcome))
        flip = {"A": "B", "B": "A", "tie": "tie", None: None}
        automatic = {t["record_id"]: (flip[t["verdict"]] if swap else t["verdict"]) for t in result["tasks"]}
        result["human_agreement"] = agreement_report(
            human, automatic, categories={t["record_id"]: t["category"] for t in result["tasks"]},
            automatic_name=f"judge:{args.judge_model}", analysis_seed=args.seed, resamples=args.resamples,
        )
    output_format = args.format or _format_from_output_extension(
        args.output, ("markdown", "json", "csv", "html"),
    )
    text = render_judge(redact_sensitive_data(result), output_format)
    _write_or_print(text, args.output, f"Judge report ({output_format})")
    for w in result["warnings"]:
        print(f"Warning [{w['code']}]: {w['message']}", file=sys.stderr)
    for line in judge_limit.said_after(judge.spend_guard, stored=not args.no_cache):
        print(line, file=sys.stderr)
    if result["judge_calls"] and result["failed_judge_calls"] == result["judge_calls"]:
        print("Error: every request to the judge failed.", file=sys.stderr)
        return 1
    return 1 if judge.spend_guard is not None and judge.spend_guard.stopped else 0


def _handle_import_dataset(args: argparse.Namespace) -> int:
    """Convert a local file or one Hub split into an OpenBench dataset."""
    from openbench.importers import HubSource, import_benchmark
    from openbench.security import validate_safe_output_path

    input_source = args.input
    if args.hub_dataset is not None:
        if not args.split or not args.split.strip():
            print("Error: --hub-dataset requires --split.", file=sys.stderr)
            return 2
        input_source = HubSource(args.hub_dataset, args.split, args.config, args.revision)
    elif any(value is not None for value in (args.split, args.config, args.revision)):
        print("Error: --split, --config and --revision require --hub-dataset.", file=sys.stderr)
        return 2

    out = validate_safe_output_path(args.output)
    if out.exists() and not args.overwrite:
        print(f"Error: {out} exists; use --overwrite to replace it.", file=sys.stderr)
        return 2
    result = import_benchmark(
        input_source,
        args.import_format,
        category=args.category,
        id_prefix=args.id_prefix,
        source=args.source,
        license_name=args.license_name,
        difficulty=args.difficulty,
        question_field=args.question_field,
        answer_field=args.answer_field,
        id_field=args.id_field,
    )
    use_items = args.hub_dataset is not None or args.import_format.endswith("-json")
    unit = "item" if use_items else "line"
    if not result.records:
        print(f"Error: no records could be converted ({len(result.skipped)} skipped).", file=sys.stderr)
        for s in result.skipped[:20]:
            print(f"  {unit} {s['line']}: {s['reason']}", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    write_text(out, result.to_jsonl())
    dataset = DatasetLoader.load(out)  # validate with the normal loader
    print(f"Imported {len(dataset)} record(s) into {out} (checksum {dataset.checksum[:12]}).")
    if result.skipped:
        print(f"Warning: skipped {len(result.skipped)} record(s):", file=sys.stderr)
        for s in result.skipped[:20]:
            print(f"  {unit} {s['line']}: {s['reason']}", file=sys.stderr)
    print("Check the benchmark's licence before sharing results or the converted file.")
    return 0


def _handle_audit_contamination(args: argparse.Namespace) -> int:
    """`openbench audit-contamination` (v0.5.0): read-only n-gram overlap check."""
    from openbench.contamination import audit_contamination, render_contamination

    dataset = DatasetLoader.load(args.dataset_path)
    fields = tuple(dict.fromkeys(args.fields))
    payload = audit_contamination(
        dataset,
        args.corpus,
        ngram=args.ngram,
        threshold=args.threshold,
        min_words=args.min_words,
        fields=fields,
    )
    output_format = args.format or _format_from_output_extension(
        args.output, ("markdown", "json", "csv"),
    )
    text = render_contamination(payload, output_format)
    _write_or_print(text, args.output, f"Contamination audit ({output_format})")
    s = payload["summary"]
    print(f"{s['records_flagged']} of {len(payload['records'])} record(s) flagged (overlap >= {args.threshold}). "
          "A low overlap does not prove the dataset is clean.", file=sys.stderr)
    return 0


def _handle_dataset_card(args: argparse.Namespace) -> int:
    """`openbench dataset-card` (v0.5.0)."""
    from openbench.datacard import build_card, render_card

    card_format = args.format or _format_from_output_extension(args.output, ("markdown", "json", "html"))
    card = build_card(args.dataset_path)
    _write_or_print(render_card(card, card_format), args.output, f"Dataset card ({card_format})")
    return 0


def _handle_serve(args: argparse.Namespace) -> int:
    """`openbench serve` (v0.5.0): read-only local dashboard."""
    from openbench.serve import create_server

    try:
        server = create_server(args.experiments_dir, args.reports_dir, args.host, args.port, args.allow_remote)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    host, port = server.server_address[:2]
    bound_host = f"[{host}]" if ":" in host else host
    bound_url = f"http://{bound_host}:{port}/"
    browser_host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    browser_host = f"[{browser_host}]" if ":" in browser_host else browser_host
    url = f"http://{browser_host}:{port}/"
    if args.open:
        threading.Thread(
            target=webbrowser.open,
            args=(url,),
            daemon=True,
        ).start()
    print(f"OpenBench dashboard (read-only) at {bound_url}  -  press Ctrl+C to stop.")
    if url != bound_url:
        print(f"Local dashboard URL: {url}")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("Warning: listening on a non-loopback address; anyone who can reach it can read your results.", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _handle_metrics(args: argparse.Namespace) -> int:
    """Execute `openbench metrics list` (v0.5.0)."""
    from openbench.metrics import METRIC_REGISTRY, list_registered_metrics
    from openbench.plugins import plugin_source

    if getattr(args, "metrics_action", None) != "list":
        print("Error: Specify a metrics subcommand ('list').", file=sys.stderr)
        return 2
    metas = list_registered_metrics()
    rows = []
    for meta in metas:
        cls = METRIC_REGISTRY.get(meta.name)
        source = plugin_source(cls) if cls is not None else None
        rows.append({**meta.to_dict(), "source": source or "built-in"})
    if args.format == "json":
        print(json.dumps(rows, indent=2))
        return 0
    print(f"Registered Metrics ({len(rows)}):")
    for row in rows:
        src = row["source"]
        tag = f" [plugin: {src.get('distribution') or src.get('entry_point')}]" if isinstance(src, dict) else ""
        print(f"  - {row['name']}{tag}: {row.get('description', '')}")
    return 0


def _handle_plugins(args: argparse.Namespace) -> int:
    """Execute `openbench plugins list` (v0.5.0)."""
    from openbench.plugins import load_plugins, plugins_disabled

    if getattr(args, "plugins_action", None) != "list":
        print("Error: Specify a plugins subcommand ('list').", file=sys.stderr)
        return 2
    infos = [i.to_dict() for i in load_plugins()]
    if args.format == "json":
        print(json.dumps({"disabled": plugins_disabled(), "plugins": infos}, indent=2))
        return 0
    if plugins_disabled():
        print("Plugin discovery is disabled (OPENBENCH_DISABLE_PLUGINS is set).")
        return 0
    if not infos:
        print("No OpenBench plugins installed.")
        return 0
    print(f"Installed plugins ({len(infos)}):")
    for i in infos:
        pkg = f" from {i['distribution']} {i['version']}" if i["distribution"] else ""
        print(f"  - {i['kind']}: {i['name']} -> {i['entry_point']}{pkg}")
    return 0


def _format_cache_stats_text(stats: dict[str, Any]) -> str:
    """A short readable summary of `ResponseCache.stats()`: one line per provider and model."""
    lines = [
        f"Cache: {stats['cache_dir']}",
        f"Entries: {stats['stored_entries']} ({stats['file_size_bytes']} bytes on disk)",
        f"Oldest entry: {stats['oldest_cached_at'] or 'unknown'}",
        f"Newest entry: {stats['newest_cached_at'] or 'unknown'}",
    ]
    if stats["unknown_age_entries"]:
        lines.append(f"Entries with an unreadable cached_at: {stats['unknown_age_entries']}")
    lines.append("By provider and model:")
    lines += [f"  {row['provider']} / {row['model']}: {row['entries']}" for row in stats["by_model"]] or ["  (none)"]
    lines.append(f"This session: {stats['session_hits']} hit(s), {stats['session_misses']} miss(es)")
    return "\n".join(lines)


def _handle_cache(args: argparse.Namespace) -> int:
    """Execute `openbench cache clear|prune|stats`."""
    if not args.cache_action:
        print("Error: Specify a cache subcommand ('clear', 'prune' or 'stats').", file=sys.stderr)
        return 2

    cache = ResponseCache(cache_dir=getattr(args, "cache_dir", None), enabled=True)
    if args.cache_action == "clear":
        cleared = cache.clear()
        print(f"Cleared {cleared} cached response(s) from {cache.cache_dir}")
        return 0
    if args.cache_action == "prune":
        if args.older_than is None and args.provider is None and args.model is None:
            print(
                "Error: Specify at least one filter: --older-than, --provider, or --model.",
                file=sys.stderr,
            )
            return 2
        try:
            result = cache.prune(
                args.older_than,
                dry_run=args.dry_run,
                provider=args.provider,
                model=args.model,
            )
        except OpenBenchError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        verb = "Would remove" if result.dry_run else "Removed"
        provider_name = args.provider.strip() if args.provider is not None else None
        model_name = args.model.strip() if args.model is not None else None
        filter_parts: list[str] = []
        if provider_name is not None and model_name is not None:
            filter_parts.append(f"for provider {provider_name} and model {model_name}")
        elif provider_name is not None:
            filter_parts.append(f"for provider {provider_name}")
        elif model_name is not None:
            filter_parts.append(f"for model {model_name}")
        if args.older_than is not None:
            filter_parts.append(f"older than {args.older_than} day(s)")
        filter_desc = " ".join(filter_parts)
        print(f"{verb} {result.removed} cached response(s) {filter_desc} from {cache.cache_dir}")
        kept_unit = "entry" if result.kept == 1 else "entries"
        if provider_name is None and model_name is None:
            print(f"Kept {result.kept} newer {kept_unit}.")
        else:
            print(f"Kept {result.kept} remaining {kept_unit}.")
        if result.unknown_age:
            unit = "entry" if result.unknown_age == 1 else "entries"
            print(f"Kept {result.unknown_age} {unit} with a missing or unreadable cached_at.")
        return 0
    if args.cache_action == "stats":
        try:
            stats = cache.stats()
        except OpenBenchError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if args.format == "text":
            print(_format_cache_stats_text(stats))
        else:
            print(json.dumps(stats, indent=2))
        return 0
    return 2


def _is_closed_pipe_error(exc: OSError) -> bool:
    """True when `exc` means stdout's reader went away (EPIPE, or EINVAL on Windows)."""
    import errno

    if isinstance(exc, BrokenPipeError):
        return True
    # Windows reports writes to a closed pipe as EINVAL (pip handles it the same way).
    return sys.platform == "win32" and exc.errno == errno.EINVAL


def _exit_quietly_after_closed_stdout() -> int:
    """Point stdout at the null device so the interpreter's final flush cannot fail, then exit 1."""
    import os

    try:
        fileno = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):
        # stdout has no real file descriptor (e.g. replaced by a StringIO); nothing to redirect.
        return 1
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fileno)
    finally:
        # dup2 duplicated the descriptor onto stdout; the original is no longer needed (#6).
        os.close(devnull)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Main entry point for the `openbench` CLI."""
    code = _main(argv)
    if argv is None:  # the program itself, not a call from Python
        end_program(code)
    return code


def _main(argv: Sequence[str] | None) -> int:
    if argv is None:
        write_every_character()
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 2

    if (
        args.command == "cache"
        and args.cache_action == "prune"
        and args.older_than is None
        and args.provider is None
        and args.model is None
    ):
        parser.error(
            "openbench cache prune requires at least one filter: "
            "--older-than, --provider, or --model."
        )

    with safe_terminal():
        return _run_command(args)


def _run_command(args: argparse.Namespace) -> int:
    try:
        if args.command == "validate-dataset":
            if getattr(args, "quality_checks", False):
                return _handle_dataset_audit(args)
            if args.output is not None or args.format is not None:
                print(
                    "Note: --output and --format only apply with --quality-checks. "
                    "No report was written.",
                    file=sys.stderr,
                )
            return _handle_validate_dataset(args.dataset_path)
        if args.command == "evaluate":
            return _handle_evaluate(args)
        if args.command == "compare":
            return _handle_compare(
                results_args=args.results,
                output_arg=args.output,
            )
        if args.command == "list-datasets":
            return _handle_list_datasets(args)
        if args.command == "inspect-dataset":
            return _handle_inspect_dataset(args)
        if args.command == "dataset-stats":
            return _handle_dataset_stats(args)
        if args.command == "history":
            return _handle_history(args)
        if args.command == "export":
            return _handle_export(args)
        if args.command == "run":
            return _handle_run(args)
        if args.command == "runs":
            return _handle_runs(args)
        if args.command == "providers":
            return _handle_providers(args)
        if args.command == "doctor":
            return _handle_doctor(args)
        if args.command == "cache":
            return _handle_cache(args)
        if args.command == "metrics":
            return _handle_metrics(args)
        if args.command == "rank":
            return _handle_rank(args)
        if args.command == "plan":
            return _handle_plan(args)
        if args.command == "judge":
            return _handle_judge(args)
        if args.command == "import-dataset":
            return _handle_import_dataset(args)
        if args.command == "audit-contamination":
            return _handle_audit_contamination(args)
        if args.command == "dataset-card":
            return _handle_dataset_card(args)
        if args.command == "serve":
            return _handle_serve(args)
        if args.command == "plugins":
            return _handle_plugins(args)
        if args.command == "analyze":
            return _handle_analyze(args)
        if args.command == "preferences":
            return _handle_preferences(args)
        command = commands.find(args.command)
        if command is not None:
            return command.handle(args)
    except BrokenPipeError:
        # v0.4.0: output piped into a command that closed early (e.g. `| head`); exit quietly.
        return _exit_quietly_after_closed_stdout()
    except KeyboardInterrupt:  # v0.6.0: outside of a run, or pressed again while a run was stopping
        print("\nStopped.", file=sys.stderr)
        return EXIT_CODE
    except FileNotFoundError as exc:
        print(f"Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return 1
    except OpenBenchError as exc:
        print(f"Validation/Evaluation Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return 1
    except RecursionError:
        print("Validation/Evaluation Error: something in the input is nested too deeply to work with", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover
        if isinstance(exc, OSError) and _is_closed_pipe_error(exc):
            # Windows reports a closed stdout reader as OSError(EINVAL), not BrokenPipeError.
            return _exit_quietly_after_closed_stdout()
        # v0.4.0: messages are scrubbed of embedded credentials before printing.
        print(f"Unexpected Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
