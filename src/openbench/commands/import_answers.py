"""``openbench import-answers``: score and store answers that another tool made (v0.6.0)."""

from __future__ import annotations

import argparse
import math
import shlex
import sys
from typing import Any

NAME = "import-answers"


def register(subparsers: Any) -> None:
    from openbench.answer_import import FORMATS
    from openbench.cli import _add_judge_arguments

    parser = subparsers.add_parser(
        NAME,
        help="v0.6.0: Read finished answers from a CSV, a JSONL or a Promptfoo output file and store a run per model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  openbench import-answers answers.csv --format csv --tasks my_tasks/ --judge-model ollama=<judge>\n"
            "  openbench import-answers results.json --format promptfoo --tasks my_tasks/ --dry-run"
        ),
    )
    parser.add_argument("file", metavar="FILE", help="v0.6.0: The file with the answers. It is only read.")
    parser.add_argument("--format", required=True, choices=FORMATS,
                        help="v0.6.0: What the file is. promptfoo is Promptfoo's .json or .jsonl output.")
    parser.add_argument("--tasks", required=True, metavar="PATH",
                        help="v0.6.0: Your tasks: a task folder or a JSONL dataset.")
    parser.add_argument("--id-field", default=None, metavar="NAME",
                        help="v0.6.0: The column with the task's ID (default: task_id or id). For Promptfoo, the "
                             "variable or metadata field with it.")
    parser.add_argument("--model-field", default=None, metavar="NAME",
                        help="v0.6.0: The column with the model's name (default: model or model_name).")
    parser.add_argument("--answer-field", default=None, metavar="NAME",
                        help="v0.6.0: The column with the answer (default: answer, response or output).")
    parser.add_argument("--model-name", default=None, metavar="NAME",
                        help="v0.6.0: Name of the model, when all answers in the file come from one.")
    parser.add_argument("--prompt", default=None, metavar="LABEL",
                        help="v0.6.0: For Promptfoo: read only the results of the prompt with this label or ID.")
    parser.add_argument("--metrics", nargs="+", default=None,
                        help="v0.6.0: Metrics to score with (default: checklist_solved checklist when every task has a "
                             "checklist and a judge is named, exact_match accuracy keyword_coverage when every task has "
                             "an answer and no checklist, otherwise none: the answers are stored for people to mark).")
    _add_judge_arguments(parser)
    parser.add_argument("--pricing-file", default=None, metavar="FILE",
                        help="v0.6.0: JSON file with token prices, for the cost estimate of the judge.")
    parser.add_argument("--max-cost", type=float, default=None, metavar="AMOUNT",
                        help="v0.6.0: Stop before the first judge call if the judge could cost more than this, in the "
                             "currency of its prices.")
    parser.add_argument("--dry-run", action="store_true",
                        help="v0.6.0: Read and match the answers and count the judge calls, but call and store nothing.")
    parser.add_argument("--experiments-dir", default=None,
                        help="v0.6.0: Directory of the stored runs (default: experiments).")


def _config(args: argparse.Namespace, dataset: Any) -> Any:
    """What to score with, or ``None`` to store the answers unmarked."""
    from openbench.evaluator import DEFAULT_METRIC_NAMES, EvaluationConfig
    from openbench.judging import (
        CHECKLIST_METRICS,
        JudgeOptionError,
        judge_key_notes,
        judge_metrics,
        require_judge_model,
        with_judge,
    )

    names = args.metrics
    if names is None:
        if args.judge_model is not None:
            if not all(record.checklist for record in dataset.records):
                raise JudgeOptionError(
                    "not every task has a checklist for the judge to mark. Say what to score with --metrics, "
                    "for example --metrics llm_judge."
                )
            names = CHECKLIST_METRICS
        elif all(record.has_reference and not record.checklist for record in dataset.records):
            names = DEFAULT_METRIC_NAMES
        else:
            names = ()
    config = with_judge(
        EvaluationConfig(metric_names=list(names)),
        model=args.judge_model,
        endpoint=args.judge_endpoint,
        api_key_env=args.judge_api_key_env,
        pass_mark=args.pass_mark,
        pricing_file=args.pricing_file,
    )
    require_judge_model(config)
    if args.max_cost is not None and not judge_metrics(config.metric_names):
        raise JudgeOptionError("--max-cost limits what a judge can cost, and none is used here.")
    for note in judge_key_notes(config):
        print(f"Note: {note}", file=sys.stderr)
    return config if names else None


def _show_judge_calls(plans: list[Any], max_cost: float | None) -> bool:
    """Print the judge calls to come. Return whether they stay within the limit."""
    from openbench.judging import JudgeOptionError, judge_cost
    from openbench.performance import format_cost_amount

    spent: dict[str, float] = {}
    for plan in plans:
        line = f"Judge calls ({plan.metric}): {plan.calls} with {plan.judge}"
        if plan.pricing is not None:
            cost = judge_cost(plan)
            spent[plan.pricing.currency] = spent.get(plan.pricing.currency, 0.0) + cost
            line += f", at most about {format_cost_amount(cost)} {plan.pricing.currency} at your prices"
        print(line, file=sys.stderr, flush=True)
    if max_cost is None or not plans:
        return True
    if any(plan.pricing is None for plan in plans) or len(spent) > 1:
        raise JudgeOptionError("--max-cost needs the judge's prices, in one currency. Give them with --pricing-file.")
    (currency, total), = spent.items()
    if total <= max_cost:
        return True
    print(
        f"Error: the judge could cost {format_cost_amount(total)} {currency}, more than --max-cost "
        f"{format_cost_amount(max_cost)}. Nothing was called or stored.",
        file=sys.stderr,
    )
    return False


def _own_judge_warnings(response_sets: Any, plans: list[Any]) -> list[str]:
    """Models that also mark their own answers, by the ID that Promptfoo gives a model.

    The metrics compare the judge with the model's name, and that may be a label here.
    """
    judges = {plan.judge.split("/", 1)[1] for plan in plans}
    return [
        f"{answers.model_name!r} is also the judge ({judge}). Judges tend to prefer their own answers; use "
        "a different judge model."
        for answers in response_sets
        for judge in sorted(judges)
        if str(answers.inference_config["import"].get("provider_id", "")).lower().endswith(f":{judge.lower()}")
    ]


def handle(args: argparse.Namespace) -> int:
    from openbench.answer_import import answer_evaluator, judge_calls, read_answers, store_answers
    from openbench.dataset import DatasetLoader
    from openbench.experiments import ExperimentManager
    from openbench.judging import JudgeOptionError

    if args.max_cost is not None and not (math.isfinite(args.max_cost) and args.max_cost >= 0):
        print("Error: --max-cost must be a number of 0 or more.", file=sys.stderr)
        return 2
    dataset = DatasetLoader.load(args.tasks)
    try:
        config = _config(args, dataset)
    except JudgeOptionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    imported = read_answers(
        args.file, args.format, dataset,
        id_field=args.id_field, model_field=args.model_field, answer_field=args.answer_field,
        model_name=args.model_name, prompt_label=args.prompt,
    )
    for note in imported.notes:
        print(f"Note: {note}", file=sys.stderr)

    evaluator = answer_evaluator(dataset, config)
    plans = judge_calls(evaluator, dataset, imported.response_sets)
    for warning in _own_judge_warnings(imported.response_sets, plans):
        print(f"Warning: {warning}", file=sys.stderr)
    try:
        within = _show_judge_calls(plans, args.max_cost)
    except JudgeOptionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if not within:
        return 2
    total = len(dataset)
    if args.dry_run:
        for answers in imported.response_sets:
            print(f"{answers.model_name}: answers to {len(answers.responses)} of {total} tasks")
        print("Dry run: no judge was called and nothing was stored.")
        return 0

    # Everything is scored before anything is stored, so a judge that fails leaves no half import.
    results = evaluator.evaluate_multiple(dataset, imported.response_sets)
    manager = ExperimentManager(experiments_root=args.experiments_dir)
    run_ids = []
    for answers, result in zip(imported.response_sets, results, strict=True):
        if config is not None:
            for warning in result.warnings:
                print(f"Warning [{result.model_name}]: {warning}", file=sys.stderr)
        record = store_answers(manager, dataset, answers, result)
        run_ids.append(record.run_id)
        scores = ", ".join(f"{name} {score:.3f}" for name, score in record.aggregate_scores.items())
        print(f"{record.run_id}  {record.model_name}: answers to {record.completed_items} of {total} tasks"
              + (f"; {scores}" if scores else ""))
    runs = " ".join(run_ids)
    folder = f" --experiments-dir {shlex.quote(args.experiments_dir)}" if args.experiments_dir else ""
    review = f"openbench review create --runs {runs} --output review/{folder}"
    if config is None:
        print("Stored without marks. To score the answers, run this command again with --judge-model or --metrics.")
        if any(record.checklist for record in dataset.records):
            print("To let people mark them:")
            print(f"  {review}")
    elif "checklist_solved" in config.metric_names:
        print("To check the judge against people:")
        print(f"  {review}")
        if len(run_ids) > 1:
            print("To compare the models (choose your own gap):")
            print(f"  openbench verdict --runs {runs} --gap 0.1{folder}")
    return 0
