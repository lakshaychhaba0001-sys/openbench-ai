"""``openbench import-answers``: score and store answers that another tool made (v0.6.0)."""

from __future__ import annotations

import argparse
import math
import sys
from typing import Any

from openbench.terminal import on_one_line

NAME = "import-answers"


def register(subparsers: Any) -> None:
    from openbench.answer_import import FORMATS
    from openbench.cli import _add_judge_arguments, _add_judge_timeout

    parser = subparsers.add_parser(
        NAME,
        help="v0.6.0: Read finished answers from a CSV, a JSONL, a text or a Promptfoo output file and store a run per model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  openbench import-answers answers.csv --format csv --tasks my_tasks/ --judge-model ollama=<judge>\n"
            "  openbench import-answers table.csv --format csv --tasks my_tasks/ --answer-field \"Answer A\" \"Answer B\"\n"
            "  openbench import-answers chat.txt --format text --tasks my_tasks/ --model-name \"Model A\" --dry-run\n"
            "  openbench import-answers results.json --format promptfoo --tasks my_tasks/ --dry-run"
        ),
    )
    parser.add_argument("file", metavar="FILE", help="v0.6.0: The file with the answers. It is only read.")
    parser.add_argument("--format", required=True, choices=FORMATS,
                        help="v0.6.0: What the file is. text is one text with a line such as \"Task 3\" before each "
                             "answer, for example from one chat. promptfoo is Promptfoo's .json or .jsonl output.")
    parser.add_argument("--tasks", required=True, metavar="PATH",
                        help="v0.6.0: Your tasks: a folder of text files, or a JSONL file.")
    parser.add_argument("--id-field", default=None, metavar="NAME",
                        help="v0.6.0: The column with the task's ID (default: task_id or id). For Promptfoo, the "
                             "variable or metadata field with it.")
    parser.add_argument("--question-field", default=None, metavar="NAME",
                        help="v0.6.0: The column with the task's text, for a file without IDs (default: question or "
                             "prompt). It has to be the text word for word.")
    parser.add_argument("--model-field", default=None, metavar="NAME",
                        help="v0.6.0: The column with the model's name (default: model or model_name).")
    parser.add_argument("--answer-field", nargs="+", default=[], metavar="NAME",
                        help="v0.6.0: The column with the answer (default: answer, response or output). For a table "
                             "with one column for each model, name them all.")
    parser.add_argument("--model-name", nargs="+", default=[], metavar="NAME",
                        help="v0.6.0: Name of the model, when all answers in the file come from one, or a name for each "
                             "--answer-field, in the same order (default: the names of the columns).")
    parser.add_argument("--prompt", default=None, metavar="LABEL",
                        help="v0.6.0: For Promptfoo: read only the results of the prompt with this label or ID.")
    parser.add_argument("--metrics", nargs="+", default=None,
                        help="v0.6.0: Metrics to score with (default: checklist_solved checklist when every task has a "
                             "checklist and a judge is named, exact_match accuracy keyword_coverage when every task has "
                             "a sample answer and no checklist, otherwise none: the answers are stored for people to mark).")
    _add_judge_arguments(parser)
    _add_judge_timeout(parser)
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
        with_judge_timeout,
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
        max_tokens=args.judge_max_tokens,
        pricing_file=args.pricing_file,
    )
    config = with_judge_timeout(config, args.timeout)
    require_judge_model(config)
    if args.max_cost is not None and not judge_metrics(config.metric_names):
        raise JudgeOptionError("--max-cost limits what a judge can cost, and none is used here.")
    for note in judge_key_notes(config):
        print(f"Note: {note}", file=sys.stderr)
    return config if names else None


def _show_what_was_read(imported: Any, file: str, dataset: Any) -> None:
    """Say what was found in the file, so that a wrong column is seen before it is stored."""
    from pathlib import Path

    tasks = [record.id for record in dataset.records]
    prompts = {record.id: record.prompt for record in dataset.records}
    what = "Its parts" if imported.task_lines else "Rows"
    print(f"Read from {Path(file).name}. {what} were matched to your tasks by {imported.matched_by}.")
    for answers in imported.response_sets:
        found = answers.response_map
        missing = [task for task in tasks if task not in found]
        column = answers.inference_config["import"].get("column")
        print(f"  {answers.model_name}" + (f", from the column {column!r}" if column not in (None, answers.model_name) else ""))
        print(f"    answers to {len(found)} of {len(tasks)} tasks"
              + (f", none to {_some(missing)}" if missing else ""))
        if imported.task_lines:  # a number can be read in two ways, so every match is shown
            for line, task in imported.task_lines:
                print(f"    {on_one_line(line)} is {on_one_line(task)}: {_end_of(prompts[task])}")
                print(f"      its answer: {_start_of(found[task]) if task in found else 'none'}")
            continue
        first = next(task for task in tasks if task in found)
        print(f"    the first, to {on_one_line(first)}: {_start_of(found[first])}")


def _some(names: list[str], limit: int = 5) -> str:
    return ", ".join(map(on_one_line, names[:limit])) + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _start_of(text: str, limit: int = 70) -> str:
    """The start of an answer on one line. ``repr`` keeps a terminal from acting on what is in it."""
    line = " ".join(text.split())
    return repr(line if len(line) <= limit else line[:limit].rstrip() + "...") if line else "(an empty reply)"


def _end_of(text: str, limit: int = 70) -> str:
    """The end of a task, because tasks often start with the same instructions and end with the question."""
    line = " ".join(text.split())
    return repr(line if len(line) <= limit else "..." + line[-limit:].lstrip())


def _judge_addresses(evaluator: Any) -> dict[str, str]:
    """Where each metric's judge gets the tasks and the answers."""
    from openbench.pick import _where
    from openbench.security import sanitize_error_message

    found = {}
    for metric in evaluator.metrics:
        judge = getattr(getattr(metric, "checklist_judge", None), "model", None) or getattr(metric, "judge", None)
        if judge is not None:
            found[metric.name] = sanitize_error_message(_where(judge))
    return found


def _next_steps(run_ids: list[str], config: Any, dataset: Any, experiments_dir: str | None) -> list[str]:
    """The commands that go on from the stored runs."""
    from openbench.itemscores import metric_score_kind
    from openbench.shell import command_line

    def command(*words: str) -> str:
        folder = ["--experiments-dir", experiments_dir] if experiments_dir else []
        return "  " + command_line(["openbench", *words, *folder])

    review = command("review", "create", "--runs", *run_ids, "--output", "review/")
    if config is None:
        lines = []
        if any(record.checklist for record in dataset.records):
            lines += ["Next, let people mark the answers:", review]
        return [*lines, "To score them instead, run this command again with --judge-model or --metrics."]

    names = config.metric_names
    solved = next((name for name in ("checklist_solved", "accuracy", *names)
                   if name in names and metric_score_kind(name) == "binary"), None)
    lines = []
    if len(run_ids) < 2:
        lines += ["Next, look at the answers one by one:", command("runs", "show", run_ids[0]),
                  "Import another model's answers to the same tasks to compare the two."]
    elif solved is not None:
        metric = [] if solved == "checklist_solved" else ["--metric", solved]
        lines += ["Next, compare the models (0.1 is a gap of 10 percentage points; choose the one that matters to you):",
                  command("verdict", "--runs", *run_ids, "--gap", "0.1", *metric)]
    else:
        lines += ["Next, compare the models:", command("rank", "--runs", *run_ids, "--metric", names[0])]
    if "checklist_solved" in names:
        lines += ["To check the judge against people:", review]
    return lines


def _show_judge_calls(plans: list[Any], addresses: dict[str, str], max_cost: float | None) -> bool:
    """Print the judge calls to come. Return whether they stay within the limit."""
    from openbench.judging import JudgeOptionError, judge_cost
    from openbench.performance import format_cost_amount

    spent: dict[str, float] = {}
    for plan in plans:
        line = f"Judge calls ({plan.metric}): {plan.calls} with {plan.judge}"
        if plan.metric in addresses:
            line += f", at {addresses[plan.metric]}"
        if plan.pricing is not None:
            cost = judge_cost(plan)
            spent[plan.pricing.currency] = spent.get(plan.pricing.currency, 0.0) + cost
            line += f", at most about {format_cost_amount(cost)} {plan.pricing.currency} at your prices"
        elif plan.calls:
            line += ". The cost isn't known, because no prices were given (--pricing-file)"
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
    from openbench.cli import _print_unmarked
    from openbench.commands._missing_marks import tell_missing_marks
    from openbench.dataset import DatasetLoader
    from openbench.experiments import ExperimentManager
    from openbench.judging import JudgeOptionError
    from openbench.run_marks import scored_answers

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
        id_field=args.id_field, question_field=args.question_field, model_field=args.model_field,
        answer_fields=args.answer_field, model_names=args.model_name, prompt_label=args.prompt,
    )
    _show_what_was_read(imported, args.file, dataset)
    sys.stdout.flush()
    for note in imported.notes:
        print(f"Note: {note}", file=sys.stderr)

    evaluator = answer_evaluator(dataset, config)
    plans = judge_calls(evaluator, dataset, imported.response_sets)
    for warning in _own_judge_warnings(imported.response_sets, plans):
        print(f"Warning: {warning}", file=sys.stderr)
    try:
        within = _show_judge_calls(plans, _judge_addresses(evaluator), args.max_cost)
    except JudgeOptionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if not within:
        return 2
    if args.dry_run:
        print("Dry run: no judge was called and nothing was stored.")
        return 0

    # Everything is scored before anything is stored, so a judge that fails leaves no half import.
    results = evaluator.evaluate_multiple(dataset, imported.response_sets)
    manager = ExperimentManager(experiments_root=args.experiments_dir)
    records = []
    for answers, result in zip(imported.response_sets, results, strict=True):
        if config is not None:
            for warning in result.warnings:
                print(f"Warning [{result.model_name}]: {warning}", file=sys.stderr)
        record = store_answers(manager, dataset, answers, result)
        records.append(record)
        counts = scored_answers(record)
        scores = ", ".join(
            f"{name} {counts[name].text(f'{score:.3f}') if name in counts else f'{score:.3f}'}"
            for name, score in record.aggregate_scores.items()
        )
        print(f"Stored {record.model_name} as {record.run_id}" + (f": {scores}" if scores else ""), flush=True)
        _print_unmarked(manager, record)
    if config is not None and any(result.missing_response_ids for result in results):
        print("These scores count a missing answer as 0. A verdict leaves that task out for every model.")
    unmarked = tell_missing_marks(
        manager, records, judge_key=args.judge_api_key_env, experiments_dir=args.experiments_dir
    )
    print("\n".join(_next_steps([record.run_id for record in records], config, dataset, args.experiments_dir)))
    return 1 if unmarked else 0
