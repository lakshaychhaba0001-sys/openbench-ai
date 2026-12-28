"""``openbench paste``: compare models from a chat window, without an API key (v0.6.0)."""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections.abc import Callable, Mapping
from itertools import count
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openbench.dataset import Dataset
    from openbench.evaluator import EvaluationConfig, Evaluator
    from openbench.metrics import BaseMetric
    from openbench.paste import AnswerFile

NAME = "paste"

_INTRO = """\
Open {model} in your browser or app. For each task:
  1. start a new chat, so that earlier tasks can't influence the answer;
  2. copy the task from here into the chat;
  3. copy the whole answer back.
Every answer is saved at once in {path}.
You can stop at any time. The same command goes on where you stopped."""


def register(subparsers: Any) -> None:
    from openbench.cli import _add_judge_arguments, _add_judge_timeout

    parser = subparsers.add_parser(
        NAME,
        help="v0.6.0: Paste a model's answers from a chat window and store them as a run. Needs no API key.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  openbench paste --tasks my_tasks/ --model-name \"Model A\"\n"
            "  openbench paste --tasks my_tasks/ --model-name \"Model A\" --redo refund\n"
            "  openbench paste --tasks my_tasks/ --model-name \"Model A\" --judge-model ollama=JUDGE"
        ),
    )
    parser.add_argument("--tasks", required=True, metavar="PATH",
                        help="v0.6.0: Your tasks: a folder of text files, or a JSONL file.")
    parser.add_argument("--model-name", required=True, metavar="NAME",
                        help="v0.6.0: The name of the model whose answers you paste, as you want to see it in reports.")
    parser.add_argument("--model-version", default=None, metavar="TEXT",
                        help="v0.6.0: Its version, if the chat tells you (default: unspecified).")
    parser.add_argument("--answers", default=None, metavar="FILE",
                        help="v0.6.0: The file that keeps the answers while you work "
                             "(default: pasted_answers/TASKS/MODEL.json, with a number after TASKS if another "
                             "test has a folder of that name).")
    parser.add_argument("--redo", nargs="+", default=[], metavar="TASK",
                        help="v0.6.0: Ask for these tasks again, for example after a wrong paste.")
    parser.add_argument("--note", default=None, metavar="TEXT",
                        help="v0.6.0: A remark about what this took, such as \"a tenth of my weekly limit\". "
                             "Reports show it as your own words. Without it you are asked once at the end.")
    parser.add_argument("--end-line", default=None, metavar="TEXT",
                        help="v0.6.0: The line that ends an answer (default: /end). Change it if an answer has such a line.")
    parser.add_argument("--metrics", nargs="+", default=None,
                        help="v0.6.0: Metrics to score with (default: accuracy when every task has a sample "
                             "answer; for tasks with a checklist, checklist_solved and checklist if you name a "
                             "judge model, otherwise none, so that people can mark them).")
    _add_judge_arguments(parser)
    _add_judge_timeout(parser)
    parser.add_argument("--pricing-file", default=None, metavar="FILE",
                        help="v0.6.0: Read the judge model's token prices from a JSON file keyed by model name.")
    parser.add_argument("--max-cost", type=float, default=None, metavar="AMOUNT",
                        help="v0.6.0: Stop before the first judge call if the judge could cost more than this, in the "
                             "currency of its prices. Your answers stay saved.")
    parser.add_argument("--experiments-dir", default=None,
                        help="v0.6.0: Directory of the stored runs (default: experiments).")


def handle(args: argparse.Namespace) -> int:
    from openbench.answer_import import answer_evaluator, judge_calls, store_answers
    from openbench.cli import _print_unmarked
    from openbench.commands._missing_marks import tell_missing_marks
    from openbench.commands.import_answers import _judge_addresses, _show_judge_calls
    from openbench.dataset import DatasetLoader
    from openbench.experiments import ExperimentManager
    from openbench.judging import JudgeOptionError
    from openbench.paste import (
        END_LINE,
        PasteSession,
        files_beside,
        in_reading_order,
        prompts_differ,
    )

    dataset = DatasetLoader.load(args.tasks)
    try:
        config = _scoring(args, dataset)
        read = _reader()
        end_line = END_LINE if args.end_line is None else args.end_line.strip()
        if not end_line or "\n" in end_line:
            raise _UsageError("--end-line must be one line that isn't empty.")
        unknown = [task for task in args.redo if task not in dataset.record_map]
        if unknown:
            raise _UsageError(f"--redo names a task that isn't in {args.tasks}: {', '.join(unknown)}.")
        file, place = _answer_file(args, dataset)
    except (JudgeOptionError, _UsageError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    # Anything that would stop the scoring has to stop here, before someone pastes for an hour.
    evaluator = answer_evaluator(dataset, config)
    addresses = _judge_addresses(evaluator)
    try:
        judges = _judges_to_come(args, evaluator, dataset, addresses)
    except JudgeOptionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    records = in_reading_order(dataset.records) if os.path.isdir(args.tasks) else dataset.records
    others, damaged = files_beside(file, records, place)
    for path in damaged:
        print(
            f"Note: {path} can't be read, so it is passed over. It belongs to another model, and the answers of "
            f"{file.model_name} aren't affected.", file=sys.stderr,
        )
    changed = prompts_differ(file, records)
    if changed:
        print(f"The text of these tasks changed since you answered them, so they are asked again: {', '.join(changed)}.")
    done = sum(file.is_done(r) for r in records)
    enough = _enough_tasks(len(records), 1 + max(1, sum(o.model_name != file.model_name for o in others)))
    if done < len(records) or args.redo:
        if enough:
            print(f"{enough}\n")
        for line in judges:
            print(line)
        print(_INTRO.format(model=file.model_name, path=file.path))
        if done:
            print(f"Done so far: {done} of {len(records)} tasks.")
    session = PasteSession(file, records, read=read, write=print, others=others, end_line=end_line, tasks=args.tasks)
    try:
        if not session.ask_all(args.redo):
            _say_where_it_stands(file, dataset)
            return 0
        if args.note is not None:
            file.note = args.note.strip()
            file.save()
        elif any(file.answer(r) is not None for r in records):
            session.ask_note()
    except (EOFError, KeyboardInterrupt):
        print("\nAn answer you hadn't finished isn't saved.")
        _say_where_it_stands(file, dataset)
        return 1

    answers = file.response_set(dataset)
    if not answers.responses:
        print("Every task was skipped, so there is nothing to store. Use --redo with the names of tasks to answer them.")
        return 1
    print()
    manager = ExperimentManager(experiments_root=args.experiments_dir)
    content = file.fingerprint(dataset, evaluator.config.to_dict())
    before = file.stored or {}
    # The same answers scored in the same way are stored once, so that no judge is paid twice.
    is_new = before.get("content") != content or not (manager.root / str(before.get("run_id")) / "config.json").exists()
    if is_new:
        plans = judge_calls(evaluator, dataset, [answers])
        if not _show_judge_calls(plans, addresses, args.max_cost):
            print("Your answers stay saved. Run the same command again with a higher limit or another judge.", file=sys.stderr)
            return 2
        if plans:
            print("The judge marks the answers now. If this fails, your answers stay saved. Run the same command again.")
            sys.stdout.flush()
        result = evaluator.evaluate(dataset, answers)
        for warning in result.warnings:
            print(f"Warning: {warning}", file=sys.stderr)
        file.stored = {
            "run_id": store_answers(manager, dataset, answers, result).run_id, "content": content,
            "tasks_checksum": dataset.checksum, "scoring": _scoring_key(evaluator.config),
        }
        file.save()
    assert file.stored is not None
    run_id = file.stored["run_id"]
    skipped = len(records) - len(answers.responses)
    print(f"{'Stored' if is_new else 'Nothing changed. These answers are already stored'} as {run_id}: "
          f"{len(answers.responses)} of {len(records)} tasks answered{f', {skipped} skipped' if skipped else ''}. "
          "Cost and time: not measured.", flush=True)
    record = manager.load_run_record(run_id)
    _print_unmarked(manager, record)
    unmarked = tell_missing_marks(
        manager, [record], judge_key=args.judge_api_key_env, experiments_dir=args.experiments_dir
    )
    print(_next_step(args, file, others, evaluator.metrics, dataset))
    return 1 if unmarked else 0


def _enough_tasks(tasks: int, models: int) -> str | None:
    """Say before the first paste how much these tasks can show, so that nobody works for nothing."""
    from openbench.commands.review import _too_few
    from openbench.verdict import _LOW_TASKS

    more = "You can add tasks at any time. The answers you have pasted are kept."
    few = _too_few(models, tasks)
    if few:
        return f"{few} With these tasks you can only look at the answers side by side. {more}"
    if tasks < _LOW_TASKS:
        return f"With {tasks} tasks, only a large difference between two models can show. {more}"
    return None


def _judges_to_come(
    args: argparse.Namespace, evaluator: Evaluator, dataset: Dataset, addresses: Mapping[str, str]
) -> list[str]:
    """Who will mark the answers, and where they go. Raises if ``--max-cost`` couldn't be kept."""
    from openbench.answer_import import judge_calls
    from openbench.evaluator import ModelResponseSet, ResponseItem
    from openbench.judging import JudgeOptionError, judge_key_notes, judge_metrics

    if args.max_cost is not None:
        if not (math.isfinite(args.max_cost) and args.max_cost >= 0):
            raise JudgeOptionError("--max-cost must be a number of 0 or more.")
        if not judge_metrics(evaluator.config.metric_names):
            raise JudgeOptionError("--max-cost limits what a judge can cost, and none is used here.")
    # The number of calls and the prices don't depend on what the answers say.
    all_answered = ModelResponseSet("answers", "", [ResponseItem(r.id, "an answer") for r in dataset.records])
    lines = []
    for plan in judge_calls(evaluator, dataset, [all_answered]):
        if plan.pricing is None and args.max_cost is not None:
            raise JudgeOptionError("--max-cost needs the judge's prices. Give them with --pricing-file.")
        where = f" at {addresses[plan.metric]}" if plan.metric in addresses else ""
        local = "this computer" in addresses.get(plan.metric, "")
        cost = "" if plan.pricing or local else " The cost isn't known, because no prices were given (--pricing-file)."
        lines.append(f"At the end, {plan.judge}{where} gets the tasks and the answers to mark them: up to {plan.calls} "
                     f"call(s).{cost}")
    lines += [f"Note: {note}" for note in judge_key_notes(evaluator.config)]
    return [*lines, ""] if lines else []


class _UsageError(ValueError):
    """A wrong option. The command exits with code 2."""


def _scoring(args: argparse.Namespace, dataset: Dataset) -> EvaluationConfig | None:
    """How to score the answers, or ``None`` to store them for people to mark."""
    from openbench.evaluator import EvaluationConfig
    from openbench.judging import (
        CHECKLIST_METRICS,
        judge_metrics,
        require_judge_model,
        with_judge,
        with_judge_timeout,
    )

    with_checklist = sum(bool(r.checklist) for r in dataset.records)
    with_answer = sum(r.has_reference for r in dataset.records)
    judge = any(v is not None for v in (
        args.judge_model, args.judge_endpoint, args.judge_api_key_env, args.pass_mark, args.judge_max_tokens,
    ))
    if args.metrics:
        names = list(args.metrics)
    elif with_checklist == len(dataset):
        if not judge:
            if args.pricing_file is not None:
                raise _UsageError("--pricing-file gives the judge's prices here. Name the judge with --judge-model.")
            return None
        names = list(CHECKLIST_METRICS)
    elif with_answer == len(dataset):
        names = ["accuracy"]
    else:
        raise _UsageError(
            f"{with_checklist} of {len(dataset)} tasks have a checklist and {with_answer} have a sample answer, so "
            "no metric can score all of them. Put the two kinds in separate folders and paste each on its own, or "
            "choose a metric with --metrics."
        )
    config = with_judge(
        EvaluationConfig(metric_names=names), model=args.judge_model, endpoint=args.judge_endpoint,
        api_key_env=args.judge_api_key_env, pass_mark=args.pass_mark, max_tokens=args.judge_max_tokens,
        pricing_file=args.pricing_file,
    )
    if args.pricing_file is not None and not judge_metrics(config.metric_names):
        raise _UsageError("--pricing-file gives the judge's prices here, and no selected metric uses a judge.")
    config = with_judge_timeout(config, args.timeout)
    require_judge_model(config)
    return config


def _reader() -> Callable[[], str]:
    """Read lines from the terminal or from a pipe.

    Without line editing, a terminal cuts every line after 1,024 characters on macOS and 4,096 on
    Linux, and says nothing. Importing ``readline`` makes ``input`` read without that limit, but
    only when the output goes to the terminal too.
    """
    if os.name == "posix" and sys.stdin.isatty():
        try:
            import readline
        except ImportError:
            readline = None  # type: ignore[assignment]
        if readline is None or not sys.stdout.isatty():
            why = "this Python was built without 'readline'" if readline is None else "its output is redirected"
            raise _UsageError(
                f"'openbench paste' can't read from this terminal, because {why}. Long lines would be cut off "
                "without a warning."
            )
        readline.set_auto_history(False)
    return input


def _answer_file(args: argparse.Namespace, dataset: Dataset) -> tuple[AnswerFile, str]:
    """Open the answer file of this model for this test, or prepare a new one. Also return its place."""
    from datetime import date
    from pathlib import Path

    from openbench.answer_import import UNSPECIFIED
    from openbench.cli import _slugify
    from openbench.paste import AnswerFile, choose_file, place_of

    name = " ".join(args.model_name.split())
    if not name:
        raise _UsageError("--model-name must not be empty.")
    version = (args.model_version or "").strip()
    copy, taken = None, False
    if args.answers:
        path = Path(args.answers)
        place = place_of(args.tasks, path)
    else:
        folder, file_name = _slugify(dataset.name), f"{_slugify(name)}.json"
        place = place_of(args.tasks, Path("pasted_answers", folder, file_name))
        path, copy, taken = choose_file(Path("pasted_answers"), folder, file_name, dataset.records, place)
    if not path.exists():
        file = AnswerFile(path, name, version or UNSPECIFIED, dataset.name, started=date.today().isoformat())
        file.belongs_to(dataset.records, place)
        if copy is not None and copy.model_name == name:
            file.take_over(copy)
            file.model_version = version or file.model_version
            file.save()
            print(f"The same tasks were answered from another folder, in {copy.path}. These answers are copied to {path}.")
        elif taken:
            print(f"Another test has a folder with the name {dataset.name!r}. Its answers stay as they are, and the ones "
                  f"for this test go to {path.parent}.")
        return file, place
    file = AnswerFile.load(path)
    if file.model_name != name:
        raise _UsageError(
            f"{path} holds the answers of {file.model_name!r}, not {name!r}. Write the name as before, or "
            "name another file with --answers."
        )
    if file.fit(dataset.records, place) == "other":
        raise _UsageError(
            f"{path} holds answers to other tasks, from the test {file.tasks_name!r}. Name another file with --answers."
        )
    file.belongs_to(dataset.records, place)
    file.model_version = version or file.model_version
    return file, place


def _scoring_key(config: EvaluationConfig) -> list[Any]:
    """What has to be the same for two runs to be compared. A judge's prices don't."""
    from openbench.judging import comparable_options

    options = config.to_dict().get("metric_options", {})
    return [sorted(config.metric_names), {name: comparable_options(value) for name, value in options.items()}]


def _say_where_it_stands(file: AnswerFile, dataset: Dataset) -> None:
    done = sum(file.is_done(r) for r in dataset.records)
    print(f"{done} of {len(dataset)} tasks done, saved in {file.path}. Run the same command again to go on.")


def _review_folder(dataset: Dataset) -> tuple[str, list[str]]:
    """A folder for marking that is still free, and the options that go with it.

    If an earlier review holds some of these tasks, its marks can be taken over.
    """
    from pathlib import Path

    from openbench.exceptions import OpenBenchError
    from openbench.review import TASKS_FILE, load_tasks

    earlier = None
    for number in count(1):
        name = "review" if number == 1 else f"review_{number}"
        if not Path(name).exists():
            break
        try:
            shown = {task["prompt"] for task in load_tasks(Path(name, TASKS_FILE))}
        except (OSError, ValueError, OpenBenchError):
            continue
        if shown & {record.prompt for record in dataset.records}:
            earlier = name
    return name, ["--marks-from", f"{earlier}/"] if earlier else ["--reviewers", "me"]


def _next_step(
    args: argparse.Namespace, file: AnswerFile, others: list[AnswerFile], metrics: list[BaseMetric], dataset: Dataset
) -> str:
    """The command that comes next, with the other models that were pasted for these tasks."""
    from openbench.shell import command_line

    assert file.stored is not None
    same_tasks = [o for o in others if o.stored and o.stored.get("tasks_checksum") == file.stored["tasks_checksum"]]
    ready = [o for o in same_tasks if o.stored and o.stored.get("scoring") == file.stored["scoring"]]
    lines = []
    for other in others:
        if other.stored and other not in ready:
            why = "scored in another way" if other in same_tasks else "stored before the tasks changed"
            lines.append(
                f"{other.model_name} was {why}, so the two can't be compared yet. Run this command for "
                f"{other.model_name} too, with the same options. Its answers are kept."
            )
    if not ready:
        lines.append("Next: run the same command with the --model-name of another model.")
        return "\n".join(lines)
    runs = [*(str(o.stored["run_id"]) for o in ready if o.stored), str(file.stored["run_id"])]
    folder = ["--experiments-dir", str(args.experiments_dir)] if args.experiments_dir else []

    def command(*words: str) -> str:
        return f"  {command_line(['openbench', *words])}"

    if len(dataset) == 1:
        lines.append("One task can't show which model is better, but it can show what each one kept and missed.")
    if not metrics:
        review, options = _review_folder(dataset)
        lines.append(
            "These tasks have a checklist, so a person or a judge model has to mark the answers.\n"
            "By hand, without seeing which model wrote what:\n"
            f"{command('review', 'create', '--runs', *runs, '--output', f'{review}/', *options, *folder)}\n"
            f"{command('review', 'mark', f'{review}/')}\n"
            f"{command('review', 'report', f'{review}/')}\n"
            "and then, with your own gap (0.1 is 10 percentage points):\n"
            f"{command('verdict', '--runs', *runs, '--gap', '0.1', '--people', f'{review}/report.json', *folder)}\n"
            "With a judge model: run this command again for each model, with --judge-model."
        )
        return "\n".join(lines)
    metric = next((m.name for m in metrics if m.score_kind == "binary"), None)
    if metric is None:
        lines.append(f"Next:\n{command('runs', 'compare', *runs, *folder)}")
        return "\n".join(lines)
    lines.append(
        "Next, with the smallest difference that matters to you as the gap (0.1 is 10 percentage points):\n"
        f"{command('verdict', '--runs', *runs, '--metric', metric, '--gap', '0.1', *folder)}"
    )
    return "\n".join(lines)
