"""``openbench runs resume`` for a judge's marks: ask again, or let another judge mark everything (v0.6.0)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openbench.experiments import ExperimentManager, ExperimentRecord
    from openbench.missing_marks import JudgePlan, MarkedRun


def handle(args: argparse.Namespace, manager: ExperimentManager) -> int:
    from openbench.exceptions import ConfigurationError
    from openbench.experiments import evaluation_config_from_record
    from openbench.interrupt import EXIT_CODE, finish_on_ctrl_c
    from openbench.judging import judge_key_notes
    from openbench.missing_marks import _members, mark_missing, mark_with_another_judge

    problem = None
    if args.key_env_name is not None:
        problem = ("--api-key-env is for the model, and the model isn't asked here. The judge's key goes with "
                   "--judge-api-key-env.")
    elif args.missing_marks and args.judge_model:
        problem = ("another judge marks all answers, so that the marks of two judges are never mixed in one run. "
                   "Leave out --missing-marks.")
    elif not args.judge_model and (args.judge_endpoint or args.pricing_file):
        problem = "--judge-endpoint and --pricing-file go with --judge-model."
    if problem:
        print(f"Error: {problem}", file=sys.stderr)
        return 2
    new = args.run_id
    if args.missing_marks:
        from openbench.cli import _may_resume

        with suppress(KeyError):  # said below
            if not _may_resume(_members(manager, args.run_id), None, args):
                return 2
    try:
        with finish_on_ctrl_c() as stop:
            if args.missing_marks:
                config = evaluation_config_from_record(
                    _members(manager, args.run_id)[0], judge_api_key_env=args.judge_api_key_env
                )
                _tell_key_notes(judge_key_notes(config))
                runs = mark_missing(
                    manager, args.run_id, judge_api_key_env=args.judge_api_key_env, max_cost=args.max_cost,
                    timeout_seconds=args.timeout,
                )
            else:
                new, runs = mark_with_another_judge(
                    manager, args.run_id, args.judge_model, judge_endpoint=args.judge_endpoint,
                    judge_api_key_env=args.judge_api_key_env, pricing_file=args.pricing_file, max_cost=args.max_cost,
                    timeout_seconds=args.timeout,
                    on_plan=lambda plan: _tell_plan(args.run_id, plan),
                )
    except KeyboardInterrupt:  # pressed again, and not while a request was on its way
        again = ["--missing-marks"]
        if args.judge_model:
            again = ["--judge-model", args.judge_model]
            again += ["--judge-endpoint", args.judge_endpoint] if args.judge_endpoint else []
            again += ["--pricing-file", str(args.pricing_file)] if args.pricing_file else []
        again += ["--max-cost", str(args.max_cost)] if args.max_cost is not None else []
        print("\nStopped. Clear replies of the judge are kept.\n"
              f"To go on without paying for them again: {_command(args, args.run_id, *again)}", file=sys.stderr)
        return EXIT_CODE
    except KeyError as exc:
        print(f"Error: {exc.args[0]}", file=sys.stderr)
        return 1
    except ConfigurationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    still_open = _count_open(manager, new) if stop.requested else 0
    if still_open:
        marked = sum(run.asked - run.still_missing for run in runs)
        what = "missing marks are stored" if args.missing_marks else "answers are marked and stored"
        print(f"Stopped. {marked:,} of {marked + still_open:,} {what} in {new}.", file=sys.stderr)
        print(("To go on without paying for them again: " if marked else "To go on: ")
              + _command(args, new, "--missing-marks"), file=sys.stderr)
        return EXIT_CODE
    if args.missing_marks:
        return _tell_again(args, runs, manager)
    missing = sum(run.still_missing for run in runs)
    print(f"{args.judge_model} was given all {sum(run.asked for run in runs):,} answers of {args.run_id}. "
          f"The marks are stored as {new}" + (f", and {missing:,} {_have(missing)} none." if missing else "."))
    print(f"{args.run_id} stays as it is. Only compare {new} with runs that the same judge marked.")
    stopped = _tell_limit(args, runs, new)
    return 1 if missing or stopped else 0


def _count_open(manager: ExperimentManager, run_or_group_id: str) -> int:
    from openbench.missing_marks import _members, answers_without_mark

    evaluations = [manager.load_evaluation(record.run_id) for record in _members(manager, run_or_group_id)]
    return sum(len(set().union(*answers_without_mark(evaluation).values())) for evaluation in evaluations)


def _tell_key_notes(notes: list[str]) -> None:
    for note in notes:
        print(f"Note: {note}", file=sys.stderr)


def _tell_plan(run_id: str, plan: JudgePlan) -> None:
    """Before the first request: where the answers go, how many calls, and what they can cost."""
    from openbench.commands.import_answers import _judge_addresses, _show_judge_calls

    judges = " and ".join(dict.fromkeys(call.judge for call in plan.calls))
    print(f"This sends all answers of {run_id}, with their tasks, to {judges}. The model isn't asked.", file=sys.stderr)
    _tell_key_notes(plan.key_notes)
    _show_judge_calls(plan.calls, _judge_addresses(plan.evaluator), None)
    if plan.old_limit and plan.max_cost is None:
        print(f"The cost limit of {run_id}, {plan.old_limit}, doesn't count for this judge. Set one with --max-cost.",
              file=sys.stderr)
    sys.stderr.flush()


def _command(args: argparse.Namespace, run_id: str, *options: str) -> str:
    """The next command to paste, for the same key variable and folder of runs."""
    from openbench.shell import command_line

    key = ["--judge-api-key-env", args.judge_api_key_env] if args.judge_api_key_env else []
    folder = ["--experiments-dir", args.experiments_dir] if args.experiments_dir else []
    slow = ["--timeout", f"{args.timeout:g}"] if args.timeout is not None else []
    return command_line(["openbench", "runs", "resume", run_id, *options, *key, *slow, *folder])


def other_marks_lines(runs: Sequence[str], experiments_dir: str | None, *, another: str | None = None) -> list[str]:
    """What gets missing marks when the same judge would only repeat itself. ``another`` names another judge."""
    from openbench.missing_marks import NO_USE_ASKING_AGAIN
    from openbench.shell import command_line

    folder = ["--experiments-dir", str(experiments_dir)] if experiments_dir else []
    if another is None:
        command = command_line(["openbench", "runs", "resume", runs[0], "--judge-model", "PROVIDER=NAME", *folder])
        another = f"To let another judge mark all answers, for every run you compare: {command}"
    people = command_line(["openbench", "review", "create", "--runs", *runs, "--output", "review", *folder])
    return [NO_USE_ASKING_AGAIN, another, "To mark the answers yourself"
            + (", name every run you compare" if len(runs) == 1 else "") + f": {people}"]


def tell_missing_marks(
    manager: ExperimentManager, records: Sequence[ExperimentRecord], *, judge_key: str | None, experiments_dir: str | None
) -> bool:
    """For answers from elsewhere: say how to get the marks that these stored runs miss. ``False`` if none does."""
    from openbench.cli import _print_ask_judge_again
    from openbench.missing_marks import asking_again_can_help
    from openbench.run_marks import answers_without_marks, scored_answers

    missing = [record.run_id for record in records if answers_without_marks(scored_answers(record)) is not None]
    again = [run_id for run_id in missing if asking_again_can_help(manager, run_id)]
    for run_id in again:
        _print_ask_judge_again(manager, run_id, [], judge_key, experiments_dir)
    if len(again) < len(missing):
        print("\n".join(other_marks_lines(
            [record.run_id for record in records], experiments_dir,
            another="To let another judge mark all answers, use the same command with another --judge-model.",
        )), file=sys.stderr)
    return bool(missing)


def _have(count: int) -> str:
    return "has" if count == 1 else "have"


def _tell_again(args: argparse.Namespace, runs: list[MarkedRun], manager: ExperimentManager) -> int:
    from openbench.missing_marks import asking_again_can_help

    run_id = args.run_id
    if not runs:
        print(f"Every answer of {run_id} has its marks, so the judge wasn't asked.")
        return 0
    for run in runs:
        marked = run.asked - run.still_missing
        print(f"{run.record.run_id}: {run.asked:,} {'answer' if run.asked == 1 else 'answers'} had no mark. "
              f"{marked:,} {_have(marked)} one now"
              + (f", and {run.still_missing:,} still {_have(run.still_missing)} none." if run.still_missing else "."))
    missing = any(run.still_missing for run in runs)
    if _tell_limit(args, runs, run_id):
        return 1
    if missing and not asking_again_can_help(manager, run_id):
        print("\n".join(other_marks_lines([run_id], args.experiments_dir)))
    elif missing:
        print("Asking once more can help if requests failed. If the judge's replies can't be used, let another judge "
              "mark all answers, for every run you compare: " + _command(args, run_id, "--judge-model", "PROVIDER=NAME"))
    return 1 if missing else 0


def _tell_limit(args: argparse.Namespace, runs: list[MarkedRun], run_id: str) -> bool:
    from openbench.performance import format_cost_amount

    limit: dict[str, Any] | None = runs[-1].cost_limit
    if not limit or not limit["stopped"]:
        return False
    print(f"Stopped by the cost limit: {limit['stopped']}.\n"
          f"  Used: {format_cost_amount(round(limit['used_in_all'], 6))} of {format_cost_amount(limit['limit'])} "
          f"{limit['currency']}. To go on: {_command(args, run_id, '--missing-marks', '--max-cost', 'LIMIT')}, with a "
          "limit that includes what was used.", file=sys.stderr)
    return True
