"""``openbench suite``: run a test that is kept in a file, and compare its models (v0.6.0)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from openbench.shell import command_line

if TYPE_CHECKING:
    from openbench.experiments import ExperimentManager
    from openbench.pick import PickResult
    from openbench.suite import SuiteTest

NAME = "suite"
_MADE_BY = "openbench suite report"
_ACTIONS = ("run", "report", "check")
_OUTSIDE_HELP = (
    "v0.6.0: Take paths in the test file that lead out of its folder. Without it, the command stops and names the "
    "path. Look at the file first if someone else made it."
)


def register(subparsers: Any) -> None:
    from openbench.confirm import YES_HELP
    from openbench.output_file import OVERWRITE_HELP

    parser = subparsers.add_parser(
        NAME,
        help="v0.6.0: Keep a test in a file, run it the same way every time and compare its models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  openbench suite run support.json --dry-run\n"
            "  openbench suite run support.json\n"
            "  openbench suite report support.json --output report.html\n"
            "  openbench suite check support.json"
        ),
    )
    actions = parser.add_subparsers(dest="suite_command", required=True, metavar="ACTION")
    _suggest_run(parser)

    run = actions.add_parser(
        "run", help="v0.6.0: Ask every model of the test all of its tasks, and say which did better.",
    )
    run.add_argument("suite_file", metavar="FILE", help="v0.6.0: The test file (JSON, or YAML with the config extra).")
    run.add_argument("--dry-run", action="store_true",
                     help="v0.6.0: Show the requests, the judge calls, the highest cost and who gets the tasks, then "
                          "stop. Nothing is sent.")
    run.add_argument("--yes", action="store_true",
                     help=f"{YES_HELP} Also says that a key may go where the test file sends it. A script needs it "
                          "for that when the address isn't the provider's own.")
    run.add_argument("--allow-outside", action="store_true", help=_OUTSIDE_HELP)
    again = run.add_mutually_exclusive_group()
    again.add_argument("--go-on", action="store_true",
                       help="v0.6.0: Finish a run that didn't say how it ended, for example because the computer went "
                            "off. Make sure that it isn't still running in another window: both would then be paid for.")
    again.add_argument("--restart", action="store_true",
                     help="v0.6.0: Ask every model everything again, also if the last run was stopped. Without it, a "
                          "stopped run is finished, and its answers aren't asked for again.")
    run.add_argument("--concurrency", type=int, default=1, help="v0.6.0: Requests at the same time (default: 1).")
    run.add_argument("--timeout", type=float, default=None,
                     help="v0.6.0: Seconds to wait for one reply (default: 30). The judge gets as long, and never less "
                          "than 30, unless the test file gives it a timeout_seconds of its own.")
    run.add_argument("--max-requests-per-minute", type=float, default=None,
                     help="v0.6.0: Upper limit on requests per minute, for each model.")
    run.add_argument("--use-cache", action="store_true",
                     help="v0.6.0: Take stored answers where there are any. By default the models are asked again, "
                          "because a stored answer can't show that a model changed.")
    run.add_argument("--cache-dir", default=None, help="v0.6.0: Directory of the stored answers, for --use-cache.")
    run.add_argument("--experiments-dir", default=None,
                     help="v0.6.0: Directory for the stored runs (default: experiments).")

    report = actions.add_parser(
        "report", help="v0.6.0: Compare the models of the test's last run. Calls no model.",
    )
    report.add_argument("suite_file", metavar="FILE", help="v0.6.0: The test file.")
    report.add_argument("--allow-outside", action="store_true", help=_OUTSIDE_HELP)
    report.add_argument("--experiments-dir", default=None,
                        help="v0.6.0: Directory of the stored runs (default: experiments).")
    report.add_argument("--output", default=None, help="v0.6.0: Write the report to this file instead of stdout.")
    report.add_argument("--overwrite", action="store_true", help=OVERWRITE_HELP)
    report.add_argument("--format", choices=["markdown", "json", "html"], default=None,
                        help="v0.6.0: Report format. Default: chosen from the --output extension (.html/.htm, .json), "
                             "otherwise markdown.")

    check = actions.add_parser(
        "check", help="v0.6.0: Fail if a model of the last run is worse than the baseline. Calls no model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "exit codes:\n"
            "  0  every candidate is better than the baseline, or not worse by the gap or more\n"
            "  1  a candidate is worse\n"
            "  2  it can't be checked: a wrong file, no matching run, or answers are missing, or marks that matter\n"
            "  3  not settled yet (see --not-settled)"
        ),
    )
    check.add_argument("suite_file", metavar="FILE", help="v0.6.0: The test file. It has to name a baseline.")
    check.add_argument("--not-settled", choices=["ok", "fail"], default=None,
                       help="v0.6.0: What to do when the tasks don't settle it: 'ok' exits with 0, 'fail' with 1. "
                            "Default: exit code 3. Missing answers, or marks that matter, never count as ok.")
    check.add_argument("--allow-outside", action="store_true", help=_OUTSIDE_HELP)
    check.add_argument("--experiments-dir", default=None,
                       help="v0.6.0: Directory of the stored runs (default: experiments).")
    check.add_argument("--format", choices=["text", "json"], default="text", help="v0.6.0: Output format.")


def _suggest_run(parser: argparse.ArgumentParser) -> None:
    """Say what is missing when the file comes right after ``openbench suite``."""
    usual = parser.error

    def error(message: str) -> NoReturn:
        wrong = re.search(r"invalid choice: '(.+?)'", message)
        if wrong and (Path(wrong[1]).suffix.lower() in (".json", ".yaml", ".yml") or Path(wrong[1]).is_file()):
            message = (
                f"say what to do with {wrong[1]}: {', '.join(_ACTIONS[:-1])} or {_ACTIONS[-1]}. For example: "
                f"{command_line(['openbench', 'suite', 'run', wrong[1]])}"
            )
        usual(message)

    parser.error = error  # type: ignore[method-assign]


def handle(args: argparse.Namespace) -> int:
    from openbench.exceptions import OpenBenchError
    from openbench.suite import open_suite

    # Everything wrong with the file, or with what it points to, is told here with exit code 2.
    try:
        test = open_suite(args.suite_file, allow_outside=args.allow_outside)
    except (OpenBenchError, OSError, ValueError) as exc:  # ValueError: a file that isn't UTF-8
        return _stop(exc)
    return {"run": _run, "report": _report, "check": _check}[args.suite_command](args, test)


def _stop(problem: object) -> int:
    from openbench.security import sanitize_error_message

    print(f"Error: {sanitize_error_message(str(problem))}", file=sys.stderr)
    return 2


def _tell(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _missing_marks(
    args: argparse.Namespace, test: SuiteTest, manager: ExperimentManager, result: PickResult, report: dict[str, Any]
) -> list[str]:
    """How many answers of this run have no mark, and the commands that ask the judge only for these.

    The report counts them, because a run that was finished may have some from before the stop. A
    model that was cut short, or whose judge failed, is left out: ``suite run`` goes on with it itself.
    """
    from openbench.commands._missing_marks import other_marks_lines
    from openbench.commands.pick import missing_marks_command
    from openbench.judging import help_without_judge
    from openbench.missing_marks import asking_again_can_help, what_to_fill_in

    going_on = {run.identifier for run in result.runs if run.cut_short or run.judge_failed}
    count = 0
    commands = []
    repeats = False
    for arm_id, missing in ((report.get("missing") or {}).get("by_model") or {}).items():
        if not missing.get("no_mark") or arm_id in going_on or help_without_judge(test.metric):
            continue
        if not asking_again_can_help(manager, arm_id):
            repeats = True
            continue
        command = missing_marks_command(
            manager, arm_id, judge_api_key_env=test.suite.judge.get("api_key_env"), experiments_dir=args.experiments_dir
        )
        if command is not None:
            count += missing["no_mark"]
            commands.append(command)
    lines = other_marks_lines(
        [run.identifier for run in result.runs if run.identifier is not None], args.experiments_dir,
        another=f"To let another judge mark all answers, name it in {test.suite.path} and run the "
                "test again. That asks the models again too.",
    ) if repeats else []
    if not commands:
        return lines
    # The words of `pick`.
    return [
        *lines,
        f"To ask the judge again, only for the missing mark{'s' if count > 1 else ''} ({count}):",
        *(f"  {line}" for line in (*commands, *what_to_fill_in(commands))),
    ]


def _run(args: argparse.Namespace, test: SuiteTest) -> int:
    from openbench.cache import ResponseCache
    from openbench.commands.pick import _check_can_write
    from openbench.confirm import go_on
    from openbench.exceptions import ConfigurationError, OpenBenchError, RunNotWholeError
    from openbench.experiments import ExperimentManager
    from openbench.interrupt import EXIT_CODE, finish_on_ctrl_c
    from openbench.pick import refused_keys
    from openbench.report_verdict import result_in_short
    from openbench.security import sanitize_error_message
    from openbench.suite import (
        RUN_BEFORE,
        SuiteStillOpenError,
        outside_option,
        plan_suite,
        run_suite,
        stopped_suite,
        suite_report,
    )

    place = [*(["--experiments-dir", args.experiments_dir] if args.experiments_dir else []), *outside_option(test.suite)]
    slow = [] if args.timeout is None else ["--timeout", f"{args.timeout:g}"]
    again = command_line(["openbench", "suite", "run", args.suite_file, *slow, *place])
    try:
        _check_can_write(args.experiments_dir, folder=True, option="--experiments-dir")
        manager = ExperimentManager(experiments_root=args.experiments_dir)
        stopped = None if args.restart else stopped_suite(test, manager, go_on=args.go_on)
        plan = plan_suite(
            test, concurrency=args.concurrency, timeout_seconds=30.0 if args.timeout is None else args.timeout,
            max_requests_per_minute=args.max_requests_per_minute, use_cache=args.use_cache, stopped=stopped,
        )
    except SuiteStillOpenError as exc:
        _stop(exc)
        _tell("Nothing was sent.")
        _tell(f"If it isn't running any more, finish it with: {again} --go-on")
        _tell(f"To ask every model everything again: {again} --restart")
        return 2
    except OpenBenchError as exc:
        return _stop(exc)
    blockers = plan.blockers()
    # A real run shows its plan on standard error, before anything is sent.
    out = sys.stdout if args.dry_run else sys.stderr
    print(f"Test: {test.suite.name}", file=out)
    if stopped:
        when = stopped.started_at.strftime("%Y-%m-%d %H:%M")
        print(
            f"Going on with the run of {when} UTC, which was stopped. {stopped.answers} of its "
            f"{sum(model.answers for model in plan.models)} answers are stored. To start again from the beginning, "
            "add --restart.", file=out,
        )
    for line in plan.lines():
        print(line, file=out)
    if args.dry_run:
        for blocker in blockers:
            print(f"A real run would stop: {blocker}")
        if plan.keys_to_confirm:
            print(
                "A real run asks first, because the test file sends a key to an address that isn't the provider's own: "
                f"{'; '.join(plan.keys_to_confirm)}. A script needs --yes for that."
            )
        print("Nothing was sent and no file was written.")
        return 0
    if blockers:
        for blocker in blockers:
            _stop(blocker)
        return 2
    if not go_on(plan, yes=args.yes):
        return 2
    refused = refused_keys(plan)
    if refused:
        for sentence in refused:
            _stop(sentence)
        _tell("No task was sent.")
        return 2
    # The plan can wait at a question for long. In that time, another window may have started this test.
    try:
        unchanged = args.restart or stopped_suite(test, manager, go_on=args.go_on) == stopped
    except OpenBenchError:
        unchanged = False
    if not unchanged:
        _stop("this test was started in another window in the meantime")
        _tell("Nothing was sent.")
        return 2
    with finish_on_ctrl_c():
        result = run_suite(
            test, plan, manager, cache=ResponseCache(cache_dir=args.cache_dir, enabled=args.use_cache),
            on_progress=_tell, stopped=stopped,
        )
    ids = [model.id for model in test.models]
    if result.interrupted:
        kept = ", ".join(f"{model} ({run.how_far})" for model, run in zip(ids, result.runs, strict=True))
        _tell(f"Stopped. What is stored: {kept}.")
        _tell(f"To go on without paying for them again: {again}")
        return EXIT_CODE
    for problem in result.problems:
        _tell(problem)
    unfinished = [
        f"{model} ({run.how_far})" for model, run in zip(ids, result.runs, strict=True) if not run.is_complete
    ]
    if unfinished:
        _tell(f"Not complete: {', '.join(unfinished)}")
    if result.stopped and any(run.answered and run.identifier for run in result.runs):
        cut = any(run.cut_short for run in result.runs)
        raised = f"raise max_cost in {args.suite_file}, which counts what was used, and use " if cut else ""
        try:
            stopped_suite(test, manager)
        except OpenBenchError as exc:  # the same command would say this too
            _tell(f"{exc}")
            _tell(f"  {again} --restart")
        else:
            _tell(f"To go on without paying for these answers again: {raised}{again}")
    try:
        payload = suite_report(test, manager)
    except (ConfigurationError, RunNotWholeError) as exc:
        print(f"Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return 1
    for line in _missing_marks(args, test, manager, result, payload):
        _tell(line)
    print(result_in_short(payload))
    for warning in payload["warnings"]:
        if warning["code"] == RUN_BEFORE:
            print(warning["message"])
    page = ["openbench", "suite", "report", args.suite_file, *place, "--output", "report.html"]
    print(f"Full report: {command_line(page)}")
    return 0 if result.is_complete else 1


def _report(args: argparse.Namespace, test: SuiteTest) -> int:
    from openbench.cli import _format_from_output_extension
    from openbench.experiments import ExperimentManager
    from openbench.output_file import check_output, write_or_print
    from openbench.report_verdict import FORMATS, render_verdict, result_in_short
    from openbench.suite import suite_report

    suite = test.suite
    protected = [args.suite_file, suite.tasks, suite.pricing_file, suite.system_prompt_file]
    check_output(args.output, _MADE_BY, overwrite=args.overwrite, protected=protected)
    payload = suite_report(test, ExperimentManager(experiments_root=args.experiments_dir))
    report_format = args.format or _format_from_output_extension(args.output, FORMATS)
    write_or_print(
        render_verdict(payload, report_format), args.output, _MADE_BY, label=f"Report ({report_format})",
        overwrite=args.overwrite, protected=protected,
    )
    if args.output:
        print(result_in_short(payload))
    return 0


def _check(args: argparse.Namespace, test: SuiteTest) -> int:
    from openbench.exceptions import OpenBenchError
    from openbench.experiments import ExperimentManager
    from openbench.security import redact_sensitive_data
    from openbench.suite import INCOMPLETE, NOT_SETTLED, PASS, WORSE, describe_check, suite_check

    # Exit code 1 means "worse" here, so that every error has to be 2.
    try:
        payload = suite_check(test, ExperimentManager(experiments_root=args.experiments_dir))
    except (OpenBenchError, KeyError, OSError, ValueError) as exc:
        return _stop(exc)
    code = {PASS: 0, WORSE: 1, INCOMPLETE: 2, NOT_SETTLED: {"ok": 0, "fail": 1, None: 3}[args.not_settled]}[
        payload["outcome"]
    ]
    payload = redact_sensitive_data({**payload, "exit_code": code})
    if args.format == "json":
        print(json.dumps(payload, indent=2))
        return code
    result = {
        PASS: "passed", WORSE: "failed, a model is worse", INCOMPLETE: "failed, it can't be checked",
        NOT_SETTLED: "not settled yet" + {"ok": ", accepted by --not-settled ok", "fail": ", failed by --not-settled fail",
                                          None: ""}[args.not_settled],
    }[payload["outcome"]]
    print("\n".join([*describe_check(payload), f"Result: {result} (exit code {code})."]))
    return code
