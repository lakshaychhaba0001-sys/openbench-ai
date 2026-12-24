"""``openbench verdict``: say which model did better, or that it isn't settled (v0.6.0)."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from openbench.output_file import OVERWRITE_HELP

NAME = "verdict"
MADE_BY = f"openbench {NAME}"

_WHAT_A_GAP_IS = (
    "--gap is missing. It is the smallest difference in solved tasks that would matter to you: "
    "--gap 0.1 means 10 percentage points, such as 70% against 80% solved. Choose it before you look at the results."
)


def _gap(value: str) -> float:
    try:
        gap = float(value)
    except ValueError:
        gap = -1.0
    if not 0.0 < gap < 1.0:
        raise argparse.ArgumentTypeError(f"{value!r} is not between 0 and 1; write 10 percentage points as 0.1")
    return gap


def register(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        NAME,
        help="v0.6.0: Say which model did better on your tasks, which are tied, or that it isn't settled yet.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  openbench verdict --runs run_<a> run_<b> --gap 0.1\n"
            "  openbench verdict --runs grp_<a> grp_<b> --gap 0.1 --metric exact_match --output verdict.html\n"
            "  openbench verdict --runs run_<a> run_<b> --gap 0.1 --people review/report.json"
        ),
    )
    parser.add_argument("--runs", nargs="+", required=True, metavar="RUN",
                        help="v0.6.0: Two or more run IDs (run_...) or repeat group IDs (grp_...).")
    parser.add_argument("--gap", type=_gap, default=None,
                        help="v0.6.0: The smallest difference in solved tasks that matters to you, between 0 and 1. "
                             "0.1 is 10 percentage points. Needed; there is no default.")
    parser.add_argument("--metric", default="checklist_solved",
                        help="v0.6.0: The metric that says solved or not solved (default: checklist_solved).")
    parser.add_argument("--review", default=None, metavar="FILE",
                        help="v0.6.0: The report.json that `openbench review report` wrote for these runs, to show how "
                             "people checked the judge and the corrected rates.")
    parser.add_argument("--people", default=None, metavar="FILE",
                        help="v0.6.0: The same report.json, to decide by people's marks alone, without a judge. A judge's "
                             "marks on these runs aren't used then.")
    parser.add_argument("--pricing-file", default=None, metavar="FILE",
                        help="v0.6.0: JSON file with token prices keyed by model name, to use in place of the prices "
                             "stored with the runs. It needs an entry for every model.")
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="v0.6.0: Error rate of the tests (default: 0.05).")
    parser.add_argument("--resamples", type=int, default=10_000,
                        help="v0.6.0: Bootstrap resamples for the intervals (default: 10000).")
    parser.add_argument("--seed", type=int, default=0, help="v0.6.0: Seed for the resampling (default: 0).")
    parser.add_argument("--experiments-dir", default=None,
                        help="v0.6.0: Directory of the stored runs (default: experiments).")
    parser.add_argument("--output", default=None, help="v0.6.0: Write the report to this file instead of stdout.")
    parser.add_argument("--overwrite", action="store_true", help=OVERWRITE_HELP)
    parser.add_argument("--format", choices=["markdown", "json", "html"], default=None,
                        help="v0.6.0: Report format. Default: chosen from the --output extension (.html/.htm, .json), "
                             "otherwise markdown.")


def handle(args: argparse.Namespace) -> int:
    from openbench.cli import _format_from_output_extension
    from openbench.exceptions import ConfigurationError
    from openbench.experiments import ExperimentManager
    from openbench.output_file import check_output, write_or_print
    from openbench.paired import ComparisonArm
    from openbench.performance import load_pricing_file
    from openbench.report_verdict import (
        FORMATS,
        render_verdict,
        requested_by_openbench,
        result_in_short,
        verdict_report,
    )

    problem = None
    if args.gap is None:
        problem = _WHAT_A_GAP_IS
    elif len(args.runs) < 2:
        problem = "--runs needs at least two runs or repeat groups to compare."
    elif len(set(args.runs)) != len(args.runs):
        problem = "--runs names the same run twice."
    elif args.people is not None and args.review is not None:
        problem = "use --people (people's marks decide) or --review (a judge's marks decide, checked by people), not both."
    elif args.people is not None and args.metric != "checklist_solved":
        problem = "--people takes the place of --metric. Leave one of them out."
    if problem:
        print(f"Error: {problem}", file=sys.stderr)
        return 2

    saving: dict[str, Any] = {"overwrite": args.overwrite, "protected": [args.review, args.people, args.pricing_file]}
    try:
        check_output(args.output, MADE_BY, **saving)
    except ConfigurationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    manager = ExperimentManager(experiments_root=args.experiments_dir)
    try:
        arms = [ComparisonArm.from_experiments(manager, run) for run in args.runs]
    except KeyError as exc:
        print(f"Error: {exc.args[0]}", file=sys.stderr)
        return 1
    prices = None
    if args.pricing_file is not None:
        try:
            prices = {
                arm.arm_id: load_pricing_file(args.pricing_file, arm.label)
                for arm in arms if requested_by_openbench(arm)
            }
        except ConfigurationError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    report = verdict_report(
        arms, manager, gap=args.gap, metric=args.metric, alpha=args.alpha, resamples=args.resamples,
        analysis_seed=args.seed, review=args.review, people=args.people, prices=prices,
    )
    report_format = args.format or _format_from_output_extension(args.output, FORMATS)
    write_or_print(render_verdict(report, report_format), args.output, MADE_BY, label=f"Verdict ({report_format})", **saving)
    if args.output:
        print(result_in_short(report))
    return 0
