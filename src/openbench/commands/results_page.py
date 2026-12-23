"""``openbench results-page``: a small website with what your stored runs showed (v0.6.0)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openbench.paired import ComparisonArm

NAME = "results-page"


def register(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        NAME,
        help="v0.6.0: Build a folder of web pages with what your stored runs showed, ready to share.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  openbench results-page --runs run_<a> run_<b> grp_<c> --output site/\n"
            "  openbench results-page --runs run_<a> run_<b> --metric exact_match --output site/"
        ),
    )
    parser.add_argument("--runs", nargs="+", required=True, metavar="RUN",
                        help="v0.6.0: Run IDs (run_...) or repeat group IDs (grp_...), on one or more datasets.")
    parser.add_argument("--output", "--out", required=True, metavar="FOLDER",
                        help="v0.6.0: Folder for the pages. Open index.html in it. Building again replaces the pages.")
    parser.add_argument("--metric", nargs="+", default=None, metavar="METRIC",
                        help="v0.6.0: Show only these metrics (default: every metric that the runs have).")
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="v0.6.0: Error rate of the tests in each table (default: 0.05).")
    parser.add_argument("--resamples", type=int, default=10_000,
                        help="v0.6.0: Bootstrap resamples for the intervals (default: 10000).")
    parser.add_argument("--seed", type=int, default=0, help="v0.6.0: Seed for the resampling (default: 0).")
    parser.add_argument("--experiments-dir", default=None,
                        help="v0.6.0: Directory of the stored runs (default: experiments).")


def _without_scores(arms: Sequence[ComparisonArm], experiments_dir: str | None) -> str:
    """Say why there is nothing to show, and what to do with answers that people mark."""
    from openbench.report_results import same_tasks
    from openbench.shell import command_line

    ids = [arm.arm_id for arm in arms]
    message = (
        f"Error: {', '.join(ids)}: no scores to show yet. This page shows scores from a metric or a judge."
    )
    if len(arms) < 2:
        return message
    runs = ["--runs", *(ids if same_tasks(arms) else ["RUN_A", "RUN_B"])]
    folder = ["--experiments-dir", experiments_dir] if experiments_dir else []
    verdict = ["openbench", "verdict", *runs, "--gap", "0.1", "--people", "review/report.json",
               "--output", "verdict.html", *folder]
    create = ["openbench", "review", "create", *runs, "--output", "review/", "--reviewers", "me", *folder]
    return (
        f"{message}\nIf people marked the answers, this makes a page from their marks:\n  {command_line(verdict)}\n"
        f"If nobody has marked them yet, start with:\n  {command_line(create)}"
    )


def handle(args: argparse.Namespace) -> int:
    from openbench.experiments import ExperimentManager
    from openbench.paired import ComparisonArm
    from openbench.report_results import has_scores, render_results, results_report, write_pages

    if len(set(args.runs)) != len(args.runs):
        print("Error: --runs names the same run twice.", file=sys.stderr)
        return 2
    manager = ExperimentManager(experiments_root=args.experiments_dir)
    try:
        arms = [ComparisonArm.from_experiments(manager, run) for run in args.runs]
    except KeyError as exc:
        print(f"Error: {exc.args[0]}", file=sys.stderr)
        return 1
    if not any(has_scores(arm) for arm in arms):
        print(_without_scores(arms, args.experiments_dir), file=sys.stderr)
        return 1
    report = results_report(
        arms, metrics=args.metric, alpha=args.alpha, resamples=args.resamples, analysis_seed=args.seed,
    )
    pages = render_results(report)
    index = write_pages(pages, args.output)
    print(f"Results page written to: {index}")
    if report["runs_without_a_table"]:
        print(f"Without a score there: {', '.join(report['runs_without_a_table'])}.")
    return 0
