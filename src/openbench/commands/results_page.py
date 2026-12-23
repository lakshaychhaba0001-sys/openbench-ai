"""``openbench results-page``: a small website with what your stored runs showed (v0.6.0)."""

from __future__ import annotations

import argparse
import sys
from typing import Any

NAME = "results-page"


def register(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        NAME,
        help="v0.6.0: Build a folder of web pages with what your stored runs showed, ready to share.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  openbench results-page --runs run_<a> run_<b> grp_<c> --out site/\n"
            "  openbench results-page --runs run_<a> run_<b> --metric exact_match --out site/"
        ),
    )
    parser.add_argument("--runs", nargs="+", required=True, metavar="RUN",
                        help="v0.6.0: Run IDs (run_...) or repeat group IDs (grp_...), on one or more datasets.")
    parser.add_argument("--out", "--output", required=True, metavar="FOLDER",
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


def handle(args: argparse.Namespace) -> int:
    from openbench.experiments import ExperimentManager
    from openbench.paired import ComparisonArm
    from openbench.report_results import render_results, results_report, write_pages

    if len(set(args.runs)) != len(args.runs):
        print("Error: --runs names the same run twice.", file=sys.stderr)
        return 2
    manager = ExperimentManager(experiments_root=args.experiments_dir)
    try:
        arms = [ComparisonArm.from_experiments(manager, run) for run in args.runs]
    except KeyError as exc:
        print(f"Error: {exc.args[0]}", file=sys.stderr)
        return 1
    report = results_report(
        arms, metrics=args.metric, alpha=args.alpha, resamples=args.resamples, analysis_seed=args.seed,
    )
    pages = render_results(report)
    index = write_pages(pages, args.out)
    print(f"Results page written to: {index}")
    return 0
