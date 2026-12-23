"""``openbench runs resume ID --missing-marks``: ask a judge only about answers without a mark (v0.6.0)."""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openbench.experiments import ExperimentManager


def ask_for_missing_marks(args: argparse.Namespace, manager: ExperimentManager) -> int:
    from openbench.exceptions import ConfigurationError
    from openbench.missing_marks import mark_missing
    from openbench.performance import format_cost_amount

    if args.key_env_name is not None:
        print("Error: --api-key-env is for the model, and --missing-marks doesn't ask the model. "
              "The judge's key goes with --judge-api-key-env.", file=sys.stderr)
        return 2
    try:
        runs = mark_missing(manager, args.run_id, judge_api_key_env=args.judge_api_key_env, max_cost=args.max_cost)
    except KeyError as exc:
        print(f"Error: {exc.args[0]}", file=sys.stderr)
        return 1
    except ConfigurationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if not runs:
        print(f"Every answer of {args.run_id} has its marks, so the judge wasn't asked.")
        return 0
    for run in runs:
        marked = run.asked - run.still_missing
        print(f"{run.record.run_id}: {run.asked:,} {'answer' if run.asked == 1 else 'answers'} had no mark. "
              f"{marked:,} {'has' if marked == 1 else 'have'} one now"
              + (f", and {run.still_missing:,} still {'has' if run.still_missing == 1 else 'have'} none." if run.still_missing else "."))
    limit = runs[-1].cost_limit
    if limit and limit["stopped"]:
        print(f"Stopped by the cost limit: {limit['stopped']}.\n"
              f"  Used: {format_cost_amount(round(limit['used_in_all'], 6))} of {format_cost_amount(limit['limit'])} "
              f"{limit['currency']}. To go on, use the same command with a higher --max-cost, which includes what was used.",
              file=sys.stderr)
    elif any(run.still_missing for run in runs):
        print("Asking once more can help if requests failed. If the judge's replies can't be used, have another judge "
              "or people mark the answers.")
    return 1 if any(run.still_missing for run in runs) or (limit and limit["stopped"]) else 0
