"""``openbench checklist draft``: let a model propose a checklist for a task (v0.6.0)."""

from __future__ import annotations

import argparse
import math
import sys
from typing import Any

NAME = "checklist"
DEFAULT_MAX_TOKENS = 4096


def register(subparsers: Any) -> None:
    parser = subparsers.add_parser(NAME, help="v0.6.0: draft a checklist for a task, for you to change and approve.")
    actions = parser.add_subparsers(dest="checklist_action")
    draft = actions.add_parser(
        "draft",
        help="v0.6.0: let a model propose a checklist. Nothing uses it until you rename the file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  openbench checklist draft my_tasks/refund.md --provider ollama --model llama3.2:3b\n"
            "  openbench checklist draft my_tasks/refund.md --provider openai_compatible --model MODEL "
            "--reference policy.md --pricing-file prices.json --dry-run"
        ),
    )
    draft.add_argument(
        "task", metavar="TASK", help="v0.6.0: the task's file, NAME.md or NAME.txt. The draft goes next to it."
    )
    draft.add_argument("--provider", required=True, help="v0.6.0: provider of the model that writes the draft.")
    draft.add_argument(
        "--model", required=True, help="v0.6.0: model that writes the draft. Take one that you won't compare."
    )
    draft.add_argument(
        "--reference", default=None, metavar="FILE",
        help="v0.6.0: text file that shows what a good answer needs, such as a policy, a sample answer or your "
        "own notes. It's sent to the model too.",
    )
    draft.add_argument(
        "--compared-models", nargs="+", default=[], metavar="MODEL",
        help="v0.6.0: models you will compare with this checklist; warns if the drafting model is one of them.",
    )
    draft.add_argument("--endpoint", default=None, help="v0.6.0: override the provider's default endpoint URL.")
    draft.add_argument(
        "--api-key-env", default=None, help="v0.6.0: environment variable that holds the provider's API key "
        "(default: the provider's own variable, at the provider's own address or on this computer)."
    )
    draft.add_argument(
        "--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
        help=f"v0.6.0: longest reply, with the model's reasoning included (default: {DEFAULT_MAX_TOKENS}).",
    )
    draft.add_argument(
        "--timeout", type=float, default=120.0, help="v0.6.0: timeout in seconds for the request (default: 120)."
    )
    draft.add_argument(
        "--pricing-file", default=None,
        help="v0.6.0: JSON file with token prices by model name, to show the highest cost before the request.",
    )
    draft.add_argument(
        "--max-cost", type=float, default=None,
        help="v0.6.0: don't send the request if it could cost more than this; needs --pricing-file.",
    )
    draft.add_argument(
        "--dry-run", action="store_true",
        help="v0.6.0: show what would be sent and what it could cost, without a request or a file.",
    )


def handle(args: argparse.Namespace) -> int:
    if getattr(args, "checklist_action", None) == "draft":
        return _draft(args)
    print("Error: Specify a checklist subcommand (draft).", file=sys.stderr)
    return 2


def _draft(args: argparse.Namespace) -> int:
    from openbench import checklist_draft as drafting
    from openbench.adapters.base import GenerationConfig
    from openbench.cli import _instantiate_provider_from_args_or_profile
    from openbench.exceptions import ResponseValidationError
    from openbench.judge import _same_model
    from openbench.judging import key_variable_for, no_key_note
    from openbench.performance import ceiling_tokens, format_cost_amount, load_pricing_file

    if args.max_tokens < 1:
        print("Error: --max-tokens must be at least 1.", file=sys.stderr)
        return 2
    if args.max_cost is not None and not (math.isfinite(args.max_cost) and args.max_cost >= 0):
        print("Error: --max-cost must be a finite number of 0 or more.", file=sys.stderr)
        return 2
    if args.max_cost is not None and args.pricing_file is None:
        print("Error: --max-cost needs token prices. Give them with --pricing-file.", file=sys.stderr)
        return 2

    files = drafting.draft_files(args.task)
    reference = drafting.read_text(args.reference) if args.reference is not None else None
    prompt = drafting.build_draft_prompt(drafting.read_text(files.task), reference)
    pricing = load_pricing_file(args.pricing_file, args.model) if args.pricing_file is not None else None
    model = _instantiate_provider_from_args_or_profile(
        provider_name=args.provider,
        model_name=args.model,
        model_version="latest",
        endpoint=args.endpoint,
        gen_cfg=GenerationConfig(temperature=0.0, max_tokens=args.max_tokens),
        timeout_seconds=args.timeout,
        extra_prov_cfg={"api_key_env": key_variable_for(args.provider, args.endpoint, args.api_key_env)},
    )
    note = no_key_note("the model", args.provider, args.endpoint, args.api_key_env, option="--api-key-env")
    if note is not None:
        print(f"Note: {note}", file=sys.stderr)
    name = f"{model.provider_name}/{model.model_name}"

    # What is sent and what it can cost comes before the request, on stderr like other progress.
    sent = f"{files.task.name} and {args.reference}" if reference is not None else files.task.name
    tokens = ceiling_tokens(prompt)
    print(f"This sends {sent} to {name}, in one request.", file=sys.stderr)
    size = f"at most about {tokens} tokens in, at most {args.max_tokens} out"
    if pricing is None:
        print(f"Cost: unknown without --pricing-file ({size}).", file=sys.stderr)
    else:
        cost = pricing.estimate_cost(tokens, args.max_tokens)
        ceiling = float(cost["estimated_total_cost"])
        shown = f"{format_cost_amount(ceiling)} {cost['currency']}"
        print(f"Cost: at most about {shown} ({size}). This is an estimate, not an invoice.", file=sys.stderr)
        if args.max_cost is not None and ceiling > args.max_cost:
            print(
                f"Error: that is more than --max-cost {format_cost_amount(args.max_cost)} {cost['currency']}. "
                "Nothing was sent.",
                file=sys.stderr,
            )
            return 2
    if any(_same_model(model.model_name, other) for other in args.compared_models):
        print(
            f"Warning: {model.model_name} is also one of the models you compare. Its checklist can favour the "
            "way it answers itself. Draft with another model, or check every point with that in mind.",
            file=sys.stderr,
        )
    if args.dry_run:
        print(f"Dry run: nothing was sent and no file was written. The draft would go to {files.draft}")
        return 0

    reply = drafting.request_draft(model, prompt)
    try:
        draft = drafting.read_draft_reply(reply.text, cut_short=reply.cut_short)
    except ResponseValidationError as exc:
        cut = ", because it was cut at --max-tokens" if reply.cut_short else ""
        print(f"Error: {exc}{cut}. No file was written. The reply was:\n", file=sys.stderr)
        print(drafting.printable(reply.text) or "(empty)", file=sys.stderr)
        return 1
    text = drafting.draft_file_text(draft, files, name)
    try:
        drafting.write_draft(files, text)
    except OSError as exc:
        # The reply is paid for, so it isn't lost with the file.
        print(text)
        print(f"Error: the draft above could not be saved: {exc}", file=sys.stderr)
        return 1

    print(f"Draft written to {files.draft}\n")
    print(draft.text)
    if draft.points:
        must = sum(point.must_pass for point in draft.points)
        print(
            f"{len(draft.points)} point(s), {sum(point.marks for point in draft.points)} mark(s), "
            f"{must} must or must not."
        )
    if draft.unread:
        print(f"{len(draft.unread)} line(s) couldn't be read as a point. The file can't be used until you correct them.")
    if draft.checks:
        print("Look at these first:")
        for note in draft.checks:
            print(f"- {note}")
    print(
        f"\nOnly you know what a good answer is. Change the draft, then rename it to {files.checklist.name}. "
        "Until then, nothing uses it."
    )
    if files.has_checklist:
        print(f"{files.checklist.name} already exists and stays in use until you replace it.")
    if not args.compared_models:
        print(f"Don't also compare {model.model_name} with this checklist: it can favour the way it answers itself.")
    return 0
