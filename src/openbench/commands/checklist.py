"""``openbench checklist draft``: let a model propose checklists for your tasks (v0.6.0)."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.exceptions import ConfigurationError

if TYPE_CHECKING:
    from openbench.checklist_draft import ChecklistDraft, DraftFiles

NAME = "checklist"
DEFAULT_MAX_TOKENS = 4096
#: A model that breaks the format this often in a row will not get it right on the next task.
MAX_UNREADABLE_IN_A_ROW = 3


def register(subparsers: Any) -> None:
    parser = subparsers.add_parser(NAME, help="v0.6.0: draft checklists for your tasks, for you to change and approve.")
    actions = parser.add_subparsers(dest="checklist_action")
    draft = actions.add_parser(
        "draft",
        help="v0.6.0: let a model propose checklists. Nothing uses them until you rename the files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  openbench checklist draft my_tasks/refund.md --provider ollama --model llama3.2:3b\n"
            "  openbench checklist draft my_tasks/refund.md --provider openai_compatible --model MODEL "
            "--reference policy.md --pricing-file prices.json --dry-run\n"
            "  openbench checklist draft my_tasks/ --provider ollama --model llama3.2:3b            # one for each task\n"
            "  openbench checklist draft my_tasks/ --shared --provider ollama --model llama3.2:3b   # one for all tasks"
        ),
    )
    draft.add_argument(
        "target", metavar="TASK_OR_FOLDER",
        help="v0.6.0: the file of one task (NAME.md or NAME.txt), or a folder, for every task in it that has no "
        "checklist. The drafts go next to the tasks.",
    )
    draft.add_argument(
        "--shared", action="store_true",
        help="v0.6.0: with a folder, draft one checklist for all its tasks in one request, instead of one for each.",
    )
    draft.add_argument(
        "--redraft", action="store_true",
        help="v0.6.0: ask also for a task that has a checklist. The checklist stays as it is, and the draft goes "
        "next to it.",
    )
    draft.add_argument(
        "--provider", required=True,
        help="v0.6.0: provider of the model that writes the draft. 'openai' is OpenAI itself, unless --endpoint "
        "says otherwise.",
    )
    draft.add_argument(
        "--model", required=True, help="v0.6.0: model that writes the draft. Take one that you won't compare."
    )
    draft.add_argument(
        "--reference", default=None, metavar="FILE",
        help="v0.6.0: text file that shows what a good answer needs, such as a policy, a sample answer or your "
        "own notes. It's sent to the model too, with every request.",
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
        "--timeout", type=float, default=120.0, help="v0.6.0: timeout in seconds for each request (default: 120)."
    )
    draft.add_argument(
        "--pricing-file", default=None,
        help="v0.6.0: JSON file with token prices by model name, to show the highest cost before the first request.",
    )
    draft.add_argument(
        "--max-cost", type=float, default=None,
        help="v0.6.0: send nothing if all requests together could cost more than this; needs --pricing-file.",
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
    from openbench.judge import _same_model
    from openbench.judging import endpoint_for, key_variable_for, no_key_note
    from openbench.performance import load_pricing_file

    if args.max_tokens < 1:
        print("Error: --max-tokens must be at least 1.", file=sys.stderr)
        return 2
    if args.max_cost is not None and not (math.isfinite(args.max_cost) and args.max_cost >= 0):
        print("Error: --max-cost must be a finite number of 0 or more.", file=sys.stderr)
        return 2
    if args.max_cost is not None and args.pricing_file is None:
        print("Error: --max-cost needs token prices. Give them with --pricing-file.", file=sys.stderr)
        return 2

    reference = drafting.read_text(args.reference) if args.reference is not None else None
    if args.shared:
        requests = _shared_request(args, reference)
    elif Path(args.target).is_dir():
        requests = _folder_requests(args, reference)
    else:
        requests = _task_request(args, reference)
    if isinstance(requests, int):
        return requests

    pricing = load_pricing_file(args.pricing_file, args.model) if args.pricing_file is not None else None
    endpoint = endpoint_for(args.provider, args.endpoint)
    model = _instantiate_provider_from_args_or_profile(
        provider_name=args.provider,
        model_name=args.model,
        model_version="latest",
        endpoint=endpoint,
        gen_cfg=GenerationConfig(temperature=0.0, max_tokens=args.max_tokens),
        timeout_seconds=args.timeout,
        extra_prov_cfg={"api_key_env": key_variable_for(args.provider, endpoint, args.api_key_env)},
    )
    note = no_key_note("the model", args.provider, endpoint, args.api_key_env, option="--api-key-env")
    if note is not None:
        _tell(f"Note: {note}")
    if not _show_plan(args, model, requests, pricing):
        return 2
    if any(_same_model(model.model_name, other) for other in args.compared_models):
        _tell(
            f"Warning: {model.model_name} is also one of the models you compare. Its checklist can favour the "
            "way it answers itself. Draft with another model, or check every point with that in mind."
        )
    if args.dry_run:
        print("Dry run: nothing was sent and no file was written. The drafts would go to:")
        for request in requests:
            print(f"  {request.files.draft}")
        return 0
    try:
        code = _draft_all(model, requests) if len(requests) > 1 else _draft_one(model, requests[0])
    except KeyboardInterrupt:
        written = sum(request.files.draft.exists() for request in requests)
        _tell(f"\nStopped. {written} of {len(requests)} draft(s) are written, and the same command goes on with the rest.")
        _tell("The provider may still charge for the request that was under way.")
        return 130
    if code == 0 and not args.compared_models:
        print(f"Don't also compare {model.model_name} with a checklist it drafted: it can favour the way it answers itself.")
    return code


def _tell(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# -- what to ask for -------------------------------------------------------------------------


@dataclass(frozen=True)
class _Request:
    files: DraftFiles
    prompt: str
    #: What is sent, in words.
    sends: str


def _task_request(args: argparse.Namespace, reference: str | None) -> list[_Request] | int:
    from openbench import checklist_draft as drafting

    files = drafting.draft_files(args.target)
    if files.has_checklist and not args.redraft:
        _tell(
            f"Error: {files.subject} already has a checklist, {files.checklist.name}, so nothing was sent. "
            "Add --redraft to ask for a new draft next to it."
        )
        return 1
    shared = drafting.shared_checklist(files.draft.parent)
    if shared is not None and not files.has_checklist:
        _tell(f"This folder has a shared checklist, {shared.name}. A checklist for {files.subject} takes its place there.")
    prompt = drafting.build_draft_prompt(drafting.read_text(args.target), reference)
    return [_Request(files, prompt, files.subject)]


def _folder_requests(args: argparse.Namespace, reference: str | None) -> list[_Request] | int:
    from openbench import checklist_draft as drafting

    found = drafting.folder_drafts(args.target, redraft=args.redraft)
    for names, why in (
        (found.has_checklist, "already has a checklist"),
        (found.uses_shared, "uses the shared checklist"),
        (found.has_draft, "already has a draft that you haven't renamed yet"),
    ):
        if names:
            _tell(f"Left out, {len(names)} task(s): each {why} ({_named(names)}).")
    if not found.to_draft:
        redraft = "" if args.redraft or not (found.has_checklist or found.uses_shared) else (
            " Add --redraft to ask for new drafts next to the checklists."
        )
        print(f"No task needs a draft, so nothing was sent.{redraft}")
        return 0
    return [
        _Request(files, drafting.build_draft_prompt(drafting.read_text(files.task), reference), files.subject)
        for files in found.to_draft
        if files.task is not None
    ]


def _shared_request(args: argparse.Namespace, reference: str | None) -> list[_Request] | int:
    from openbench import checklist_draft as drafting

    files, tasks, using = drafting.shared_draft(args.target)
    if files.has_checklist and not args.redraft:
        _tell(
            f"Error: this folder already has a shared checklist, {files.checklist.name}, so nothing was sent. "
            "Add --redraft to ask for a new draft next to it."
        )
        return 1
    prompt = drafting.build_shared_prompt([(path.name, drafting.read_text(path)) for path in tasks], reference)
    sends = f"{len(tasks)} tasks and their file names"
    if using > len(tasks):
        sends += f" (spread over the {using} that would share the checklist)"
    return [_Request(files, prompt, sends)]


def _named(names: tuple[str, ...], limit: int = 5) -> str:
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return ", ".join(names[:limit]) + more


# -- the plan --------------------------------------------------------------------------------


def _show_plan(args: argparse.Namespace, model: Any, requests: list[_Request], pricing: Any) -> bool:
    """Say what is sent and what it can cost, before anything is sent. False if that is too much."""
    from openbench.performance import ceiling_tokens, format_cost_amount
    from openbench.pick import place_of

    sends = requests[0].sends if len(requests) == 1 else f"{len(requests)} tasks"
    if args.reference is not None:
        sends += f", with {args.reference} each time," if len(requests) > 1 else f" and {args.reference}"
    endpoint = getattr(model, "endpoint", None)
    where = f" at {place_of(model.provider_name, endpoint, model.model_name)}" if endpoint else ""
    count = "1 request" if len(requests) == 1 else f"{len(requests)} requests, one for each task"
    _tell(f"This sends {sends} to {model.provider_name}/{model.model_name}{where}: {count}.")
    tokens_in = sum(ceiling_tokens(request.prompt) for request in requests)
    tokens_out = args.max_tokens * len(requests)
    size = f"at most about {tokens_in} tokens in and {tokens_out} out"
    if pricing is None:
        _tell(f"Cost: not known, because no price was given ({size}). --pricing-file takes your prices.")
    else:
        cost = pricing.estimate_cost(tokens_in, tokens_out)
        ceiling = float(cost["estimated_total_cost"])
        _tell(
            f"Cost: at most about {format_cost_amount(ceiling)} {cost['currency']} ({size}). "
            "This is an estimate, not an invoice."
        )
        if args.max_cost is not None and ceiling > args.max_cost:
            _tell(
                f"Error: that is more than --max-cost {format_cost_amount(args.max_cost)} {cost['currency']}. "
                "Nothing was sent."
            )
            return False
    if len(requests) > 1 and _could_share(args.target):
        _tell("If the same points fit all of them, --shared drafts one checklist for all, in one request.")
    return True


def _could_share(folder: str) -> bool:
    from openbench.checklist_draft import shared_draft
    from openbench.exceptions import DatasetValidationError

    try:
        return not shared_draft(folder)[0].has_checklist
    except DatasetValidationError:
        return False


# -- asking and writing ----------------------------------------------------------------------


def _ask(model: Any, request: _Request) -> ChecklistDraft | None:
    """Ask for one draft and write it. Returns no draft when the reply holds no point."""
    from openbench import checklist_draft as drafting
    from openbench.exceptions import ResponseValidationError

    reply = drafting.request_draft(model, request.prompt)
    try:
        draft = drafting.read_draft_reply(reply.text, cut_short=reply.cut_short)
    except ResponseValidationError as exc:
        cut = ", because it was cut at --max-tokens" if reply.cut_short else ""
        _tell(
            f"Error: {exc}{cut}. No file was written for {request.files.subject}. The reply was:\n\n"
            f"{drafting.printable(reply.text) or '(empty)'}\n"
        )
        return None
    text = drafting.draft_file_text(draft, request.files, f"{model.provider_name}/{model.model_name}")
    try:
        drafting.write_draft(request.files, text)
    except OSError as exc:
        # The reply is paid for, so it isn't lost with the file.
        print(text)
        raise ConfigurationError(f"the draft above could not be saved: {exc}") from exc
    return draft


def _size(draft: ChecklistDraft) -> str:
    must = sum(point.must_pass for point in draft.points)
    return f"{len(draft.points)} point(s), {sum(point.marks for point in draft.points)} mark(s), {must} must or must not"


def _draft_one(model: Any, request: _Request) -> int:
    files = request.files
    draft = _ask(model, request)
    if draft is None:
        return 1
    print(f"Draft written to {files.draft}\n")
    print(draft.text)
    if draft.points:
        print(f"{_size(draft)}.")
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
    if files.task is None:
        print("It will then be used for every task in the folder that has no checklist and no sample answer of its own.")
    if files.has_checklist:
        print(f"{files.checklist.name} already exists and stays in use until you replace it.")
    return 0


def _draft_all(model: Any, requests: list[_Request]) -> int:
    from openbench.exceptions import OpenBenchError

    written = 0
    unreadable: list[str] = []
    in_a_row = 0
    problem = None
    for number, request in enumerate(requests, start=1):
        try:
            draft = _ask(model, request)
        except OpenBenchError as exc:
            problem = f"{request.files.subject}: {exc}"
            break
        if draft is None:
            unreadable.append(request.files.subject)
            in_a_row += 1
            if in_a_row == MAX_UNREADABLE_IN_A_ROW and number < len(requests):
                problem = f"{in_a_row} replies in a row had no point in them. Try another model, or one task at a time"
                break
            continue
        in_a_row = 0
        written += 1
        line = f"{number} of {len(requests)}: {request.files.draft.name}: {_size(draft) if draft.points else 'not usable yet'}"
        if draft.unread:
            line += f"; {len(draft.unread)} line(s) to correct"
        if draft.checks:
            line += f"; {len(draft.checks)} thing(s) to look at"
        print(line, flush=True)

    print(f"\n{written} of {len(requests)} draft(s) written to {requests[0].files.draft.parent}")
    if written:
        print(
            "Only you know what a good answer is. Read each draft, starting with its '# Check:' and '# Question:' lines, "
            "change it, and rename NAME.checklist.draft.md to NAME.checklist.md. Until then, nothing uses it."
        )
    if unreadable:
        _tell(f"No draft for {_named(tuple(unreadable))}: the reply had no point in it.")
    if problem is not None:
        _tell(f"Error: stopped at {problem.rstrip('.')}. What is written stays, and the same command goes on with the rest.")
    return 1 if problem is not None or unreadable else 0
