"""``openbench preferences mark``: choose the better of two answers in the terminal (v0.6.0)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from openbench.commands._ask import UsageError, check_numbers, shell, show, whose


def register(actions: Any) -> None:
    mark = actions.add_parser(
        "mark",
        help="v0.6.0: choose the better of two answers, one pair at a time in the terminal. "
        "Every choice is saved at once.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  openbench preferences mark prefs/ --annotator lc\n"
            "  openbench preferences mark prefs/ --annotator lc --redo 7"
        ),
    )
    mark.add_argument("folder", help="v0.6.0: folder with the tasks.jsonl that 'preferences create' wrote.")
    mark.add_argument(
        "--annotator", default=None, metavar="NAME",
        help="v0.6.0: a short name for the person who chooses. Not needed again while the folder has the choices "
        "of one person only.",
    )
    mark.add_argument(
        "--redo", nargs="+", type=int, default=[], metavar="N",
        help="v0.6.0: ask for these pairs again, by their number, to correct a choice.",
    )
    mark.add_argument(
        "--only", nargs="+", type=int, default=None, metavar="N",
        help="v0.6.0: ask only for these pairs, by their number.",
    )


def command(folder: Any, annotator: str | None) -> str:
    return shell("openbench", "preferences", "mark", folder, *(["--annotator", annotator] if annotator else []))


def handle(args: argparse.Namespace) -> int:
    from openbench.choosing import ChoiceSheet, ChoosingSession, annotators_of
    from openbench.preferences import annotator_problem

    if not Path(args.folder).is_dir():
        raise FileNotFoundError(f"Folder does not exist: {args.folder}")
    try:
        name = whose(
            args.annotator, annotators_of(args.folder), option="--annotator", files="choices",
            command=lambda who: command(args.folder, who),
        )
        problem = annotator_problem(name)
        if problem:
            raise UsageError(problem)
        sheet = ChoiceSheet(args.folder, name)
        total = len(sheet.pairs)
        check_numbers(total, redo=args.redo, only=args.only)
    except UsageError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    asked = range(total) if args.only is None else [number - 1 for number in args.only]
    limited = f" --only {' '.join(map(str, args.only))}" if args.only else ""
    session = ChoosingSession(sheet, read=input, write=show)
    if args.redo or not all(sheet.choice(pair) for pair in asked):
        show(f"{total} pairs of answers, {sheet.done} done. Every choice is saved at once in {sheet.path}.")
        show("For each pair, type 1 or 2 for the better answer, t for a tie, or n if neither is good enough.")
        show("Judge only the text shown. Which model comes first is random and changes from pair to pair.")
        for line in session.introduction():
            show(line)
        show("Type k to skip, b to go back, s to stop, ? for more. The same command goes on where you stopped.")
    code = 0
    try:
        finished = session.ask_all([number - 1 for number in args.redo], asked)
    except (EOFError, KeyboardInterrupt):
        finished, code = False, 1
        show("")
    again = command(args.folder, None if annotators_of(args.folder) == [name] else name)
    if not finished or session.skipped:
        state = "Stopped." if not finished else f"{len(session.skipped)} skipped."
        show(f"{state} {sheet.done} of {total} pairs have a choice, saved in {sheet.path}. To go on:"
             if sheet.done else f"{state} No pair has a choice yet. To go on:")
        show(f"  {again}{limited}")
        return code
    show(f"{f'All {total} pairs' if args.only is None else 'These pairs'} have a choice, in {sheet.path}.")
    show(f"To correct one, add --redo and its number: {again} --redo {total}")
    _next_step(Path(args.folder), sheet.path)
    return 0


def _next_step(folder: Path, mine: Path) -> None:
    from openbench.preferences import KEY_FILE, annotation_files

    key = folder / KEY_FILE
    if key.is_file():
        show("Next, when everyone is done:")
        files = annotation_files(folder)
        show(f"  {shell('openbench', 'preferences', 'analyze', '--key', key, '--annotations', *files, '--format', 'markdown')}")
        show("The result names the models. Don't show it to anyone who is still choosing.")
    else:
        show(f"Next: send {mine.name} to the person who made these pairs.")
