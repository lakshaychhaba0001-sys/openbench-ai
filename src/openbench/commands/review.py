"""``openbench review``: let people mark checklist answers blind, and check the judge (v0.6.0)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

NAME = "review"
#: Two, because one person's marks can't show how far people agree with each other.
DEFAULT_REVIEWERS = ("reviewer_1", "reviewer_2")


def register(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        NAME,
        help="v0.6.0: let people mark checklist answers without knowing which model wrote them, "
        "and check the judge against them.",
    )
    actions = parser.add_subparsers(dest="review_action")

    create = actions.add_parser(
        "create",
        help="v0.6.0: draw tasks at random from stored runs and write blind marking files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n  openbench review create --runs run_<a> run_<b> --output review/ --reviewers lc ab",
    )
    create.add_argument(
        "--runs", nargs="+", required=True, metavar="RUN",
        help="v0.6.0: stored runs or repeat groups, one per model.",
    )
    create.add_argument(
        "--experiments-dir", default=None,
        help="v0.6.0: directory holding the runs (default: experiments).",
    )
    create.add_argument(
        "--sample", type=int, default=None, metavar="N",
        help="v0.6.0: how many tasks to draw; people mark every model's answer to each "
        "(default: the number advised for the size of the test, from 50 to 300, or all if there are fewer).",
    )
    create.add_argument(
        "--seed", type=int, default=None,
        help="v0.6.0: seed for the draw and the order, to make the same files again "
        "(default: a secret random one, stored in the key).",
    )
    create.add_argument("--output", required=True, help="v0.6.0: folder for the files.")
    create.add_argument(
        "--reviewers", nargs="+", default=None, metavar="NAME",
        help="v0.6.0: a short name for each person, not an email address "
        f"(default: {' '.join(DEFAULT_REVIEWERS)}, or the people of --marks-from).",
    )
    create.add_argument(
        "--marks-from", default=None, metavar="FOLDER",
        help="v0.6.0: an earlier review. Its marks are taken over where the task, the points and the answer are "
        "exactly the same.",
    )
    create.add_argument(
        "--dataset", default=None,
        help="v0.6.0: the tasks with the checklists, if they aren't where the run found them.",
    )
    create.add_argument(
        "--key-output", default=None,
        help="v0.6.0: where to write the key that names the models (default: OUTPUT/tasks.key.json).",
    )
    create.add_argument(
        "--overwrite", action="store_true",
        help="v0.6.0: replace existing files. Files with marks in them are never replaced.",
    )

    mark = actions.add_parser(
        "mark",
        help="v0.6.0: mark the answers one at a time in the terminal. Every mark is saved at once.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  openbench review mark review/ --reviewer lc\n"
            "  openbench review mark review/ --reviewer lc --redo 7"
        ),
    )
    mark.add_argument("folder", help="v0.6.0: folder that 'review create' wrote.")
    mark.add_argument(
        "--reviewer", default=None, metavar="NAME",
        help="v0.6.0: whose marks these are. Not needed when the folder is for one person.",
    )
    mark.add_argument(
        "--redo", nargs="+", type=int, default=[], metavar="N",
        help="v0.6.0: ask for these answers again, by their number, to correct a mark.",
    )
    mark.add_argument(
        "--only", nargs="+", type=int, default=None, metavar="N",
        help="v0.6.0: mark only these answers, by their number, for example those that two people disagreed about.",
    )

    validate = actions.add_parser(
        "validate",
        help="v0.6.0: check filled-in marks files. Needs no key, so people can check their own.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n  openbench review validate review/",
    )
    validate.add_argument("folder", help="v0.6.0: folder with tasks.jsonl and the marks files.")
    validate.add_argument(
        "--marks", nargs="+", default=None, metavar="FILE",
        help="v0.6.0: marks files to check (default: every marks-*.jsonl in the folder).",
    )
    validate.add_argument(
        "--format", choices=["text", "json"], default="text", help="v0.6.0: output format (default: text)."
    )

    report = actions.add_parser(
        "report",
        help="v0.6.0: compare people with the judge and with each other, and correct the judge's solved rates.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n  openbench review report review/",
    )
    report.add_argument("folder", help="v0.6.0: folder with the marks files and the key.")
    report.add_argument(
        "--marks", nargs="+", default=None, metavar="FILE",
        help="v0.6.0: marks files to use (default: every marks-*.jsonl in the folder).",
    )
    report.add_argument("--key", default=None, help="v0.6.0: the key file (default: FOLDER/tasks.key.json).")
    report.add_argument(
        "--output", default=None, help="v0.6.0: folder for report.md and report.json (default: FOLDER)."
    )
    report.add_argument("--seed", type=int, default=0, help="v0.6.0: seed for the intervals (default: 0).")
    report.add_argument(
        "--confidence-level", type=float, default=0.95,
        help="v0.6.0: confidence level between 0.5 and 0.999 (default: 0.95).",
    )
    report.add_argument(
        "--resamples", type=int, default=10_000, help="v0.6.0: number of bootstrap resamples (default: 10000)."
    )
    report.add_argument(
        "--overwrite", action="store_true",
        help="v0.6.0: replace report.md and report.json even if this command didn't write them.",
    )


def handle(args: argparse.Namespace) -> int:
    action = getattr(args, "review_action", None)
    if action == "create":
        return _create(args)
    if action == "mark":
        return _mark(args)
    if action == "validate":
        return _validate(args)
    if action == "report":
        return _report(args)
    print("Error: Specify a review subcommand (create, mark, validate, report).", file=sys.stderr)
    return 2


def _create(args: argparse.Namespace) -> int:
    from openbench.experiments import ExperimentManager
    from openbench.marking import CarriedMarks, carry_over, reviewers_of
    from openbench.paired import ComparisonArm
    from openbench.review import NO_ANSWER, build_review, check_reviewers, find_marks, write_review

    earlier = args.marks_from
    if earlier is not None and not find_marks(earlier):
        raise FileNotFoundError(f"There is no marks-NAME.jsonl in {earlier}, so no marks can be taken from it")
    reviewers = args.reviewers or (reviewers_of(earlier) if earlier else list(DEFAULT_REVIEWERS))
    check_reviewers(reviewers)
    _check_new_folder(args)
    manager = ExperimentManager(experiments_root=args.experiments_dir)
    arms = []
    for identifier in args.runs:
        try:
            arms.append(ComparisonArm.from_experiments(manager, identifier))
        except KeyError as exc:
            print(f"Error: {exc.args[0]}", file=sys.stderr)
            return 1
    review = build_review(arms, tasks=args.sample, seed=args.seed, dataset_path=args.dataset)
    carried = carry_over(earlier, review, reviewers) if earlier else CarriedMarks()
    if earlier:
        review.key["carried_over"] = {
            "answers": {name: len(rows) for name, rows in carried.rows.items()}, "uneven_tasks": carried.uneven_tasks,
        }
    written = write_review(
        review, args.output, reviewers=reviewers, key_path=args.key_output, overwrite=args.overwrite,
        marks=carried.rows,
    )

    sampling = review.key["sampling"]
    print(
        f"Drew {sampling['tasks_picked']} of {sampling['tasks_available']} tasks at random: "
        f"{len(review.tasks)} answers to mark."
    )
    print(_why(args.sample, sampling["tasks_picked"], sampling["tasks_available"]))
    too_few = _too_few(len(arms), sampling["tasks_picked"]) if review.key["judge"] is None else None
    if too_few:
        print(too_few)
    for name, rows in carried.rows.items():
        print(
            f"{name}: {len(rows)} of {len(review.tasks)} answers are the same as in {earlier}, so their marks are "
            "taken over."
        )
    if carried.left_behind:
        print(f"Not taken over, because they aren't named in --reviewers: the marks of {', '.join(carried.left_behind)}.")
    print("Next, mark the answers one at a time:")
    for name in reviewers:
        print(f"  {_mark_command(args.output, name, alone=len(reviewers) == 1)}")
    print(f"Or fill in {' and '.join(written['marks'])} by hand, next to {written['reading']}.")
    print(f"The key names the models. Keep it away from the people who mark: {written['key']}")
    if args.seed is not None:
        print("Don't tell them the --seed either: it could help someone to work out the order.")
    if review.key["not_shown"]:
        print(f"{len(review.key['not_shown'])} empty or unusable answer(s) count as not solved and aren't shown.")
    for reason, count in review.key["left_out"].items():
        if reason != NO_ANSWER:
            print(f"Warning: {count} task(s) left out ({reason.replace('_', ' ')}).", file=sys.stderr)
        else:
            _warn_unanswered(review.key, manager)
    if carried.uneven_tasks:
        print(
            f"Warning: for {carried.uneven_tasks} task(s), only some of the models' answers are left to mark. Someone who "
            "marks them could work out that they come from the same model. To mark all answers blind, leave out "
            "--marks-from.",
            file=sys.stderr,
        )
    lines = sorted({line for warning in review.key["leak_warnings"] for line in warning["lines"]})
    if lines:
        print(
            f"Warning: {len(lines)} answer(s) name a model, provider or run in their text: "
            f"ANSWER {', '.join(map(str, lines[:10]))}{' and more' if len(lines) > 10 else ''}.",
            file=sys.stderr,
        )
    return 0


def _warn_unanswered(key: dict[str, Any], manager: Any) -> None:
    """Say it before anyone marks: which models have no answer to a task, and how to get those answers."""
    from openbench.missing_marks import resume_command, what_to_fill_in
    from openbench.review import NO_ANSWER, _labels
    from openbench.verdict import no_answer_text

    found, labels = key["left_out"][NO_ANSWER], _labels(key)
    text = no_answer_text(
        {labels[arm]: count for arm, count in found["by_model"].items()},
        found["tasks"] + key["sampling"]["tasks_available"],
    )
    verdict = ", and that can keep a verdict from being settled" if len(labels) > 1 else ""
    print(f"Warning: {text}. Those tasks can't be marked{verdict}.", file=sys.stderr)
    commands = [c for arm in found["by_model"] if (c := resume_command(manager, arm, marks=False))]
    if commands:
        hints = what_to_fill_in(commands)
        print("To get the missing answers before anyone marks:", file=sys.stderr)
        for command in commands:
            print(f"  {command}", file=sys.stderr)
        print(" ".join([*hints, "Then make the review again."]), file=sys.stderr)


def _shell(*words: Any) -> str:
    """Write words, such as a path, the way they can be pasted into this computer's terminal."""
    from openbench.shell import command_line

    return command_line([str(word) for word in words])


def _mark_command(folder: Any, reviewer: str, *, alone: bool = False) -> str:
    return _shell("openbench", "review", "mark", folder, *([] if alone else ["--reviewer", reviewer]))


def _check_new_folder(args: argparse.Namespace) -> None:
    """Refuse a folder with marks in it, and say how to make a new review that keeps them."""
    from openbench.exceptions import ConfigurationError
    from openbench.review import _has_marks, find_marks

    folder = Path(args.output)
    marked = [path.name for path in find_marks(folder) if _has_marks(path)]
    if not marked or args.overwrite:
        return
    start = re.sub(r"_\d+$", "", folder.name)
    new = next(name for n in range(2, 10_000) if not (name := folder.with_name(f"{start}_{n}")).exists())
    raise ConfigurationError(
        f"{folder} is a review with marks in it ({', '.join(marked)}), and marks are never overwritten. For a new "
        f"review that keeps the marks that still fit, run the same command with: "
        + _shell("--output", new, "--marks-from", folder)
    )


def _too_few(models: int, tasks: int) -> str | None:
    """Say it before someone marks for an hour. The exact paired test needs this many tasks at best."""
    pairs = models * (models - 1) // 2
    fewest = next(n for n in range(1, 100) if pairs * 2 * 0.5**n <= 0.05)
    if not pairs or tasks >= fewest:
        return None
    return (
        f"{tasks} task{'s are' if tasks > 1 else ' is'} too few to show that a model is better: with {models} models "
        f"it takes at least {fewest}, and usually many more."
    )


def _why(asked: int | None, picked: int, available: int) -> str:
    from openbench.judge_check import recommended_marked_tasks

    advised = recommended_marked_tasks(available)
    if picked < advised:
        return (
            f"You asked for {picked}. For {available} tasks, {advised} are advised. With fewer, the ranges in the "
            "report can be too narrow."
        )
    if picked == available:
        return "That is every task that could be drawn."
    if asked is None:
        return (
            f"With {available} tasks to draw from, {picked} are advised, so that the ranges in the report can be "
            "relied on. --sample changes the number."
        )
    return f"You asked for {picked}. For {available} tasks, {advised} are advised."


def _mark(args: argparse.Namespace) -> int:
    from openbench.marking import MarkingSession, MarkSheet, reviewers_of
    from openbench.review import KEY_FILE, check_reviewers

    if not Path(args.folder).is_dir():
        raise FileNotFoundError(f"Folder does not exist: {args.folder}")
    try:
        reviewer = _whose_marks(args)
        check_reviewers([reviewer])
        sheet = MarkSheet(args.folder, reviewer)
        total = len(sheet.tasks)
        for option, numbers in (("--redo", args.redo), ("--only", args.only or [])):
            wrong = [number for number in numbers if not 1 <= number <= total]
            if wrong:
                raise _UsageError(f"{option} takes numbers from 1 to {total}, not {', '.join(map(str, wrong))}.")
    except _UsageError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    command = _mark_command(args.folder, reviewer, alone={*reviewers_of(args.folder), reviewer} == {reviewer})
    only = None if args.only is None else [number - 1 for number in args.only]
    limited = f" --only {' '.join(map(str, args.only))}" if args.only else ""
    if args.redo or not all(sheet.is_done(answer) for answer in (range(total) if only is None else only)):
        _show(f"{total} answers to mark, {sheet.done} done. Every mark is saved at once in {sheet.path}.")
        _show("For each point, say whether the answer does it: y (yes), n (no) or u (unsure).")
        _show("Judge only the text shown. Some points describe something a good answer would not do. Mark them the")
        _show("same way: y if the answer does it.")
        _show("Type b to go back, s to stop, ? for more. The same command goes on where you stopped.")
    code = 0
    try:
        finished = MarkingSession(sheet, read=input, write=_show).ask_all([number - 1 for number in args.redo], only)
    except (EOFError, KeyboardInterrupt):
        finished, code = False, 1
        _show("")
    if not finished:
        _show(f"Stopped. {sheet.done} of {total} answers are marked, saved in {sheet.path}. To go on:")
        _show(f"  {command}{limited}")
        return code
    _show(f"{f'All {total} answers' if only is None else 'These answers'} are marked, in {sheet.path}.")
    _show(f"To correct one, add --redo and its number: {command} --redo {total}")
    if (Path(args.folder) / KEY_FILE).is_file():
        _show("Next, when everyone is done:")
        _show(f"  {_shell('openbench', 'review', 'report', args.folder)}")
    else:
        _show(f"Next: send {sheet.path.name} to the person who made this review.")
    return 0


class _UsageError(ValueError):
    """A wrong option. The command exits with code 2."""


def _whose_marks(args: argparse.Namespace) -> str:
    """Return the person's name: the one given, or the only one there is."""
    from openbench.marking import reviewers_of

    names = reviewers_of(args.folder)
    if args.reviewer is None:
        if len(names) == 1:
            return names[0]
        if not names:
            raise _UsageError(f"There is no marks file in {args.folder} yet. Say who you are with --reviewer NAME.")
        raise _UsageError(
            f"This review is for {' and '.join(names)}. Say who you are, for example: "
            f"{_mark_command(args.folder, names[0])}"
        )
    # On some systems marks-Ana and marks-ana are one file, so upper and lower case are the same person.
    return next((name for name in names if name.lower() == args.reviewer.lower()), None) or _new_person(args, names)


def _new_person(args: argparse.Namespace, names: list[str]) -> str:
    """Let someone join a review later, but not by a slip of the keyboard."""
    if names:
        _show(f"There are marks files for {' and '.join(names)}, but none for {args.reviewer!r}.")
        try:
            answer = input(f"Start a new one for {args.reviewer!r}? (y/n): ")
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            raise _UsageError(f"Nothing was changed. Use --reviewer with one of: {', '.join(names)}.")
    return str(args.reviewer)


def _show(text: str) -> None:
    """Print a line, also where the terminal can't show every character of an answer."""
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "ascii"
        print(text.encode(encoding, "replace").decode(encoding))


def _marks_files(args: argparse.Namespace) -> list[Path]:
    from openbench.exceptions import ConfigurationError
    from openbench.review import find_marks

    if not Path(args.folder).is_dir():
        raise FileNotFoundError(f"Folder does not exist: {args.folder}")
    files = [Path(name) for name in args.marks] if args.marks else find_marks(args.folder)
    if not files:
        raise ConfigurationError(f"No marks-*.jsonl file in {args.folder}. Name the files with --marks.")
    return files


def _print_errors(checked: Any, file: Any, limit: int | None = None) -> None:
    for error in checked.errors[:limit]:
        print(f"  {error['file']}, line {error['line']}: {error['message']}", file=file)
    if limit is not None and len(checked.errors) > limit:
        print(f"  and {len(checked.errors) - limit} more", file=file)


def _validate(args: argparse.Namespace) -> int:
    from openbench.review import TASKS_FILE, load_marks, load_task_points

    files = _marks_files(args)
    checked = load_marks(files, load_task_points(Path(args.folder) / TASKS_FILE))
    if args.format == "json":
        print(json.dumps(checked.to_dict(), indent=2, ensure_ascii=False))
        return 0 if checked.valid else 1
    if checked.errors:
        print(f"{len(checked.errors)} problem(s) to fix:")
        _print_errors(checked, sys.stdout)
    else:
        print("No mistakes found.")
    for line in _how_far(checked):
        print(line)
    if not checked.marks and checked.valid:
        print("Nothing has been marked yet.")
    if checked.valid:
        _print_unfinished(args, checked)
    for warning in checked.warnings:
        where = f"{warning['file']}, line {warning['line']}: " if "file" in warning else ""
        print(f"Note: {where}{warning['message']}")
    return 0 if checked.valid else 1


def _how_far(checked: Any) -> list[str]:
    return [
        f"{name}: {row['answers_marked']} of {checked.answers} answers marked"
        for name, row in checked.reviewers().items()
    ]


def _print_unfinished(args: argparse.Namespace, checked: Any) -> None:
    from openbench.marking import reviewers_of

    done = checked.reviewers()
    if args.marks:
        return
    for name in reviewers_of(args.folder):
        row = done.get(name)
        if row is None or row["answers_marked"] < checked.answers or row["points_left_empty"]:
            print(f"To go on marking: {_mark_command(args.folder, name)}")


def _report(args: argparse.Namespace) -> int:
    from openbench.integrity import compute_file_sha256
    from openbench.people_verdict import settle_sentence
    from openbench.review import (
        KEY_FILE,
        TASKS_FILE,
        build_report,
        key_points,
        load_key,
        load_marks,
        main_sentences,
        write_report,
    )
    from openbench.shell import command_line

    files = _marks_files(args)
    key_file = Path(args.key) if args.key else Path(args.folder) / KEY_FILE
    key = load_key(key_file)
    checked = load_marks(files, key_points(key))
    if not checked.valid:
        print(f"Error: {len(checked.errors)} problem(s) in the marks:", file=sys.stderr)
        _print_errors(checked, sys.stderr, limit=20)
        return 1
    report = build_report(
        key,
        checked,
        analysis_seed=args.seed,
        confidence_level=args.confidence_level,
        resamples=args.resamples,
        inputs=[{"file": path.name, "sha256": compute_file_sha256(path)} for path in [key_file, *files]],
    )
    tasks_file = Path(args.folder) / TASKS_FILE
    if tasks_file.is_file() and compute_file_sha256(tasks_file) != key["tasks_jsonl_sha256"]:
        report["warnings"].insert(
            0,
            {
                "code": "tasks_changed",
                "message": f"{TASKS_FILE} was changed after it was created. People may have marked other text.",
            },
        )
    markdown, data = write_report(report, args.output or args.folder, overwrite=args.overwrite)
    for line in _how_far(checked):
        print(line)
    _print_unfinished(args, checked)
    for sentence in main_sentences(report):
        print(sentence)
    for warning in report["warnings"]:
        if warning["code"] != "unfinished_marks":  # said above, with the command to go on
            print(f"Warning: {warning['message']}", file=sys.stderr)
    print(f"Report: {markdown} and {data}")
    print("It names the models. Don't show it to anyone who is still marking.")
    left_open = [row for row in report["people_results"] if row["left_open"]]
    if left_open and (key["judge"] is not None or len(report["models"]) > 1):
        harm = "can keep a verdict from being settled" if key["judge"] is None else "makes the corrected rates less exact"
        print(
            f"People left an answer open or unsure on {len(left_open)} task(s), and that {harm}. "
            + settle_sentence(
                sorted(number for row in left_open for number in row["answers"]),
                sum(1 for row in report["reviewers"].values() if row["answers_marked"]),
                folder=_shell(args.folder),
            )
            + "\nDo that before you look at the report or the verdict."
        )
    if key["judge"] is None and len(report["models"]) > 1 and any(row["people"] for row in report["people_results"]):
        runs = [model["arm_id"] for model in report["models"]]
        split = [row for row in report["people_results"] if row["reason"] == "split"]
        if split:
            print(
                f"People were split evenly on {len(split)} task(s), so those can't show which model is better. "
                + settle_sentence(
                    sorted(number for row in split for number in row["answers"]),
                    sum(1 for row in report["reviewers"].values() if row["answers_marked"]),
                    folder=_shell(args.folder),
                )
                + "\nDo that before you look at the report or the verdict."
            )
        command = ["openbench", "verdict", "--runs", *runs, "--gap", "0.1", "--people", str(data)]
        print(
            "For a verdict by these marks alone, choose the gap before you open the report. "
            "0.1 is 10 percentage points:\n"
            f"  {command_line(command)}"
        )
    return 0
