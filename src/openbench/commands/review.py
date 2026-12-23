"""``openbench review``: let people mark checklist answers blind, and check the judge (v0.6.0)."""

from __future__ import annotations

import argparse
import json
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
        "--tasks", type=int, default=None,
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
        "--reviewers", nargs="+", default=list(DEFAULT_REVIEWERS), metavar="NAME",
        help="v0.6.0: a short name for each person, not an email address. Each gets a marks-NAME.jsonl to fill in.",
    )
    create.add_argument(
        "--dataset", default=None,
        help="v0.6.0: the dataset with the checklists, if it isn't where the run found it.",
    )
    create.add_argument(
        "--key-output", default=None,
        help="v0.6.0: where to write the key that names the models (default: OUTPUT/tasks.key.json).",
    )
    create.add_argument(
        "--overwrite", action="store_true",
        help="v0.6.0: replace existing files. Files with marks in them are never replaced.",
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
    report.add_argument("--overwrite", action="store_true", help="v0.6.0: replace an existing report.")


def handle(args: argparse.Namespace) -> int:
    action = getattr(args, "review_action", None)
    if action == "create":
        return _create(args)
    if action == "validate":
        return _validate(args)
    if action == "report":
        return _report(args)
    print("Error: Specify a review subcommand (create, validate, report).", file=sys.stderr)
    return 2


def _create(args: argparse.Namespace) -> int:
    from openbench.experiments import ExperimentManager
    from openbench.paired import ComparisonArm
    from openbench.review import NO_ANSWER, build_review, check_reviewers, write_review

    check_reviewers(args.reviewers)
    manager = ExperimentManager(experiments_root=args.experiments_dir)
    arms = []
    for identifier in args.runs:
        try:
            arms.append(ComparisonArm.from_experiments(manager, identifier))
        except KeyError as exc:
            print(f"Error: {exc.args[0]}", file=sys.stderr)
            return 1
    review = build_review(arms, tasks=args.tasks, seed=args.seed, dataset_path=args.dataset)
    written = write_review(
        review, args.output, reviewers=args.reviewers, key_path=args.key_output, overwrite=args.overwrite
    )

    sampling = review.key["sampling"]
    print(
        f"Drew {sampling['tasks_picked']} of {sampling['tasks_available']} tasks at random: "
        f"{len(review.tasks)} answers to mark."
    )
    print(_why(args.tasks, sampling["tasks_picked"], sampling["tasks_available"]))
    print(f"Read the answers in: {written['reading']}")
    print('Fill in one file per person, with "yes", "no" or "unsure" for each point:')
    for path in written["marks"]:
        print(f"  {path}")
    print(f"Then check them with: openbench review validate {args.output}")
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
            "relied on. --tasks changes the number."
        )
    return f"You asked for {picked}. For {available} tasks, {advised} are advised."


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
    for name, row in checked.reviewers().items():
        print(f"{name}: {row['answers_marked']} of {checked.answers} answers marked")
    if not checked.marks and checked.valid:
        print("Nothing has been marked yet.")
    for warning in checked.warnings:
        where = f"{warning['file']}, line {warning['line']}: " if "file" in warning else ""
        print(f"Note: {where}{warning['message']}")
    return 0 if checked.valid else 1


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
    for sentence in (report["corrected_rates"] or report["judge_check"])["sentences"]:
        print(sentence)
    for warning in report["warnings"]:
        print(f"Warning: {warning['message']}", file=sys.stderr)
    print(f"Report: {markdown} and {data}")
    print("It names the models. Don't show it to anyone who is still marking.")
    left_open = [row for row in report["people_results"] if row["left_open"]]
    if key["judge"] is None and len(report["models"]) > 1 and left_open:
        print(
            f"People left an answer open or unsure on {len(left_open)} task(s), and that can keep a verdict from being "
            "settled. "
            + settle_sentence(
                sorted(number for row in left_open for number in row["answers"]),
                sum(1 for row in report["reviewers"].values() if row["answers_marked"]),
                listed_in="open_answers_to_settle",
            )
            + " Do that before you look at the report or the verdict."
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
                )
                + " Do that before you look at the report or the verdict."
            )
        command = ["openbench", "verdict", "--runs", *runs, "--gap", "0.1", "--people", str(data)]
        print(
            "For a verdict by these marks alone, choose the gap before you open the report. 0.1 is 10 points:\n"
            f"  {command_line(command)}"
        )
    return 0
