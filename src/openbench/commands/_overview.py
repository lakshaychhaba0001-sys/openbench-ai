"""The order of the commands in ``openbench --help`` (v0.6.0).

Only the overview is made here. A command's own help, and its name, stay where it is defined.
"""

from __future__ import annotations

import argparse
from typing import Any

#: A name that isn't a command yet is skipped, and its line appears when the command is added.
GROUPS: tuple[tuple[str, dict[str, str]], ...] = (
    ("start here", {
        "init": "Try it: a small example test, free and without a key",
        "pick": "Compare once: ask two or more models your own tasks",
        "paste": "Without a key: paste answers from a chat window",
        "suite": "A test you repeat: the same tasks every time",
    }),
    ("tasks", {
        "validate-dataset": "Check your tasks for mistakes before a run",
        "checklist": "Let a model draft what a good answer has to do",
        "list-datasets": "List the built-in datasets, or those in a folder",
        "inspect-dataset": "Show what a dataset holds, with a few examples",
        "dataset-stats": "Count what is in a dataset and how long it is",
        "import-dataset": "Turn a file of questions and answers into a dataset",
        "dataset-card": "Write a page that describes a dataset",
        "audit-contamination": "Look for text that a dataset shares with another",
    }),
    ("answers and scores", {
        "run": "Ask one model every task, score and store the answers",
        "import-answers": "Read finished answers from a CSV or JSONL file",
        "evaluate": "Score a file of answers that you already have",
        "runs": "List, show, check, resume, compare or delete runs",
    }),
    ("compare models", {
        "verdict": "Say which model did better, or that it isn't settled",
        "analyze": "Compare stored runs with the full statistics",
        "rank": "Put several models in order, with the uncertainty",
        "compare": "Put saved evaluation files side by side",
        "plan": "How many tasks a comparison needs",
    }),
    ("people and judges", {
        "review": "People mark answers without knowing the model",
        "preferences": "People choose the better of two answers, blind",
        "judge": "A model chooses the better of two answers",
    }),
    ("reports", {
        "results-page": "Build web pages from stored runs, ready to share",
        "serve": "Look at runs and reports in your browser",
        "export": "Turn a saved result into CSV or Markdown",
        "history": "List, show and compare earlier evaluations",
    }),
    ("setup", {
        "doctor": "Check this computer and say what to fix",
        "providers": "List the providers, or check that one answers",
        "metrics": "List the ways to score an answer",
        "plugins": "List the installed plugins",
        "cache": "Show, prune or clear the stored model answers",
    }),
)
OTHER_TITLE = "other commands"


class OverviewFormatter(argparse.HelpFormatter):
    """Leaves room for the longest command name, so that every command keeps to one line."""

    def __init__(self, prog: str) -> None:
        super().__init__(prog, max_help_position=26)


def group_commands(parser: argparse.ArgumentParser, subparsers: Any) -> None:
    """Show the commands of ``parser`` in groups. Call it after the last command was added.

    This changes the help text alone. A command without a line in ``GROUPS`` is listed under
    "other commands" with its own help.
    """
    # argparse has no public way to group subcommands. It reads these lists only to print help.
    left = {entry.dest: entry for entry in subparsers._choices_actions}  # noqa: SLF001
    groups = []
    for title, lines in GROUPS:
        entries = []
        for name, line in lines.items():
            if left.pop(name, None) is not None:
                entries.append(argparse.Action([], dest=name, metavar=name, help=line))
        groups.append((title, entries))
    groups.append((OTHER_TITLE, list(left.values())))

    shown = []
    for title, entries in groups:
        if entries:
            group = parser.add_argument_group(title)
            group._group_actions.extend(entries)  # noqa: SLF001
            shown.append(group)
    parser._action_groups[:] = [*shown, parser._optionals]  # noqa: SLF001
