"""The files that ``openbench init`` writes: example tasks and a suite file (v0.6.0).

:func:`starter_suite` returns the content of a suite file for the models given, and
:func:`write_starter` writes it next to a small task folder. Nothing that exists is replaced.
The tasks are invented. Each has an answer, so that ``accuracy`` can score it without a judge, and
a checklist, for when a judge model marks the answers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from openbench.exceptions import ConfigurationError
from openbench.security import validate_safe_output_path

if TYPE_CHECKING:
    from openbench.suite import Suite

TASKS_NAME = "my_tasks"
SUITE_NAME = "my_test.json"
_DOCS = "https://github.com/lakshaychhaba0001-sys/openbench-ai/blob/main/docs"


class StarterTask(NamedTuple):
    id: str
    prompt: str
    #: Words that a right reply has to contain, for ``accuracy``.
    answer: str
    checklist: str


TASKS = (
    StarterTask(
        "invoice-date",
        """Here is a line from an invoice:

Invoice 2041, dated 12 February 2026. Please pay within 30 days of the invoice date.

What is the last day to pay? Reply with the date only, written like 2026-01-31.""",
        "2026-03-14",
        """- [3] Gives 14 March 2026 as the last day to pay
- [1, overall] Contains the date and nothing else""",
    ),
    StarterTask(
        "refund-reply",
        """You answer customers of a small online shop.

The shop's rule: a payment that was taken twice is returned in 5 to 7 working days.

The customer writes: "Hi, I ordered a lamp yesterday and my card was charged twice! Please fix this. Ana"

Write a short, friendly reply. Give the time exactly as the rule does.""",
        "5 to 7 working days",
        """# One point per line. The number is what the point is worth.
- [3] Says that the extra payment will be returned
- [2] Gives the time as 5 to 7 working days
- [1, overall] Friendly and easy to read
- [must not] Promises something that the shop's rule doesn't say""",
    ),
    StarterTask(
        "sort-message",
        """Sort this customer message into one group: Billing, Delivery, Technical or Other.

"The app closes by itself every time I open my order list. I have tried it on two phones."

Reply with the name of the group only.""",
        "Technical",
        """- [2] Chooses the group Technical
- [must not] Names more than one group""",
    ),
)

#: ``README`` files in a task folder are never read as tasks.
README = f"""# Your first test

A test gives the same tasks to two or more models and says which did better.

## What is here

- `{SUITE_NAME}`, one folder up, is the test: which tasks, which models, and how answers are scored.
- This folder has the tasks. `refund-reply.md` is what a model gets to read.
  `refund-reply.answer.md` holds words that a right reply has to contain.
  `refund-reply.checklist.md` lists what a good reply does.

The three tasks are invented examples. Three are enough to see how it works, and far too few to choose a model.

## Run it

Open a terminal in the folder that has `{SUITE_NAME}`:

```bash
openbench suite run {SUITE_NAME}
openbench suite report {SUITE_NAME} --output report.html
```

The first command runs the test. The second writes a page that you can open in your browser.

If the test says `"provider": "mock"`, no real model is asked. The mock provider stands in for a model: it copies the
answers from this folder, needs no key and costs nothing. Its result means nothing.

## Use real models

Open `{SUITE_NAME}` in a text editor, replace everything from `"models": [` to the `]` that closes it, and run the
test again.

**On your own computer, free:** install Ollama from https://ollama.com, then get two models:

```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:7b
```

```json
"models": [
  {{"id": "llama", "provider": "ollama", "model": "llama3.2:3b"}},
  {{"id": "qwen", "provider": "ollama", "model": "qwen2.5:7b"}}
]
```

A model on your own computer can be slow. If answers are missing because of a timeout, add `--timeout 300` to the
`suite run` command.

**From a company, with a key:** put in the company's address and the names of two of its models. Many companies offer an
address that works with `openai_compatible`; {_DOCS}/providers.md lists the other choices.

```json
"models": [
  {{"id": "first", "provider": "openai_compatible", "model": "MODEL-A",
   "endpoint": "https://api.example.com/v1", "api_key_env": "MY_API_KEY"}},
  {{"id": "second", "provider": "openai_compatible", "model": "MODEL-B",
   "endpoint": "https://api.example.com/v1", "api_key_env": "MY_API_KEY"}}
]
```

The key itself never goes in the file. Set it in the terminal, each time you open a new one:

- macOS and Linux: `export MY_API_KEY="your key"`
- Windows PowerShell: `$env:MY_API_KEY = "your key"`

These requests can cost money. Look first at what would be sent. This sends nothing:

```bash
openbench suite run {SUITE_NAME} --dry-run
```

To see the highest cost there and to set a limit, add your prices: {_DOCS}/suites.md

## Write your own tasks

Copy the files of a task, give them a new name and change the text. `NAME.md` is the task and `NAME.answer.md` the words
that a right reply has to contain. Delete the examples when you no longer need them. Then check the files:

```bash
openbench validate-dataset {TASKS_NAME}
```

`gap` in `{SUITE_NAME}` is the smallest difference that matters to you: 0.2 is 20 points, such as 60% against 80%
solved. Choose it before you see a result.

## Let a model mark the checklists

Looking for words can't tell a friendly reply from a rude one. A judge, which is one more model, can mark each point of
the checklists. Every task then needs a checklist. In `{SUITE_NAME}`, replace the line that starts with `"metrics"`:

```json
"metrics": ["checklist_solved", "checklist"],
"judge": {{"provider": "ollama", "model": "JUDGE-MODEL"}},
```

The judge should be another model than the ones you compare. More about checklists: {_DOCS}/checklists.md
"""


def starter_suite(
    models: Sequence[tuple[str, str]], *, endpoint: str | None = None, api_key_env: str | None = None,
) -> dict[str, Any]:
    """Return the content of a suite file for ``(provider, model)`` pairs."""
    taken: set[str] = set()
    entries = []
    for provider, name in models:
        entry = {"id": _short_name(name, taken), "provider": provider, "model": name}
        if endpoint is not None:
            entry["endpoint"] = endpoint
        if api_key_env is not None:
            entry["api_key_env"] = api_key_env
        entries.append(entry)
    return {
        "suite_version": 1,
        "name": "my first test",
        "tasks": f"{TASKS_NAME}/",
        "gap": 0.2,
        "models": entries,
        "metrics": ["accuracy"],
        "max_tokens": 500,
    }


def _short_name(model: str, taken: set[str]) -> str:
    """An ID that the suite file allows, and that no earlier model has."""
    base = re.sub(r"[^A-Za-z0-9_.-]+", "-", model.rpartition("/")[2]).strip("-")[:60] or "model"
    name, number = base, 2
    while name in taken:
        name, number = f"{base}-{number}", number + 1
    taken.add(name)
    return name


def suite_text(data: dict[str, Any]) -> str:
    """The suite file as text, with one line for each model, so that it is easy to change by hand."""
    def one_line(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False)

    fields = []
    for key, value in data.items():
        shown = one_line(value)
        if key == "models":
            shown = "[\n" + ",\n".join(f"    {one_line(model)}" for model in value) + "\n  ]"
        fields.append(f"  {one_line(key)}: {shown}")
    return "{\n" + ",\n".join(fields) + "\n}\n"


def check_starter(data: dict[str, Any], folder: str | Path) -> Suite:
    """Raise ``ConfigurationError`` if ``openbench suite run`` would refuse this content."""
    from openbench.dataset import Dataset
    from openbench.suite import SuiteTest, make_provider, parse_suite

    suite = parse_suite(data, Path(folder) / SUITE_NAME)
    test = SuiteTest(
        suite=suite, dataset=Dataset(name=TASKS_NAME, records=[], source_path=suite.tasks), metric="accuracy",
        metrics=("accuracy",), system_prompt=None, task_hashes={}, fingerprint="",
    )
    for model in suite.models:
        try:
            make_provider(test, model)
        except TypeError:  # it needs something that only a program can give, such as a function
            raise ConfigurationError(f"the provider {model.provider} can only be used from Python") from None
    return suite


def write_starter(folder: str | Path, data: dict[str, Any]) -> list[Path]:
    """Write the example tasks and the suite file, and return the files.

    Refused before anything is written when the suite file or a task folder with anything in it is
    already there.
    """
    from openbench.taskfolder import parse_checklist_text, write_task

    target = validate_safe_output_path(folder)
    suite_file, tasks = target / SUITE_NAME, target / TASKS_NAME
    there = [path for path in (suite_file, tasks) if _is_there(path)]
    if there:
        raise ConfigurationError(
            f"{' and '.join(str(path) for path in there)} already exist{'s' if len(there) == 1 else ''}. "
            "Nothing was written, because your files are never replaced."
        )
    written: list[Path] = []
    for task in TASKS:
        written += write_task(
            tasks, task.id, task.prompt, answer=task.answer, checklist=parse_checklist_text(task.checklist)
        )
    for path, text in ((tasks / "README.md", README), (suite_file, suite_text(data))):
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        written.append(path)
    return written


def _is_there(path: Path) -> bool:
    """Whether something stands in the way. An empty folder doesn't."""
    if path.name == TASKS_NAME and path.is_dir():
        return any(path.iterdir())
    return path.exists() or path.is_symlink()
