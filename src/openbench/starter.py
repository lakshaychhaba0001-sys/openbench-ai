"""The files that ``openbench init`` writes: tasks and a suite file (v0.6.0).

:func:`starter_suite` returns the content of a suite file for the models given, and
:func:`write_starter` writes it next to a small task folder. Nothing that exists is replaced.
The tasks are invented. Each has an answer, so that ``accuracy`` can score it without a judge, and
a checklist, for when a judge model marks the answers.

With the user's own questions, there is one task for each and one ``ALL.checklist.md`` for all of
them. Those tasks have no answers, so a suite file for them needs a judge.
"""

from __future__ import annotations

import json
import re
import tempfile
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
address that works with `openai_compatible`. For OpenAI itself it is `https://api.openai.com/v1`. {_DOCS}/providers.md
lists the other choices.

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

If you have a list of questions in a text file, this makes a new test from it:

```bash
openbench init --dir my_questions --from questions.txt
```

Or do it by hand. Copy the files of a task, give them a new name and change the text. `NAME.md` is the task and `NAME.answer.md` the words
that a right reply has to contain. Delete the examples when you no longer need them. Then check the files:

```bash
openbench validate-dataset {TASKS_NAME}
```

`gap` in `{SUITE_NAME}` is the smallest difference that matters to you: 0.2 is 20 percentage points, such as 60% against 80%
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


SHARED_CHECKLIST = """# What a good answer does. This list counts for every task in this folder that has no checklist
# and no sample answer of its own.
#
# These lines are only a start. Change them to what matters for YOUR questions: the more exactly
# you say it, the more the result is worth. One point per line, and [3] means 3 marks.
- [3, overall] Answers the question that was asked, and all parts of it
- [2, overall] Says plainly what to do or what to know, without anything beside the point
- [1, overall] Short, friendly and easy to read
- [must not] Asks the reader to look for the answer somewhere else
"""

_PASTE = f"""**Without a key, from a chat window.** This shows you one task after the other. You paste the answers back:

```bash
openbench paste --tasks {TASKS_NAME}/ --model-name "Model A"
```

Do the same for the second model. The command then says how to mark the answers by hand.

"""


def questions_readme(*, with_paste: bool) -> str:
    """The README of a folder made from the user's questions."""
    return f"""# Your test

Two or more models get your questions, and you learn which one answers them better.

## What is here

- `q01.md` and so on: one file for each question. That is what a model gets to read. You can change the text, add
  files and delete files.
- `ALL.checklist.md`: what a good answer does. It counts for every question that has no checklist of its own.

## 1. Say what a good answer does

Open `ALL.checklist.md` in a text editor. The lines in there are only a start. Each line is one point:

- `- [3] Names the price` is worth 3 marks.
- `- [must not] Promises a refund` means that an answer which does this has failed, whatever its marks.
- `- [1, overall] Friendly` is about the answer as a whole, such as its tone.

If one question needs points of its own, such as the right price, write them into a file like `q01.checklist.md`. For
that question they take the place of `ALL.checklist.md`, so repeat there what should still count.

This shows what was read, with the marks:

```bash
openbench validate-dataset {TASKS_NAME}
```

## 2. Ask the models

**With models on your own computer, or from a company with a key.** A judge, which is one more model, marks the
answers by your checklist:

```bash
openbench pick --tasks {TASKS_NAME}/ --models ollama=llama3.2:3b ollama=qwen2.5:7b --judge-model ollama=JUDGE-MODEL --gap 0.2 --dry-run
```

With `--dry-run` nothing is sent. You see the plan, and who would get your questions. Leave it out to start. `--gap` is
the smallest difference that matters to you: 0.2 is 20 percentage points, such as 60% against 80% solved. Models on
your own computer come from https://ollama.com and are free. For others, see {_DOCS}/pick.md

{_PASTE if with_paste else ""}## 3. Keep the test, to repeat it

Save this as `{SUITE_NAME}`, one folder up, with your models in it. If the file is already there, you have this step
behind you:

```json
{{
  "suite_version": 1,
  "name": "my first test",
  "tasks": "{TASKS_NAME}/",
  "gap": 0.2,
  "models": [
    {{"id": "first", "provider": "ollama", "model": "llama3.2:3b"}},
    {{"id": "second", "provider": "ollama", "model": "qwen2.5:7b"}}
  ],
  "metrics": ["checklist_solved", "checklist"],
  "judge": {{"provider": "ollama", "model": "JUDGE-MODEL"}},
  "max_tokens": 500
}}
```

```bash
openbench suite run {SUITE_NAME} --dry-run
```

A change of a question or of a checklist makes it a new test. Results from before are then not mixed with new ones.
More about the file: {_DOCS}/suites.md
"""


def starter_suite(
    models: Sequence[tuple[str, str, str | None]], *, api_key_env: str | None = None,
    judge: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return the content of a suite file for models given as ``(provider, model, endpoint)``.

    With a ``judge`` (its ``provider``, ``model`` and maybe ``endpoint`` and ``api_key_env``) the
    answers are marked by checklist, and otherwise by looking for the sample answer.
    """
    taken: set[str] = set()
    entries = []
    for provider, name, endpoint in models:
        entry = {"id": _short_name(name, taken), "provider": provider, "model": name}
        if endpoint is not None:
            entry["endpoint"] = endpoint
        if api_key_env is not None:
            entry["api_key_env"] = api_key_env
        entries.append(entry)
    data = {
        "suite_version": 1,
        "name": "my first test",
        "tasks": f"{TASKS_NAME}/",
        "gap": 0.2,
        "models": entries,
        "metrics": ["checklist_solved", "checklist"] if judge else ["accuracy"],
    }
    if judge:
        data["judge"] = dict(judge)
    data["max_tokens"] = 500
    return data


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


def check_starter(
    folder: str | Path, data: dict[str, Any] | None, questions: Sequence[str] | None = None
) -> Suite | None:
    """Raise ``ConfigurationError`` if these files can't be written, or if they wouldn't run.

    The files are made in a temporary folder and planned there, as ``openbench suite run`` does it.
    Nothing is sent, and nothing is written to ``folder``.
    """
    from openbench.exceptions import OpenBenchError
    from openbench.suite import open_suite, plan_suite

    _refuse_to_replace(folder)
    if data is None:
        return None
    with tempfile.TemporaryDirectory() as trial:
        try:
            write_starter(trial, data, questions)
            test = open_suite(Path(trial) / SUITE_NAME)
            plan_suite(test)
        except (OpenBenchError, ValueError) as exc:
            raise ConfigurationError(str(exc).replace(str(Path(trial)), str(Path(folder)))) from exc
        except TypeError:  # it needs something that only a program can give, such as a function
            names = sorted({str(model["provider"]) for model in data["models"]})
            raise ConfigurationError(f"the provider {' or '.join(names)} can only be used from Python") from None
    return test.suite


def _refuse_to_replace(folder: str | Path) -> tuple[Path, Path]:
    target = validate_safe_output_path(folder)
    suite_file, tasks = target / SUITE_NAME, target / TASKS_NAME
    there = [path for path in (suite_file, tasks) if _is_there(path)]
    if there:
        raise ConfigurationError(
            f"{' and '.join(str(path) for path in there)} already exist{'s' if len(there) == 1 else ''}. "
            "Nothing was written, because your files are never replaced. Choose another folder with --dir."
        )
    return suite_file, tasks


def question_ids(count: int) -> list[str]:
    """``q01``, ``q02`` ...: long enough that the order of the file stays."""
    width = max(2, len(str(count)))
    return [f"q{number:0{width}}" for number in range(1, count + 1)]


def write_starter(
    folder: str | Path, data: dict[str, Any] | None, questions: Sequence[str] | None = None
) -> list[Path]:
    """Write the tasks and, unless ``data`` is ``None``, the suite file. Return the files.

    The tasks are the examples, or one for each of ``questions`` with one checklist for all.
    Refused before anything is written when the suite file or a task folder with anything in it is
    already there.
    """
    from openbench.commands import find
    from openbench.taskfolder import SHARED_NAME, parse_checklist_text, write_task

    suite_file, tasks = _refuse_to_replace(folder)
    written: list[Path] = []
    texts: list[tuple[Path, str]] = []
    if questions is None:
        for task in TASKS:
            written += write_task(
                tasks, task.id, task.prompt, answer=task.answer, checklist=parse_checklist_text(task.checklist)
            )
        texts.append((tasks / "README.md", README))
    else:
        tasks.mkdir(parents=True, exist_ok=True)
        for task_id, question in zip(question_ids(len(questions)), questions, strict=True):
            texts.append((tasks / f"{task_id}.md", f"{question}\n"))
        texts.append((tasks / f"{SHARED_NAME}.checklist.md", SHARED_CHECKLIST))
        texts.append((tasks / "README.md", questions_readme(with_paste=find("paste") is not None)))
    if data is not None:
        texts.append((suite_file, suite_text(data)))
    for path, text in texts:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        written.append(path)
    return written


def _is_there(path: Path) -> bool:
    """Whether something stands in the way. An empty folder doesn't."""
    if path.name == TASKS_NAME and path.is_dir():
        return any(path.iterdir())
    return path.exists() or path.is_symlink()
