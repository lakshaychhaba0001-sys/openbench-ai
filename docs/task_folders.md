# Your own tasks as text files

You can test models on your own work without learning a file format first. Put each task in a text
file, say in a second file what a good answer is, and give OpenBench the folder.

*New in v0.6.0, not yet on PyPI.*

## An example

```text
my_tasks/
  capital.md               the prompt
  capital.answer.md        the answer
  refund.md                the prompt
  refund.checklist.md      what a good reply must do
```

`capital.md` holds what you would send to the model:

```text
What is the capital of France? Reply with the name only.
```

`capital.answer.md` holds the answer: `Paris`.

A reply to a customer has no single right wording, so `refund.md` gets a checklist instead. This is
`refund.checklist.md`:

```text
# One point per line
- [3] Says the extra payment will be returned
- [2] Gives the time as 5 to 7 working days
- [1, overall] Polite and easy to read
- [must] Answers in the customer's language
- [must not] Promises something the policy doesn't allow
```

Every command that takes a dataset takes the folder:

```bash
openbench validate-dataset my_tasks/
openbench run --dataset my_tasks/ --provider mock --model demo --metrics llm_judge --dry-run
```

`validate-dataset` checks every file and names the file and the line when something is wrong.
`--quality-checks` works on a folder too.

## The files

Each `.md` or `.txt` file directly inside the folder is one task. Its text is the prompt.

| File | What it holds |
| --- | --- |
| `NAME.md` or `NAME.txt` | The prompt. |
| `NAME.answer.md` or `NAME.answer.txt` | A sample answer. |
| `NAME.checklist.md` or `NAME.checklist.txt` | A checklist. |

- A task needs an answer, a checklist, or both. With both, the answer is one good example.
- An empty file is an error, and so is an answer or a checklist whose task isn't there.
- These are not read: a file called `README`, hidden files, other kinds of files, and folders
  inside the folder. A file that ends in `.checklist.draft.md` isn't read either, so you can keep
  an unfinished checklist there.
- **A folder that has a `.jsonl` file anywhere inside it is a JSONL dataset**, as before. Its text
  files are then ignored.
- Save the files as UTF-8, which most editors do by default. Line breaks at the end of a file
  don't count, and Windows and Unix line breaks give the same task.

## Checklist lines

Each point is one line that starts with `- `. Empty lines and lines that start with `#` are
skipped. A long point stays on one line, because the next line would be a new point.

| Start of the line | Meaning |
| --- | --- |
| `- Text` | Worth 1 mark. |
| `- [3] Text` | Worth 3 marks, from 1 to 100. |
| `- [must] Text` | If the answer doesn't do this, it isn't solved, whatever its marks. |
| `- [must not] Text` | If the answer does this, it isn't solved, whatever its marks. |
| `- [2, not] Text` | Worth 2 marks if the answer does **not** do this. |
| `- [must, 2] Text` | A must point that also carries 2 marks. `[must not, 2]` works too. |
| `- [1, overall] Text` | About the answer as a whole. `overall` also goes with `must` and `must not`. |

Use `overall` for a quality of the whole answer, such as its tone or its length, where no single
quote from the answer could show that the point is met.

- Write a "not" point as the bad thing itself: "Promises something the policy doesn't allow".
- At least one point must carry marks.
- Any other word in the brackets is an error, so that a typo such as `[msut]` is caught. If the
  point itself starts with a bracket, put its marks first: `- [1] [Name] is replaced by a real name`.

The points get the IDs `p1`, `p2` and so on, from top to bottom. [Tasks with a
checklist](checklists.md) explains how marks become a result, and which metrics can score a task
that has no answer. The default metrics can't.

## IDs, order and stored runs

- The task's ID is its file name without the ending. Spaces and every other character outside
  `a` to `z`, `A` to `Z`, digits, `.`, `_`, `-` and `:` become `-`. If two files end up with the same
  ID, the error names both.
- A name with other letters, such as `é` or Hindi ones, keeps its readable part and gets a short code
  made from the whole name, as in `caf-850f7dc4` for `café`. With no readable part, the ID looks like
  `task-3f9a1c20`. The same name always gives the same ID.
- Tasks are read in the order of their IDs, so `10` comes before `2`. Write `02` if the order
  matters to you.
- The category of every task is `tasks`.
- The same files give the same dataset checksum on Linux, macOS and Windows.
- `openbench runs resume` reads the folder again. If you changed, added or removed a task since the
  run started, it isn't the same dataset any more, so start a new run.

## In Python

```python
from openbench.checklist import ChecklistPoint
from openbench.dataset import DatasetLoader
from openbench.taskfolder import write_task

write_task("my_tasks", "capital", "What is the capital of France?", answer="Paris")
write_task(
    "my_tasks",
    "refund",
    "Customer: I was charged twice for my order.",
    checklist=[
        ChecklistPoint("p1", "Says the extra payment will be returned", marks=3),
        ChecklistPoint("p2", "Promises something the policy doesn't allow",
                       marks=0, must_pass=True, avoid=True),
    ],
)
tasks = DatasetLoader.load("my_tasks")
print([task.id for task in tasks])  # ['capital', 'refund']
```

`write_task` writes one new task and never replaces a file. It refuses what a text file can't keep,
such as a point with an ID of its own. Use a `.jsonl` file for those.
