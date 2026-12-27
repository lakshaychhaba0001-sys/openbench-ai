# Your own tasks as text files

You can test models on your own work without learning a file format first. Put each task in a text
file, say in a second file what a good answer is, and give OpenBench the folder.

*New in v0.6.0, not yet on PyPI.*

## An example

```text
my_tasks/
  refund.md                what the model gets to read
  refund.checklist.md      what a good reply must do
  late-parcel.md
  late-parcel.checklist.md
```

`refund.md` holds what you would send to the model:

```text
The shop's rule: duplicate payments are returned in 5 to 7 working days.

A customer writes: "I was charged twice for my order." Write the reply.
```

A reply to a customer has no single right wording, so `refund.checklist.md` lists what it must do:

```text
# One point per line
- [3] Says the extra payment will be returned
- [2] Gives the time as 5 to 7 working days
- [1, overall] Polite and easy to read
- [must] Answers in the customer's language
- [must not] Promises something the policy doesn't allow
```

Every command that takes tasks or a dataset takes the folder:

```bash
openbench validate-dataset my_tasks/
openbench pick --tasks my_tasks/ --models ollama=MODEL-A ollama=MODEL-B --judge-model ollama=JUDGE --gap 0.2 --dry-run
```

`validate-dataset` reads every file. It names all files that have a problem, with the line, and shows the points and
marks that it read. `--quality-checks` works on a folder too.

**When a question has one right answer,** put it in `NAME.answer.md` instead of a checklist: `capital.md` asks for the
capital of France, and `capital.answer.md` holds `Paris`. Then no judge is needed. Keep one kind in a folder: a
comparison scores all of its tasks in one way.

## Start from a list of questions

Take the questions as they come. If you collect the ones your current model failed,
[almost any other model looks better](pick.md#compare-real-models).

```bash
openbench init --from questions.txt
```

This makes `my_tasks/` with one file for each question (`q01.md`, `q02.md` and so on) and one `ALL.checklist.md` for
all of them. Open that checklist and say what a good answer does. The lines in it are only a start.

`init` shows the questions it read, and asks before it writes anything. In a script it doesn't ask. The questions in a
text file are told apart like this:

| Your file has | Then |
| --- | --- |
| Lines with only `---` | They stand between the questions |
| Numbers from the first line on: `1.`, `2.`, ... | A new number is a new question. The numbers are left out |
| Empty lines, and a question that goes over several lines | The empty lines stand between the questions |
| Anything else | Every line is a question |

If the guess is wrong, add `--split line` or `--split empty-line`. A CSV file works too: every row is a question, and if
there are several columns, the one called `question` is read. Save an Excel sheet as CSV UTF-8, and a Word file as plain
text.

## The files

Each `.md` or `.txt` file directly inside the folder is one task. Its text is the prompt.

| File | What it holds |
| --- | --- |
| `NAME.md` or `NAME.txt` | The prompt. |
| `NAME.answer.md` or `NAME.answer.txt` | A sample answer. |
| `NAME.checklist.md` or `NAME.checklist.txt` | A checklist. |
| `ALL.checklist.md` or `ALL.checklist.txt` | A checklist for every task that has no checklist and no sample answer. |

- A task needs a sample answer, a checklist, or both. With both, the answer is one good example.
- **`ALL.checklist.md` is not added to a task's own checklist.** A task with a checklist of its own uses only that one.
  `validate-dataset` says for which tasks the shared one was used.
- The shared checklist is part of every task that uses it. If you change it, those are other tasks, and results from
  before are not mixed with new ones.
- An empty file is an error, and so is an answer or a checklist whose task isn't there.
- These are not read: a file called `README`, hidden files, other kinds of files, and folders
  inside the folder. A file that ends in `.checklist.draft.md` isn't read either, so you can keep
  an unfinished checklist there. `validate-dataset` names what it left out.
- A link to a file outside the folder isn't read, because in a folder from someone else it could lead to any private
  file of yours, whose text would then go to the models. `validate-dataset` names it under "Not read". If the link is
  an answer or a checklist, there is an error, so that no task is scored in another way than its files say. Links
  inside the folder work.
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
- Marks in another place, such as `- Names the price [3]` or `- (3) Names the price`, are an error too, because the
  point would silently be worth 1 mark. If the 3 belongs to the text, put the marks first here as well.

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
  run started, these aren't the same tasks any more, so start a new run.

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
