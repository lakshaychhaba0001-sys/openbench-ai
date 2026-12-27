# Answers from other tools

You already have answers: from another tool, from your own script, or from the product you run.
`openbench import-answers` reads them and stores one run for each model. After that they are like
any other run, and the command prints what to do next: a judge can mark them, people can check the judge, and `openbench verdict` can
compare the models. No model is asked again.

```bash
openbench import-answers answers.csv --format csv --tasks my_tasks/ --judge-model ollama=JUDGE
```

You need two things:

- **Your tasks**, as a [folder of text files](task_folders.md) or a JSONL file. This is where the
  questions and [checklists](checklists.md) come from.
- **The file with the answers.** It is only read, never changed.

## A table with a column for each model

This is what many spreadsheets look like:

| Question | Answer A | Answer B |
| --- | --- | --- |
| I was charged twice. What now? | We will return the second payment. | Please contact your bank. |
| Where is my parcel? | It left our warehouse on Monday. | |

Save it as CSV ("CSV UTF-8" in Excel) and name the columns with the answers:

```bash
openbench import-answers table.csv --format csv --tasks my_tasks/ --answer-field "Answer A" "Answer B" --dry-run
```

The dry run shows what was read and stores nothing:

```text
Read from table.csv. Rows were matched to your tasks by the text in the column 'Question'.
  Answer A
    answers to 2 of 2 tasks
    the first, to parcel: 'It left our warehouse on Monday.'
  Answer B
    answers to 1 of 2 tasks, none to parcel
    the first, to refund: 'Please contact your bank.'
```

If that is right, run it again without `--dry-run`. `--model-name "Model A" "Model B"` gives the
models better names, in the order of the columns.

**No ID is needed** if the question is the text of the task. Spaces, line breaks and capitals don't
matter, but every word does. The column is found if it is called `question` or `prompt`, and
`--question-field` names another. A column with the tasks' IDs works too, as below, and wins over
the question. A row that fits no task is left out and named.

## A CSV or JSONL file with one answer in each row

The other form has three columns:

```text
task_id,model,answer
refund,model-a,"Sorry! We will return the second payment in 5 to 7 working days."
refund,model-b,"Please contact your bank."
```

As JSONL, that is one object on each line:

```json
{"task_id": "refund", "model": "model-a", "answer": "Sorry! We will return the second payment in 5 to 7 working days."}
```

| Column | Also found as | Another name |
| --- | --- | --- |
| The task's ID | `id` | `--id-field NAME` |
| Or the task's text | `question`, `prompt` | `--question-field NAME` |
| The model's name | `model_name` | `--model-field NAME`, or `--model-name` if all answers come from one model |
| The answer | `response`, `output` | `--answer-field NAME` |

- Other columns are ignored. If the file has an ID and the question too, OpenBench tells you when the
  question isn't the one of the task, because numbered tasks are easily mixed up.
- IDs have to match exactly, capitals included. If one doesn't, the message says which task it may
  have been meant for.
- In a CSV file, commas, semicolons and tabs all work. Save it as UTF-8 ("CSV UTF-8" in Excel).
- **An empty cell means "no answer".** If the model really replied with nothing, use JSONL and
  write `""`. An empty reply scores 0. A missing answer doesn't in a verdict, which leaves that task
  out for every model. Only the average score of a run counts it as 0, here and in `openbench runs list`.

## One text from a chat

If you gave a chat all your tasks at once, you have one long text. Put a line such as `Task 3` before each
answer, if the chat hasn't done it, save the text in a file, and look at what is matched to what:

```bash
openbench import-answers chat.txt --format text --tasks my_tasks/ --model-name "Model A" --dry-run
```

```text
Read from chat.txt. Its parts were matched to your tasks by the line before each answer (the task's place in the list).
  Model A
    answers to 2 of 2 tasks
    Task 1 is parcel: 'Where is my parcel?'
      its answer: 'It left our warehouse on Monday.'
    Task 2 is refund: 'I was charged twice. What now?'
      its answer: 'We will return the second payment.'
```

If every task has its own answer, run it again without `--dry-run`.

- **The line** has only the word "Task" and the number, or the task's ID: `Task 3`, `## Task 3`, `**Task 3:**` or
  `Task refund`. If no line has only that, lines such as `Task 3: Returns` count too, and what follows the number
  stays with the answer.
- **The number** is the one in the task's ID, as in `support_003`, or the task's place in the list. A folder is counted
  in the order of [`openbench paste`](paste_answers.md). If both are possible and mean different tasks, nothing is
  read, and you are asked to write the IDs. An ID that is only a number, such as `3`, always wins.
- **What fits nowhere is named:** text before the first such line, a line that only looks like one, such as
  `Task 3 of 20` or `1. Task 3`, and an answer with the task itself in it. Two answers to one task stop the import.

In one chat, a model sees its earlier answers, and that can change the later ones. For a fair comparison, give
every model its tasks in the same way, best each in a [new chat](paste_answers.md).

## A Promptfoo file

Write Promptfoo's results to a file, then import it:

```bash
promptfoo eval --output results.json
openbench import-answers results.json --format promptfoo --tasks my_tasks/
```

Both `.json` and `.jsonl` work. Promptfoo's CSV, HTML and YAML files don't.

**How a result finds its task.** The first of these that fits is used:

1. the ID of a task, in a variable or metadata field called `task_id` or `id`, or as the test's
   `description`. `--id-field` names another variable, and then only that one counts;
2. the text of the task, as the whole prompt or as one of the variables. Spaces, line breaks and
   capitals don't matter. If two tasks have the same text, neither is used.

**What is read:** the answer as Promptfoo saved it, the provider's label (or its ID),
and the time and token counts of answers that didn't come from Promptfoo's cache. **Promptfoo's own
grades and costs aren't read.** A request that failed is a task without an answer.

- **Several prompts in the file?** Choose one with `--prompt`, by its label or by the first 12
  characters of its ID. Without a label of its own, a prompt's label is its template. The message
  lists both. Import another one with another `--model-name` if you want to compare prompts.
- **The same provider twice**, for example with two temperatures, needs a label for each in
  Promptfoo.
- **Repeated tests** (`--repeat`) can't be read yet. Run Promptfoo without it.

This follows Promptfoo's documentation of its [output file](https://www.promptfoo.dev/docs/configuration/outputs/)
and its [fields](https://www.promptfoo.dev/docs/configuration/reference/) as read on
23 December 2026, and was tried on files written by Promptfoo 0.128.0. OpenBench reads version 3 of
the output and refuses other versions.

## Who marks the answers

| Your tasks | Without further options | With `--judge-model` |
| --- | --- | --- |
| All have a checklist | Stored without marks, for people | `checklist_solved` and `checklist` |
| All have an answer, none a checklist | `exact_match`, `accuracy`, `keyword_coverage` | Say which metrics, for example `--metrics llm_judge` |
| A mix | Stored without marks | Say which metrics |

`--metrics` chooses others. The judge's options are those of `openbench run`: see
[LLM judge](llm_judge.md). A judge can cost money, so look first:

- `--dry-run` reads and matches everything, counts the judge calls and says where the judge gets the
  answers. It calls and stores nothing.
- `--pricing-file prices.json` adds the most they can cost, and `--max-cost 2` stops before the first
  call if that is more than 2.

If the judge fails on every answer, nothing is stored. What it did mark is kept in its cache, so running the
command again doesn't pay for it twice.

If it marked only some of them, the run is stored, and the command says how many marks are missing and why:

```text
Stored model-a as run_<a>: checklist_solved 0.500 (18 of 20 marked), checklist 0.644 (18 of 20 marked)
  2 answered but not scored. First error: timed out after 30.0s
To ask the judge for the missing marks: openbench runs resume run_<a> --missing-marks
```

It then ends with exit code 1. If the judge replied, but would only say the same again, it names
[another judge or your own marks](verdict.md#when-marks-are-missing) instead.

### Check a judge on answers you already have

This works for answers that OpenBench never made:

```bash
openbench import-answers answers.csv --format csv --tasks my_tasks/ --judge-model ollama=JUDGE
openbench review create --runs run_a1 run_b1 --output review/
```

People then fill in the files in `review/`, and `openbench review report review/` says how often
they agree with the judge. [Checking the judge](checking_the_judge.md) has the steps.

Without a judge, people can mark first. A judge that comes later needs a new import, which makes
new runs, and the marks people made for the old ones don't carry over.

## Good to know

- **The run says that it was imported.** Its origin is `manually_imported`, and it stores the file's
  name and SHA-256. OpenBench can't know how the answers were made, or that they came from the model
  the file names.
- **Provider and version** are `unspecified`. Costs are unknown, and so are times and tokens
  unless a Promptfoo file has them. They are never shown as 0.
- **Compare like with like.** Import every model against the same version of the tasks. If the
  tasks changed in between, a verdict doesn't compare them.
- **The file is untrusted.** Nothing in it is run or opened. The limits are 50 MB for the file,
  1,000,000 characters for an answer and 50 models. A problem is reported with its line (or the
  number of the result, in a Promptfoo JSON file), and then nothing is stored.

## In Python

```python
from openbench.answer_import import answer_evaluator, read_answers, store_answers
from openbench.dataset import DatasetLoader
from openbench.experiments import ExperimentManager

tasks = DatasetLoader.load("my_tasks/")
imported = read_answers("answers.csv", "csv", tasks)
print(imported.notes)

evaluator = answer_evaluator(tasks, None)  # or an EvaluationConfig with metrics
manager = ExperimentManager("experiments")
for answers in imported.response_sets:
    run = store_answers(manager, tasks, answers, evaluator.evaluate(tasks, answers))
    print(run.run_id, run.model_name)
```
