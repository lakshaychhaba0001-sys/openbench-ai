# Compare models without an API key

You can use a model through a chat subscription and still test it on your own tasks. OpenBench
shows you one task at a time. You copy it into the chat, paste the answer back, and OpenBench keeps
the books. When you have done this for two models, `openbench verdict` compares them.

*New in v0.6.0, not yet on PyPI.*

## Step by step

**1. Write your tasks** as [text files in a folder](task_folders.md). If a task has one right
answer, add an answer file. Then no judge is needed.

**2. Paste the first model's answers:**

```bash
openbench paste --tasks my_tasks/ --model-name "Model A"
```

For each task you see the text to copy:

```text
========================================================================
Task 2 of 3: refund    (answers of Model A)
========================================================================
A customer was charged 40 euros twice. How much do we owe them? Reply with the amount only.
------------------------------------------------------------------------
Paste the answer of Model A to this task.
Then press Enter, and type /end on a line of its own.
Or type /skip (no answer), /back (the task before this one) or /stop (go on another time).
```

Start a **new chat for every task**. In one long chat, the model sees your earlier tasks and its
own earlier answers, and that changes the result.

**3. Do the same for the second model**, with another `--model-name`. At the end you get the command
that compares the two:

```bash
openbench verdict --runs run_<a> run_<b> --metric accuracy --gap 0.1
```

[The verdict](verdict.md) explains the gap and the result.

**How many tasks?** To show that one of two models is better, it takes at least 6 tasks, and usually
many more. With fewer than 30, only a large difference can show. The command says so before the
first task. With one task you can still look at the answers side by side. You can add tasks at any
time: the answers you have pasted are kept, and only the new tasks are asked.

Tasks from a folder are asked in the order people number them, so `q2` comes before `q10`.

## Stop and go on

Every answer is saved as soon as you finish it. Type `/stop`, press Ctrl+C or close the window, and
run the same command later: it asks only for the tasks that are still open. An answer you were in
the middle of isn't saved.

The answers are in `pasted_answers/`, in one file per model. `--answers FILE` chooses another place.
Each file knows which test it belongs to. If you have two tests in folders with the same name, such as
`garden/my_tasks` and `work/my_tasks`, the second one gets `pasted_answers/my_tasks_2/`, and neither
can replace the answers of the other. If both folders hold exactly the same tasks, the second starts
with a copy of the answers you already have.
`openbench evaluate --responses` reads these files too.

## If something went wrong

| You want to | Do this |
| --- | --- |
| Fix the answer you just gave | Type `/back` at the next task |
| Fix an earlier answer, even after the end | Add `--redo NAME` with the name of the task |
| Leave a task without an answer | Type `/skip` |
| Leave a saved answer as it is, after `/back` or `--redo` | Type `/keep` |

These words count only before the answer starts. After that, only `/end` does, and everything else
is part of the answer. Capitals make no difference. If an answer has a line with `/end` in it, choose another word with
`--end-line`.

A pasted answer can easily land in the wrong place, so OpenBench asks before it saves a text that

- is the task itself, or starts with it;
- you already pasted for another task;
- you already pasted as the answer of another model to these tasks;
- has lines such as `Task 1` and `Task 2`, so that it looks like the answers to several tasks. The command that
  [reads them all at once](import_answers.md#one-text-from-a-chat) is shown too.

For the first three, it asks only when the text is long enough (40 characters) that this is unlikely to be chance. After
each answer it shows the name of the task and the first and last line it saved.

**If an answer file is damaged**, only that model is affected. The others go on, and the message names
the file.

**If you change the text of a task** after answering it, the task is asked again. Other answers are
kept. All models have to be stored for the same version of the tasks, so run the command again for
each model after any change to the folder, also to an answer or a checklist. OpenBench tells you when
a model was stored before the change. Without that step, `verdict` refuses the runs and says that
their dataset checksums differ.

## How the answers are scored

| Your tasks have | What happens |
| --- | --- |
| A sample answer | `accuracy`: is the sample answer somewhere in the reply? Ask for short answers, or choose another metric with `--metrics`. |
| A [checklist](checklists.md), and you name a judge | A judge model marks each point, with `checklist_solved` and `checklist`. |
| A checklist, and no judge | The answers are stored without a score, for people to mark by hand. Their marks can give the verdict. |
| Some one, some the other | Put them in two folders. No metric can score both kinds. |

**With a judge model.** A judge is called through a provider. One that runs on your own computer
needs no key either, for example with [Ollama](ollama.md):

```bash
openbench paste --tasks my_tasks/ --model-name "Model A" --judge-model ollama=JUDGE
```

Before the first task, the command says where the judge gets the tasks and answers, and whether the
cost is known. With prices (`--pricing-file`), `--max-cost` stops before the first call if the judge
could cost more. Your answers stay saved.

You can add the judge later. Run the command again for each model with `--judge-model`: your answers
are already there, so it only marks them. If the judge fails, nothing is lost. If some answers got no
mark, the command says how many and why, prints what gets the missing ones, and ends with exit code 1.

**By hand.** [`openbench review mark`](checking_the_judge.md) shows you one answer at a time without the
name of the model, and asks about each point. If you add tasks later, `--marks-from` keeps the marks you
already gave. Then `openbench verdict --people` decides
[by your marks alone](verdict.md#let-peoples-marks-decide-without-a-judge). The command prints each step for
you. You pasted the answers yourself, so you may recognise some. If you can, wait a day before you mark, or
ask someone else.

## What to keep in mind

- **Cost and time say "not measured".** OpenBench can't see your subscription. At the end you can
  write down what the test took, such as "about 10% of my weekly limit". The verdict shows this as
  your own words and doesn't use it. `--note TEXT` sets or changes it.
- **A chat isn't the plain model.** The app may add its own instructions, your saved preferences, web
  search or files. That is fine if you want to know which app to use. It says less about the
  model behind an API. Use the same settings for every task and every model.
- **Skip only when there is no answer.** A skipped task is left out and not counted against the model.
  If you skip bad answers, the result is wrong. Paste a refusal like any other answer.
- **Paste answers as they are**, without corrections.
- **Your tasks go to the company behind the chat** when you paste them there. OpenBench itself sends
  nothing, unless you name a judge model at a hosted provider.
- One answer per task is stored for each model. Repeated answers aren't supported here.

The run is marked `manually_imported`, so it can never be mistaken for one that OpenBench ran itself.
It also keeps the day you started, because the model behind a chat can change without notice. If the chat
tells you the model's version, give it with `--model-version`. For answers that are already in a file,
such as a spreadsheet, use [`openbench import-answers`](import_answers.md).
