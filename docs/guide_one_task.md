# One person, one task

You have one thing that you'd like to hand to an AI model: a weekly update, a kind of email, notes that
have to become a summary. Which model should you give it to? This guide compares two models on **your**
task, with nothing more than the chat windows you already use.

You don't need an API key or any code. You copy texts between your browser and a terminal.

*New in v0.6.0, not yet on PyPI.*

Until it is, [install it from the source](installation.md).

## What you get, and what you don't

You get a page that shows which model did your task better, answer by answer, judged by what matters to
you. One person seldom has more than a handful of examples, though, and that limits what can be proven.
This is for two models and a gap of 20 percentage points, the smallest difference that would matter to you. With a
larger gap, "tied" is possible with fewer examples:

| Examples of your task | What the result can say |
| --- | --- |
| 1 | Nothing about which model is better. You can still read the two answers side by side |
| 2 to 5 | Always "not settled yet", even if one model gets everything right and the other nothing |
| 6 to 13 | "Better", but only if one model is far ahead, for example with 6 wins and no loss, or 8 wins and 1 loss |
| 14 and more | Also "tied", if the two hardly ever differ. With exactly 14, they may not differ at all |

A win is an example that this model solved and the other didn't.

**That doesn't make a small test useless.** You see what each model gets wrong on your own work, and you
see it without knowing which one you are reading. For one person, that is often the part that helps. Just
don't read a small lead as proof.

## Try it with three examples

`openbench init` writes three small invented tasks into a new folder, `my_tasks/`. Then you paste a model's
answers to them:

```bash
openbench init
openbench paste --tasks my_tasks/ --model-name "Model A" --metrics accuracy
```

The second command shows one task at a time:

```text
========================================================================
Task 1 of 3: invoice-date    (answers of Model A)
========================================================================
Here is a line from an invoice:

Invoice 2041, dated 12 February 2026. Please pay within 30 days of the invoice date.

What is the last day to pay? Reply with the date only, written like 2026-01-31.
------------------------------------------------------------------------
Paste the answer of Model A to this task.
Then press Enter, and type /end on a line of its own.
Or type /skip (no answer), /back (the task before this one) or /stop (go on another time).
```

Copy the task into a **new chat**, copy the answer back, press Enter and type `/end`. Do the same with the
second model:

```bash
openbench paste --tasks my_tasks/ --model-name "Model B" --metrics accuracy
```

At the end it prints the command that compares the two. Yours has other run IDs. The gap is the smallest
difference that would matter to you, and 0.2 means 20 percentage points:

```bash
openbench verdict --runs run_<a> run_<b> --metric accuracy --gap 0.2
```

With invented answers, of which one was wrong, it said:

> **Not settled yet.** Model A solved 1 more of 3 tasks, which could still be luck. Roughly 83 more tasks
> would be needed to settle a gap of 20 percentage points. This is about these tasks. Other tasks can come
> out differently.

These three tasks have one right answer each, so a fixed rule (`accuracy`) can score them. Your own task
probably hasn't. That is what the next part is for.

## Your own task

The example here is invented. A gardener turns short notes into a friendly update for a client, every
week.

### 1. Collect past examples

Look for times when you did this task before. Eight old weeks are eight examples. Take them as they come,
and don't leave out the awkward ones. Don't collect only the ones that your current model failed either: on those,
almost any other model looks better.

Put them all in one text file, here `weeks.txt`. Each example holds exactly what you would type into the chat,
with the instruction at the top. A line with `---` stands between two examples. These are the first two of eight:

```text
Turn my notes into a short update for my client, in at most 60 words. Friendly, no jargon. Don't add anything that isn't in the notes.

My notes:
fence done tues. gate hinges wrong size, new ones come thurs, so gate not up yet. no extra cost. need them to pick a stain colour by fri
---
Turn my notes into a short update for my client, in at most 60 words. Friendly, no jargon. Don't add anything that isn't in the notes.

My notes:
rain mon + tues, lost 2 days. patio base in on weds. finish moves from 14 to 16 may
```

**Take out names and private details first.** What you paste into a chat goes to the company behind it.

Make a test from the file, in a folder of its own, and go into that folder:

```bash
openbench init --from weeks.txt --dir garden
cd garden
```

It shows what it read and asks before it writes. The examples are now called `q01` to `q08`. Stay in this folder for
all commands that follow, also when you come back another day.

### 2. Say what a good answer does

Write it down before you see any answer. Otherwise you will like whatever you read first. Open
`my_tasks/ALL.checklist.md` in a text editor, and replace the lines in it with what matters to you:

```text
- [3, overall] Leaves out nothing important from the notes
- [2, overall] A client understands it without asking back
- [1, overall] Is friendly
- [must not] Says something that isn't in the notes
```

The number is what a point is worth, and `overall` means that it is about the answer as a whole. An answer is
**solved** with at least 70% of the marks, if it does nothing that it `[must not]` do. Three to five points are
enough. This list counts for every example, and one that needs its own can have it: [the rules for these
files](task_folders.md).

This command shows how your list was read:

```bash
openbench validate-dataset my_tasks/
```

```text
Valid: 'my_tasks' (8 tasks)
ALL.checklist.md is the checklist of 8 tasks: q01, q02, q03, q04, q05, q06, q07, q08
  p1   3 marks, overall  Leaves out nothing important from the notes
  p2   2 marks, overall  A client understands it without asking back
  p3   1 mark, overall   Is friendly
  p4   must not          Says something that isn't in the notes
```

### 3. Paste the answers

```bash
openbench paste --tasks my_tasks/ --model-name "Model A"
openbench paste --tasks my_tasks/ --model-name "Model B"
```

Start a new chat for every example. In one long chat, the model sees its earlier answers. You can stop with
`/stop` and go on another day with the same command. [Compare models without an API key](paste_answers.md)
has the details, also for when something lands in the wrong place.

After the second model, it prints your next commands, with your run IDs in them:

```text
Stored as run_c36ea348b06d: 8 of 8 tasks answered. Cost and time: not measured.
These tasks have a checklist, so a person or a judge model has to mark the answers.
By hand, without seeing which model wrote what:
  openbench review create --runs run_2fc5de6e8580 run_c36ea348b06d --output review/ --reviewers me
  openbench review mark review/
  openbench review report review/
and then, with your own gap (0.1 is 10 percentage points):
  openbench verdict --runs run_2fc5de6e8580 run_c36ea348b06d --gap 0.1 --people review/report.json
With a judge model: run this command again for each model, with --judge-model.
```

### 4. Mark them without knowing who wrote what

Copy the first two of those commands, one after the other. The first shuffles the answers and leaves out the
names. With eight examples and two models, there are 16 answers to mark. The second starts the marking:

```bash
openbench review create --runs run_<a> run_<b> --output review/ --reviewers me
openbench review mark review/
```

It shows one answer at a time and asks one point after the other. Type `y` for yes, `n` for no and `u` if you can't
decide, and press Enter:

```text
========================================================================
Answer 3 of 16
========================================================================
The task:
  | Turn my notes into a short update for my client, in at most 60 words. Friendly, no jargon. Don't add anything that isn't in the notes.
  |
  | My notes:
  | rain mon + tues, lost 2 days. patio base in on weds. finish moves from 14 to 16 may

The answer:
  | Hello! We lost two days to rain, but the patio base went in on Wednesday. We're still on course to finish by 14 May. Have a lovely weekend!
------------------------------------------------------------------------
1 of 4. Leaves out nothing important from the notes
   y, n or u: n
2 of 4. A client understands it without asking back
   y, n or u: y
3 of 4. Is friendly
   y, n or u: y
4 of 4. Says something that isn't in the notes
   y, n or u: y
Saved. 3 of 16 answers are marked.
```

**The last point is something that a good answer would not do.** So `y` is the bad mark there. This answer says
that they are on course for 14 May, and the notes say 16.

Every mark is saved at once. Type `s` to stop, and go on with the same command. You pasted these answers
yourself, so you may recognise some. Wait a day, or ask someone who knows your work. Don't open
`review/tasks.key.json`, because it says who wrote what.

### 5. Read the result

Choose your gap now, before the next command shows any rates. Then:

```bash
openbench review report review/
openbench verdict --runs run_<a> run_<b> --gap 0.2 --people review/report.json --output verdict.html
```

For the gardener, with invented answers, the page `verdict.html` begins like this:

> **Not settled yet.** Model B solved 2 more of 8 tasks, which could still be luck. Roughly 100 more tasks
> would be needed to settle a gap of 20 percentage points. This is about these tasks. Other tasks can come
> out differently.

| Model | Solved | Cost per task | Cost per solved task | Typical time |
| --- | --- | --- | --- | --- |
| Model B | 7 of 8 (87.5%) | not measured | not measured | not measured |
| Model A | 5 of 8 (62.5%) | not measured | not measured | not measured |

Nobody has a hundred old weeks. So read on, to "Where the models differed":

| Task | Question | Model B | Model A |
| --- | --- | --- | --- |
| q02 | ... rain mon + tues, lost 2 days. patio base in on weds. finish moves from 14 to 16 may | solved | not solved. Missed: Leaves out nothing important from the notes. Did what it must not: Says something that isn't in the notes |
| q03 | ... old tree roots under the lawn. need a digger 1 day, 180 extra. can't go on till they say yes | not solved. Missed: Leaves out nothing important from the notes. Did what it must not: Says something that isn't in the notes | solved |
| q06 | ... neighbour complained re noise sat morning. my fault, started 7.30 not 9. won't work sats anymore. client might hear about it | solved | not solved. Missed: Leaves out nothing important from the notes |
| q08 | ... lights in, one path light flickers, coming back tues 10am to swap it. someone needs to let me in | solved | not solved. Missed: Leaves out nothing important from the notes; A client understands it without asking back |

This is worth more here than the count. The page also says that Model A most often missed "Leaves out nothing
important from the notes". Look those answers up in `review/tasks.txt`: it left out the new finish date, whose
mistake the noise was, and that someone has to open the door. Model B once wrote that a digger was already booked,
before the client had agreed to pay for it. The gardener now knows what to check before sending, whichever
model they use.

**So which one do you take?** If nothing is settled, the test gives you no reason to pay more or to switch.
Take the one you already have or the cheaper one, and keep checking its answers for the mistakes you just
saw.

Each new week is one more example. Collect them until you have many more, and don't test again after every one. Then
put them into `my_tasks/` as `q09.md`, `q10.md` and so on, and paste again. It asks only for the new ones, and the
commands it prints keep the marks you gave.

## What it costs, and who sees what

- **Pasting:** nothing beyond the subscription you have. OpenBench can't see your account, so cost and time
  say "not measured". At the end you can write down what it took, such as "about 2% of my weekly limit".
- **Who gets your text:** the company behind each chat, because you paste it there. Your answers, checklists
  and marks stay on your computer.
- **A chat isn't the plain model.** The app may add its own instructions or your saved preferences. Use the
  same settings for both, and turn off memory if you can.
- **If you'd rather not mark by hand,** a judge model can do it. On your own computer it is free and private,
  with [Ollama](ollama.md). At a company it needs a key and costs money, and the company gets your tasks and
  every answer. [How to name one](paste_answers.md#how-the-answers-are-scored).

## If it's one big job

Perhaps you don't have a task that comes back, but one large job: a handbook, a long report, forty pages to
rewrite. There is only one, so nothing can be proven about which model is better at it. You can still avoid
finding out on page 40.

**Try a small part first.** Split the job into parts, give both models the same two parts, one ordinary and
one hard, and mark the answers as above. Then go on with the model whose mistakes you can live with.

There is also an experiment that estimates the time and the marks of the whole job from those two parts. Nobody
has shown yet that it works on real answers, and it takes a small Python file. If that doesn't put you off:
[Estimating a big task from a part](estimating_a_big_task.md#try-it-on-your-own-job).

## Go further

- Answers already in a spreadsheet? [Answers from other tools](import_answers.md) reads them, so you needn't paste.
- Hard to say in points what makes an answer good? Then only [choose the better of two answers](human_preferences.md#2-annotate),
  also without seeing the names.
- More examples, or more than one person? [Test your support bot](guide_support_bot.md) shows the same test
  with models that OpenBench asks by itself, so that a hundred examples are no more work than ten.
- What "better", "tied" and "not settled yet" mean exactly: [The verdict](verdict.md).
