# Checking the judge against people

When an AI judge marks the answers, its mistakes end up in your result. A judge that is equally
strict with every model does little harm. A judge that is **kinder to one model** can put the wrong
model on top, and more tasks don't help, because the mistake is repeated on every one.

The way out is to have people mark a small random part of the same answers. OpenBench then tells
you two things:

1. how often the judge agrees with a person, next to how often people agree with each other;
2. what each model's solved rate is after correcting for the judge's mistakes.

The numbers describe the judge on **your** tasks, with **your** checklist. OpenBench never says that
a judge is good or bad.

> **v0.6.0:** `openbench review` makes the files to mark, checks them and writes the report. The same
> calculations are available in Python, in `openbench.judge_check`.

## How many answers to mark

**Mark 50 tasks if you have up to 200, 100 for up to 500, 150 for 1,000, and at least 300 for 5,000.**
Draw them at random, and mark every model's answer to each. With two models and 50 tasks, that is
100 answers. Decide the number before you start.

| Tasks in your test | Tasks to mark |
| --- | --- |
| up to 50 | all of them |
| up to 200 | 50 |
| up to 500 | 100 |
| up to 1,000 | 150 |
| more | at least 300 |

In Python, `recommended_marked_tasks(total)` gives this number.

With fewer, trust the difference between models more than each model's own rate, and read both as
rough. **With fewer than 20, OpenBench doesn't say how sure a result is**, because the intervals are
far too narrow then.

Four rules matter more than the number:

- **Draw the tasks at random.** Don't pick the ones that look wrong, or the short ones. A correction
  from hand-picked tasks is wrong in a way that nobody can see, so OpenBench refuses it.
- **Mark every model's answer to a drawn task.** Otherwise the models are corrected on different
  tasks.
- **Mark blind.** Don't look at the model's name or the judge's marks first.
- **Finish the set.** If a point can't be decided, say "unsure". Don't skip the hard tasks. If people's
  marks decide the verdict, open and unsure answers can keep it from being settled, and
  `openbench review report` names the answers that another person should look at.

**Ask a second person to mark the same answers**, or at least part of them. If the judge agrees with
you 85% of the time, that means one thing when two people agree 98% of the time and another when
they agree 86% of the time. Without a second person you can still correct the rates.

## Marking, step by step

It works for tasks that have a [checklist](checklists.md). Nothing leaves your computer.

**1. Create the files.** Name one stored run (or repeat group) per model, and a short name for each
person. Don't use email addresses.

```bash
openbench review create --runs run_<a> run_<b> --output review/ --reviewers ana ben
```

This draws tasks at random and takes every model's answer to each. How many follows the table above,
and the output says why. `--sample` changes the number. Without a judge, and with three models or more, tasks that
one model failed to answer [can come along too](verdict.md#let-peoples-marks-decide-without-a-judge). The folder
then holds:

| File | What it is |
| --- | --- |
| `tasks.txt` | The answers to read, numbered and shuffled. It doesn't say which model wrote them. |
| `marks-ana.jsonl`, `marks-ben.jsonl` | One file to fill in for each person |
| `tasks.jsonl` | The same answers for programs, and for checking the marks. Leave it as it is. |
| `tasks.key.json` | Which model wrote which answer, what the judge said, and the seed of the draw |

**Keep `tasks.key.json` to yourself.** Someone else who marks gets the other files only. If you mark
too, don't open it before you finish. `--key-output` puts it in another folder.

The draw and the order come from a secret random seed that only the key holds. You can choose one
with `--seed`, to make the same files again. Then keep it from the people who mark, because it could
help someone to work out the order.

OpenBench never changes an answer. If one names a model, for example "As model X, I can't ...", you
get a warning, because that answer isn't blind.

**2. Mark.** Each person runs this, with their own name:

```bash
openbench review mark review/ --reviewer ana
```

It shows one answer at a time, without the model's name, and asks one point after the other:

```text
========================================================================
Answer 7 of 100
========================================================================
The task:
  | Policy: duplicate payments are returned in 5 to 7 working days.
  | Customer: I was charged twice for my order.

The answer:
  | We are sorry. The second payment will be back on your card within a week.
------------------------------------------------------------------------
1 of 3. Says the extra payment will be returned
   y, n or u: y
2 of 3. Gives the time as 5 to 7 working days
   y, n or u:
```

- Type `y` if the answer does what the point says, `n` if it doesn't, and `u` if you can't decide.
- Some points describe something a good answer would **not** do. Mark them the same way: `y` means
  that the answer does it.
- **Every mark is saved at once.** Type `s` or press Ctrl+C to stop. The same command goes on where
  you stopped.
- **To correct a mark,** type `b` to go back one point, or start the command with `--redo 7` to see
  answer 7 again. Enter keeps a mark as it is.
- `/note` and some text keeps a remark about the answer. `?` lists everything you can type.
- **Someone can join later** with a new name. OpenBench asks before it starts a new file. `--only 7 12` asks
  for these answers alone, for example those that two people disagreed about.

You can also fill in the marks file by hand, in a plain text editor beside `tasks.txt`. ANSWER 1
belongs to line 1, ANSWER 2 to line 2, and so on. `yes`, `no` and `unsure` can be written as `y`, `n`
and `u`:

```json
{"schema_version": "0.6.0", "task_id": "9f2c41aa03be77d1", "reviewer_id": "ana", "points": {"refund": "yes", "time": "no", "no_promise": "unsure"}, "note": ""}
```

**3. Check the files.** This says how far each person got, and finds typing mistakes in files that were
filled in by hand. It doesn't need the key, so everyone can check their own file.

```bash
openbench review validate review/
```

```text
1 problem(s) to fix:
  marks-ana.jsonl, line 7: the mark for 'time' must be "yes", "no" or "unsure", got 'yess'
ana: 99 of 100 answers marked
ben: 60 of 100 answers marked
Note: marks-ben.jsonl, line 61: 40 answer(s) not marked yet, the first on this line
```

**4. Make the report.** Put everyone's marks file in the folder with the key.

```bash
openbench review report review/
```

It writes `report.md` to read and `report.json` with all the details: the corrected rates, the
agreement, and the points that were marked differently. Those points often need clearer wording. Run it
again when there are more marks: it replaces its own report, and no other file.

### Next time: keep the marks that still fit

When you add tasks or try the models again, most answers may be the same as before. Name the earlier
review, and its marks are taken over:

```bash
openbench review create --runs run_<c> run_<d> --output review_2/ --marks-from review/
```

A mark is taken over only if the task, the points and the answer are **exactly** the same, word for word.
OpenBench says how many were, and `review mark` asks only for the rest. If you changed the marks of a
point or made it a must-pass point, its answers don't have to be marked again.

If only one model's answers changed, the answers that are left all come from that model, and whoever
marks them can guess it. OpenBench warns you, and the report says so. Leave out `--marks-from` to mark
everything blind.

Good to know:

- **No judge at all?** People's marks can
  [decide between the models alone](verdict.md#let-peoples-marks-decide-without-a-judge). `review report` prints
  the command.
- **No judge yet?** You can still mark. The report then shows how often people agree with each other
  and how many of the marked tasks each model solved.
- **Several people:** a person counts towards a model's solved rate on a task only if they settled
  every model's answer to it. So a half-finished file can't favour one model.
- **An empty reply** isn't shown, because there is nothing to mark. It counts as not solved, for
  people as for the judge.
- **Repeated runs:** every repetition is shown. A task counts as solved when more than half of the
  repetitions with a result solved it.
- **Your marks are safe.** `create --overwrite` replaces blank files, but never one with marks in it.

## Reading the agreement

An invented example: two models, 50 tasks, three checklist points each, marked by Ana and Ben.

> The judge gave the same mark as a person 85.7% of the time (300 checklist points).
>
> Two people gave the same mark 89.3% of the time (300 checklist points).
>
> On the points that two or more people marked, the judge agreed with people 3.7 percentage points
> less often than people agreed with each other (95% interval -7.5 to -0.2). That is more than
> chance would easily explain.
>
> For model-a, the judge said yes 1.0 percentage points more often than people did (95% interval
> -2.3 to +4.3). The direction isn't settled: it could be chance.
>
> For model-b, the judge said yes 10.3 percentage points more often than people did (95% interval
> +4.0 to +17.0). That is more than chance would easily explain.

- **Start with the last two lines.** The judge is kinder to model B. That can change who wins, and
  the overall 85.7% doesn't show it.
- **The interval** is the range that the real figure plausibly lies in. If it runs from below zero to
  above zero, you don't know the direction yet.
- **"Yes" means that the reply does what the point says.** For a point that names something the reply
  must *not* do, more yes means that the judge is stricter, not kinder.
- **Kappa** is agreement with luck taken out: 1 is perfect, 0 is what luck alone would give. Look at
  it when nearly every mark is a yes. A judge that says yes to everything then agrees with people
  most of the time and still has a kappa of 0.
- **The same figures for must-pass points alone** come separately, because one wrong mark there
  changes whether a task counts as solved.

The judge is compared with single people, not with what most of them said. A majority makes fewer
slips than any one person, so a comparison with it would flatter the judge.

## Reading the corrected rates

On the marked tasks, OpenBench knows how far the judge is off for each model. It adds that to the
judge's rate on all tasks:

`corrected rate = judge's rate on all tasks + average of (people - judge) on the marked tasks`

By hand: the judge calls 77% of model B's 200 tasks solved. On the 50 marked tasks it says 76% and
people say 66%, so it is 10 percentage points too kind. The corrected rate is 77 - 10 = 67%.

> model-a: 71.0% solved by the judge's marks, 75.0% after the correction (95% interval 67.5% to
> 82.5%).
>
> model-b: 77.0% solved by the judge's marks, 67.0% after the correction (95% interval 56.0% to
> 77.5%).
>
> After the correction, model-a is 8.0 percentage points ahead of model-b (95% interval -2.5 to
> +18.5). The direction isn't settled: it could be chance.
>
> The correction changes who is ahead: by the judge's marks alone, model-b was ahead.

The judge alone would have picked model B. The corrected rates lean to model A, but they don't
settle it.

**If people left answers open or "unsure"**, the page names the models: "People left 9 answers of model-b open and 1 of
model-a." These may be the answers that the model got wrong. So the corrected rates are worked out twice, with all open
answers solved and with none, and the page shows both ends:

> model-b: 65.0% solved by the judge's marks, 52.0% to 61.0% after the correction (95% interval 44.5% to 67.5%).

If the two ends put different models ahead, the page doesn't say who is ahead. `openbench review report` names the
answers that one more person should mark. Do that before you read the report. The interval goes beyond
both ends, by less than for a single number: it has to hold the true rate, which can't be at both ends at once.

In Python, with one result per model and task (1 solved, 0 not solved, `None` for no result):

```python
from openbench.judge_check import corrected_rates

judge = {"model-a": {"t1": 1, "t2": 1, "t3": 0, "t4": 1}, "model-b": {"t1": 1, "t2": 1, "t3": 1, "t4": 1}}
people = {"model-a": {"t1": 1, "t3": 0}, "model-b": {"t1": 1, "t3": 0}}  # the drawn tasks only

result = corrected_rates(judge, people, sampling="simple_random_tasks")
for sentence in result["sentences"]:
    print(sentence)
```

`None` in `people` means that people left the answer open. Name drawn tasks that nobody got to in `not_asked`. Two marked
tasks are far too few, and the result says so. With several people, give
each task the average of their results. `judge_check` takes one `PointMark` for each checklist point
of each answer.

## What to do when the judge is off

| What you see | What to do |
| --- | --- |
| The judge is kinder or stricter to **one** model | Use the corrected difference between the models. Don't rank them by the judge's marks. |
| It is off by about the same for **every** model | The order is probably right, but the rates aren't. Report the corrected ones. |
| It disagrees with people, and **people disagree with each other** just as much | The checklist is unclear. Reword the points that people read differently, then mark again. |
| It disagrees with people, and people agree with each other | Look at the points where it goes wrong. Reword them, or try another judge. |
| It is wrong mostly on **must-pass** points | Have people check those points on every answer, or try another judge. |
| The corrected interval is too wide to decide anything | Draw more tasks at random and mark them. If the judge is wrong often, it adds little, and marking by hand is the better use of time. |

**After any change to the judge or the checklist, judge all tasks again and draw new tasks to mark.**
The old ones helped you to choose the change, so they would make the new judge look better than it is.

## How far to rely on the intervals

A 95% interval should hold the true value 95 times in 100. We tried it on invented tests where the
truth is known. A set-up is one kind of judge (careful, too kind to one model, too strict with one)
with models that solve from 10% to 95% of the tasks. Each was tried 2,000 times, and passes if the
intervals hold the truth in 93% to 97% of tries. The last two columns show the worst set-up.

| All tasks | Marked | Passes (93% to 97%) | Lowest, one model | Lowest, difference |
| --- | --- | --- | --- | --- |
| 100 | 50 | 15 of 15 | 94.2% | 93.7% |
| 200 | 30 | 16 of 40 | 87.0% | 91.3% |
| 200 | **50** | **40 of 40** | 93.4% | 93.4% |
| 200 | 100 | 40 of 40 | 93.8% | 93.8% |
| 500 | 50 | 4 of 15 | 85.0% | 92.0% |
| 500 | **100** | **15 of 15** | 93.1% | 93.8% |
| 1,000 | 50 | 2 of 40 | 77.0% | 90.7% |
| 1,000 | 100 | 35 of 40 | 90.6% | 93.2% |
| 1,000 | **150** | **15 of 15** | 93.3% | 93.2% |
| 5,000 | 100 | 2 of 15 | 72.2% | 90.5% |
| 5,000 | **300** | 14 of 15 | 91.5% | 93.0% |

- **The correction is right on average everywhere.** In one invented test the judge put a model 14
  points ahead of an equally good one. After the correction, nothing was left of that lead on average.
- **With the numbers advised above, the 95% interval held the truth in about 93% to 97% of invented
  tests.** For 5,000 tasks, one set-up in 15 fell short.
- **With fewer than 100 tasks, a model that solves nearly everything or nearly nothing can have an
  interval that is too narrow.** The difference between two models holds up better. Marking more can't cure
  this, but OpenBench warns you when fewer than five of a model's marked tasks were solved, or fewer
  than five weren't.
- **With fewer marked tasks than advised, a single model's rate suffers most.** The difference between two models holds up better.
- **What breaks the interval is too few differences** between the judge and people on the marked tasks.
  OpenBench also warns you when there are fewer than five for a model.

What the correction can't do:

- **It takes people's marks as right.** A mistake that all your people make stays in.
- **It is about these tasks.** Other tasks can come out differently.
- **It can give a rate a little below 0% or above 100%.** It is shown as it came out, because
  cutting it off would make the results wrong on average. Read it as "close to that end".

The assumptions and formulas are in [statistical_methodology.md](statistical_methodology.md),
section 21. The method is known as prediction-powered inference: Angelopoulos, Bates, Fannjiang,
Jordan and Zrnic (2023), *Science* 382:669-674. For a judge that picks the better of two answers, see
[llm_judge.md](llm_judge.md).
