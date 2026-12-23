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

**Draw 50 tasks at random, and mark every model's answer to each of them.** With two models that
is 100 answers. Decide the number before you start.

| Your situation | Tasks to mark |
| --- | --- |
| Most tests | 50 |
| Models that solve nearly everything (about 85% or more) | 100 |
| Many more tasks than you mark (1,000, say) | 100 |
| You only want to spot a big problem | 30, but read the range as a rough guide |

Four rules matter more than the number:

- **Draw the tasks at random.** Don't pick the ones that look wrong, or the short ones. A correction
  from hand-picked tasks is wrong in a way that nobody can see, so OpenBench refuses it.
- **Mark every model's answer to a drawn task.** Otherwise the models are corrected on different
  tasks.
- **Mark blind.** Don't look at the model's name or the judge's marks first.
- **Finish the set.** If a point can't be decided, say "unsure". Don't skip the hard tasks.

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

This draws 50 tasks at random (`--tasks` changes that) and takes every model's answer to each. The
folder then holds:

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

**2. Mark.** Open `tasks.txt` beside your marks file, in a plain text editor. ANSWER 1 belongs to
line 1 of the marks file, ANSWER 2 to line 2, and so on. Each line lists the points, with empty
quotes to fill in:

```json
{"schema_version": "0.6.0", "task_id": "9f2c41aa03be77d1", "reviewer_id": "ana", "points": {"refund": "yes", "time": "no", "no_promise": "unsure"}, "note": ""}
```

- Write `yes` if the reply does what the point says, `no` if it doesn't, and `unsure` if you can't
  decide.
- Some points describe something a good reply would **not** do. Mark them the same way: `yes` means
  that the reply does it.
- `note` is optional.

**3. Check the files.** This finds typing mistakes and says how far each person got. It doesn't need
the key, so everyone can check their own file.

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
agreement, and the points that were marked differently. Those points often need clearer wording.

Good to know:

- **No judge yet?** You can still mark. The report then shows how often people agree with each other
  and how many of the marked tasks each model solved.
- **Several people:** a person counts towards a model's solved rate on a task only if they settled
  every model's answer to it. So a half-finished file can't favour one model.
- **An empty reply** isn't shown, because there is nothing to mark. It counts as not solved, for
  people as for the judge.
- **Repeated runs:** every repetition is shown. A task counts as solved when more than half of the
  repetitions with a result solved it.
- **Your marks are safe.** `create --overwrite` replaces blank files, but never one with marks in it.
  To add a person later, run `create` again with the same runs and `--tasks`, `--seed` with the
  `seed` from the key, the new name only, and `--overwrite`.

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
people say 66%, so it is 10 points too kind. The corrected rate is 77 - 10 = 67%.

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

In Python, with one result per model and task (1 solved, 0 not solved, `None` for no result):

```python
from openbench.judge_check import corrected_rates

judge = {"model-a": {"t1": 1, "t2": 1, "t3": 0, "t4": 1}, "model-b": {"t1": 1, "t2": 1, "t3": 1, "t4": 1}}
people = {"model-a": {"t1": 1, "t3": 0}, "model-b": {"t1": 1, "t3": 0}}  # the drawn tasks only

result = corrected_rates(judge, people, sampling="simple_random_tasks")
for sentence in result["sentences"]:
    print(sentence)
```

Four tasks are far too few, and the result says so in `result["warnings"]`. With several people, give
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

A 95% interval should hold the true value 95 times in 100. We tried it on made-up tests where the
truth is known: 2,000 tries for each line, with the passing range set to 93% to 97% beforehand. Each
cell gives the results for model A, model B and the difference between them.

| Invented test | All tasks | Marked | Interval holds the truth: A / B / difference | Passes |
| --- | --- | --- | --- | --- |
| Judge far too kind to B (both models solve 60%) | 200 | 30 | 94.5% / 93.3% / 93.9% | yes |
| Judge far too kind to B (both models solve 60%) | 200 | 50 | 94.5% / 94.0% / 94.7% | yes |
| Judge far too kind to B (both models solve 60%) | 200 | 100 | 95.6% / 95.2% / 95.3% | yes |
| Judge somewhat too kind to B (70% and 60%) | 200 | 30 | 92.8% / 92.8% / 94.7% | **no** |
| Judge somewhat too kind to B (70% and 60%) | 200 | 50 | 94.5% / 95.6% / 94.8% | yes |
| Judge somewhat too kind to B (70% and 60%) | 200 | 100 | 95.7% / 95.2% / 95.4% | yes |
| Careful judge, equally strict (70% and 60%) | 200 | 30 | 93.8% / 93.8% / 93.0% | yes |
| Careful judge, equally strict (70% and 60%) | 200 | 50 | 95.1% / 95.1% / 95.3% | yes |
| Careful judge, equally strict (70% and 60%) | 200 | 100 | 95.0% / 96.2% / 95.8% | yes |
| Models that solve nearly everything (90% and 85%), judge too kind to B | 200 | 30 | 91.7% / 89.0% / 92.2% | **no** |
| Models that solve nearly everything (90% and 85%), judge too kind to B | 200 | 50 | 94.6% / 94.5% / 94.5% | yes |
| Models that solve nearly everything (90% and 85%), judge too kind to B | 200 | 100 | 95.3% / 95.1% / 95.3% | yes |
| The same, with many tasks | 1,000 | 50 | 89.2% / 92.3% / 92.8% | **no** |
| The same, with many tasks | 1,000 | 100 | 93.7% / 93.5% / 93.7% | yes |

- **The correction is right on average in every line.** In the first test the judge put model B 14 points
  ahead of an equally good model A. After the correction, the average lead was between -0.1 and 0.2
  points.
- **30 marked tasks are not always enough.** They passed in two tests, one of them only just, and fell
  short in the other two. The interval then holds the truth about 9 times in 10, not 95 in 100.
- **50 marked tasks passed with 200 tasks in all, and 100 passed everywhere.** With 1,000 tasks, 50 fell
  short, because the marked tasks then decide nearly all of the uncertainty.
- **What counts is how often the judge and people differ on the marked tasks.** With fewer than about five
  differences for a model, its interval can be too narrow. OpenBench warns you when that happens. This
  is why models that solve nearly everything need more marked tasks.

What the correction can't do:

- **It takes people's marks as right.** A mistake that all your people make stays in.
- **It is about these tasks.** Other tasks can come out differently.
- **It can give a rate a little below 0% or above 100%.** It is shown as it came out, because
  cutting it off would make the results wrong on average. Read it as "close to that end".

The assumptions and formulas are in [statistical_methodology.md](statistical_methodology.md),
section 21. The method is known as prediction-powered inference: Angelopoulos, Bates, Fannjiang,
Jordan and Zrnic (2023), *Science* 382:669-674. For a judge that picks the better of two answers, see
[llm_judge.md](llm_judge.md).
