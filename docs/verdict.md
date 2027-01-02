# The verdict: better, tied or not settled yet

You ran the same tasks on two or more models. The verdict says which one of four things the
results support, in plain sentences, and never more than that:

| Result | What it means | Recommended |
| --- | --- | --- |
| **Better** | One model solved more tasks than the others, by more than luck would explain. | That model |
| **Tied** | A test confirmed that the difference is smaller than the gap you chose. | The cheaper one, if that isn't chance. It takes a price for each and usually 80 tasks |
| **Not settled yet** | Neither of the two could be shown. More tasks would be needed, or marks that are missing. | Nothing, even if one model is much cheaper |
| **No comparison** | The runs share one task, or none. For one task, the report shows [what each model kept and missed](#one-task-or-a-few). | Nothing |

"Not settled yet" is not a weak form of "tied". A tie has to be shown, just like a win.

`openbench verdict` writes it as a report that anyone can read. It reads stored results and never
calls a model.

## Choose the gap first

The **gap** is the smallest difference that would matter to you. If you wouldn't switch models
for 5 more solved tasks in 100, a gap of 10 percentage points (`gap=0.1`) may fit. There is no
default: only you know what a difference is worth. Choose it before you look at the results. A gap picked
afterwards can turn almost any result into a tie.

## Get the report

Give it the stored runs and your gap:

```bash
openbench verdict --runs run_a1 run_b1 --gap 0.1 --output verdict.html
```

Use a repeat group (`grp_...`) in place of a run if you repeated the tasks. The file name decides
the format: a web page (`.html`), Markdown (`.md`) or data (`.json`). Without `--output` the report
appears in the terminal as Markdown. The same command may replace the file that it made. It never
replaces any other file unless you add `--overwrite`.

A report names runs and files, but no folders on your computer, so you can pass it on. All three
formats hold the same content, from top to bottom:

1. **The verdict**, in the sentences shown on this page.
2. **The models:** tasks solved, marks, cost per task, cost per solved task and typical time.
   Costs and times cover the compared tasks only, so every model is priced for the same work.
   Below it stands the [difference in cost per task](performance_monitoring.md#7-the-difference-in-cost-between-two-models),
   from 80 tasks up with a 95% range if no answer is missing. It never decides the result.
3. **What more tasks would settle**, if the result is open and people's marks don't put it in doubt.
4. **Where the models differed:** up to 10 tasks, with the checklist points that were missed. If one
   point is behind most of the tasks that a model didn't solve, it is named above the table.
5. **Failed only because of a "must not":** the answers that failed for that alone, also where no
   model solved the task, with the words in which the judge saw it. One sentence that the judge misread is enough to fail
   such an answer, so read them.
6. **How the judge was checked**, or "This judge hasn't been checked against people", with the
   command that does it.
7. **Warnings.**
8. **Details for checking:** the tests, everything the judge check says, and which files the numbers
   came from. On the web page this part is closed until you click it.

The metric is `checklist_solved` unless you choose another one with `--metric`. It must say solved
or not solved for each task (`score_kind = "binary"`, such as `exact_match` or `accuracy`). For a
metric that gives part marks, you get an error that names a metric to use. If nobody has marked the
answers yet, the error gives the command to mark them yourself.

Cost never decides who is better or tied. Between tied models, the report names the cheaper one as the
sensible choice, but only if that isn't chance: the range of the
[difference in cost](performance_monitoring.md#7-the-difference-in-cost-between-two-models) has to be
wholly on one side of zero, so it takes at least 80 tasks, and no answer may be missing. A difference
that is the same on every task needs no range from 80 tasks on, and a model that costs nothing never
does. Otherwise the report says what each model cost and why that doesn't decide it.

If the runs were stored without prices, or with old ones, add `--pricing-file prices.json`. The report
then uses these prices for every model and says so. If the answers are from different days, a warning
names the days, because a hosted model can change behind the same name.

### One task, or a few

One task can't show which model is better, and neither can five. The report still shows what there
is: for each task, a table with **what each model kept and missed**, point by point. It stands in
place of "Where the models differed" while there are too few tasks to find any model better. That
takes at least 6 tasks for two models and 7 for three. Usually it takes many more, so see
[how many tasks you need](#how-many-tasks-do-i-need).

If you have one task, such as a weekly summary, add last week's and next week's version of it.

### Add people's marks

If people marked some of the answers blind, as described in
[Check the judge against people](checking_the_judge.md), add their report:

```bash
openbench verdict --runs run_a1 run_b1 --gap 0.1 --review review/report.json --output verdict.html
```

The report then shows the solved rates that people's marks correct beside the judge's own rates. The
verdict itself still uses the judge's marks. If people's marks speak against it, a notice at the top says that they put
the result in doubt (`review.in_doubt` in the JSON). That is so if

- a winner's lead could be chance after the correction, or another model is ahead then,
- the correction shows a clear difference between two models that aren't told apart, and one that the judge's marks
  don't show, or
- two tied models are as far apart as the gap after the correction.

With three models or more, only the pairs that the result rests on count. If one model is clearly ahead of two others,
it doesn't matter which of those two is better. And a model stays out as long as one better model is left.

Two tied models are nearly level, so a small correction can swap them. That alone is no reason for doubt. While a result
is in doubt, no model is recommended and no cheaper one is called the sensible choice. A second run or more tasks
wouldn't help either, because the judge would make the same mistakes again. What helps is people marking more answers, or
[another judge](checking_the_judge.md#what-to-do-when-the-judge-is-off). For an open result, the verdict says so in place
of a number of tasks.

If a lead is only vague because people left answers open, and the tasks that they settled support the verdict, the notice
says that instead: "People left 8 answers open, so their marks can't confirm this result yet. Mark those answers first."
(`review.not_confirmed_yet`). The terminal shows these notices too, before the result. The review report must be about the same runs.

### Let people's marks decide, without a judge

If no judge marked your tasks, or you don't want to use one, people's marks can decide alone. You need
no API key for this. Mark the answers with [`openbench review`](checking_the_judge.md), then name the
report with `--people`:

```bash
openbench review create --runs run_a1 run_b1 --output review/ --reviewers ana
openbench review mark review/            # one answer at a time
openbench review report review/
openbench verdict --runs run_a1 run_b1 --gap 0.1 --people review/report.json
```

The tests and the wording are the same as for any other verdict. What is different:

- **Only marked tasks count.** `review create` draws a number of tasks at random, and `--sample` changes
  that number. A task counts if at least one person settled every model's answer to it. The report says how many
  tasks were left out and why: nobody finished them, a point that decides was marked "unsure", or people were
  split evenly.
- **An answer that people left open can keep the result open.** People may be unsure about the very answers that
  one model got wrong. An answer counts as open too if one person passed over it and another person marked it
  without the other models' answers to the same task. So "better" and "tied" are only said if they hold however
  these answers would have come out. Otherwise it is "not settled yet", and the page says whose answers are open
  and which ones another person should look at. See [When marks are missing](#when-marks-are-missing).
- **A task that one model has no answer to can too**, for example after a failed request. People can't mark such a
  task. `review create` names the model before anyone marks, with the command that gets the answers. If you go on
  without them, the verdict counts these tasks as open and says "model-b has no answer to 5 of 60 tasks". What helps
  is `openbench runs resume RUN` and then a new review, with `--marks-from` to keep the marks you have. If you drew a part of the tasks, the same share of these
  tasks counts, rounded up.
- **With three models or more, the others are still compared.** If the requests of one model failed, people mark the
  answers that the other models gave to those tasks. `review create` says how many of these tasks there are. These
  models are then compared on all tasks that they answered. The missing answers stay open: the model with the gaps is
  only ahead, tied or out if that holds however they would have come out. If one of the answers that are there is
  left open, or people are split evenly on it, it counts as open too. If a judge marked the runs, people don't get
  these tasks. For a model with no answers at all, leave it out of `--runs`.
- **While marking isn't finished**, the report says so at the top, with the number of answers that are marked. Finish
  before you decide. If you look again and again and stop as soon as a result shows, luck names a better model too often.
- **Several people:** a task counts when most of them agree on every model's answer. Tasks on which they are split
  evenly are left out and counted, unless most of the splits are about one model (see below). Calling them not
  solved would count against a model whose answers are harder to mark. The review report shows the average over
  people instead, so its rates can differ a little.
- **Let a third person settle the split tasks.** With two people, a quarter of the tasks or more can be split.
  `review report` prints the command for just those answers, `openbench review mark` with `--only`. Do this before
  you look at the report or the verdict.
- **Splits on one model count as open.** If people disagreed much more often about one model (at least 5 of its
  answers, and at least twice as many as for another model), one of the people may take its wrong answers for right.
  Then every split answer is treated like one that was left open: "better" and "tied" are only said if they hold
  whichever way it is settled. The page names the model and the answers for one more person.
- **Below that limit, the splits can still have picked the winner.** Then the page says right under the verdict:
  "This result rests on leaving out 20 tasks on which people were split, and more of those splits are about
  model-b, which is ahead, than about model-a." Let a third person settle them before you rely on the result. No
  rule can see it when two people are fooled by the same answers.
- **They can have made a tie too.** If one person takes some wrong answers of the weaker model for right, the two
  models look more alike. The page then says the same under the tie, about the tied model with the most splits. With
  three models or more, it compares with the model that has the fewest splits, so yet another one can have more. One
  of several models often has more splits by chance. So with three or more, the page says this only if chance would
  make them this uneven in at most 3 of 10 tests.
- **A judge's marks are never mixed in.** If the runs have some, the report says that they weren't used.
  `--review` is the other way round: the judge decides, and people check it.
- **Choose the gap before you open the review report**, because that report shows the solved rates.
- **Mark with care.** Random slips make two models look more alike than they are, so a tie is only as good as the
  marking. They rarely make a wrong "better" if people slip equally often for every model. If one model's
  answers are harder to mark, they can.
- **Mark once.** Decide how many tasks to mark before you start, as with any other test.

In the JSON, `people` holds the number of people, the tasks that were left out, and what they found for each
task. `tasks_partly_answered` is there if people marked tasks that not every model answered. In `results`, the row of
such a task has `no_answer_from`, and the rest of it is about the other models. `left_open` says for a task without a result whether each model's answer was `solved`,
`not_solved` or `open`. It is `null` if the task isn't open in this sense. `rests_on_splits` is `true` if
"better" or "tied" wouldn't hold with the split answers settled against the winner, or against one of the tied
models, and clearly more of the splits are about that model than about another one (with three models or more, also
more than chance often makes them). `splits_lean_to` names it,
and is `null` otherwise. A result from one person rests on that person's reading of the checklist, and the
report says so.

## Use it from Python

```python
from openbench.experiments import ExperimentManager
from openbench.paired import ComparisonArm
from openbench.verdict import decide, outcomes_from_arms

manager = ExperimentManager()
arms = [ComparisonArm.from_experiments(manager, run) for run in ("run_a1", "run_b1")]
outcomes, details = outcomes_from_arms(arms, "exact_match")
verdict = decide(
    outcomes,
    gap=0.1,
    details=details,
    costs={"run_a1": (0.0021, "USD"), "run_b1": (0.0040, "USD")},  # per task, optional
)
print(" ".join(verdict["sentences"]))
```

These costs are averages, so of two tied models `decide` names none as the cheaper one, unless it costs
nothing. For that, call `openbench.verdict.use_costs(verdict, rows)` with rows from
`openbench.cost_difference.cost_differences`.

`openbench.report_verdict.verdict_report` returns the data of the whole report. If you already know
which tasks each model solved, skip the runs and pass `{"model-a": {"task-1": 1, "task-2": 0}, ...}`
to `decide`.

If the better model's lead is smaller than your gap, the verdict adds "The lead seen here is
smaller than the 10 percentage points you chose." The model is better, but maybe not by enough to
matter to you.

## One invented example of each

A shop tests two models, `model-a` and `model-b`, on answers to customers. The gap is 10 percentage
points.

**Better.** 60 tasks. Only `model-b` solved 19 of them, only `model-a` solved 4.

> model-b solved more of these tasks: 48 of 60, against 33 for model-a. That is more than luck
> would explain. This is about these tasks. Other tasks can come out differently.

**Tied.** 200 tasks. Only `model-b` solved 17, only `model-a` solved 14. `model-a` costs less per
task, and the range of that difference is wholly on one side of zero.

> model-b and model-a are tied on these tasks: the difference is smaller than the 10 percentage
> points you chose. model-a costs less, so it is the sensible choice. This is about these tasks.
> Other tasks can come out differently.

If the cheaper model could be the cheaper one by chance, the report doesn't name a choice. In place of
"model-a costs less, so it is the sensible choice." it then says one of these:

- **The range goes both ways:** "Average cost per task: model-b 0.004 USD and model-a 0.0021 USD. That
  difference could be chance, so cost doesn't decide it."
- **Too few tasks for a range:** "Average cost per task: model-b 0.004 USD and model-a 0.0021 USD. With
  fewer than 80 tasks, that difference could be chance, so cost doesn't decide it."
- **Missing answers:** "Average cost per task: model-b 0.004 USD and model-a 0.0021 USD. But 10 answers of
  model-a are missing, and these costs leave them out, so cost doesn't decide it."

Two models can also differ for real by less than your gap. With 300 tasks, 16 solved only by
`model-b` and 3 only by `model-a`, the result is still a tie, with one more sentence: "model-b is
slightly ahead of model-a: it solved 13 more of 300 tasks, which is more than luck would explain."

**Not settled yet.** 20 tasks. Only `model-b` solved 4, only `model-a` solved 1.

> Not settled yet. model-b solved 3 more of 20 tasks, which could still be luck. Roughly 220 more
> tasks would be needed to settle a gap of 10 percentage points. This is about these tasks. Other
> tasks can come out differently.

**One task.** Only `model-b` solved it.

> model-b solved this task, and model-a didn't. One task can't show which model is better. Add
> similar ones, such as last week's and next week's version of it: from 6 tasks on, a large
> difference can show.

**Not settled yet, because marks are missing.** 60 tasks. `model-a` got 8 wrong. `model-b` got 20
others wrong, and the judge could mark none of those 20.

> Not settled yet. 20 of model-b's 60 answers have no mark, and that could change the result. What
> helps: ask the judge for the missing marks again, or get them from another judge or from people. This
> is about these tasks. Other tasks can come out differently.

On the 40 tasks with a mark, `model-b` solved all 40 and `model-a` 32. That looks like a clear win for
the wrong model.

**No comparison.** The two runs used different task files.

> These runs can't be compared: there is no task that every model has a result for.

## How many tasks do I need?

It depends on the gap and on how often the models disagree, that is, on the share of tasks that
exactly one of the two solves. For two models, at the usual settings (5% error rate, 80% power):

| Gap | They disagree on 10% of tasks | 20% | 30% | 40% |
| --- | --- | --- | --- | --- |
| 20 percentage points | - | 43 | 65 | 86 |
| 10 percentage points | 86 | 172 | 257 | 343 |
| 5 percentage points | 343 | 686 | 1,028 | 1,371 |

Read them as "roughly". Each number is the larger of two: the tasks needed to find a difference as
large as the gap, and the tasks needed to confirm a tie between models that do equally well. If
the true difference lies between zero and the gap, it takes more. More than two models take more
too, because every pair has to be settled.

A tie can only be confirmed with up to 500 tasks, the limit of the exact tie test. Above that, a
win can still be found, but "tied" is never said. So the row with 5 percentage points is out of reach for a tie
unless the models rarely disagree, and the verdict then says so instead of asking for more tasks.

**Decide on the number of tasks once.** If you test, add tasks and test again until something
comes out, luck gets several chances, and each kind of mistake can happen more than 5% of the time.
Even one extra round of the suggested size was wrong up to about 7% of the time in invented tests,
and more rounds add to that. If you'd rather not ask more tasks than you need, plan the looks from the start with
[`openbench pick --looks`](pick.md#stop-as-soon-as-it-is-settled).

## What is counted

- **Only shared tasks.** Two models are compared on the tasks that both have a result for. Tasks without
  a result are listed under `left_out`, by model and reason.
- **With three or more models, the pairs can rest on different tasks.** If `model-c` has no marks, `model-a` and `model-b`
  are still compared on all of theirs. The page then says how many tasks each model is compared on. A task that one of
  the runs never had counts for no pair.
- **A refused or empty answer counts as not solved.** So does one that the provider's safety check cut off halfway, and
  a reply whose required structure is broken.
  The warnings say how many answers each model refused or left empty. An answer that used up its tokens
  before the first word is missing instead.
- **A failed request, or an answer that couldn't be marked, has no result.** It isn't counted
  against the model, but the result has to hold without it. See
  [When marks are missing](#when-marks-are-missing).
- **Repeated runs.** A task counts as solved when more than half of its repetitions solved it.
  Exactly half counts as not solved, so use an odd number. If a repetition has no result and could
  change that, the task has no result either.
- **Runs that differ in task content, metric version or metric options are refused.**

## When marks are missing

A judge may fail most often on the very answers that a model got wrong. If those were just left out,
the weaker model would look better, and could even win. So the verdict is also worked out for the worst
case: every missing result is filled in against each model in turn. "Better" and "tied" are only said
if they hold however the missing results would have come out.

- **They could change the result:** it is "not settled yet", and the verdict says how many answers of
  which model have no mark. Nothing is recommended. That is also so when nothing is settled without
  them. The verdict then names what helps, and no number of extra tasks: new tasks with the same judge
  would leave the same gaps.
- **They can't change it:** the result stands, with a note such as "3 of model-b's 60 answers have no
  mark. That can't change the result." The solved rates still cover the other tasks only.

Without a result, the report prints the commands that get them, ready to copy. If the runs are in a folder of their own,
`--experiments-dir` is in each of them.

- **Answers without a mark:** this asks the judge again, and only about these answers.

  ```bash
  openbench runs resume RUN --missing-marks
  ```

  The model isn't asked, and marks that are there stay as they are. It works for runs and repeat
  groups, and also for answers you imported or pasted. The run's cost limit still holds, and
  `--max-cost` sets a new one. If the tasks or the judge's instructions have changed since the run,
  nothing is sent.

  If the judge replied, but its quotes aren't in the answers, it would most likely say the same again.
  The report then prints the commands for another judge and for people instead, as below.

  You can stop it with Ctrl+C. It waits for the replies on their way, and stores them and their cost.
  The same command then asks only for the rest. A second Ctrl+C doesn't wait. The replies on their way
  then count toward the cost limit at the most that they can cost.
- **Missing answers:** for failed requests, `openbench runs resume RUN` sends them again and keeps the
  other answers. For answers from elsewhere, add the ones that are missing and import them again.

Then make the report again. Asking again helps when requests failed. A judge that gave an unusable
reply may give the same one again. Then let another judge mark the answers, reword a point that it can't
decide, or let people mark them.

**Another judge marks all answers, not only the open ones:**

```bash
openbench runs resume RUN --judge-model PROVIDER=NAME
```

Two judges can be strict in different ways. If the second one marked only what the first couldn't, one
model's result could rest on other standards than the other's. So its marks are stored as a new run,
and the first run stays as it is. The model isn't asked again. Its answers, their cost and their times
are taken over. Do this for every run you compare: a report on runs with different judges is refused.

Before the first request, it prints where the answers go, how many calls that is, and the most that
they can cost at the prices in `--pricing-file`, or that the cost isn't known. The cost limit of the
first run doesn't count for this judge. Set one with `--max-cost`. Ctrl+C works here too: the new run is
stored with the marks so far, and the command for the rest is printed.

One missing mark in a hundred rarely matters. More do, because the verdict can't know that they are
missing by chance. In invented tests of 100 tasks, where one model solves 85% and the other 65%, a
"better" that all marks would have shown was still said 95% of the time with 1% of the marks missing at
random, 64% with 5% and 25% with 10%. With 85% against 55% it was 100%, 95% and 74%. So get missing
marks before you add tasks.

Some tasks aren't missing in this sense, because nobody asked for a result: tasks outside the random
part that people marked, or tasks that imported answers leave out for every model. They say nothing
about any model and are simply left out. Tasks on which people are split are left out too, and the page
counts them.

**People's marks (`--people`)** follow the same rule. An answer is open if somebody marked a point that
decides "unsure" or left it empty, or if nobody marked the answer although later answers in the file have
marks. For example, a person marks 60 tasks and is unsure about 20 answers, all from `model-b`:

> Not settled yet. People left model-b's answer open or unsure on 20 of 60 tasks, and that could change
> the result. What helps: have another person look at those answers. This is about these tasks. Other
> tasks can come out differently.

The page and `openbench review report` then name the answers for that person, without saying which model
wrote them. These are all answers to the open tasks, because a person counts for a task only after marking
every model's answer to it. If someone else already settled the task, it isn't open.

The end of the file that nobody has got to yet is different. The file is in random order, so which
answers are there says nothing about a model, and these tasks are left out. This needs people to go
through the file from the start, so don't skip the answers that are hard to mark: mark them "unsure".

## Three or more models

Every pair is tested, and the error rate is shared among the pairs. A model is out when some
other model is better than it. If one model is left, it is the better one. If several are left and
every pair of them is tied, they are tied. In every other case the result is "not settled yet".

**One model without marks doesn't stop the others.** Say `model-a` solved 55 of 60 tasks and `model-b` 32, and the
judge could mark no answer of `model-c`:

> Not settled yet. model-b is out: it solved 32 of 60 tasks, against 55 for model-a, which is more than luck would
> explain. 60 of model-c's 60 answers have no mark, and that could change the result. What helps: ask the judge for the
> missing marks again, or get them from another judge or from people. This is about these tasks. Other tasks can come
> out differently.

No model is recommended, because `model-c` could still be the best one. A pair is as hard to settle as with every mark
there: it still counts as one of three, and it has to hold for every way to fill the gaps of its own two models.

## Fields

`decide` returns plain data that can be stored as JSON. `describe(verdict)` gives the sentences
again from that data. The JSON report has the same fields, plus `runs`, `spend` and `cost_differences`
([what each field means](performance_monitoring.md)), `differences`, `task_by_task` (empty unless
there are only a few tasks), `judges`, `review` and `provenance`. If someone
[pasted the answers in](paste_answers.md) and wrote a note, `user_notes` has it. The less obvious
fields:

| Field | Meaning |
| --- | --- |
| `tasks_compared`, `pairs[].tasks`, `models[].tasks` | The tasks that count for at least one pair, for this pair (both models have a result), and for this model. All the same if no result is missing |
| `pairs[].difference` | Solved rate of `b` minus solved rate of `a`, on the tasks of the pair. `null`, like the interval, if the two share no task with a result |
| `pairs[].interval` | 95% bootstrap [confidence interval](glossary.md#confidence-interval) for that difference. Approximate, for that pair alone, and not used for the decision |
| `pairs[].p_difference`, `pairs[].p_tie` | p-values of the two tests after [Holm correction](glossary.md#holm-correction), so they can be compared with `alpha` directly. When `p_tie` is well above `alpha`, it can be up to 0.001 too high before the correction, never too low. It is `null` when the tie test wasn't run |
| `pairs[].open_tasks` | Tasks where at least one of the two models has no result, though both were asked |
| `pairs[].p_difference_worst` | `p_difference` with every missing result counted against the model that is ahead |
| `pairs[].gaps_decide` | `true` if the pair would be better or tied on the marked tasks alone, but missing results could change that. `result` is then `not_settled` |
| `missing` | `null`, or for each model the number of answers, of those without a mark and of failed requests, and how many tasks that leaves open. With `--people` it also has `left_open`, the tasks for which people left the model's answer open, `split`, those on which they were split evenly if that counts as open, and `not_marked`, those for which the model had no answer when the review was made. There, `request_failed` counts tasks too. `tasks_asked` counts the tasks that every model was asked. `could_change_result` is `true` if there is no result now and some way of filling the gaps gives "better" or "tied" (with three or more models, a rare way can be missed). It is `false` next to a result, because a result is only given if it holds for every way. `result_without_them` is what the marked tasks alone would have said |
| `commands_for_gaps` | Only if there is no result, missing answers or marks may help and OpenBench can ask for them again: for each model, whether the command gets `marks` or `answers`, and the command. `other_marks` is the command for another judge, for every model, if the same judge would only repeat itself (`missing.judge_would_repeat` is then `true`, if that is so for every missing mark). `NAME` or `FOLDER` in it is for you to fill in, because a run doesn't store the name of a key's variable and a report shows no full path |
| `failed_only_by_must_not` | Only if there are any, and never with `--people`: for each answer that failed only because of "must not" points, the task, the model, and each `text` with the judge's `quote` (cut to 160 characters, or `null`) |
| `review_command` | How to let people mark the answers of these runs, if a judge marked them |
| `recommended`, `recommended_because` | The better model (`solved_more`), or of tied models the one that is surely cheaper (`costs_less`), or `null`. Always `null` while people's marks put the result in doubt |
| `notices` | What the report says about how far to trust the result, before anything else: that people's marks put it in doubt or can't confirm it yet, that marking isn't finished, or that it rests on leaving out split tasks. Empty if there is nothing of that kind |
| `more_tasks` | `about` how many more, whether finding a `difference` or confirming a `tie` needs them, and the share of disagreement that this assumes. `null` if the result isn't open, and while people's marks put it in doubt |
| `looks` | Only for a test with [planned early looks](pick.md#stop-as-soon-as-it-is-settled): how many tasks were planned (`planned_tasks`), asked (`tasks_asked`) and left out (`tasks_not_asked`), after how many tasks each look was planned (`points`), how many were taken (`looks_taken`), whether it `stopped_early`, how many tests with looks (`earlier_tests`) and usual comparisons (`earlier_comparisons`) of these models [came before it](pick.md#when-you-have-seen-answers-before) and how many of its tasks they had (`known_tasks`), and what each look saw (`steps`). `interval`, `p_difference`, `p_tie`, `p_difference_worst` and `more_tasks` are then `null`, because the usual ones are for a test that looks once |
| `warnings` | For example `few_tasks`, `tasks_left_out`, `pairs_on_different_tasks`, `model_without_result`, `tie_not_tested` and `tie_out_of_reach` (confirming a tie would take more than 500 tasks) |

The tests, their assumptions and how often they are wrong are described in
[statistical_methodology.md](statistical_methodology.md), section 23.
