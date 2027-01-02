# Which model for your work? One command

`openbench pick` gives your own tasks to two or more models, scores the answers, and says which
model did better, that they are tied, or that it isn't settled yet. It shows what it will do and
what that could cost before it sends anything.

*New in v0.6.0.*

## Try it without a model

Put a few tasks in a folder, as described in [Your own tasks as text files](task_folders.md):

```text
my_tasks/
  capital.md               What is the capital of France? Reply with the name only.
  capital.answer.md        Paris
  river.md                 Which river flows through Vienna? Reply with the name only.
  river.answer.md          Danube
```

The `mock` provider stands in for a model. It runs on your computer, costs nothing and copies the
sample answers, so its verdict means nothing. It shows you how the command works with the two tasks above:

```bash
openbench pick --tasks my_tasks/ --models mock=first mock=second --gap 0.2
```

## Compare real models

**Don't choose tasks by how a model did on them.** If you collect the ones your current model failed, almost any other
model looks better.

```bash
openbench pick --tasks my_tasks/ --models ollama=llama3.2:3b openai_compatible=MODEL-A \
  --gap 0.2 --pricing-file prices.json --max-cost 2 --output verdict.html
```

- **`--models`** takes `PROVIDER=NAME` for each model. If all models use one provider, write the
  names alone and add `--provider`. `--endpoint` and `--api-key-env` work only then, so that a key
  never goes to a provider it doesn't belong to.
- **Which service:** `openai=NAME` goes to OpenAI itself, with the key in `OPENAI_API_KEY`.
  `openai_compatible=NAME` goes to a server on your computer, or wherever `--endpoint` says. A server
  on your computer gets that key too, if it is set. A server anywhere else gets a key only if you name
  its variable with `--api-key-env`.
- **`--gap`** is the smallest difference that would matter to you: 0.2 is 20 percentage points, such as 60%
  against 80% solved. [Choose it before you look at the results](verdict.md#choose-the-gap-first).
- **`--output`** saves the whole report, as a web page (`.html`), Markdown (`.md`) or data (`.json`).
  [The verdict page](verdict.md) explains what it shows. A file that `pick` didn't make is never
  replaced, unless you add `--overwrite`. Without `--output`, you get the result in one or two
  sentences, and the command that makes the report.

Every model gets the same tasks, the same settings and the same scoring. Two settings to know:

- A reply is cut off after `--max-tokens`, which is 2,048 unless you change it. Thinking counts,
  so raise it for long answers and for models that think a lot. `pick` says how many answers reached the limit.
- Each task is asked once. `--repetitions 3` asks three times, but the same money spent on more
  tasks usually teaches you more.

## Compare two prompts or settings of one model

Give each group of settings a short name with `--variant`. Every model in `--models` is asked once with
each of them, so one model is enough:

```bash
openbench pick --tasks my_tasks/ --models openai_compatible=MODEL-A --gap 0.2 \
  --variant brief system-prompt-file=brief.txt --variant careful system-prompt-file=careful.txt
```

- The verdict calls them `MODEL-A [brief]` and `MODEL-A [careful]`.
- A variant can set `system-prompt-file`, `temperature`, `max-tokens` and
  [`reasoning-effort`](providers.md) (`low`, `medium` or `high`, for `openai_compatible` only). What it
  doesn't set comes from the options for every model. A variant with a name alone is how you compare
  against the usual settings.
- Two variants with the same settings are refused. Their answers would be the same ones from the cache,
  and look like a tie.

## What counts as solved

| Your tasks have | A task is solved when | Metric |
| --- | --- | --- |
| A checklist | A judge model finds enough of the checklist in the answer | `checklist_solved` |
| Only a sample answer | The sample answer appears in the reply | `accuracy` |

`accuracy` only looks for the text: "It is not Paris" contains "Paris" too. A number has to
[stand on its own](metrics.md#numbers), so 12 isn't in "12.5". If all your answers are numbers,
`--metric number_match` compares them by value, and the plan reminds you of it. Any metric that says solved or not solved
can be named with `--metric`.

Tasks with a checklist need a judge. Name one with `--judge-model`, best a model that isn't one of
those you compare. `--judge-endpoint`, `--judge-api-key-env`, `--judge-max-tokens` and `--pass-mark` work as they do in
[`openbench run`](checklists.md#let-a-judge-model-mark-the-points). A judge makes mistakes too, so
[check it against people](checking_the_judge.md) before you rely on the result.

If some tasks have a checklist and others don't, the command stops and says so. One result needs one
way of scoring.

## See the plan first

`--dry-run` shows the plan and stops. Nothing is sent, and no file is written. This one is for replies of up to
256 tokens (`--max-tokens 256`). With the usual 2,048, the highest cost is several times as much:

```text
Plan: 2 models on 20 tasks
Solved means: a judge model finds enough of the checklist in the answer (checklist_solved)
Smallest difference that matters to you: 20 percentage points
  openai_compatible/model-a           20 requests  up to 0.0106 USD
  openai_compatible/model-b           20 requests  up to 0.0053 USD
  openai_compatible/judge (judge)  up to 40 calls  up to 2.52516 USD
  Together                               80 calls  up to 2.54106 USD
...
What is sent:
  the tasks in my_tasks
Who gets your tasks:
  openai_compatible/model-a: the tasks, at https://api.example.com/v1, with the key in MY_KEY
  ...
```

The prices here are invented. Notice the judge: it reads every answer and has room for 4,096 tokens in each reply, so
that it can think first. The highest cost counts all of that room. A judge that doesn't think uses a small part of it, and
the bill is then far lower. `--judge-max-tokens 1000` brings the highest cost down.

A real run prints the same plan on standard error before its first request. If a model or judge that
isn't on your computer has no price, it asks "Go on? (y/n)". It never asks in a script, with prices for
all of them, with `--max-cost` or with `--yes`. With `--dry-run --format json` you get the plan as data.

## Set a limit

With `--max-cost`, nothing is sent if all models and the judge **together** could cost more than
that. It needs a [pricing file](performance_monitoring.md#prices-for-several-models-in-one-file) with
an entry for every model and for the judge, all in one currency. Give a model that costs you nothing
prices of 0. OpenBench has no prices built in.

The limit is then checked again before every request, for all models and the judge together. Requests
that had to be repeated count. If the next request may no longer fit, nothing more is sent:

- The answers so far are kept and stored, and the exit code is 1.
- The verdict is made from the models that were finished. If there are fewer than two, the model that was
  cut short is in it too, with the tasks it answered.
- The command names the models that weren't asked, and says how to go on. A new limit counts from 0 when you
  run the command again, and includes what every model used when you finish a stored run with `runs resume`.

The limit goes by your prices and by the tokens that a provider reports, so it can't cover
[what a provider bills without saying so](performance_monitoring.md#the-limit-also-holds-during-the-run). For that,
set a limit in your account at the provider too.

## Stop as soon as it is settled

If one model is clearly better, you often know that before the last task. With `--looks` the command
checks 3, 4 or 5 times on the way, and stops at the first look that settles it:

```bash
openbench pick --tasks my_tasks/ --models openai_compatible=MODEL-A openai_compatible=MODEL-B \
  --gap 0.2 --looks 3 --pricing-file prices.json
```

```text
May stop early: 3 looks, after 34, 67 and 100 tasks, in a random order. The first look that settles it ends the test, and the rest isn't asked. The amounts below are for all tasks.
...
Look 1 of 3: this settles it, so the other 66 tasks aren't asked.
```

**What you get, and what it costs.** When one model is clearly better, a test asks a fifth to a third fewer tasks on
average. All looks together share the usual 5% error rate, so each look needs a larger lead than a single look at
the end. That makes a close case a little more likely to stay open, and a tie is rarely confirmed early with fewer
than about 200 tasks.
[How it works, and how it was checked](statistical_methodology.md#24-planned-early-looks-openbenchstatssequential-v060).

- **It is for two models** (or one model with two variants) and 40 to 500 tasks, and it needs `--gap`. With more models,
  compare two at a time, or leave `--looks` out.
- **Everything is fixed before the first request:** the number of tasks and looks, the gap, and a random
  order of the tasks. They can't be changed afterwards.
- **A look comes only when both models have been asked the same tasks,** in every repetition. While the test runs, the
  command says "not settled yet" and shows no scores.
- **Ctrl+C, the cost limit or a failed request don't spoil it.** The same command goes on where the test stopped, and
  pays for no answer twice. The cost limit then counts what was used so far. If the last run ended without a word,
  for example because the computer went off, add `--go-on`.
- **On a finished test, the same command shows the result again** and asks nothing. `--fresh` starts a new test. That gives luck
  another chance, so [the new result says so](#when-you-have-seen-answers-before).
- **Answers from other runs and from the cache aren't used.** You may already know their result. Nor are the answers of this
  test used by a later `pick` or `suite`.
- **Missing answers or marks** count as in [any verdict](verdict.md#when-marks-are-missing): a look settles the
  test only if the result holds however they come out.

`openbench verdict` on the two runs knows the plan and gives the same result. Every other comparison, such as `analyze`,
`rank` and `review`, refuses them and says why, because the usual tests are for a single look. `runs show` and
`runs list` say that these runs hold only a part of the tasks.

### When you have seen answers before

A new test is one more chance for luck, and a model at temperature 0 mostly gives the same answers again. So
if both models have answered any of these tasks before, the plan and the result say how many:

```text
These two models were already asked 12 of these 200 tasks in 1 test with early looks and 1 usual comparison. If you chose the models or the tasks by those answers, or test again to get another result, this result says less than that of a first test. A task that is shared by accident does no harm.
```

Nothing is refused, and the verdict stays the same. But if you made your choice by those answers, a wrong result comes
up more often than the 5% that a first test allows. The most common trap is to compare five models, and then to
test the best against the worst on the same tasks. If all five are equally good, that names a wrong winner in about
one test in five. **For a result that counts like a first one, use new tasks,** and don't repeat that until you
like the result.

**No number of known tasks is always fine.** A single one, chosen because the better model failed it, can make a wrong
"tied" more likely: in up to 9% of simulated tests, instead of at most 5%. So the first known task is already mentioned.
[The numbers](statistical_methodology.md#24-planned-early-looks-openbenchstatssequential-v060).

- **It counts** earlier tests with looks, also stopped ones, and other runs of both models from `pick`, `run` or a suite
  with the same settings. The same answers again count once.
- **It goes by the question, not by the task's ID.** A task with changed wording is a new one.
- **It can't see** runs in another `--experiments-dir`, deleted runs, answers you pasted or imported, or the same models with
  other settings, such as another temperature.

## When something fails

- **A model that fails on some or all tasks doesn't stop the others.** It is named at the end, with
  the first error. A model with no answers at all isn't in the verdict. One that misses some tasks is,
  and then only the tasks that every model answered count. If that leaves too few, the command prints
  a second line that compares only the complete models.
- **A judge that fails stops the comparison**, before the next model is paid for. If none of its first
  8 replies can be used, it isn't asked for the rest, and you see the first error. The answers are kept,
  so the same command goes on without paying for them again, and asks the judge again. With
  `--repetitions` or `--fresh`, use the `openbench runs resume` line that the command prints first.
- **A judge that needs more than 30 seconds**, such as a large model on your own computer: run the same command
  again with `--timeout 300`. The time counts for the models and for the judge.
- **A judge that leaves out some answers doesn't stop it.** The command that asks only for these marks
  is printed at the end.
- **A wrong API key stops it too.** Before the first task is sent, each provider is asked for its list of
  models with your key, which costs nothing. If a provider shows its list to anyone, the first task tells,
  and nothing more is sent.
- **The same command again asks only for what is missing.** See the next section.
- **A second `pick` in the same folder sends nothing (v0.6.1).** While one is running, another one with the same
  `--experiments-dir` stops with exit code 2, because both would ask and pay for the same answers. Wait for the first and
  use the command again, or give the second a folder of its own. After a crash or a power cut nothing is blocked: your
  computer itself frees the file `pick.lock` when a program ends. The file stays, and means nothing by itself.
- **Ctrl+C stops it and keeps the answers.** Press it once. Answers on their way are waited for, and the
  command says what is stored and how to go on. That is the same command, or with `--repetitions` or
  `--fresh` first an `openbench runs resume` line. A second Ctrl+C doesn't wait.

| Exit code | Meaning |
| --- | --- |
| 0 | Every model answered every task, and there is a verdict. "Not settled yet" is a verdict too |
| 1 | Something is incomplete: a model missed answers, or there is no verdict |
| 2 | Refused before anything was sent |
| 130 | You stopped it with Ctrl+C |

Every run is stored as usual. At the end, the command prints the `openbench verdict` line that makes
the same report again without asking a model.

## Add a model later

When a new model comes out, add it to `--models` and run the command again. Only the new model is
asked. The plan shows what is used again, from which day it is and what it cost then (here again with
`--max-tokens 256`):

```text
  openai_compatible/model-a   nothing to ask  20 stored answers from 21 December 2026, paid then: 0.0018 USD
  openai_compatible/model-c      20 requests  up to 0.0053 USD
  Together now                      20 calls  up to 0.0053 USD
A hosted model can change behind the same name. --fresh asks every model again.
```

The estimate, and so `--max-cost`, counts only what is sent now, never what you paid earlier.

Stored answers are used only if **everything** is the same: the model, its settings and variant name, every task with
its answer and checklist, the number of repetitions, the metric, the judge and the pass mark. No
answer may be missing, and the files must be unchanged. Otherwise the plan says what differs and asks
again. If several stored runs fit, the newest is used.

Text in a setting that looks like a password or key, for example in a system prompt, isn't stored. Then two
settings can't be compared, so stored runs of that model aren't used, and the plan says why.

With one repetition, the answer cache helps where a stored run doesn't fit. If you change one task,
only that task is asked again. If you change a checklist or the judge, the models aren't asked, and
the judge marks the answers they gave. The plan says how many answers come from the cache. With more
repetitions, the whole model is asked again.

If the answers in a verdict are from different days, the report says so in its warnings, with the days
of each model. Use `--fresh` to ask every model on the same day. `--no-cache` means the same here.

If you add or change prices, the report prices the stored answers with your file as it is now, so that
all models are compared at the same prices. What the judge cost stays as it was.

## Use it from Python

```python
from openbench import DatasetLoader, EvaluationConfig, ExperimentManager, PricingConfig, create_provider
from openbench.pick import PickModel, choose_metric, plan_pick, run_pick

dataset = DatasetLoader.load("my_tasks/")
metric, metrics = choose_metric(dataset)
plan = plan_pick(
    dataset,
    [PickModel(create_provider("mock", model_name=name), PricingConfig(0.001, 0.002)) for name in ("first", "second")],
    EvaluationConfig(metric_names=metrics),
    metric=metric,
    gap=0.2,
    max_cost=1.0,
)
print("\n".join(plan.lines()))
if not plan.blockers():
    result = run_pick(plan, ExperimentManager())
    print(" ".join(result.report["sentences"]) if result.report else result.problems)
```

`plan_pick` sends nothing. `plan.total` is the estimate for everything together, or `None` if a price
is missing. `run_pick` refuses a plan that has `blockers()`. Give `plan_pick` your `ExperimentManager`
as `reuse_from` to use stored answers; without it, every model is asked. For a test that may stop early,
`openbench.pick_looks.plan_with_looks` makes the plan, and `run_pick` runs it.
