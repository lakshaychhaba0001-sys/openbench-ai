# Tests you can repeat

Keep a test in a file: which tasks, which models, how the answers are marked and
which gap matters to you. Run the file today and again next month, and it is the same test both
times.

`openbench suite run` asks every model all of the tasks and says which one did better.
`openbench suite report` writes the full report on the last run. It calls no model.
`openbench suite check` fails when a model is worse than the one you use now, so a build can stop.

To compare models just once, [`openbench pick`](pick.md) does the same without a file.

## Write the file

`openbench init` writes a test file and three example tasks that run right away. Change them, or write your own.

Put the test file next to your tasks:

```text
support/
  support.json          the test file
  prices.json           your prices
  my_tasks/             the tasks, as text files
```

```json
{"suite_version": 1, "name": "support bot",
 "tasks": "my_tasks/", "repetitions": 1, "gap": 0.1,
 "models": [{"id": "current", "provider": "openai_compatible", "model": "MODEL-A"},
            {"id": "candidate", "provider": "ollama", "model": "llama3.2:3b"}],
 "metrics": ["checklist_solved", "checklist"],
 "judge": {"provider": "openai_compatible", "model": "JUDGE"},
 "pricing_file": "prices.json", "max_cost": 5, "baseline": "current"}
```

| Field | Needed | Meaning |
| --- | --- | --- |
| `suite_version` | yes | `1` |
| `name` | yes | What you call this test. It is stored with every run |
| `tasks` | yes | A [folder of text files](task_folders.md), a `.jsonl` file or a folder of them |
| `gap` | yes | The smallest difference in solved tasks that matters to you: `0.1` is 10 percentage points. [Choose it before you see results](verdict.md#choose-the-gap-first) |
| `models` | yes | Two or more models, see below |
| `metrics` | no | How answers are scored. The first one that says solved or not solved decides, such as `checklist_solved` or `accuracy`. Without this field it is the checklist metrics if every task has a [checklist](checklists.md), and `accuracy` if none has |
| `judge` | for the checklist metrics | The model that marks the answers. It takes the options of the [checklist judge](checklists.md), such as `provider`, `model`, `endpoint`, `api_key_env`, `pass_mark` and `per_point` |
| `repetitions` | no | How often each task is asked (default 1). More tasks teach more than more repetitions |
| `temperature`, `max_tokens`, `seed` | no | The same for every model. Defaults: 0, 2048 and none |
| `system_prompt_file` | no | A text file with a system prompt for every model |
| `pricing_file` | no | [Your prices](performance_monitoring.md), with an entry for every model, and one for the judge if there is one |
| `max_cost` | no | The most that one run may cost, for all models and the judge together. It needs prices |
| `baseline` | for `suite check` | The `id` of the model you use now |

Each model has an `id` (your short name for it), a `provider` and a `model`. It can also have a
`model_version`, an `endpoint` and an `api_key_env`. A model of the provider `mock` can have a
`mock_error_rate` from 0 to 1, the share of answers it gets wrong, to try out a test for free.

- **Paths are read from the test file's folder**, wherever you start the command. They have to stay in that
  folder, also after links are followed. A path that leads out of it stops the command, which names the
  place. If you know it, add `--allow-outside`.
- **A key never goes in the file.** `api_key_env` holds the name of the environment variable that
  has the key.
- **`openai` without an `endpoint` is OpenAI itself**, for the models and for the judge.
  `openai_compatible` without one is a server on your computer.
- **Each service gets only its own key.** By itself, the key in `OPENAI_API_KEY` goes to OpenAI and
  to a server on this computer, and nowhere else. For any other address, name the variable in
  `api_key_env`. Without that, a model or judge there gets no key, and the plan says so. More under
  [providers](providers.md).
- **A field that isn't in the table is an error**, so a typing mistake can't change the test
  without a word.
- A setting that a provider would ignore, such as a system prompt for Ollama, is an error too.
  Otherwise the models would not take the same test.

The file is JSON. A `.yaml` file with the same fields works with
`pip install "openbench-ai[config]"`.

## Run it

```bash
openbench suite run support/support.json --dry-run
openbench suite run support/support.json
```

The dry run shows the number of requests and judge calls, the highest cost at your prices, which files are
sent, who gets them, and the variable of the key that goes along. If the judge's folder already has stored
replies, it says how many and where. It sends nothing. A real run shows the same plan first, and stops
before the first request if the cost could pass `max_cost`.

A real run asks "Go on? (y/n)" in two cases. `--yes` answers both.

- **Nobody knows the cost**, because a model or judge that isn't on your computer has no price. A script is
  never asked about this.
- **The file sends a key somewhere else**: it names an address that isn't the provider's own, and a variable
  whose key goes there. It asks whatever the prices say, because they come from the file too. A script stops
  here with exit code 2, unless it says `--yes`.

At the end, one line says what the run really cost at your prices, and how much of `max_cost` that
is. Marks that come from the judge's cache aren't in it, because nothing was paid for them.

If one model fails, the others still run. The command then names it and exits with code 1. You can
finish its run with `openbench runs resume RUN`.

### Stop it and go on later

Press Ctrl+C once. No more requests are sent, answers that are on their way are waited for, and
everything is stored:

```text
Stopped. What is stored: current (12 of 12 answered), candidate (7 of 12 answered, 0 marked).
To go on without paying for them again: openbench suite run support/support.json
```

The same command then asks only for what is missing. It says so first, with the time of the stopped
run. A run that reached `max_cost`, or whose judge or key failed, is finished the same way. A judge that
failed is asked again, and the models only for answers that they haven't given yet. For a
higher `max_cost`, change it in the file. What was used before still counts.

**If the time for a reply ran out,** raise `--timeout`, or `timeout_seconds` under `judge` in the file, and run the
same command. The run goes on with the new time. The same holds for the judge's `concurrency` and
`max_requests_per_minute`. None of these changes a mark, so the runs can still be compared.

- `--restart` asks everything again instead. **Use it in scheduled jobs that keep their
  `experiments/` folder.** A job then never goes on with the answers of an older one, and never waits
  for someone to say what happened to it.
- Press Ctrl+C twice to stop without waiting. The answers on their way are then lost, and you may
  still pay for them.

**If a run didn't say how it ended,** it may still be running in another window, or the computer went
off. Then `suite run` sends nothing, says so and ends with exit code 2, because going on with a run
that is still going would pay for the same answers twice. Once you know that it isn't running:

- `--go-on` finishes it. Models that were complete are kept. The one that was being asked starts again.
- `--restart` starts over.

**If the disk was full,** make room and run the same command. Answers that were stored without their scores are
scored, and aren't asked for again (v0.6.1).

### Every run is a new test

**A run that ended asks the models again next time.** A stored answer can't show that a model has changed. While you
are still writing your tasks, `--use-cache` takes the answers that an earlier run with
`--use-cache` stored. That works with one repetition only. The judge's marks are always taken from its own cache when it has marked the
very same answer before, so equal answers get equal marks. The plan says how many replies are stored, and the
report says how many were used. To have every answer marked again, name an empty folder in `cache_dir`.

| Exit code | Meaning |
| --- | --- |
| 0 | Every model answered every task |
| 1 | Some answers are missing |
| 2 | Something is wrong with the file, the tasks, a key or the limit, you said no, or the last run may still be going. No task was sent |
| 130 | You stopped it with Ctrl+C |

**When the judge couldn't mark some answers,** `suite run` prints the command that asks the judge only for
these, and still ends with 0. If the judge replied and would only repeat itself, it names another judge, for
which you run the test again, or your own marks instead. Whether they matter is for [`suite check`](#fail-when-a-model-got-worse) to
decide: it gives 2 if they could change the result.

## Read the report

```bash
openbench suite report support/support.json --output report.html
```

It is the report of [`openbench verdict`](verdict.md) for the models of the last run, with the gap
from the file. It can also be Markdown or JSON. The runs are looked up in `experiments/` in the
current folder, so start both commands in the same place or give both the same `--experiments-dir`.

`--output` replaces a page that this command made. Any other file is refused, unless you add
`--overwrite`. The test file, your prices and your tasks are never replaced.

To add [people's marks](checking_the_judge.md), take the run IDs from the report and use
`openbench verdict --review`.

## Fail when a model got worse

```bash
openbench suite run support/support.json
openbench suite check support/support.json
```

The check compares every other model of the last run with the `baseline`, and tells you in words
what it found. It calls no model.

| Exit code | Meaning |
| --- | --- |
| 0 | Every candidate is better than the baseline, or not worse by your gap or more |
| 1 | A candidate is worse |
| 2 | It can't be checked: a wrong file, no run that matches, missing answers, or missing marks that matter |
| 3 | Not settled yet: too few tasks to say either |

`--not-settled ok` turns 3 into 0, and `--not-settled fail` turns it into 1. Whatever is missing never
counts as ok, because it could be what a model gets wrong. So each of these gives 2:

- a model didn't answer every task in every repetition
- answers have no mark, for example because the judge failed, and these marks could change the
  result. The check counts every one of them against the candidate. If all candidates still pass, it
  gives 0, and a note says how many marks are missing. Otherwise it prints the command that asks the
  judge again, only for the missing marks, or says that another judge is needed
- the last `suite run` stopped before it stored anything. The check never falls back to an older run.
  A run that was refused before it started, for example because a price is missing, doesn't count
- the baseline solved no task, so that nothing could be worse

A candidate that is worse however the missing results come out gives 1.

**What "worse" rests on.** Two questions are asked about each candidate:

1. **Worse?** Look only at the tasks that exactly one of the two models solved. Did the baseline win
   more of them than luck would explain? A model that does equally well is called worse at most 5%
   of the time. Asked the other way round, it is called better at most 5% of the time too.
2. **Not worse by the gap or more?** Can a loss that large be ruled out? A model that really is worse
   by the gap passes at most 5% of the time.

A candidate passes on the second question, even if a smaller loss was found. The text then says that
it is behind. If it doesn't pass and
the first answer is yes, it is worse. If neither is answered, it isn't settled. Seeing no loss is
not enough to pass: with ten tasks, even a much worse model can look the same. With several
candidates, both questions are made stricter, so that these limits hold for all of them together.

**The check can be surer than the report.** The check asks one thing: is this candidate worse than the
baseline? The report asks which of the two is better, and it compares every model with every other. That
takes more. So the check can say that a candidate is worse, while the report on the same run says "Not
settled yet". Both are right. The check then says "On this one question", and adds that the report can be
less sure. The exit code is the same either way.

**How many tasks?** With 30 tasks and a gap of 10 percentage points, a single lost task already leaves the result
open, unless the candidate wins two others. This is how often the check gives the right answer:

| Tasks | Gap | They disagree on | An equal model passes | A model worse by the gap fails |
| --- | --- | --- | --- | --- |
| 40 | 20 percentage points | 20% of tasks | 82% | 92% |
| 60 | 10 percentage points | 10% | 67% | 73% |
| 100 | 10 percentage points | 10% | 89% | 98% |
| 100 | 10 percentage points | 20% | 69% | 68% |

In the other cases the result is mostly "not settled yet". With `--not-settled ok` those get through
too: with 30 tasks and a gap of 10 percentage points, a model that is worse by 10 percentage points gets through about 8
times in 10. Above 500 tasks, only a candidate that is
better than the baseline can pass, because the second question can't be answered there.

If you check at every push, each check is a new chance for luck. Up to one in 20 checks can fail
although nothing got worse. Run it again on more tasks before you act on it, not on the same ones.
Adding tasks until the result pleases you gives luck new chances too: see
[`openbench verdict`](verdict.md).

### In GitHub Actions

[`examples/github_actions/`](https://github.com/lakshaychhaba0001-sys/openbench-ai/tree/main/examples/github_actions)
has a workflow to copy. It runs a test, keeps the report and fails when the candidate is worse. It
needs no secret as it is, because it uses mock models. It needs v0.6.0 or newer: older versions have
no `openbench suite`.

## Compare with last month

The report compares the models with each other. It doesn't say when the model you use has changed
since the last time. For that, compare two runs of the same model:

```bash
openbench runs list --model MODEL-A
openbench verdict --runs OLD NEW --gap 0.1
```

1. `runs list` shows the date of each run. Take the ID of last month's run for `OLD`, and that of the
   newest one for `NEW`. For a test with repetitions, take the group IDs (`grp_...`, in the last column
   without the `#` and the number after it).
2. `verdict` says which of the two runs solved more of these tasks, or that it isn't settled. Use the
   gap from your test file. A test without checklists also needs its metric, such as `--metric accuracy`.

This is a fair comparison only if both runs had the same tasks, settings and judge. Then a real difference
means that the provider has changed something behind the same name. `runs show RUN` gives the time of a
run and how many answers its scores rest on.

## Which runs belong to the test

Each run stores a link to its test: the name, a **fingerprint** of the test and the time. The
report uses only runs whose fingerprint is that of the file and the tasks as they are now. Runs of
the same test from before a change are listed under "Warnings" and not compared.

| A change of this makes it a new test | A change of this doesn't |
| --- | --- |
| The content of a task, or adding or removing one | The gap and the baseline |
| The models: provider, name, version or endpoint | A model's `id`, and the order of the models |
| The metrics, the judge and its options | Prices and `max_cost` |
| Repetitions, temperature, reply length, seed, system prompt | `api_key_env`, and the judge's speed and cache settings |

If you rename a test, its earlier runs no longer belong to it.

A provider can change a hosted model without changing its name. The fingerprint can't show that.
It is a reason to run the test again.

**Running the same tasks again is not more evidence.** The report looks at the last run only, and says how
often the same test was run before. If you
repeat a run until the result pleases you, luck decides. To settle an open result, add tasks, as
many as the report suggests, and run it once.

## Use it from Python

```python
from openbench.experiments import ExperimentManager
from openbench.suite import open_suite, plan_suite, run_suite, suite_report

test = open_suite("support/support.json")
plan = plan_suite(test)
print("\n".join(plan.lines()))

manager = ExperimentManager()
run_suite(test, plan, manager)
print(" ".join(suite_report(test, manager)["sentences"]))
```

`suite_runs(test, manager)` gives the run ID of each model in the last run (`arms`), the models that
have none (`missing`) and the runs that don't match (`not_matching`). The JSON report has the same
in its `suite` block. `suite_check(test, manager)` gives the result of the check as data.

`stopped = stopped_suite(test, manager)` is the last run if it was stopped, or `None`. Give it to
both `plan_suite(test, stopped=stopped)` and `run_suite(..., stopped=stopped)` to finish it. It raises
`SuiteStillOpenError` if the last run may still be going; `go_on=True` says that it isn't. In
Python, Ctrl+C raises `KeyboardInterrupt` as usual, unless the run is inside
`with openbench.interrupt.finish_on_ctrl_c():`.
