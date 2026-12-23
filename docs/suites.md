# Tests you can repeat: the suite file

A **suite** is one test kept in a file: which tasks, which models, how the answers are marked and
which gap matters to you. Run the file today and again next month, and it is the same test both
times.

`openbench suite run` asks every model all of the tasks and says which one did better.
`openbench suite report` writes the full report on the last run. It calls no model.

To compare models just once, [`openbench pick`](pick.md) does the same without a file.

## Write the file

`openbench init` writes a suite file and three example tasks that run right away. Change them, or write your own.

Put the suite file next to your tasks:

```text
support/
  support.json          the suite file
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
| `gap` | yes | The smallest difference in solved tasks that matters to you: `0.1` is 10 points. [Choose it before you see results](verdict.md#choose-the-gap-first) |
| `models` | yes | Two or more models, see below |
| `metrics` | no | How answers are scored. The first one that says solved or not solved decides, such as `checklist_solved` or `accuracy`. Without this field it is the checklist metrics if every task has a [checklist](checklists.md), and `accuracy` if none has |
| `judge` | for the checklist metrics | The model that marks the answers. It takes the options of the [checklist judge](checklists.md), such as `provider`, `model`, `endpoint`, `api_key_env`, `pass_mark` and `per_point` |
| `repetitions` | no | How often each task is asked (default 1). More tasks teach more than more repetitions |
| `temperature`, `max_tokens`, `seed` | no | The same for every model. Defaults: 0, 256 and none |
| `system_prompt_file` | no | A text file with a system prompt for every model |
| `pricing_file` | no | [Your prices](performance_monitoring.md), with an entry for every model, and one for the judge if there is one |
| `max_cost` | no | The most that one run may cost, for all models and the judge together. It needs prices |
| `baseline` | no | The `id` of the model you use now |

Each model has an `id` (your short name for it), a `provider` and a `model`. It can also have a
`model_version`, an `endpoint` and an `api_key_env`.

- **Paths are read from the suite file's folder**, wherever you start the command.
- **A key never goes in the file.** `api_key_env` holds the name of the environment variable that
  has the key.
- **A field that isn't in the table is an error**, so a typing mistake can't change the test
  without a word.
- A setting that a provider would ignore, such as a system prompt for Ollama, is an error too.
  Otherwise the models would not take the same test.

The file is JSON. A `.yaml` file with the same fields works with
`pip install 'openbench-ai[config]'`.

## Run it

```bash
openbench suite run support/support.json --dry-run
openbench suite run support/support.json
```

The dry run shows the number of requests and judge calls, the highest cost at your prices, and who
gets your tasks. It sends nothing. A real run shows the same plan first, and stops before the first
request if the cost could pass `max_cost`.

If one model fails, the others still run. The command then names it and exits with code 1. You can
finish its run with `openbench runs resume RUN`.

**Every run asks the models again.** A stored answer can't show that a model has changed. While you
are still writing your tasks, `--use-cache` takes the answers that an earlier run with
`--use-cache` stored. That works with one repetition only. The judge's marks are always taken from its own cache when it has marked the
very same answer before, so equal answers get equal marks.

| Exit code | Meaning |
| --- | --- |
| 0 | Every model answered every task |
| 1 | Some answers are missing |
| 2 | Something is wrong with the file, the tasks or the limit. Nothing was sent |

## Read the report

```bash
openbench suite report support/support.json --output report.html
```

It is the report of [`openbench verdict`](verdict.md) for the models of the last run, with the gap
from the file. It can also be Markdown or JSON. The runs are looked up in `experiments/` in the
current folder, so start both commands in the same place or give both the same `--experiments-dir`.

To add [people's marks](checking_the_judge.md), take the run IDs from the report and use
`openbench verdict --review`.

## Which runs belong to the suite

Each run stores a link to its suite: the name, a **fingerprint** of the test and the time. The
report uses only runs whose fingerprint is that of the file and the tasks as they are now. Runs of
the same suite from before a change are listed under "Warnings" and not compared.

| A change of this makes it a new test | A change of this doesn't |
| --- | --- |
| The content of a task, or adding or removing one | The gap and the baseline |
| The models: provider, name, version or endpoint | A model's `id`, and the order of the models |
| The metrics, the judge and its options | Prices and `max_cost` |
| Repetitions, temperature, reply length, seed, system prompt | `api_key_env`, and the judge's speed and cache settings |

If you rename a suite, its earlier runs no longer belong to it.

A provider can change a hosted model without changing its name. The fingerprint can't show that.
It is a reason to run the suite again.

**Running the same tasks again is not more evidence.** The report looks at the last run only. If you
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
in its `suite` block.
