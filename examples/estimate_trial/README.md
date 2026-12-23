# The big-task trial

`openbench.estimate` claims that a few tested parts can tell you what a whole job would cost, how long it would take and how good it would be. This folder holds the material that puts it to the test. The rules and the limits are in [docs/estimating_a_big_task.md](../../docs/estimating_a_big_task.md). **It is an experiment, and no real run has been done yet.**

`briefs/` has 12 invented reports. Every shop, school and ferry in them is made up. Each brief has the facts, 10 sections with a length and a kind (`typical` or `hard`), and a checklist for each section. A hard section needs a sum with several steps, or weighs things against each other. Models see the facts and the task of the section, never the checklist.

## Try it without a model

```bash
python scripts/estimate_trial.py --invented pass --output trial_pass
python scripts/estimate_trial.py --invented fail --output trial_fail
```

The answers, tokens and times are invented, so this shows only that the script works.

## Before a real run

```bash
python scripts/estimate_trial.py --dry-run
```

This shows the requests and tokens. With both models, the judge and a price file, it also shows the cost. A real run needs all of these and `--max-cost`. `python scripts/estimate_trial.py --help` lists the options.

- Every answer is saved as it arrives. If the run stops, the same command carries on and doesn't ask for a saved answer again.
- Pick two models with prices that aren't far apart. If one always costs twice as much, poor estimates can tell which is dearer too. `--dry-run` shows what each is expected to cost.
- Pick two models whose quality differs clearly. If their marks are close in most reports, the marks line ends in "can't tell".
- Pick a judge that isn't one of the two models.
- Leave `--concurrency` at 1 if you can, because time is part of the test.
- Set `--max-tokens` high enough for models that think before they answer. Answers that are cut off spoil the test, and the report warns about them.

### What `--max-cost` can't promise

The script works out the most the trial can cost, and doesn't start when that is above `--max-cost`. It looks again before the second model and before the judge, and counts every failed request of the two models at the most it can cost. It also stops when an answer has more tokens than `--max-tokens`. Your bill can still be higher:

- The cost comes from the prices you give and the tokens that the provider reports. A provider may bill something that it doesn't report, such as an answer that came after the timeout.
- Prompts are counted from their words before the run, so their real number of tokens can be a little higher.
- Requests to the judge that fail and are tried again aren't counted.

If the money matters, set a spending limit at the provider too.

## Read the result

The report also shows how much the sections vary in tokens and time for each word asked. Two sections can only stand for the rest if the others are like them. That number isn't a line of the test, but it explains why a line failed.

## Add a report

Give the sections clearly different lengths. If they are all alike, a plain guess is nearly as good as an estimate.

Put another file in `briefs/` with the same fields. The script reads every `.json` file there, and refuses fewer than 12. Decide on the number before the first real run, not after it.

| Field | Meaning |
| --- | --- |
| `facts` | Everything the writer may use. A sum in a checklist must follow from these. |
| `words` | The length asked for. This is the size that the estimate uses. |
| `kind` | `typical` or `hard`. A report needs at least one of each. |
| `checklist` | As in [docs/checklists.md](../../docs/checklists.md). |
