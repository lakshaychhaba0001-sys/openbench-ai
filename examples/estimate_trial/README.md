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

- Every answer is saved as it arrives. If the run stops, the same command carries on and doesn't pay for a saved answer again.
- Pick a judge that isn't one of the two models.
- Leave `--concurrency` at 1 if you can, because time is part of the test.
- Set `--max-tokens` high enough for models that think before they answer. Answers that are cut off spoil the test, and the report warns about them.

## Add a report

Put another file in `briefs/` with the same fields. The script reads every `.json` file there, and refuses fewer than 12. Decide on the number before the first real run, not after it.

| Field | Meaning |
| --- | --- |
| `facts` | Everything the writer may use. A sum in a checklist must follow from these. |
| `words` | The length asked for. This is the size that the estimate uses. |
| `kind` | `typical` or `hard`. A report needs at least one of each. |
| `checklist` | As in [docs/checklists.md](../../docs/checklists.md). |
