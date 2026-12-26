# Ranking several models and planning sample sizes

Two commands answer the questions that come before and after a comparison:

- **`openbench rank`**: which of these models should we ship, and how sure are we of the order?
- **`openbench plan`**: how many questions do we need before a difference means anything?

Neither command calls a model. Both work on stored runs, [repeat groups](glossary.md#repeat-group) or evaluation files.

With `plan --pilot-runs`, the report estimates the cost of running the planned items on both models when both pilots have costs in the same currency. Estimates use pilot token counts and user-supplied prices and may vary between runs; otherwise the report explains why the cost is unknown.

## `openbench rank`

```bash
openbench rank --runs run_<a> run_<b> grp_<c> run_<d> --metric exact_match --format markdown
openbench rank --results a.json b.json c.json --metric f1 --output ranking.json --format json
openbench rank --results baseline.json a.json b.json --metric exact_match --baseline baseline --output ranking.csv
```

Without `--format`, the format follows the `--output` extension: `.html`/`.htm` gives HTML, `.json` gives JSON, `.csv` gives CSV, and anything else (or printing to the terminal) gives Markdown. An explicit `--format` always wins.

Output, one row per model:

| Column | Meaning |
| --- | --- |
| Rank | Rank of the observed mean (1 = best). Equal means share the average rank. |
| [Rank interval](glossary.md#rank-interval) | The ranks the data support. `1-1` means clearly first; `1-3` means it could be anywhere from first to third. All intervals hold together with about 95% confidence. |
| Mean, 95% CI | The model's score with a percentile bootstrap [confidence interval](glossary.md#confidence-interval) over items. |
| Not told apart from the top | `yes`: not significantly different from the best observed model. That doesn't show that the two are equally good. `top` is that model itself. JSON and CSV keep the names they have had since v0.5.0, `tied_with_top` and `Tied with top`. |
| p(best), bootstrap | Share of resampled item sets in which the model scored highest. It describes how stable the top spot is, not the probability that the model is truly best. |

The report also lists every pairwise test with its [Holm-adjusted](glossary.md#holm-correction) p-value.

How it works: every pair of models is compared with the [paired test](glossary.md#paired-comparison) `openbench analyze`
would use, and all pairs are corrected together with Holm's method. A model's best possible
rank is 1 plus the number of models significantly better than it; its worst is the number of
models minus the number significantly worse. See [statistical_methodology.md](statistical_methodology.md), section 18.

### Comparing against a baseline

Add `--baseline` to compare every other model with one reference model:

```bash
openbench rank --results baseline.json a.json b.json --metric exact_match --baseline baseline
```

`--baseline` accepts an arm ID or a model label. The command keeps the all-pairs ranking
above and adds a **Comparisons against baseline** table with one row per challenger:

| Column | Meaning |
| --- | --- |
| Difference (challenger - baseline) | Signed mean difference over the shared items, in metric units. |
| 95% CI (unadjusted) | Percentile bootstrap interval for that single difference. It is not corrected for the number of challengers, so it is not a simultaneous interval. |
| p | The paired test's unadjusted p-value. |
| Adjusted p (Holm) | [Holm-adjusted](glossary.md#holm-correction) p-value across the k - 1 challenger comparisons. With one challenger this equals the unadjusted p-value. |
| Verdict | `better`, `worse` or `not distinguishable`. It comes from the sign of the difference and the Holm-adjusted p-value, not from whether the CI crosses zero. For a lower-is-better metric the sign is reversed. |

The baseline table uses the same shared item set as the all-pairs ranking: only items scored
by every model, baseline included. The baseline family is separate from the all-pairs family
used for the rank intervals; each controls its own familywise error rate at alpha. An unknown
baseline exits with status 2 and lists the available arms. JSON and CSV add fields or columns
without changing the existing ones.

Rules that also apply to `analyze`:
- Items are aligned by record ID; only items scored by every model are used.
- Inputs that fail hard compatibility checks (different record content, metric version or
  normalization) are refused. `--exploratory` ranks them anyway, labelled [descriptive only](glossary.md#descriptive-only).
- With few items, intervals are wide and several models can't be told apart from the top. To show that two models are equally good, use `openbench verdict` with a gap, or `analyze --equivalence-margin`.
- If one model lacks results, the item is left out for all of them. When the missing ones could change which of two models is ahead, a [warning](model_comparison.md#when-missing-results-could-change-the-result) names the pair (v0.6.0).

## `openbench plan`

```bash
# How many items to detect a 5-point accuracy gain over a 70% baseline?
openbench plan --baseline-accuracy 0.7 --difference 0.05

# If the two models disagree on about 20% of items:
openbench plan --discordance 0.2 --difference 0.1 --power 0.9

# Estimate the inputs from two pilot runs you already have:
openbench plan --pilot-runs run_<a> run_<b> --metric exact_match --difference 0.05

# Reverse: what can 200 items detect?
openbench plan --items 200 --baseline-accuracy 0.7

# What accuracy difference can 300 items detect if the models disagree on 20% of items?
openbench plan --items 300 --discordance 0.2

# Continuous metrics: give (or estimate) the SD of per-item differences
openbench plan --continuous --sd-difference 0.3 --difference 0.05
```

What matters for binary metrics is not only the size of the difference but **how often the
two models disagree**. Two models at 70% and 75% that disagree on 10% of items need far fewer
questions than two that disagree on 40%. If you do not know the [discordance rate](glossary.md#discordance), the planner
assumes the models' errors are independent. That usually overstates disagreement, so the
answer is cautious. Pilot runs give a better estimate.

With `--items`, you can also supply two binary pilot runs with `--pilot-runs`. The planner
estimates the disagreement rate from items scored in both runs, counting those where exactly
one model was correct. The report states how the rate was obtained. The largest possible
accuracy difference equals the disagreement rate. If even that difference cannot reach the
target power at the given item count, the command reports an error.

Do not give `--discordance` together with `--pilot-runs`. The command refuses the pair
(exit 2) instead of silently replacing the rate you typed with the pilot estimate.

A pilot can be a single `run_...` or a repeat group `grp_...`. For a repeat group, OpenBench
takes the mean score for each item across its repetitions and reports the repetition counts.
It plans from the standard deviation of the paired per-item differences, rather than counting
only 0-versus-1 disagreements. The report and JSON identify this as `paired_difference_sd`
and state the assumption that the full evaluation will use the same repetition counts as the
pilots. Two single-run pilots keep the original binary planning output.

[Power](glossary.md#power-and-minimum-detectable-difference) for binary metrics is computed exactly for the [McNemar test](glossary.md#mcnemar-test) that `analyze` uses (normal
approximation above 3,000 items). See [statistical_methodology.md](statistical_methodology.md), section 19.

Sample-size plans also support `--format html --output plan.html` for a self-contained, shareable report with the same inputs, results, and caveats.
