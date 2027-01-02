# Paired model comparison

For a step-by-step walkthrough, see [Reading a comparison report](reading_a_report.md).

`openbench analyze` runs a [paired comparison](glossary.md#paired-comparison) on stored results. It never constructs or calls a model provider.

```bash
# Stored runs or repeat groups (experiments directory)
openbench analyze --runs grp_<a> run_<b> --baseline run_<b> --format markdown --output cmp.md

# Evaluation JSON files written by `openbench evaluate`
openbench analyze --results results/model_a.json results/model_b.json --equivalence-margin 0.05
```

Python:

```python
from openbench import ComparisonArm, ComparisonPolicy, ExperimentManager, PairedComparisonEngine

manager = ExperimentManager("experiments")
arms = [ComparisonArm.from_experiments(manager, "grp_..."), ComparisonArm.from_experiments(manager, "run_...")]
result = PairedComparisonEngine().compare(arms, ["exact_match", "accuracy"], ComparisonPolicy(analysis_seed=0))
```

## Comparing two prompts or settings of one model (v0.6.0)

Give each run a short name for its settings with `--variant`, and compare the runs as usual:

```bash
openbench run --dataset questions.jsonl --provider ollama --model llama3.2 --variant temp-0
openbench run --dataset questions.jsonl --provider ollama --model llama3.2 --temperature 0.7 --variant temp-0.7
openbench analyze --runs run_<a> run_<b> --format markdown
```

`analyze` and `rank` then call the runs `llama3.2 [temp-0]` and `llama3.2 [temp-0.7]`. You can pass
these names to `--baseline`, in quotes. `runs show`, `runs list --wide` and `runs compare` show the
name too. In the JSON of `runs compare`, `model_name` holds the full label and `variant` only the name.

A name has 1 to 40 letters, digits, `.`, `_` or `-`. It is only a label: it isn't sent to the model,
and all repetitions of a run share it. Runs without a name are shown as before.

When runs share a model, the report says at the top which of these stored settings differ: system
prompt, temperature, max tokens, top-p and reasoning effort. For a system prompt it only says that it differs and never
prints the text. This list is `settings_differences` in the JSON output.

## Alignment and missing data

- Items are aligned on **stable record IDs** after sorting. File order and response order never change a result. The same holds for arm order: without `--baseline`, pairs are formed in sorted arm-ID order.
- An arm's value for an item is the mean of its valid repetitions. A single run has one repetition; a [repeat group](glossary.md#repeat-group) has multiple runs.
- **Missing-data policy** (`--missing-policy`, recorded in the output):
  - `complete_case` (default): only items that both arms have an answer with a score for are used. Missing outputs are **never counted as wrong answers**.
  - `missing_as_failure`: missing outputs score 0.0, as headline scores do.
- **Refused, empty and broken answers** count as not solved with either policy (v0.6.1): they score 0, and the report says [how many there were and why](providers.md#answers-that-are-refused-or-empty). Only a metric without a fixed worst score leaves them out.
- Exclusions are counted per arm and reason: missing, invalid, metric unavailable, not in all arms, or filtered out by `--ids-file`.

### When missing results could change the result

Leaving items out is fair when results are missing by chance. If a judge can't mark just the answers that one
model got wrong, the wrong model can come out ahead. So since v0.6.0, `analyze` and `rank` test a difference
once more with every missing result counted against the model that is ahead. If it doesn't hold, they say so
next to the result, in the terminal and in `warnings` in the JSON, with the code
`missing_results_could_change_this`:

> 20 of 60 items are left out, because model-b has no result for them. If those are the ones it got wrong,
> the result can turn around. `openbench verdict` takes that into account.

No score, interval or p-value changes. An empty or broken reply isn't missing: it counts as 0. To get missing
marks, see [verdict.md](verdict.md#when-marks-are-missing).

When several metrics lack the same results, as both scores of a checklist do, the terminal has one line for all
of them. A report explains it at the first one. The JSON has the warning with each result.

`runs compare` tests nothing. It counts a missing answer as 0, and a score covers only the answers that have
a mark. It now says both for each model, and shows the number in the column **Without a result**.

### Runs that weren't marked in the same way

A score can also change because the metric or the tasks did. `analyze`, `rank` and `verdict` refuse such runs.
`runs compare`, `compare` and `history compare` still show them side by side. Since v0.6.0 they say so at the
top, with a sentence that begins with "Not a fair comparison":

> Not a fair comparison: exact_match was marked by different versions of the metric (version 0.1.0 for model-a;
> version 0.2.0 for model-b). A difference can come from the marking and not from the model.

It also comes when a metric had other settings, such as another judge model, when answers were cleaned up in
another way before marking, when tasks were changed in between, or when the runs had other tasks. A judge's
prices, waiting time and key don't count, and neither does the order of the tasks. No score changes.

Where the results don't say enough, for example because an older entry of the history doesn't hold the versions
of the metrics, the sentence begins with "This may not be a fair comparison".

In the JSON, the sentences are the first ones in `warnings`. The CSV has them in a last column,
`comparison_notes`. Without such a difference, the output is as before.

## Methods

By default, the independent unit is a paired item.

| [Metric kind](glossary.md#score-kind-score_kind) | [Confidence interval](glossary.md#confidence-interval) | Test of no difference | Effect sizes |
| --- | --- | --- | --- |
| `binary`, one repetition per arm | Paired percentile bootstrap | Exact [McNemar test](glossary.md#mcnemar-test) | [Discordant counts](glossary.md#discordance), risk difference, wins/losses/ties |
| Continuous, or binary with repetitions | Paired percentile bootstrap | Paired [sign-flip permutation test](glossary.md#sign-flip-permutation-test) (exact enumeration up to 20 non-zero differences, otherwise Monte Carlo) | Mean difference, d_z (descriptive), probability of superiority |
| `unknown` (custom metrics) | Paired percentile bootstrap | None (the reason is recorded) | Mean difference |

Every test of no difference across all pairs and metrics forms one family. Raw and adjusted p-values are reported; `--correction` selects [Holm correction](glossary.md#holm-correction) (default), [Benjamini–Hochberg](glossary.md#familywise-error-rate-and-benjaminihochberg-fdr) (BH, controls the false discovery rate, flagged) or none (flagged). Without `--metrics`, every shared metric is tested, so the report says how many were (v0.6.0). A result can be clear with one metric and not with two. Category and difficulty breakdowns are [descriptive only](glossary.md#descriptive-only) unless `--stratum-tests` adds them to the family.

### What `descriptive_only` means on breakdowns

Each category and difficulty breakdown entry carries `"descriptive_only": true` unless `--stratum-tests` is used. That means no multiplicity-adjusted hypothesis test was run for that stratum — it does **not** mean there is no interval: the entry still includes a bootstrap confidence interval. Use `--stratum-tests` to add the breakdowns to the test family (with multiplicity adjustment) instead of leaving them descriptive-only.

With `--stratum-tests`, the default item-wise analysis reports a stratum with one paired
item as `"descriptive_only": true`. With `--cluster-by`, breakdowns are descriptive.
A stratum needs at least two clusters for a confidence interval.

The **failure-rate comparison** tests paired failure indicators (missing or invalid) per arm pair. It forms its own Holm family.

**Practical importance** (`--min-practical-difference`) classifies the CI against a threshold. It is descriptive and never an equivalence claim.

**Equivalence** requires a pre-specified [equivalence margin](glossary.md#equivalence-margin) (`--equivalence-margin`) and runs a [TOST](glossary.md#tost-two-one-sided-tests):

- **Binary metrics with one repetition** use the exact unconditional score test, and are decided by the Holm-adjusted p_TOST within a separate equivalence family.
- **Continuous metrics** are not used for equivalence decisions by default. Values are reported as descriptive only, with the reason `method_not_validated`. An opt-in bounded test is described [below](#equivalence-for-continuous-metrics-v050).
- **Intervals** are labelled as not adjusted for multiple comparisons.

Wording rules: a non-significant difference is reported as "No statistically significant difference was detected (adjusted p = ...). The CI [L, U] is compatible with differences in this range." It is never reported as "equivalent" or "the same".

See [statistical_methodology.md](statistical_methodology.md) for assumptions and exact or approximate status.

### Questions that share a passage, conversation or source

When several questions depend on the same passage, one model's advantage on that passage
can affect all of its answers. Give each dataset record a field such as
`"metadata": {"cluster_id": "passage-17"}`, using the same ID for questions from that passage.
Pass the dotted field name when comparing two or more arms.

```bash
openbench analyze --results results/model_a.json results/model_b.json \
  --metrics exact_match --cluster-by metadata.cluster_id --format markdown
```

Each question still counts once toward the mean difference, even when passages have
different numbers of questions. The confidence interval resamples whole passages.
The difference test for binary and continuous scores is `cluster_sign_flip`: swapping
models swaps all answers from a passage together. Each comparison reports the item count,
cluster count and number of items without a cluster ID. Fewer than 20 clusters trigger a
warning. With fewer than two, the report gives the available descriptive scores and leaves
the interval and p-value unavailable.

`evaluate` and `run` automatically save `metadata.cluster_id` when present. For a custom
path such as `metadata.passage_info.passage`, add `--save-item-metadata` when creating the results.
This saves the record's metadata after redaction. The cluster ID belongs to the item.
Its ID must be the same nonempty string or integer across arms and repetitions. A label
present in one source and missing in another counts as a conflict. Conflicting IDs,
invalid types and redacted values produce an error naming the item and field.

When every source lacks an item's ID (field absent, null or blank), the item gets its own
one-item cluster. The report warns whenever this happens and gives the number of affected
items in `missing_cluster_id_count`. If every item lacks an ID, the report explicitly
identifies the grouping as equivalent to an item-wise analysis.

To recover the intended groups for older evaluation files, score the saved responses again
against the labeled dataset. For example, the following regenerates one input offline. Repeat
with the second model's response file and output path.

```bash
openbench evaluate --dataset questions.jsonl --responses responses_a.json \
  --metrics exact_match --output results/model_a.json
```

Grouping applies to paired comparisons, including comparisons of repeat groups.
For a standalone variability report, analyze one repeat group separately.
`--cluster-by` cannot be combined with `--stratified-bootstrap`, `--stratum-tests` or
`--equivalence-margin`.

### Equivalence for continuous metrics (v0.5.0)

By default, equivalence for continuous metrics is reported for description only, as in
v0.4.0. `--continuous-equivalence empirical_bernstein` switches to a bounded test whose error
rate is guaranteed for any distribution of per-item differences. It can establish equivalence,
but it needs many items (typically several hundred) and a margin that is not tiny:

```bash
openbench analyze --runs run_<a> run_<b> --metrics f1 --equivalence-margin 0.05 \
  --continuous-equivalence empirical_bernstein
```

See [statistical_methodology.md](statistical_methodology.md), section 22.

## Ranking more than two models

`openbench rank` ranks several runs at once, with [rank intervals](glossary.md#rank-interval). See
[ranking_and_planning.md](ranking_and_planning.md).

## Compatibility checks

| Condition | Result |
| --- | --- |
| Analysed records differ in content (per-record hashes from v0.4.0 runs; otherwise the whole-dataset checksum) | **Hard incompatibility** |
| A metric's version differs, its options differ, or normalization differs | **Hard incompatibility** |
| A metric is missing from an arm, or a repeat group's members disagree internally | **Hard incompatibility** |
| Dataset version label differs but content is verified identical | Warning |
| Record ID sets differ | Warning (the intersection is used) |
| Generation configuration differs | Warning listing every differing key (values redacted) |
| Mock provider, incomplete runs or groups, different repetition counts | Warning |
| Provider differs, or same model identity | Info |

With any hard incompatibility, `analyze` exits 1 and lists every incompatibility. `--exploratory --exploratory-reason "<why>"` produces a **descriptive-only** report instead. It carries an `EXPLORATORY` banner, includes the stated reason, sets every inferential field to null with `exploratory_incompatible_inputs`, and exits 0. There is no flag that silently allows incompatible inputs.

Evaluation files do not carry per-record hashes. Two evaluation files of the same dataset filtered to different IDs therefore have different dataset checksums and are treated as hard-incompatible. Comparing v0.4.0 runs avoids this.

## Output

Without an explicit `--format`, `analyze` uses the extension of `--output` and defaults to JSON for stdout or unrecognized extensions.

The JSON output contains:

- arms;
- per-pair compatibility;
- per pair and metric: n, exclusions, arm means and arm CIs, the difference and its CI, the test and its validity labels, raw and adjusted p, effect sizes, wins/losses/ties with IDs, disagreements sorted by size, coverage, breakdowns, and practical and equivalence results;
- failure-rate comparisons;
- the multiplicity families;
- limitations and provenance.

Markdown, CSV and HTML are rendered from the same payload. Item-wise comparisons
include a variability report for each arm that is a repeat group.
