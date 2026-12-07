# Compare models on grouped questions with `--cluster-by`

This walkthrough needs `analyze --cluster-by`, which is on the `main` branch and
will be part of the next release. It is not in 0.5.1, so install from a clone of
the repository ([Installation](installation.md)). Everything runs offline with
no GPU or network access. It uses
`examples/clustered_sample.jsonl`, which contains 32 reasoning
questions organized into 8 passages of 4 related questions each, tagged with
`"metadata": {"cluster_id": "passage_01"}` through `"passage_08"`.

When several questions share a passage, a model that misunderstands one
passage tends to miss every question built on it. Treating those 32 questions
as 32 independent items understates uncertainty. Passing
`--cluster-by metadata.cluster_id` accounts for the passage grouping.

## Run two offline arms on the grouped dataset

First, check that `examples/clustered_sample.jsonl` is valid:

```bash
openbench validate-dataset examples/clustered_sample.jsonl
```

The built-in `--provider mock` adapter returns the reference answer for every
item, so two plain mock runs tie at 100% exact match. To produce a realistic
passage-level disagreement offline, create two synthetic response files where
`model-a` misses all four questions in three passages (`passage_01` through
`passage_03`, 20/32 correct) and `model-b` misses all four questions in one
passage (`passage_08`, 28/32 correct), then score both with
`openbench evaluate`:

```bash
python - <<'PY'
import json
from pathlib import Path

records = [
    json.loads(line)
    for line in Path("examples/clustered_sample.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]

def write_responses(path: str, model_name: str, missed_clusters: set[str]) -> None:
    payload = {
        "model_name": model_name,
        "model_version": "1.0",
        "responses": [
            {
                "id": rec["id"],
                "response": "wrong" if rec["metadata"]["cluster_id"] in missed_clusters else rec["expected_answer"],
            }
            for rec in records
        ],
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

write_responses("responses_a.json", "model-a", {"passage_01", "passage_02", "passage_03"})
write_responses("responses_b.json", "model-b", {"passage_08"})
PY

openbench evaluate --dataset examples/clustered_sample.jsonl --responses responses_a.json --metrics exact_match --output results_a.json
openbench evaluate --dataset examples/clustered_sample.jsonl --responses responses_b.json --metrics exact_match --output results_b.json
```

When you run real providers with `openbench run`, `metadata.cluster_id` is
saved automatically on each item, so you can pass `--runs` directly to
`openbench analyze` without an intermediate `evaluate` step.

## Compare without `--cluster-by`

Run a standard paired comparison first:

```bash
openbench analyze --results results_a.json results_b.json \
  --baseline model-a --metrics exact_match --seed 42 --format markdown
```

Observed results section (shortened):

```text
| Metric | Pair | n | Excluded | Baseline mean | Challenger mean | Difference | 95% CI (not multiplicity-adjusted) | Test | p | Adjusted p |
|---|---|---|---|---|---|---|---|---|---|---|
| exact_match | results_a -> results_b | 32 | 0 | 0.6250 | 0.8750 | 0.2500 | [0.0312, 0.4688] | mcnemar_exact | 0.07681 | 0.07681 |

- No statistically significant difference was detected (adjusted p = 0.0768). The 95% CI [0.0312, 0.4688] is compatible with differences in this range.
- Discordant pairs: challenger-only correct 12, baseline-only correct 4; risk difference 0.2500
```

Without grouping, the report counts 12 challenger-only wins and 4
baseline-only wins as 16 independent discordant items. The 95% confidence
interval `[0.0312, 0.4688]` lies entirely above zero and the exact McNemar
p-value is `0.07681`.
The two can disagree near the boundary because they are different methods: the
interval is a percentile bootstrap, while the test is exact. The report's verdict
follows the test, so it says no significant difference was detected.

## Compare with `--cluster-by metadata.cluster_id`

Now run the same comparison with `--cluster-by metadata.cluster_id`:

```bash
openbench analyze --results results_a.json results_b.json \
  --baseline model-a --metrics exact_match --cluster-by metadata.cluster_id \
  --seed 42 --format markdown
```

Observed results section (shortened):

```text
| Metric | Pair | n | Excluded | Baseline mean | Challenger mean | Difference | 95% CI (not multiplicity-adjusted) | Test | p | Adjusted p |
|---|---|---|---|---|---|---|---|---|---|---|
| exact_match | results_a -> results_b | 32 | 0 | 0.6250 | 0.8750 | 0.2500 | [-0.2500, 0.6250] | cluster_sign_flip | 0.625 | 0.625 |

- No statistically significant difference was detected (adjusted p = 0.6250). The 95% CI [-0.2500, 0.6250] is compatible with differences in this range.
- Clusters: 8 by `metadata.cluster_id` (32 paired items). Missing cluster IDs: 0. CI method: cluster_percentile_bootstrap.
- Warning `few_clusters`: Only 8 independent clusters; inference can be unstable with fewer than 20.
```

## Why the interval is wider and the p-value is larger

The mean difference is still `0.2500` because every question keeps equal
weight. What changes is the effective number of independent units:

- Without `--cluster-by`, the analysis treats the 16 discordant answers as 16
  separate pieces of evidence.
- With `--cluster-by metadata.cluster_id`, those 16 discordant answers come
  from only 4 passages (3 passages where `model-b` won all four questions,
  and 1 passage where `model-a` won all four). Resampling whole passages in
  the bootstrap produces a much wider 95% confidence interval
  (`[-0.2500, 0.6250]` instead of `[0.0312, 0.4688]`), and flipping the sign
  of whole passages in `cluster_sign_flip` gives `p = 0.625` instead of
  `0.07681`.

## Understanding the fewer-than-20-clusters warning

The clustered report prints:

```text
Warning `few_clusters`: Only 8 independent clusters; inference can be unstable with fewer than 20.
```

Cluster-level bootstrap intervals and sign-flip tests rely on having enough
independent groups. With only 8 passages, a single passage shifts the
estimate by `1/8 = 0.125`, so the interval is coarse and the test has very
low power. Treat results with fewer than 20 clusters as preliminary and add
more distinct passages rather than adding more questions to the same passages.

For full details on how grouping, missing cluster IDs, and custom metadata
paths work, see
[Questions that share a passage, conversation or source](model_comparison.md#questions-that-share-a-passage-conversation-or-source)
and the [glossary](glossary.md#estimand-unit-of-analysis).

## Switch to real models

To run this comparison with local or hosted models instead of offline
response files, follow
[Switch to real models](cookbook_finetune.md#switch-to-real-models) and pass
`--dataset examples/clustered_sample.jsonl` (or your own grouped
JSONL dataset), then analyze the resulting run IDs with
`openbench analyze --runs <run_a> <run_b> --cluster-by metadata.cluster_id`.
