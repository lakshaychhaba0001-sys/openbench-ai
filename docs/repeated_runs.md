# Repeated-run benchmarking

A single run measures one sample of a model's behaviour. Sampling settings, provider-side nondeterminism and transient failures can change results from run to run. OpenBench lets you repeat an experiment, keeps every repetition inspectable, and reports run-to-run variability separately from item-to-item variation.

## Running repetitions

```bash
openbench run --dataset datasets/reasoning/sample.jsonl --provider ollama --model llama3.2 \
  --repetitions 5 --seed 100 --experiment-id reasoning-temp07
```

- `--repetitions 1` (the default) is a **single run** with no group. `--repetitions N` with N ≥ 2 creates a **repeat group** `grp_<12 hex>` with N runs. The flag overrides `options.repeat_count` in a YAML profile.
- `--seed S` is the generation base seed; repetition *i* uses seed `S + i`. Without `--seed`, the profile's `generation.seed` is used as the base, if one is set.
- `--experiment-id` and `--parent-experiment-id` are optional labels recorded in lineage.
- The legacy `repeated_runs_analysis.json` (v0.3.1 format) is still written into the last run directory.

Python API:

```python
from openbench import DatasetLoader, ExperimentManager, MockModelProvider

manager = ExperimentManager("experiments")
group = manager.execute_repeated(
    DatasetLoader.load("datasets/reasoning/sample.jsonl"),
    MockModelProvider(stochastic_error_rate=0.2, stochastic_seed=1),  # simulated sampling noise
    repetitions=3,
    generation_base_seed=100,
)
print(group.repeat_group_id, [r.run_id for r in group.records])
```

## What is recorded (lineage)

Every run since v0.4.0 has a `lineage` block in `config.json` and `reproducibility.json`, with run `schema_version` `0.4.0`. A single run has `repeat_group_id: null`, `repetition_index: 0` and `repetition_count: 1`.

| Field | Meaning |
| --- | --- |
| `experiment_id`, `parent_experiment_id` | Optional labels; `experiment_id` defaults to the group ID (or the run ID). |
| `repeat_group_id`, `repetition_index`, `repetition_count` | Group identity. |
| `generation_base_seed`, `repetition_seed` | Seeds (`repetition_seed = base + index`). |
| `seed_supplied`, `seed_supported_by_adapter`, `seed_passed_to_provider`, `seed_status` | What happened to the seed. |
| `selected_record_ids`, `selected_record_ids_sha256` | The exact analysed IDs. |
| `record_content_sha256` | `{record_id: SHA-256 of the full record}`, used by comparison compatibility checks. |
| `cache_provenance` | Whether the cache was enabled, the cache context, cached requests, and items preserved from an earlier attempt. |

`seed_status` takes one of these values:

- `not_supplied`
- `unsupported_by_adapter` (mock, local and Hugging Face adapters do not forward seeds)
- `passed_to_provider` (Ollama placed the seed in at least one request)
- `no_provider_requests` (a seed-capable adapter made no requests because everything was cached)
- `unknown` (v0.3.x runs)

**A seed passed to a provider does not guarantee deterministic output.** The provider may still produce different responses.

Run identity, model and provider, dataset, generation configuration, metric configuration, timestamps, failures, retries, timeouts, latency and tokens are recorded too (`config.json`, `model_metadata.json`, `performance.json`, `logs.jsonl`).

## The group index

`experiments/grp_<id>.json` summarises a group. It records:

- the planned and completed repetitions;
- the member run IDs by index, with their statuses and seeds;
- shared configuration checksums;
- a checksum over the members' `reproducibility.json` files.

It is a rebuildable index. **Per-run lineage is authoritative**: if the index and the lineage disagree, the index is rebuilt from the lineage and a warning is recorded. The index is a file at the experiments root rather than a sub-directory, so tools that list run directories are unaffected.

## Cache isolation

The cache key of a repetition includes `(repeat_group_id, repetition_index)`, so every repetition asks the model again. (Up to v0.3.1, repetitions shared cached answers and looked more alike than they were.) As a result:

- Repetitions in one group never share cache entries.
- Two independent groups with the same configuration never share entries.
- Resuming repetition *i* of group G reuses only (G, *i*) entries.
- Single runs keep the v0.3.1 key, byte for byte, so v0.3.1 caches and single-run sharing behave as before.
- `--no-cache` still performs no reads or writes.

The cache is a local file. Several OpenBench processes on one computer can use it at the same time (see [reliability](reliability.md)). OpenBench does not provide distributed exactly-once execution.

## Your own tasks, and a new model later

Keep your tasks in one folder, and compare models on it with [`openbench pick`](pick.md):

```bash
openbench pick --tasks my_tasks/ --models ollama=model-a ollama=model-b --gap 0.2 --repetitions 3
# weeks later
openbench pick --tasks my_tasks/ --models ollama=model-a ollama=model-b ollama=model-c --gap 0.2 --repetitions 3
```

The second command asks only `model-c`. The response cache can't do that for repeat groups, because
its entries belong to one group. So `pick` looks for a complete stored group of the same model with the
same settings, tasks, seed, number of repetitions, metric and judge
([the details](pick.md#add-a-model-later)). A task that you change in between is a new test: then every
model is asked again.

## Resuming

```bash
openbench runs resume grp_<id>
```

- Completed members are never re-requested.
- Partial or failed members are resumed in place, keeping their completed items.
- Missing repetition indices are created under the same group with their own seed and cache context.
- Duplicate repetition indices in lineage stop the resume with an error, so the runs can be inspected first.

Resumption restores the original metric options, normalization, exact record IDs, seeds, cache setting and model settings, `extra_options` included (v0.6.0). A group whose settings include a possible secret, or whose members were made with different `extra_options` or reasoning efforts, is not continued (see [reliability.md](reliability.md#3-interrupted-run-recovery-openbench-runs-resume)). A cost limit (`--max-cost`) holds for the whole group, so a group that it stopped needs a higher one: `openbench runs resume grp_<id> --max-cost LIMIT`.

## Inspecting and verifying

```bash
openbench runs list --group grp_<id>
openbench runs show grp_<id>
openbench runs verify grp_<id> --quality-checks
```

Before v0.6.0, `runs resume` stored the list of items as a filter in the repetitions that it filled in or finished, so `runs verify` called the group invalid. Such a group is now valid if its items and all other settings match, and a note names the repetitions that were filled in later.

When you compare two groups, `analyze` compares the averages of the repetitions, and
[`verdict`](verdict.md) asks which tasks were solved in more than half of them. So the two can differ.

## Variability analysis

```bash
openbench analyze --runs grp_<id> --format markdown --output variability.md
```

`openbench.stats.decompose_variability(evaluations)` reports three things separately:

1. **Generation variability** within items, across repetitions:
   - per-item mean, SD, minimum and maximum, and whether the score changed;
   - mean within-item variance and the share of items that change;
   - for binary metrics, the flip rate and mean pairwise agreement;
   - exact response-text identity.
2. **Item variation**: the spread of per-item means across records, and the question-level percentile bootstrap CI computed over per-item means. The unit is the item, never item × repetition.
3. **Failures**: missing and invalid responses per repetition, and items failing in some or all repetitions. Failures are excluded from per-item means, never counted as wrong answers, and reported on their own.

It also reports the run-to-run distribution of headline scores, latency and token variation, and per-category and per-difficulty breakdowns. A hierarchical bootstrap over items and repetitions is not used in v0.4.0.

### Variance components and a two-level CI (v0.5.0)

For groups with two or more repetitions, each metric in the variability analysis also has a
`variance_components` section:

- `sigma2_item` and `sigma2_repetition`: how much scores vary between questions and between
  re-runs of the same question (ANOVA estimates on items valid in every repetition);
- `summary`: a plain sentence, for example "Re-running explains 8% of the variation in scores;
  the choice of questions explains 92%.";
- `two_level_confidence_interval`: a CI for the mean that resamples questions and then
  repetitions within each question, shown next to the usual question-level CI.

If re-running explains a large share, run more repetitions; if questions do, add questions.
See [statistical_methodology.md](statistical_methodology.md), section 20.
