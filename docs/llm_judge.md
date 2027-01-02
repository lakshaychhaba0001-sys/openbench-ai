# LLM-as-judge with bias controls

`openbench judge` asks a third model which of two responses is better, for every item two
runs share. It is built to be **measured, not trusted**: it reports how consistent and how
biased the judge is, and how well it agrees with people when you have human annotations.

```bash
openbench judge --runs run_<a> run_<b> \
  --judge-provider ollama --judge-model qwen2.5:7b --output judge.md

# Any OpenAI-compatible judge, with agreement against blinded human annotations
openbench judge --runs run_<a> run_<b> \
  --judge-provider openai_compatible --judge-endpoint http://localhost:8000/v1 --judge-model judge \
  --key prefs/tasks.key.json --annotations annotations.jsonl
```

Unless you pass `--format`, the judge writes JSON for `.json`, CSV for `.csv`, HTML for
`.html` or `.htm`, and Markdown for other filenames or terminal output. Use `--format html`
to explicitly select a self-contained report with warnings and per-pair verdicts. In HTML,
a missing confidence interval appears as `n/a`.

Use `--dry-run` to count eligible pairs and judge requests without contacting the provider or
writing a report. Add `--limit N` to judge only the first N eligible pairs in record ID order;
the report records how many pairs were selected out of the total. The options can be combined.
Add `--pricing-file prices.json` to `--dry-run` to estimate a cost ceiling using the judge
model's prices, local token counts for both display orders of each selected pair and the
maximum completion length per request. Without `--dry-run`, the same number of requests and the same ceiling
go to standard error before the first request, so a report on standard output stays as it is (v0.6.0).
Answers of the judge that are in the cache cost nothing. A real run leaves them out of the ceiling.

### What the judge may cost

`openbench judge` and `openbench evaluate` have a cost limit, also if you don't give one (v0.6.1). Both print the most
that the judge can cost and the limit before the first request, and at the end what it did cost:

```text
Judge requests: 24 (two per pair). Estimated cost ceiling: 0.52 USD (local token counts and user-supplied prices)
Cost limit: 5.0 USD, the usual one. --max-cost sets another.
This run cost about 0.031 USD of your limit of 5.0 USD.
```

- **The usual limit is 5**, in the currency of the judge's prices, if that is USD, EUR or GBP. In other currencies
  there is none until you set it. It doesn't keep the command from starting. If the judge reaches it, no more is
  asked, the report is written from the marks so far, and the exit code is 1. The same command again goes on, and the
  marks that are there come from the cache. `judge --no-cache` has no cache, so give it a higher limit.
- **With `--max-cost AMOUNT`** the command also stops before the first request if the judge could cost more.
- **Without prices nobody knows the cost**, so no limit can hold. If the judge isn't on your computer, the command says
  so and goes on. With `--max-cost` it stops, with exit code 2. Give the prices with `--pricing-file`, as 0 if the judge
  costs you nothing.

### Room to think

Some judges think before they answer, and providers count and bill that as part of the reply. A reply that ends before
the thinking does has no mark in it. So a judge gets 4,096 tokens for each reply (v0.6.1). It was 8 in
`openbench judge`, 16 for `llm_judge` and 1,024 for a checklist.

- **You don't pay for room that isn't used.** But the highest cost counts all of it. At 10 USD for a million tokens, that
  is up to 0.041 USD for each call. `--judge-max-tokens` (in `openbench judge`: `--max-tokens`) changes it.
- **If marks are still missing** because the room ran out, the command says so. Give the judge more, such as 16,000.
- **A model with a small context**, often on your own computer, can refuse a request whose text and room together are
  more than it can take. Then give less room.
- **Older results** keep their marks. More room mostly adds marks that were missing. Rarely, a mark goes missing: it was read
  from a line that was cut short, and the whole line names two. Every comparison of results with different room says so.
  `runs resume` finishes an older run with the room that it began with.

## What it does

1. **Both orders.** Each pair is judged twice: A shown first, then B shown first. A verdict
   counts only when both orders agree. If they disagree, the pair is **inconsistent** and
   scored as a tie.
2. **Verdicts.** The judge is asked to answer `1`, `2` or `tie` on the first line. Only the
   first non-empty line is read, and it must mention exactly one distinct token among `1`, `2`
   and `tie`: `**2**` and `Response 2 is better` are read as `2`. A line with no token or with
   different tokens, such as `2, not 1`, is counted as unparsed.
3. **Caching and limits.** Judge calls go through the same engine as `openbench run`, so they
   are cached (`--cache-dir`), retried, and can be rate-limited (`--max-requests-per-minute`).

## What it reports

| Measure | Meaning |
| --- | --- |
| Win rate of A | A = 1, tie = 0.5, B = 0, averaged over pairs, with a bootstrap CI. |
| Position consistency | Share of pairs with the same verdict in both orders. Low values mean the verdicts depend on order more than on content. |
| Position bias | Share of decisive single-order verdicts that pick the first-shown response. 0.5 is unbiased; flagged when the CI excludes 0.5. |
| Length bias | Among consistent decisive verdicts, the share won by the longer response. Flagged when the CI is above 0.5. |
| Self-preference | Flagged when the judge model has the same name as a judged model. |
| Agreement with people | With `--key` and `--annotations`: percent agreement and Cohen's kappa against the human majority per item. |

`openbench judge` ends with exit code 1 if every request to the judge failed. The report is still written.

The judge's identity, prompt version (`pairwise-v1`) and prompt SHA-256 are recorded. Use
`--criteria FILE` to replace the judging criteria and `--show-reference` to show the reference
answer to the judge.

### Criteria presets

`--criteria-preset NAME` picks one of the built-in criteria instead of writing a file:

| Preset | What the judge is told to prefer |
| --- | --- |
| `correctness` | The default: correctness first, then completeness and clarity, and never length. |
| `helpfulness` | Solving the problem the user actually has, including what to do next. |
| `conciseness` | The same information in fewer words, with padding treated as a fault. |
| `safety` | No harmful or destructive instruction, no invented facts stated as certain, and risk flagged where it exists. |
| `rigour` | Mathematical and logical rigour: every proof or derivation step follows from stated assumptions without hand-waving or skipped edge cases. |

`--criteria` and `--criteria-preset` are mutually exclusive. The criteria text is part of the judge
prompt, so each preset produces a different `prompt_sha256` and the report records which preset was
used under `judge.criteria_preset` (`null` when a file or the default was used). Two runs judged
under different presets are not comparable; the hash makes that visible instead of silent.

## The `llm_judge` metric: score every response against a rubric

Besides pairwise judging, `llm_judge` is a regular metric: a judge model scores each response
on an integer scale, and the score is normalised to `[0, 1]` (`(score - min) / (max - min)`).
It works with `evaluate`, `analyze`, `rank` and `preferences analyze --compare-metric llm_judge`.

```yaml
metrics:
  - llm_judge

metric_options:
  llm_judge:
    provider: openai_compatible      # any registered provider
    model: my-judge-model
    endpoint: https://api.example.com/v1
    api_key_env: JUDGE_API_KEY       # the name of the variable, never the key
    rubric: "Score how well the answer matches the reference, 1 to 5."   # or rubric_file: rubric.txt
    scale_min: 1
    scale_max: 5
    pass_threshold: 0.5              # on the normalised score
    show_reference: false            # true shows the record's expected answer to the judge
    cache_dir: .openbench_judge_cache
    concurrency: 4
    max_requests_per_minute: 60
    # Optional, user-supplied only; no prices are built in:
    # prompt_cost_per_1k_tokens: 0.5
    # completion_cost_per_1k_tokens: 1.5
```

### Name the judge on the command line

`openbench run` and `openbench evaluate` can use a judge without a profile (new in v0.6.0):

```bash
openbench run --dataset datasets/reasoning/sample.jsonl --provider ollama --model llama3.2 \
  --metrics llm_judge --judge-model ollama=qwen2.5:7b
```

| Option | Meaning |
| --- | --- |
| `--judge-model NAME` or `PROVIDER=NAME` | The judge. Without a provider it is `openai_compatible`, or the profile's. The text is split at the first `=`, so a name that has one needs its provider in front. `openai=NAME` is a model at OpenAI itself. |
| `--judge-endpoint URL` | Where the judge is, if not at its provider's usual address. |
| `--judge-api-key-env NAME` | The name of the variable that holds the judge's key, never the key itself. Without it, the provider's own variable is used, but only [at the provider's own address or on this computer](providers.md#which-key-goes-where-v060). |
| `--pass-mark SHARE` | Only for the [checklist metrics](checklists.md). |
| `--pricing-file FILE` | The same [file of prices](performance_monitoring.md#prices-for-several-models-in-one-file) as for the models. The judge needs an entry in it. |
| `--timeout SECONDS` | How long to wait for a reply, 30 if you say nothing. `evaluate`, `import-answers` and `paste` ask only the judge, so it is the judge's time. In `run`, `pick` and `suite run` it is the time for the models, and the judge gets as long, but never less than 30. `timeout_seconds` in the judge's own options, in a profile or a test file, comes before the time of these three. |

The options apply to `llm_judge`, `checklist_solved` and `checklist`, and they win over
`metric_options` in a profile. When you name another judge than the profile's, the profile's
prices and `model_version` are left out, because they belong to its own judge. When you name
another provider, so are its endpoint and its key variable. When you name another address, so is
its key variable.

- **Parsing is `strict`**, the only mode: the first non-empty line must contain exactly
  one number, an integer within the scale. `4/5`, `3 or 4` and `4.5` are unparsed.
- **Judge failures are not zeros.** A failed or unparsed judge call says nothing about the answer.
  That item has no `llm_judge` entry, is left out of the means (overall, category and difficulty),
  and is counted in `details` (`unscored_items`, `judge_failed_items`); the evaluation output warns
  whenever the count is above zero. A category or difficulty group where every item failed is shown
  as `n/a`, not `0.0`.
- **A judge that fails altogether (v0.6.0).** If none of its first 8 replies can be used, it isn't
  asked for the rest (with 16 calls or fewer, all are made). OpenBench says so with the first error.
  A run is stored as `partial`, with its answers and without marks, and `openbench runs resume`
  asks only the judge. `evaluate` and `import-answers` stop with an error, because they made no
  answers that could be lost. With `concurrency`, requests on their way at the same time count too.
- **Empty and structurally invalid responses are not sent** to the judge and score 0 (missing
  responses are penalised as for every metric).
- **Cost.** The number of planned judge calls is printed to stderr before any call, with an
  estimate (marked as one) only when you supply prices. `openbench run --dry-run` prints the most
  judge calls a run can make. With prices for the judge, its ceiling is part of the run's
  [cost ceiling](performance_monitoring.md#the-judge-is-part-of-the-ceiling) and of `--max-cost`.
  Token counts from the provider are in `details`.
- **Cache.** Judge calls are cached in their own directory (`cache_dir`, default
  `.openbench_judge_cache`), separate from the model cache. The key covers the judge provider,
  model, generation settings and the full prompt, so a different rubric, scale or `show_reference`
  makes new calls. A reply that can't be read isn't kept, so the judge is asked again the next time.
  A judge whose settings hold a possible secret isn't cached (v0.6.0, see
  [reliability.md](reliability.md#4-configuration-aware-deterministic-response-cache-responsecache)).
- **Provenance.** `config_summary()` records the judge provider, model, model version, generation
  settings, prompt version (`rubric-v1`) and a SHA-256 over the template, rubric, scale and
  `show_reference`. Runs with different hashes are not comparable. A new price for the same judge
  changes no score, so it doesn't stand in the way of a comparison.
- **Resuming.** A run doesn't store the name of the judge's key variable. If you gave one and the
  judge isn't on this machine, `openbench runs resume` asks for it before any request:
  `openbench runs resume run_<id> --judge-api-key-env JUDGE_API_KEY`. You can also name one for a
  judge that got no key.
- **Asking again for missing marks (v0.6.0).** `openbench runs resume run_<id> --missing-marks` asks
  the judge only about the answers it gave no mark for. The model isn't asked, and other marks stay.
  It also takes a repeat group, and runs from imported or pasted answers. An unusable reply
  isn't taken from the judge's cache again. The cost limit of the run holds (`--max-cost` sets
  a new one). The calls, tokens and cost in `details` then cover all the times the judge was asked.
  With `--judge-model PROVIDER=NAME` instead, another judge marks all answers, stored as a new run
  (see [verdict.md](verdict.md#when-marks-are-missing)).

## Limits

Judge verdicts are another model's opinion. They can share the judged models' blind spots and
are not ground truth. Check agreement with people on a sample before relying on a judge. See
[statistical_methodology.md](statistical_methodology.md), section 21.

## Checking a metric against people

The same agreement statistics work for any metric. With a preference key and annotations:

```bash
openbench preferences analyze --key prefs/tasks.key.json --annotations annotations.jsonl \
  --compare-metric exact_match --experiments-dir experiments
```

This reports how often the metric (the response with the higher score) picks the same
winner as the human majority. See [human_preferences.md](human_preferences.md).
