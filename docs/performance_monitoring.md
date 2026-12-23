# Performance Monitoring & Token Accounting

`PerformanceMonitor` (`openbench.performance`) captures execution timing, reliability counters, token usage, and optional cost estimates in `performance.json`.

---

## 1. Captured Timing & Reliability Metrics

- **Total Execution Duration**: Wall-clock duration (`total_duration_ms`).
- **Latency Distribution**: `min_ms`, `max_ms`, `average_ms`, `median_ms` (P50), `p95_ms`, and `p99_ms`, plus per-category latency breakdowns (`category_latency`).
- **Throughput**: Completed requests per second (`throughput_requests_per_sec`).
- **Reliability Counters**: `completed_requests`, `cached_requests`, `failed_requests`, `timeout_count`, and `retry_count`.

---

## 2. Strict Token Usage Provenance

OpenBench AI strictly distinguishes three token usage states in `token_usage_summary["source"]`:
1. **`"provider_reported"`**: Exact token counts returned directly by the model provider (e.g., Ollama's `prompt_eval_count` and `eval_count`).
2. **`"locally_estimated"`**: Heuristic word-based estimates (`~1.3 tokens/word`), computed **only** when `estimate_missing_tokens: true` is explicitly enabled in configuration, and accompanied by an explicit `estimation_disclaimer`.
3. **`"unavailable"`**: Reported as `null` when the provider does not return token counts and estimation is disabled. OpenBench AI never fabricates missing token numbers.

When an OpenAI-compatible provider reports reasoning tokens, `total_reasoning_tokens` sums only the reported counts. `runs show` displays this subtotal within completion tokens, so the estimated cost stays the same.

---

## 3. Optional User-Supplied Cost Estimation (`PricingConfig`)

Because commercial and cloud hosting rates change frequently, OpenBench AI **never hardcodes provider prices**. You can supply optional pricing rates in your YAML profile to estimate run cost:

```yaml
performance:
  estimate_missing_tokens: false
  pricing:
    prompt_cost_per_1k_tokens: 0.0015
    completion_cost_per_1k_tokens: 0.0020
    currency: USD
```

You can also set pricing directly on `openbench run` (overriding any `performance.pricing` block in a profile):

```bash
openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model m \
  --prompt-cost-per-1k 0.5 --completion-cost-per-1k 1.5 --currency USD
```

Both `--prompt-cost-per-1k` and `--completion-cost-per-1k` must be provided together (and must be non-negative); `--currency` defaults to `USD` and cannot be passed without the two cost flags.

### Prices for several models in one file

If you compare models, write the prices once in a JSON file keyed by model name and pass it with `--pricing-file`. The numbers below are made up: OpenBench AI ships no prices.

```json
{
  "llama3.2": {"prompt_cost_per_1k_tokens": 0.0, "completion_cost_per_1k_tokens": 0.0},
  "my-model": {"prompt_cost_per_1k_tokens": 0.5, "completion_cost_per_1k_tokens": 1.5, "currency": "EUR"}
}
```

```bash
openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model my-model \
  --pricing-file prices.json
```

- The run uses the entry whose key matches `--model` exactly. `currency` is optional and defaults to `USD`.
- A [judge model](llm_judge.md#name-the-judge-on-the-command-line) takes its prices from the same file, by its own name. A judge named with `--judge-model` needs an entry; a profile's judge without one keeps the prices in its `metric_options`, if it has any.
- The two cost flags win over the file, and the file wins over `performance.pricing` in a profile. When both cost flags are given, the file is read only for a judge's prices.
- The file affects `--dry-run` too, so the cost ceiling uses the file's prices.
- The run stops with exit code 2, before any request, when the file is missing, is not valid JSON, is not an object of objects, has no entry for the run's model (the message lists the keys the file does have), has a rate that is missing, not a number, negative, NaN or infinite, has an unknown key inside an entry (so a typo such as `currncy` fails instead of being ignored), repeats a model name or a field, or has an empty `currency`.
- The currency comes from the file's entry. `--currency` works only with the two cost flags, so to use another currency, change the entry or pass both cost flags.
- JSON only, so the core install keeps no new dependency.

An example file in this format is [`examples/pricing_example_2026-12.json`](https://github.com/lakshaychhaba0001-sys/openbench-ai/blob/main/examples/pricing_example_2026-12.json). Its prices were checked on 2026-12-21. Prices change and the file is not kept up to date, so copy it, check each price before using it, and add your own models. OpenBench AI has no built-in prices: the file is only read when you pass it with `--pricing-file`. The DeepSeek entry uses its peak-hour rates; off-peak rates are half of those.

---

## 4. Before and After a Run

Prices are the only input OpenBench AI cannot work out for you, so the order is: give the prices, check the ceiling, run, then read what the run used. The walkthrough below uses the bundled `mock` provider, so it needs no API key and makes no network calls.

### 1. Give the prices and ask for the ceiling

Add `--dry-run` to the command that would run the benchmark ([section 3](#3-optional-user-supplied-cost-estimation-pricingconfig) shows the profile form):

```bash
openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model m \
  --prompt-cost-per-1k 0.5 --completion-cost-per-1k 1.5 --currency USD --dry-run
```

```text
Dry run summary:
Provider: mock
Model: m
Dataset: datasets/reasoning/sample.jsonl
Items: 20
Repetitions: 1
Total requests: 20
Estimated cost ceiling: 8.0095 USD (prompt tokens estimated locally; completions counted at max_tokens)
No model requests were made. Cached answers are not looked up, so the real number can be lower.
```

The figure is a **ceiling**, not a forecast. Prompt tokens are estimated locally from the dataset text, and every completion is counted at `max_tokens` — the most the provider is allowed to return, not what it usually returns. A model that answers in twenty tokens costs a small fraction of this.

#### The judge is part of the ceiling

When a metric uses a [judge model](llm_judge.md) that has prices, the judge's calls are counted too. This run asks for 2 repetitions of 2 items with at most 100 tokens per answer:

```text
Judge calls (llm_judge): up to 4 (openai_compatible/judge-x)
Estimated model cost ceiling: 0.49 USD
Estimated judge cost ceiling: 0.72 USD (llm_judge: up to 4 call(s) with openai_compatible/judge-x)
Estimated cost ceiling: 1.21 USD (model and judge; prompt tokens estimated locally; completions counted at max_tokens)
```

The judge's prompts are counted as if every answer were as long as the run's `max_tokens` allows, and its replies at the judge's own `max_tokens`. `--max-cost` checks the last line, the total. What the total can't include is said:

- **A judge without prices:** the line says "judge calls not included". With `--max-cost`, a judge named with `--judge-model` or used by the checklist metrics must have prices, or the run is refused. A profile's `llm_judge` without prices still runs, and a note says that the limit doesn't cover it.
- **A judge with prices in another currency:** its ceiling has a line of its own and isn't added. With `--max-cost`, a note says so.

### 2. Run it

Drop `--dry-run` and keep the rest of the command identical, so the run is priced the same way. A run with prices prints the same ceiling on standard error before its first request. Pass `--max-cost LIMIT` to refuse the run before any model request if that estimated cost ceiling, judge included, exceeds `LIMIT` (in the run's pricing currency):

```bash
openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model m \
  --prompt-cost-per-1k 0.5 --completion-cost-per-1k 1.5 --currency USD
```

```text
Estimated cost ceiling: 8.0095 USD (prompt tokens estimated locally; completions counted at max_tokens)
Run 'run_82741eeb833f' [completed]: 20/20 completed (provider=mock, model=m, scores={'exact_match': 1.0, 'accuracy': 1.0, 'keyword_coverage': 0.95}) -> .../experiments/run_82741eeb833f
```

### 3. Read the cost after the run

`openbench runs show RUN_ID` prints the token totals and the estimate the run recorded ([section 5](#5-viewing-tokens-and-cost-for-a-stored-run)):

```bash
openbench runs show run_82741eeb833f
```

```text
Experiment Run: run_82741eeb833f (completed)
  Origin        : provider_executed
  Provider      : mock (is_mock=True)
  Model         : m (v1.0)
  Dataset       : reasoning/sample (checksum=c448ee83...)
  Items         : 20 / 20 completed (0 failed)
  Tokens        : 526 total, 506 prompt, 20 completion (source: provider_reported)
  Est. cost     : 0.283 USD
  Scores        : {'exact_match': 1.0, 'accuracy': 1.0, 'keyword_coverage': 0.95}
  Integrity     : VALID
  Run Directory : .../experiments/run_82741eeb833f
```

The dashboard's run page shows the same `Tokens` and `Estimated cost` for the selected run; see [HTML reports and the local dashboard](dashboard.md).

### The estimate counts cache hits, and the provider does not

Run the same command a second time and the numbers are identical — `526` tokens, `0.283 USD` — even though all twenty responses came from `.openbench_cache` and the provider was never called. `performance.json` says so directly:

```json
"cached_requests": 20
```

A cached response keeps the token counts it was generated with, and those counts are included. The after-run figure therefore answers "how big was this run", not "what will the provider charge me". Pass `--no-cache` when a run should measure the provider rather than the cache.

---

## 5. Viewing Tokens and Cost for a Stored Run

`openbench runs show RUN_ID` prints `Tokens` and `Est. cost` lines from `performance.json`, showing `unavailable` when a run has no usable performance data and `not estimated (no prices given)` when no pricing was supplied.

A `Latency` line follows `Est. cost` with the run's median and 95th-percentile request latency in milliseconds (for example `median 12.5 ms, p95 48.25 ms`), read the same way as `runs compare`, and shows `unavailable` when the run has no usable latency data.
