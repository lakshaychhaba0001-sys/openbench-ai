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
2. **`"locally_estimated"`**: Heuristic word-based estimates (`~1.3 tokens/word`), computed **only** when `estimate_missing_tokens: true` is explicitly enabled in configuration, and accompanied by an explicit `estimation_disclaimer`. Since v0.6.0 the label is stored with each estimated answer (`"token_source": "locally_estimated"` in the response cache and in `responses.json`), so it stays when an answer comes from the cache, when a run is resumed, or when a stored `responses.json` is evaluated again. Estimates stored before v0.6.0 carry no label and can't be told apart from reported counts, so they still show as `provider_reported` when they are reused. To get the right label, run again with `--no-cache`, which calls the model again.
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

### Where a run's prices came from

Since v0.6.0 a run with prices stores where they came from next to its estimated cost in `performance.json`, as `price_source`:

| `price_source` | The prices came from |
| --- | --- |
| `cli_flags` | `--prompt-cost-per-1k` and `--completion-cost-per-1k` |
| `pricing_file` | `--pricing-file`; `price_source_file` holds the file's name, never its folder |
| `profile` | `performance.pricing` in the profile, or a judge's `metric_options` |

`runs show` and `runs compare` (text, Markdown and HTML) say it next to the cost, for example `0.283 USD (prices from prices.json; tokens reported by the provider)`. The JSON and CSV output of `runs compare` has the fields `price_source` and `price_source_file`. A resumed run keeps the source it started with.

A [judge model's](llm_judge.md) prices are recorded in the same way, next to the judge's own estimated cost (`judge_estimated_cost` in the metric's `details` in `evaluation.json`). They come from `pricing_file` or `profile`, never from the two cost flags, which are for the model only.

Runs stored before v0.6.0, and runs started from Python with a `PricingConfig` that has no `source`, show `prices from: not recorded` (`not_recorded` in JSON and CSV).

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
Estimated cost ceiling: 8.324 USD (prompt tokens estimated locally; completions counted at max_tokens)
What is sent:
  the tasks in datasets/reasoning/sample.jsonl
Who gets your tasks:
  mock/m: the tasks, at this computer
No model requests were made. Cached answers are not looked up, so the real number can be lower.
```

The figure is a **ceiling**, not a forecast. Prompt tokens are estimated locally from the dataset text, and every completion is counted at `max_tokens` — the most the provider is allowed to return, not what it usually returns. A model that answers in twenty tokens costs a small fraction of this.

Two things about the count:

- **Failed tries aren't in it.** A request that fails is tried again, up to `--max-attempts` times. If your provider charges for failed tries, the bill can be higher than the ceiling. With `--max-cost` they are counted [while the run is going](#the-limit-also-holds-during-the-run).
- **Prompt tokens are counted from above.** The dry run doesn't know your model's tokenizer, so it counts enough for all the common ones: a token for every three letters of a word, one for each digit and sign, one for each byte of anything outside ASCII, and 8 more for each prompt.

| Text | A newer model needs about |
| --- | --- |
| English, code | half to two thirds of what the ceiling counts |
| Long numbers | half to nine tenths |
| Chinese, Japanese, Arabic, Russian | a seventh to two fifths |
| Hindi, Tamil and other Indian scripts | a ninth to two thirds |

If `--max-cost` stops a run and most of the text is in such a script, the message says that it is counted on the high side, so that you know you can raise the limit. The token counts stored with a run, and the reports, don't use this count.

#### The judge is part of the ceiling

When a metric uses a [judge model](llm_judge.md) that has prices, the judge's calls are counted too. This run asks for 2 repetitions of 2 items with at most 100 tokens per answer, and its judge may write 16 (`--judge-max-tokens 16`):

```text
Judge calls (llm_judge): up to 4 (openai_compatible/judge-x)
Estimated model cost ceiling: 0.6 USD
Estimated judge cost ceiling: 0.9 USD (llm_judge: up to 4 call(s) with openai_compatible/judge-x)
Estimated cost ceiling: 1.5 USD (model and judge; prompt tokens estimated locally; completions counted at max_tokens)
```

The judge's prompts are counted as if every answer were as long as the run's `max_tokens` allows, and its replies at the judge's own `max_tokens`, 4,096 unless you change it. A judge that doesn't think before it answers uses a small part of that, so the real bill is then far lower. An answer in Hindi, for example, can be more tokens for the judge than it was for the model that wrote it, when the judge is an older model. Leave some room in the limit for that. `--max-cost` checks the last line, the total. What the total can't include is said:

- **A judge without prices:** the line says "judge calls not included".
- **A judge with prices in another currency:** its ceiling has a line of its own and isn't added.

`--max-cost` can't limit such a judge. So the run is refused with exit code 2 when the judge is named with `--judge-model` or used by the checklist metrics. A profile's `llm_judge` still runs, as it always could, and a note says that the limit doesn't cover it.

### 2. Run it

Drop `--dry-run` and keep the rest of the command identical, so the run is priced the same way. A run with prices prints the same ceiling on standard error before its first request. Pass `--max-cost LIMIT` to refuse the run before any model request if that estimated cost ceiling, judge included, exceeds `LIMIT` (in the run's pricing currency):

```bash
openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model m \
  --prompt-cost-per-1k 0.5 --completion-cost-per-1k 1.5 --currency USD
```

```text
Estimated cost ceiling: 8.324 USD (prompt tokens estimated locally; completions counted at max_tokens)
Run 'run_82741eeb833f' [completed]: 20/20 completed (provider=mock, model=m, scores={'exact_match': 1.0, 'accuracy': 1.0, 'keyword_coverage': 0.95}) -> .../experiments/run_82741eeb833f
```

A resumed run says the same about what is left (v0.6.0). Its stored answers are kept, and what is in the cache, the judge's included, is free:

```text
Still to ask: 3 request(s) to openai_compatible/m, and up to 3 judge call(s). What is stored or cached isn't paid again.
Estimated model cost ceiling: 0.639 USD
Estimated judge cost ceiling: 0.795 USD (llm_judge: up to 3 call(s) with openai_compatible/judge-x)
Estimated cost ceiling: 1.434 USD (model and judge; prompt tokens estimated locally; completions counted at max_tokens)
```

It takes the prices that the run was started with. For a repeat group, it is one estimate for all repetitions. A request that was on its way when the run stopped may still be billed, and isn't in it.

#### The limit also holds during the run

`--max-cost` is checked again before every request, for the model and the judge alike. Before a request is sent, the most it can cost is set aside. If that no longer fits under the limit, the request isn't sent and the run stops. After each answer, its real cost takes the place of what was set aside. This holds with parallel requests too, and for all repetitions together.

Here a provider fails after two answers, and each failed try counts:

```text
Stopped by --max-cost: the next request to openai_compatible/m can cost up to 0.154 USD, which no longer fits.
  Used: 1.353 of 1.5 USD. Of that, 1.253 is counted at the most it can be, for failed attempts and answers without token counts.
  2 of 6 answers are kept. To go on: openbench runs resume run_ae2b60752f14 --max-cost LIMIT, with a limit that includes what was used.
```

- **Failed tries** count at the most they can cost, because an answer that came too late may still be on your bill. A request that the provider turned away counts nothing. Examples are a wrong key, an unknown model, or too many requests (HTTP 429).
- **Answers without token counts,** or with counts of 0, also count at the most.
- **A provider that writes more than `max_tokens`** stops the run at once, and the message says so. The most that a request can cost isn't known any more. A higher limit won't help then. Start a new run with a higher `--max-tokens`, which models that think before they answer often need, or without `--max-cost`.
- **A stopped run** keeps its answers, is stored as `partial`, and the command ends with exit code 1.
- **`evaluate` and `judge` ask only a judge, and have a limit of their own (v0.6.1).** See [the cost of a judge](llm_judge.md#what-the-judge-may-cost).
- **To go on,** use `openbench runs resume` with a higher `--max-cost`. What was used before still counts, so a limit of 3 means 3 for the whole run. That includes failed tries, if the run already had a limit. Without the option, the run keeps its old limit. A run that had no limit can get one here, unless its judge has no prices in the run's currency. Then the limit is refused with exit code 2, as it would be for a new run.
- **A first limit on a run that had none** counts the answers that are stored, and those without token counts at the most they can have cost. If that most isn't known, for example because the task is gone, the limit is refused and nothing is sent. A judge's failed tries count too. The model's failed tries from before don't, because such a run doesn't store whether they were billed.

`openbench runs show` prints the amount used as `Cost limit`, and `performance.json` has it under `cost_limit`. A run without `--max-cost` has neither.

What the limit can't promise:

- **A provider may bill something it doesn't report,** such as a fee for each request or hidden tokens. Only the tokens it reports are counted. Set a spending limit at the provider too if an amount must never be passed.
- **The first answer that is too long** is already paid for when it is noticed, and so are the requests on their way at that moment. The run can go over by that much.
- **The first requests of a model that counts far more prompt tokens than expected** can go over by the difference. Later ones allow for it.
- **The prices are yours.** If one is too low, the limit is too high by as much.
- **A judge without prices** in the run's currency [isn't limited](#the-judge-is-part-of-the-ceiling).
- **A run that ends before it is stored** leaves no record of what it used. That happens with a crash. The same command starts counting at 0 again. After Ctrl+C a run is stored, with what it used.
- **After a second Ctrl+C with parallel requests,** those on their way aren't counted.

### 3. Read the cost after the run

`run`, `pick` and `suite run` end with one line, whenever there are prices:

```text
This run cost about 0.036 USD of your limit of 5 USD.
```

It counts what was really sent, for the model and the judge. Answers and marks from a cache aren't in it, because nothing was paid for them. Failed tries count at the most they can cost, and the line says how much of the amount that is.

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
  Est. cost     : 0.283 USD (prices from the command line; tokens reported by the provider)
  Scores        : {'exact_match': 1.0, 'accuracy': 1.0, 'keyword_coverage': 0.95}
  Integrity     : VALID
  Run Directory : .../experiments/run_82741eeb833f
```

The dashboard's run page shows the same `Tokens` and `Estimated cost` for the selected run, without the price source; see [HTML reports and the local dashboard](dashboard.md).

### The estimate counts cache hits, and the provider does not

Run the same command a second time and the numbers are identical — `526` tokens, `0.283 USD` — even though all twenty responses came from `.openbench_cache` and the provider was never called. `performance.json` says so directly:

```json
"cached_requests": 20
```

A cached response keeps the token counts it was generated with, and those counts are included. The after-run figure therefore answers "how big was this run", not "what will the provider charge me". Pass `--no-cache` when a run should measure the provider rather than the cache.

---

## 5. Viewing Tokens and Cost for a Stored Run

`openbench runs show RUN_ID` prints `Tokens` and `Est. cost` lines from `performance.json`, showing `unavailable` when a run has no usable performance data and `not estimated (no prices given)` when no pricing was supplied. The cost says where its prices came from ([section 3](#where-a-runs-prices-came-from)) and where its token counts came from ([section 2](#2-strict-token-usage-provenance)).

A `Latency` line follows `Est. cost` with the run's median and 95th-percentile request latency in milliseconds (for example `median 12.5 ms, p95 48.25 ms`), read the same way as `runs compare`, and shows `unavailable` when the run has no usable latency data.

---

## 6. Cost and Time per Model and per Solved Task

`arm_spend` (`openbench.spend`, v0.6.0) turns stored runs into the numbers you need to compare models: what one task costs, what one *solved* task costs, and how long an answer takes. It reads stored files only and never calls a provider.

```python
from openbench import ExperimentManager
from openbench.paired import ComparisonArm
from openbench.spend import arm_spend

manager = ExperimentManager()
arm = ComparisonArm.from_experiments(manager, "run_82741eeb833f")  # or a repeat group, grp_...
spend = arm_spend(arm, manager, metric="exact_match")
print(spend["cost_per_task"], spend["cost_per_solved"], spend["currency"], spend["median_seconds"])
```

`metric` decides what "solved" means: an answer is solved when it passed that metric. The default is `checklist_solved`.

| Field | Meaning |
| --- | --- |
| `answers`, `cached_answers`, `failed_requests` | Answers the model gave, how many of them came from the cache, and requests that never got an answer |
| `solved_answers` | Answers that passed the metric; `None` when the metric has no scores |
| `cost_per_task` | Average cost of an answer with a price and token counts |
| `cost_total` | Cost of all answers |
| `cost_per_solved` | Cost of the answers with a mark, divided by `solved_answers`. That is `cost_total` divided by `solved_answers` when every answer has one |
| `cost_note`, `cost_per_solved_note` | Why a cost is missing, for example `no prices`, `none solved`, or `not measured` for answers that were [pasted in](paste_answers.md) or imported without token counts; `None` when nothing is missing |
| `currency` | Currency of the three costs |
| `tokens_in_per_task`, `tokens_out_per_task` | Average prompt and completion tokens per answer |
| `token_source` | `provider_reported`, `locally_estimated`, `mixed_provider_and_estimated` or `unavailable` ([section 2](#2-strict-token-usage-provenance)) |
| `median_seconds`, `p95_seconds`, `timed_answers` | Response times, and how many answers they are based on |
| `price_source` | Where the prices came from ([section 3](#where-a-runs-prices-came-from)), or `mixed` when the runs differ. `None` when the run has no prices or didn't record it. For `pricing_file` there is also `price_source_file` |
| `judge_calls`, `judge_cost`, `judge_currency` | Calls to a judge model and their cost. Never added to the model's own cost |

A worked example: four tasks cost 0.70, 1.20, 1.70 and 2.20 USD, and the model solves two of them. The total is 5.80 USD, so a task costs 1.45 USD and a solved task costs 2.90 USD.

How the numbers are counted:

- **Repeat groups:** the costs of all repetitions are added, and each repetition of a task counts as one answer. Running a test three times makes `cost_total` three times as large, but doesn't change `cost_per_task` or `cost_per_solved` by itself.
- **Cached answers** cost the same as when they were generated ([section 4](#the-estimate-counts-cache-hits-and-the-provider-does-not)), but they have no real response time, so they are left out of the times. If every answer came from the cache, `timed_answers` is 0 and the times are `None`.
- **Failed requests** add no cost and aren't part of any average, so a model doesn't look cheaper because it failed. If your provider charges for failed or retried requests, the real cost is higher.
- **Answers without a mark** cost money too, so they are in `cost_per_task` and `cost_total`. They aren't in `cost_per_solved`, because nobody knows whether they solved their task. A model doesn't look dearer because its marks are missing.
- **Unknown is never zero.** If some answers have no price or no token counts, `cost_per_task` is the average of the others, and `cost_total` and `cost_per_solved` are `None`.
- **Different currencies are never added.** The three costs are then `None`.
- **An evaluation file** has no run behind it, so its cost and time are `None`.

These are estimates from your own prices, not a provider invoice. Compare the costs of two models only when both answered the same tasks, or pass the IDs of the tasks they share as `task_ids`. `openbench verdict` does that for you.

## 7. The Difference in Cost Between Two Models

`openbench verdict` and `openbench analyze --runs` say how much more one model costs per task than the other (v0.6.0). So do the reports of `pick` and `suite`, which use the verdict page:

```text
model-c costs 0.00264 USD more per task than model-a. The 95% range is 0.00144 to 0.0041 USD more.
```

The range shows how much the difference could move with other tasks of the same kind. If it goes from "less" to "more", either model could turn out cheaper on other tasks.

- **It says nothing about quality.** It never decides which model did better, and there is no "quality per dollar". If two models are [tied](verdict.md), it decides whether the report may call the cheaper one the sensible choice: only if the range is wholly on one side of zero and no answer is missing.
- **Only the answers are in it.** A judge's cost isn't, because it is stored for a whole run and not for a task. The verdict page gives it on a line of its own.
- **Both costs must be known.** A task counts only if every answer to it has a price and token counts, for both models. The report says how many tasks were left out. An unknown cost is never counted as 0.
- **No range while an answer is missing.** Long answers fail more often than short ones, for example because they time out. The model that lost them then looks too cheap, and more tasks only make that look surer. So the report gives the difference without a range, and says how many answers of which model are missing. Get them with [`openbench runs resume`](reliability.md#3-interrupted-run-recovery-openbench-runs-resume), then make the report again. The cost per task in the table of the models leaves them out too, and the page says so there. An answer without a price or token counts counts as missing here.
- **Failed requests** aren't in any cost, though a provider may charge for them.
- **An answer without a mark** has a cost, so it counts here. That is why the difference can cover more tasks than the verdict.
- **Different currencies are never compared.**
- **Repetitions:** a task has the average cost of its answers. The range comes from the number of tasks, so asking the same tasks more often doesn't replace more tasks.
- **Estimated token counts** are named in the report, because the range doesn't cover that error.
- **No range below 80 tasks.** Most answers are short and a few are long, and with few tasks the long ones may be missing. The report then gives the difference alone.
- **Rare, very long answers** stay a risk with more tasks too. If 1 answer in 50 is 30 times as long, a range from 80 tasks misses the real difference about 2 times in 10. The report says so under every range. See [how often the range is right](statistical_methodology.md#26-the-difference-in-cost-per-task-openbenchcost_difference-v060).

The same files and the same `--seed` give the same range. With `--exploratory` or `--cluster-by`, `analyze` shows the difference without a range. Its CSV format doesn't have the costs.

In JSON, `cost_differences` has one entry for each pair of models:

| Field | Meaning |
| --- | --- |
| `a`, `b` | The two runs or repeat groups. In `analyze`, `a` is the baseline |
| `difference` | Average cost per task of `b` minus that of `a`, or `null` if it isn't known |
| `interval`, `confidence_level` | The range of `difference`, or `null`, and its level |
| `unavailable_reason` | Why `difference` or `interval` is `null`: `cost_unknown`, `different_currencies`, `answers_missing`, `few_tasks`, `same_on_every_task`, `costs_differ_on_too_few_tasks`, `exploratory_report` or `tasks_in_groups` |
| `cost_a`, `cost_b`, `currency` | Average cost per task of each model, on the tasks that count |
| `covers` | `answers`: the judge isn't in it |
| `tasks`, `tasks_left_out` | Tasks that count, and tasks without a known cost for both |
| `answers_missing` | For each model with missing answers: `arm_id`, how many requests `failed`, and for how many answers the cost is unknown (`cost_unknown`), over all repetitions |
| `estimated_tokens_for` | The runs whose token counts were estimated, at least in part |
| `most_spread_from` | A task that makes up more than half of the spread, if there is one |
| `method`, `resamples`, `analysis_seed` | How the range was made |

If repetitions are missing for some tasks, `cost_a` can differ a little from `cost_per_task` in [section 6](#6-cost-and-time-per-model-and-per-solved-task): here every task counts the same, there every answer does.
