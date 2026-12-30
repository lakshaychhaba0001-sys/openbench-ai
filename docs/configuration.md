# YAML Evaluation Configuration Profiles

A profile is a YAML file that holds the settings of a run or an evaluation, for `openbench run --config` and `openbench evaluate --config`. Reading one needs PyYAML, which comes with the `config` extra: `pip install "openbench-ai[config]"`. In Python, use `openbench.configuration.ProfileLoader`. The profiles named below are in the [`configs/` folder](https://github.com/lakshaychhaba0001-sys/openbench-ai/tree/main/configs) of the repository.

---

## 1. Profile Schema

```yaml
name: reasoning-profile
description: Comprehensive evaluation profile for mathematical and logical reasoning datasets.

dataset:
  path: datasets/reasoning/sample.jsonl
  category: reasoning

metrics:
  - exact_match
  - accuracy
  - keyword_coverage
  - semantic_similarity
  - regex_match

metric_options:
  regex_match:
    fullmatch: true
    ignore_case: true

normalization:
  strip_whitespace: true
  case_sensitive: false
  collapse_whitespace: true
  strip_punctuation: false

options:
  difficulty:
    - easy
    - medium
    - hard
  strict_unknown_ids: false
  record_history: true

output_format:
  - json
  - markdown
  - csv
```

---

## 2. Validation Rules

- **Strict Field Checking**: Unknown top-level keys or unknown nested keys inside `dataset`, `normalization`, or `options` immediately raise `ConfigurationError`—invalid fields are never silently ignored.
- **Metric Validation**: Every metric listed in `metrics:` is verified against `METRIC_REGISTRY` before evaluation begins.

---

## 3. Running with CLI Overrides

```bash
# Run with profile defaults
openbench evaluate   --config configs/reasoning.yaml   --responses examples/sample_responses.json   --output results/

# Override dataset difficulty or metrics from the command line
openbench evaluate   --config configs/reasoning.yaml   --responses examples/sample_responses.json   --difficulty hard   --metrics exact_match accuracy   --output results/
```

Built-in profiles are provided in `configs/reasoning.yaml`, `configs/coding.yaml`, and `configs/instruction_following.yaml`.

## Repetitions and seeds in profiles (v0.4.0)

- `options.repeat_count: N` with N ≥ 2 creates a **repeat group** of N runs. `openbench run --repetitions` overrides it. N = 1 is a single run.
- `generation.seed` is the **generation base seed**: repetition *i* uses `seed + i` (`openbench run --seed` overrides it). v0.3.1 used the same seed for every repetition.
- Each repetition has its own cache context, so repetitions never share cached responses. `execution.use_cache: false` and `--no-cache` disable the cache as before.
- Only adapters that place the seed in the provider request (currently Ollama) report `seed_status: passed_to_provider`. A seed does not guarantee deterministic output.

Example (`configs/repeated_seeded_mock.yaml`):

```yaml
name: repeated-seeded-mock
dataset:
  path: datasets/reasoning/sample.jsonl
provider:
  name: mock
  model: mock-repeated-seeded
generation:
  temperature: 0.7
  seed: 100
metrics: [exact_match, keyword_coverage]
options:
  repeat_count: 3
```

See [repeated_runs.md](repeated_runs.md).

## Generation overrides on the command line (v0.6.0)

`openbench run` accepts `--temperature` and `--max-tokens`. Both default to `None`, which keeps
the profile's `generation.temperature` / `generation.max_tokens` value, or the `GenerationConfig`
default (temperature 0.0, 256 tokens) when no profile is used. A flag overrides the profile and
is recorded in the run's `generation_configuration`.

```bash
openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model m \
  --temperature 0.7 --max-tokens 512
```

A negative or non-finite temperature, or a `--max-tokens` below 1, is refused with exit code 2
before any model call. The other generation fields (`top_p`, `stop_sequences`, `stream`) are
still profile-only; `--seed` already overrides `generation.seed`.

## Hosted APIs and rate limits in profiles (v0.5.0)

```yaml
provider:
  name: openai_compatible
  model: my-model
  endpoint: https://api.example.com/v1
  api_key_env: MY_PROVIDER_KEY      # the variable's name; the key itself never goes in a profile
  system_prompt: "Answer with the final answer only."

execution:
  concurrency: 4
  max_requests_per_minute: 60       # spread requests evenly across all workers
  max_retry_after_seconds: 30       # longest Retry-After wait honoured after HTTP 429
```

Since v0.6.0, an `endpoint` in a profile needs its `api_key_env` beside it, unless it is the provider's own address
or a server on your computer. Without it no key is sent there. See [which key goes where](providers.md#which-key-goes-where-v060).

See [providers.md](providers.md) and [reliability.md](reliability.md).
