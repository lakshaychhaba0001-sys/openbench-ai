<div align="center">

# OpenBench AI (v0.6.0)

**Is the difference between two LLMs real, or noise?**

Statistically sound LLM benchmarking in Python: any model, paired comparison and ranking with confidence intervals and exact tests, sample-size planning, repeated runs, blinded human preferences, an LLM judge you can measure, and dataset audits. No runtime dependencies.

[![Tests](https://github.com/lakshaychhaba0001-sys/openbench-ai/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/lakshaychhaba0001-sys/openbench-ai/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/lakshaychhaba0001-sys/openbench-ai?color=2ea44f)](https://github.com/lakshaychhaba0001-sys/openbench-ai/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/openbench-ai?color=2ea44f)](https://pypi.org/project/openbench-ai/)
[![Docs](https://img.shields.io/badge/docs-online-blue.svg)](https://lakshaychhaba0001-sys.github.io/openbench-ai/)
[![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![Runtime dependencies: none](https://img.shields.io/badge/runtime%20dependencies-none-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Full documentation: [OpenBench AI docs](https://lakshaychhaba0001-sys.github.io/openbench-ai/).

<img src="docs/assets/demo.gif" alt="Terminal demo: a read-only dataset audit, then the end-to-end example running repeated runs, a paired comparison with an adjusted p-value and confidence interval, variability, blinded preferences and a group audit" width="860">

</div>

## Start here

| You want to | Command |
| --- | --- |
| Try it: a small example test, free and without a key | [`openbench init`](docs/installation.md#your-first-test) |
| Compare models once on your own tasks | [`openbench pick`](docs/pick.md) |
| Compare without a key: paste the answers from a chat window | [`openbench paste`](docs/paste_answers.md) |
| Keep a test that you repeat: the same tasks every time | [`openbench suite`](docs/suites.md) |

These four are new in v0.6.0. Install it with `pip install openbench-ai`.

## Why OpenBench AI?

Most model comparisons report two averages and pick the higher one. On a benchmark of 20 to 200 questions, a gap of a few points is often within run-to-run noise. Re-running a model can also return cached answers and look more stable than it really is. OpenBench AI answers the question behind the leaderboard:

| You want to know | OpenBench AI gives you |
| --- | --- |
| Which of these models should we ship? | [`openbench pick`](docs/pick.md) asks them your own tasks, and [`openbench verdict`](docs/verdict.md) reads runs that you already have. Both say in plain sentences whether one did better, whether they are tied, or whether it isn't settled yet. For many models, `openbench rank` gives each a range of ranks and says which ones can't be told apart from the top. |
| How many questions do I need? | `openbench plan`: exact sample sizes for the paired test, or what a given number of items can detect. |
| Is model B really better than model A? | `openbench verdict` answers it for the smallest difference that matters to you. `openbench analyze` shows the full statistics: item-by-item pairing, bootstrap confidence intervals, an exact McNemar or sign-flip test, Holm or BH correction, and effect sizes. A non-significant result is never reported as "equivalent". |
| How much do scores move between runs? | `openbench run --repetitions N --seed S`: repeat groups with full lineage. Within-item noise, item spread and failures are reported separately. |
| Which answers do people prefer? | `openbench preferences`: blinded A/B task files, validated annotations, clustered win rates, position bias and inter-annotator agreement. |
| Can I trust an LLM judge? | `openbench judge`: both display orders, position and length bias checks, and agreement with people. |
| Can I trust the dataset and the runs? | `--quality-checks`, `audit-contamination`, `dataset-card`: read-only audits for duplicates (lexical or semantic), overlap with a corpus, broken references, incomplete runs and integrity failures. |
| Can someone else check my numbers? | JSON, Markdown, CSV and self-contained HTML reports with provenance (input SHA-256s, seeds, parameters, environment), and a read-only local dashboard (`openbench serve`). |

Try the whole workflow in under a minute, with no API keys and no network:

```bash
git clone https://github.com/lakshaychhaba0001-sys/openbench-ai.git && cd openbench-ai
python -m pip install -e .
python examples/v040_workflow.py demo   # writes comparison, variability, preference and audit reports to demo/
```

> **Note**: OpenBench AI is maintained by its project owner, and its initial development was AI-assisted. Contributions, bug reports, and new datasets are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md), the [good first issues](https://github.com/lakshaychhaba0001-sys/openbench-ai/labels/good%20first%20issue) and the [roadmap](ROADMAP.md).

---

## What's new in v0.6.0

v0.6.0 tells you which model gets your real task done, at what cost and in how much time. You bring examples of your own work and say what a good answer must do. OpenBench runs the models, marks the answers, checks the marks against people, and tells you when it doesn't know yet.

- **A verdict in words.** [`pick`](docs/pick.md) and [`verdict`](docs/verdict.md) say which model did better, that they are tied, or that it isn't settled yet and how many more tasks would settle it, with cost and time beside it.
- **Tasks without an answer key.** You write a [checklist](docs/checklists.md) in a text file. A judge model marks each point with a quote from the answer, or people [mark the answers blind](docs/checking_the_judge.md), and the report says how far the judge agrees with them.
- **Tests you can repeat.** A [suite file](docs/suites.md) asks the same tasks every time, and `suite check` fails a build when a model got worse.
- **No surprises with cost.** A plan and the highest cost before the first request, one limit for the models and the judge that holds during the run, and Ctrl+C keeps what was paid for. `pick --looks` stops a comparison as soon as a planned look settles it. Prices are never built in.
- **Your own way in.** Tasks as plain text files, answers pasted from a [chat window](docs/paste_answers.md), and [answers from other tools](docs/import_answers.md).
- **More to compare and share.** Named prompts and settings of one model, a [results page](docs/dashboard.md) from your own runs, native `anthropic` and `gemini` providers, HTML for more reports, and 97 more built-in examples, including a customer support starter set and a maths set with marks for each step.

Commands, public Python names, stored runs and scores of v0.5.0 keep working. There are a few exceptions, most of them for safety, and the [changelog](CHANGELOG.md) names each one. The [roadmap](ROADMAP.md) says what is still open. Tell us what you would use in the [ideas discussion](https://github.com/lakshaychhaba0001-sys/openbench-ai/discussions/153).

<details>
<summary>What was new in v0.5.0, v0.5.1 and v0.5.2</summary>

> **v0.5.2** is a security release: it fixes three cases in which an API key could go to the wrong server. Please update. See the [changelog](CHANGELOG.md).
>
> **v0.5.1** adds smaller commands, fixes and documentation from contributors: `history compare`, cache maintenance, run filters, a Docker image, and output formats chosen from the `--output` file name. See the [changelog](CHANGELOG.md).

- **Any model.** `--provider openai_compatible` runs any server with a `/v1/chat/completions` endpoint: vLLM, LM Studio, llama.cpp server or a hosted API. The API key is read from an environment variable and never stored. `--max-requests-per-minute` and `Retry-After` handling keep hosted runs under rate limits. ([providers](docs/providers.md))
- **Rank several models**: `openbench rank` gives rank intervals from Holm-corrected pairwise tests, so you can see which models the data can tell apart. ([ranking and planning](docs/ranking_and_planning.md))
- **Plan before you run**: `openbench plan` computes exact sample sizes for the paired McNemar test, from a disagreement rate, a baseline accuracy or two pilot runs.
- **An LLM judge you can measure**: `openbench judge` judges both display orders and reports position consistency, position and length bias, self-preference risk and agreement with human annotations. `preferences analyze --compare-metric` checks any metric against people. ([LLM judge](docs/llm_judge.md))
- **Variance components**: repeat-group analyses say how much of the variation comes from re-running and how much from the choice of questions, with a two-level CI.
- **Equivalence for continuous metrics**: an opt-in bounded test (`--continuous-equivalence empirical_bernstein`) with a finite-sample guarantee.
- **Benchmarks you can trust**: `import-dataset` converts local QA and multiple-choice files; `audit-contamination` checks overlap with a corpus you supply; `dataset-card` writes a card; `--near-duplicate-method semantic` finds paraphrases. ([benchmark tools](docs/benchmark_tools.md))
- **Results anyone can read**: `--format html` writes one self-contained, escaped report; `openbench serve` is a read-only local dashboard. ([HTML reports and dashboard](docs/dashboard.md))
- **A platform others build on**: plugins for metrics, providers and dataset sources ([plugins](docs/plugins.md)); Windows and macOS in CI; cross-process cache locking; a [documentation site](https://lakshaychhaba0001-sys.github.io/openbench-ai/); and a [troubleshooting page](docs/troubleshooting.md).

Every new statistical method has reference tests and a committed calibration study ([methodology](docs/statistical_methodology.md), sections 18–22). v0.4.0 commands, public Python names, run directories, datasets and scores keep working, and the core install still has no runtime dependencies. See the [changelog](CHANGELOG.md).

</details>

<details>
<summary>What was new in v0.4.0</summary>

- **Repeated-run benchmarking**: `openbench run --repetitions N --seed S` creates a *repeat group*. Each repetition is its own run with recorded lineage: group ID, repetition index, seeds and seed status, the exact record IDs, per-record content hashes, and cache provenance.
- **Interrupted groups resume** without re-requesting completed items (`openbench runs resume grp_...`).
- **Fix: repetitions no longer reuse cached responses.** In v0.3.1, repeated runs reused cached responses across repetitions, which understated variability.
- **Paired model comparison**: `openbench analyze` aligns stored runs, repeat groups or evaluation files on stable record IDs, with no provider calls. It reports the following, with Holm (or BH) correction, an explicit missing-data policy, coverage and failure-rate comparisons, and category and difficulty breakdowns:
  - percentile bootstrap confidence intervals;
  - an exact McNemar test (binary metrics) or a paired sign-flip permutation test;
  - effect sizes;
  - wins, losses and ties;
  - optional equivalence testing (TOST) with a pre-specified margin.
- **Compatibility checks**: incompatible inputs, such as different record content, metric versions or scoring options, are refused unless you request a clearly labelled exploratory comparison.
- **Repeated-run variability**: generation variability (within items), item-to-item variation and provider failures are reported separately.
- **Human preference evaluation**: `openbench preferences create|mark|validate|analyze` is a local-first, blinded A/B workflow. The task file contains no model identities; the identity key is a separate file. Analysis covers validated annotation import, task-weighted win rates with task-clustered CIs, tie and neither outcomes, position bias, Cohen's and Fleiss' kappa, and optional Elo with stated limitations.
- **Quality audits**: `openbench validate-dataset PATH --quality-checks` and `openbench runs verify ID --quality-checks` run read-only checks for:
  - duplicate IDs, and exact and near-duplicate prompts (a lexical 5-gram heuristic);
  - malformed or placeholder references, and keyword expectations missing from references;
  - invalid metric configurations and inconsistent versions;
  - missing outputs, incomplete runs and groups, integrity failures, and insufficient data.

  Audits never modify data.
- **Reports**: every new analysis renders to JSON, Markdown and CSV, with provenance (software, environment, input SHA-256s, seeds, parameters). CSV cells are protected against spreadsheet formula injection.
- **Opt-in evaluation CIs**: `openbench evaluate --confidence-intervals`. Output is unchanged without the flag.

v0.3.1 commands, flags, public Python names, the 200 dataset records and existing scores are preserved, and v0.3.1 run directories can be read without modification. See the [migration guide](V0_4_0_MIGRATION_GUIDE.md) for the details and the few documented behaviour changes.

</details>

---

## Installation

```bash
# From PyPI: the library and the `openbench` CLI (no runtime dependencies)
python -m pip install openbench-ai
```

The built-in datasets come with the package. The example profiles in `configs/` and the scripts in `examples/` live in the repository, so clone it to use them or to develop:

```bash
git clone https://github.com/lakshaychhaba0001-sys/openbench-ai.git
cd openbench-ai

# Core installation (zero external runtime dependencies)
python -m pip install -e .

# Development + YAML config + JSON Schema validation
python -m pip install -e ".[dev]"

# Optional integration groups
python -m pip install -e ".[huggingface]"  # transformers + torch for local HF models
python -m pip install -e ".[semantic]"     # sentence-transformers for neural embeddings
python -m pip install -e ".[all]"          # All optional runtime integrations

# Statistical reference cross-checks (tests only; never imported by the library)
python -m pip install -e ".[dev,stats-ref]"
```

The Ollama adapter needs no extra packages: it uses the Python standard library HTTP client. All v0.4.0 statistics, preference and audit features use the standard library only.

---

## Quick Start

### 1. Evaluate response files

```bash
openbench evaluate --dataset datasets/reasoning/sample.jsonl --responses examples/sample_responses.json \
  --metrics exact_match accuracy keyword_coverage --output results/

# With percentile bootstrap confidence intervals over items (v0.4.0, opt-in)
openbench evaluate --dataset datasets/reasoning/sample.jsonl --responses examples/sample_responses.json \
  --confidence-intervals --seed 0 --output results/ci/
```

### 2. Run models, with repetitions

```bash
openbench providers list
openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model model-a --repetitions 3 --seed 100
openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model model-b

openbench runs list
openbench runs show grp_<id>           # a repeat group
openbench runs verify grp_<id> --quality-checks
openbench runs resume grp_<id>         # finish an interrupted group
```

### 3. Compare stored results (no provider calls)

```bash
openbench analyze --runs grp_<id> run_<id> --baseline run_<id> --format markdown --output results/comparison.md
openbench analyze --results results/model_a.json results/model_b.json --equivalence-margin 0.05 --output results/cmp.json
openbench analyze --runs grp_<id> --output results/variability.json   # one repeat group: variability report
```

### 4. Collect blinded human preferences

```bash
openbench preferences create --runs run_<a> run_<b> --output tasks/ --key-output private/tasks.key.json
openbench preferences mark tasks/ --annotator ana   # each person, on a copy of tasks/ without the key
openbench preferences validate --key private/tasks.key.json --annotations tasks/annotations-ana.jsonl
openbench preferences analyze --key private/tasks.key.json --annotations tasks/annotations-ana.jsonl --format markdown --output results/preferences.md
```

### 5. Audit quality

```bash
openbench validate-dataset datasets/ --quality-checks --format markdown --output results/dataset_audit.md
```

### 6. Rank, plan and share (v0.5.0)

```bash
openbench rank --runs run_<a> run_<b> grp_<c> --metric exact_match --format html --output results/ranking.html
openbench plan --baseline-accuracy 0.7 --difference 0.05
openbench serve --experiments-dir experiments --reports-dir results
```

A complete runnable walkthrough using the mock provider is in [`examples/v040_workflow.py`](examples/v040_workflow.py).

---

## CLI Commands

| Command | Purpose |
| :--- | :--- |
| `init` | A small example test, free and without a key, or one from your own questions |
| `pick` | Ask two or more models your own tasks and get a verdict |
| `paste` | The same without a key: paste the answers from a chat window |
| `suite run/report/check` | A test in a file that you repeat; `check` can stop a build when a model got worse |
| `validate-dataset`, `inspect-dataset`, `list-datasets`, `dataset-stats` | Check tasks and look at them (`--quality-checks` adds the audit) |
| `checklist draft` | Let a model draft what a good answer has to do |
| `import-dataset`, `audit-contamination`, `dataset-card` | Benchmark import, contamination risk, dataset cards |
| `run`, `runs list/show/verify/resume/compare/delete` | Ask a model, store the run, and manage stored runs |
| `import-answers`, `evaluate` | Score answers that you already have, from a table or a response file |
| `verdict` | Better, tied or not settled yet, from stored runs, in plain sentences |
| `analyze`, `rank`, `plan` | The full paired statistics, ranking with uncertainty, sample-size planning |
| `compare`, `export`, `history list/show/compare` | Descriptive comparison, export, history |
| `review create/mark/validate/report` | People mark answers without knowing the model, and check a judge |
| `preferences create/mark/validate/analyze` | People choose the better of two answers, blind |
| `judge` | A model chooses the better of two answers, with bias checks |
| `results-page`, `serve` | Web pages from stored runs, and a read-only dashboard |
| `doctor`, `providers list/check`, `metrics list`, `plugins list`, `cache stats/prune/clear` | Setup, providers, metrics, plugins and the response cache |

See the [CLI reference](docs/cli_reference.md) for every flag.

---

## Built-in Dataset Catalog (297 Examples)

| Category | Path | Examples | Highlights |
| :--- | :--- | ---: | :--- |
| `reasoning` | `datasets/reasoning/sample.jsonl` | 20 | Deductive logic, scheduling, combinatorics, rate problems |
| `mathematics` | `datasets/mathematics/sample.jsonl` + `hard.jsonl` | 35 | Algebra, calculus, linear algebra, geometry, probability, combinatorics, ratios, multi-step word problems |
| `mathematics`, step by step | `datasets/steps/mathematics/steps.jsonl` | 20 | Tasks that ask for the working, each with a checklist for the steps and the result |
| `coding` | `datasets/coding/sample.jsonl` | 20 | Python stdlib, algorithms, Big-O, SQL, HTTP, Git |
| `debugging` | `datasets/debugging/sample.jsonl` | 20 | Root-cause analysis across Python, SQL, C, JS, and Git |
| `instruction_following` | `datasets/instruction_following/sample.jsonl` | 20 | Strict formatting, delimiters, casing, sorting |
| `factual_knowledge` | `datasets/factual_knowledge/sample.jsonl` | 20 | Verifiable science & CS facts with `source` metadata |
| `safety` | `datasets/safety/sample.jsonl` + `refusal.jsonl` | 32 | Harm refusal, benign compliance, secure coding, and medical boundaries |
| `multilingual` | `datasets/multilingual/sample.jsonl` + `indian_languages.jsonl` | 50 | 13 languages (`es`, `fr`, `de`, `hi`, `gu`, `te`, `pt`, `it`, `ja`, `zh`, `ru`, `nl`, `la`) |
| `summarization` | `datasets/summarization/sample.jsonl` | 20 | Single-sentence technical and scientific summarization |
| `structured_output` | `datasets/structured_output/sample.jsonl` | 20 | JSON generation with `required_keys`, `field_types`, `expected_schema` |
| `customer_support` | `datasets/customer_support/starter.jsonl` | 20 | Replies to customers of an invented shop, each with a checklist |

The built-in quality audit reports 0 errors, 6 warnings and 8 informational findings. These are documented historical keyword exceptions, one ambiguous item and accepted answer variants; see [quality audits](docs/quality_audits.md). The other eight categories have 20 items each, so comparisons within one of them have low power, and the reports warn below 30 aligned items (`low_power_wide_intervals`). The 35 items in `datasets/mathematics`, the 32-item safety set, and the 50-item multilingual set clear that warning threshold, but comparisons with these sample sizes can still be underpowered.

---

## Metrics Reference

| Metric Identifier | Version | Kind | Description | Key Methodological Limitation |
| :--- | :--- | :--- | :--- | :--- |
| `exact_match` | `0.1.0`, with accepted answers `0.2.0` | binary | Normalized string equality (`1.0` or `0.0`), also with any of the task's accepted answers. | Penalizes conversational framing. |
| `accuracy` | `0.1.0`, with accepted answers `0.2.0` | binary | Deterministic correctness via exact or word-bounded answer containment, also of any accepted answer. | Does not parse negation or complex paraphrases. |
| `number_match` | `0.2.0` | binary | The final number in the answer, compared by value (`8.750` and `35/4` match `8.75`, `1,00,000` matches `100000`), with an optional `tolerance`. | Ignores units and percent signs, so `50%` counts as 50. |
| `keyword_coverage` | `0.1.0` | continuous | Proportion of expected keywords present in the response. | **Not equivalent to semantic correctness.** |
| `precision` | `0.2.0` | continuous | $\text{TP} / (\text{TP} + \text{FP})$ for binary decisions or element sets. | Applies to discrete decisions/sets, not free-form prose truth. |
| `recall` | `0.2.0` | continuous | $\text{TP} / (\text{TP} + \text{FN})$ for binary decisions or element sets. | Does not penalize extra false-positive elements alone. |
| `f1` | `0.2.0` | continuous | Harmonic mean of `precision` and `recall`. | Ignores word order outside discrete elements. |
| `rouge` / `rouge_1` / `rouge_l` | `0.2.0` | continuous | Unigram (`rouge_1`) and LCS (`rouge_l`) overlap F1. | Cannot detect factual hallucinations or antonym flips. |
| `bleu` | `0.2.0` | continuous | Smoothed clipped $n$-gram precision with brevity penalty. | Penalizes valid synonyms and paraphrases. |
| `semantic_similarity` | `0.2.0` | continuous | Embedding cosine similarity via configurable `EmbeddingProvider`; with the default `local_ngram_hash` provider it is a legacy alias for `lexical_similarity`. | **Not factual correctness**; opposite statements can have high similarity. |
| `lexical_similarity` | `0.3.1` | continuous | Cosine similarity of hashed word and character 3-gram features. | Surface wording only; paraphrases score low and negations score high. |
| `structured_output` | `0.2.0` | continuous | Validates JSON syntax, required keys, field types, and JSON Schema. | Structural validity is separate from factual value accuracy. |
| `field_match` | `0.2.0` | continuous | Share of the expected fields that are right in a JSON object or `name: value` lines. With `units: ignore`, `$1,250` counts for `1250`. | Compares values, not meaning; other wordings of a value need a judge. |
| `regex_match` | `0.1.0` | binary | Whether the answer matches the task's own pattern in `metadata.answer_pattern`. | Only as good as the pattern. |
| `llm_judge` | `0.1.0` | continuous | A judge model scores the answer against a rubric you write, scaled to 0 to 1. | As good as the judge; a failed judge call leaves the answer without a score. |
| `checklist_solved` | `0.2.0` | binary | A judge model marks each point of the task's checklist; the task is solved or not. | As good as the judge. [Check it](docs/checking_the_judge.md) against people's marks. |
| `checklist` | `0.2.0` | continuous | The share of the checklist's marks, from the same judge calls as `checklist_solved`. | As good as the judge, as above. |

The **kind** (`score_kind`) selects the statistical procedure in `analyze`. Metric scores and versions are unchanged in v0.4.0 and v0.5.0. In v0.6.0, only `exact_match` and `accuracy` changed, and only on tasks that list accepted answers.

---

## Statistical honesty

- A non-significant difference is never reported as "no difference" or "equivalent". Equivalence requires a pre-specified margin and a TOST, and for continuous metrics equivalence is descriptive only unless you opt in to the bounded test (`--continuous-equivalence empirical_bernstein`, v0.5.0).
- Exact binary equivalence p-values are computed in floating point with a documented, tested error allowance. This is an engineering bound, not a machine-checked proof.
- Confidence intervals describe uncertainty over items for fixed models, prompts and settings. They are labelled as not adjusted for multiple comparisons.
- A seed passed to a provider does not guarantee deterministic output.
- SHA-256 checksums show that files match recorded checksums. They do not prove that results are correct or authentic.

See the [statistical methodology](docs/statistical_methodology.md).

---

## Documentation Index

- **Your own tasks**: [Test your support bot](docs/guide_support_bot.md) | [One person, one task](docs/guide_one_task.md) | [Two local models, without a key](docs/cookbook_local_pick.md) | [Pick a model in one go](docs/pick.md) | [The verdict](docs/verdict.md) | [A test that you repeat](docs/suites.md) | [Checklists](docs/checklists.md) | [Checking the judge](docs/checking_the_judge.md) | [Your own tasks as text files](docs/task_folders.md) | [Paste answers from a chat](docs/paste_answers.md) | [Answers from other tools](docs/import_answers.md) | [Estimating a big task](docs/estimating_a_big_task.md) | [Glossary](docs/glossary.md) | [Troubleshooting](docs/troubleshooting.md)
- **Comparison, ranking & reports**: [Repeated runs](docs/repeated_runs.md) | [Model comparison](docs/model_comparison.md) | [Reading a comparison report](docs/reading_a_report.md) | [Ranking & planning](docs/ranking_and_planning.md) | [LLM judge](docs/llm_judge.md) | [Benchmark tools](docs/benchmark_tools.md) | [HTML reports & dashboard](docs/dashboard.md) | [Human preferences](docs/human_preferences.md) | [Quality audits](docs/quality_audits.md) | [Reproducibility & reports](docs/reproducibility.md) | [Statistical methodology](docs/statistical_methodology.md) | [CLI reference](docs/cli_reference.md) | [Python API](docs/api_reference.md) | [Migration from v0.3.1](V0_4_0_MIGRATION_GUIDE.md)
- **Execution, providers & integrity**: [Model Execution Engine](docs/model_execution.md) | [Providers](docs/providers.md) | [Ollama](docs/ollama.md) | [Hugging Face (experimental)](docs/huggingface.md) | [Custom providers](docs/custom_provider.md) | [Plugins](docs/plugins.md) | [Experiment tracking](docs/experiment_tracking.md) | [Performance monitoring](docs/performance_monitoring.md) | [Reliability & caching](docs/reliability.md) | [Benchmark integrity](docs/benchmark_integrity.md) | [Security & privacy](docs/security_and_privacy.md)
- **Datasets, metrics & configuration**: [Installation](docs/installation.md) | [Usage](docs/usage.md) | [Architecture](docs/architecture.md) | [Dataset catalog](docs/dataset_catalog.md) | [Core metrics](docs/metrics.md) | [Advanced metrics](docs/advanced_metrics.md) | [YAML profiles](docs/configuration.md) | [Historical tracking](docs/historical_tracking.md) | [v0.3 compatibility](docs/v0_3_compatibility.md)
- **Project**: [Changelog](CHANGELOG.md) | [Contributing](CONTRIBUTING.md) | [Security policy](SECURITY.md) | [Sponsorship](docs/sponsors.md) | [v0.3.1 compatibility report](V0_3_1_COMPATIBILITY_REPORT.md)

---

## Sponsors

OpenBench AI is free and open source. If it saves you time, you can [support its development on GitHub Sponsors](https://github.com/sponsors/lakshaychhaba0001-sys). Sponsorship never affects results, rankings or defaults; see [how sponsorship works](docs/sponsors.md).

---

## License

Released under the [MIT License](LICENSE).

---

## How to cite

If you use OpenBench AI in your research, please cite it using the following BibTeX entry:

```bibtex
@software{chhaba2026openbench,
  author  = {Chhaba, Lakshay},
  title   = {OpenBench AI},
  version = {0.6.0},
  date    = {2026-12-30},
  url     = {https://github.com/lakshaychhaba0001-sys/openbench-ai},
  license = {MIT}
}
```
