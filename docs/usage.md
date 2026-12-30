# Usage Guide

OpenBench AI can be used either from the **Command-Line Interface (`openbench`)** or programmatically via its **Python API**.

---

## 1. Command-Line Interface (CLI)

### Validate a Dataset (`validate-dataset`)

```bash
openbench validate-dataset datasets/reasoning/sample.jsonl
openbench validate-dataset datasets/
```

### Evaluate Model Responses (`evaluate`)

Evaluates a JSON response file against a JSONL dataset. Any evaluation warnings (such as missing responses, unknown response IDs, or active ID filter exclusions) are printed to `stderr` while keeping `stdout` clean:

```bash
openbench evaluate   --dataset datasets/reasoning/sample.jsonl   --responses examples/sample_responses.json   --metrics exact_match accuracy keyword_coverage   --output results/
```

### Like-for-Like Subset Evaluation Using `--ids-file`

When evaluating a response file collected on an earlier subset of a dataset (such as a 12-item `v0.1.0` response file evaluated against a 20-item `v0.2.0+` dataset), pass `--ids-file` so intentionally excluded dataset records are not counted as missing/failed responses:

```bash
openbench evaluate   --dataset datasets/reasoning/sample.jsonl   --responses legacy_12_responses.json   --ids-file legacy_reasoning_ids.txt   --output results/
```

### Paste Answers from a Chat Window (`paste`)

*v0.6.0.* Without an API key, copy each task into a chat and paste the answers back. They are stored as a run. See [Paste answers from a chat](paste_answers.md).

```bash
openbench paste --tasks my_tasks/ --model-name "Model A"
```

### Execute a Model Provider & Manage Experiment Runs (`run` / `runs`)

A `.yaml` profile needs PyYAML: `pip install "openbench-ai[config]"`.

```bash
openbench run --config configs/mock_experiment.yaml
openbench runs list
openbench runs show <RUN_ID>
openbench runs verify <RUN_ID>
openbench runs resume <RUN_ID>
openbench runs compare <RUN_ID_1> <RUN_ID_2> --output results/comparison.md
```

For a small, cheap first look at a model or a prompt, run only the first few items with `--limit`:

```bash
openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model demo --limit 5
```

The items are the first N in dataset order, after the profile's category, difficulty, tag, language and ID filters. If fewer than N are left, all of them run. Every repetition uses the same items, `--dry-run` and `--max-cost` count only those items, and `openbench runs resume` keeps to them. The first items of a file often share a category or difficulty, so read the scores as a quick check, not as the result for the whole dataset.

Preview how many model requests a run would make without calling a provider or writing cache, experiment, or report files:

```bash
openbench run --dataset datasets/reasoning/sample.jsonl --provider mock --model demo --repetitions 3 --dry-run
```

The total is the number of items kept by the profile's filters (all items when none are set) and by `--limit`, multiplied by repetitions. Cached answers are not looked up during a dry run, so a normal run can make fewer requests. When a metric uses a judge model, such as `llm_judge` or `checklist_solved`, the summary also prints the most judge calls the run can make. Empty and invalid responses are not sent to the judge. The cost ceiling [includes the judge](performance_monitoring.md#the-judge-is-part-of-the-ceiling) when the judge has prices. When token prices are given via `--prompt-cost-per-1k`/`--completion-cost-per-1k` or `performance.pricing` in a profile, the summary also prints an estimated cost ceiling using prompt tokens counted locally from above (including the system prompt, when one is set) and `max_tokens` per completion.
