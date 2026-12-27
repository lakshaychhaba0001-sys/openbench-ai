# Local Result History & Longitudinal Tracking

OpenBench AI `v0.2.0` includes a lightweight, zero-server evaluation history store (`openbench.history.ResultHistoryStore`) backed by an append-only JSONL file (`results/history.jsonl` by default).

---

## 1. Stored History Fields (`HistoryEntry`)

Each recorded evaluation run appends a single JSON object containing:
- `evaluation_id` (unique identifier, e.g., `eval_a1b2c3d4e5f6`)
- `timestamp` (UTC ISO-8601 timestamp)
- `model_name` and `model_version`
- `dataset_name`, `dataset_version`, and `dataset_checksum` (SHA-256)
- `metric_configuration`
- `openbench_version`
- `result_summary` (mapping of metric names to aggregate scores)
- `total_items`, `evaluated_items`, and `missing_responses_count`
- `report_path`
- `metric_versions` (v0.6.0: the version of each metric that marked the answers)

---

## 2. CLI History Commands

```bash
# Record a run into history during evaluation
openbench evaluate   --dataset datasets/reasoning/sample.jsonl   --responses examples/sample_responses.json   --history-file results/history.jsonl   --output results/

# List all recorded runs (or filter by --model / --dataset)
openbench history list --store results/history.jsonl

# Inspect a specific evaluation run by ID
openbench history show eval_a1b2c3d4e5f6 --store results/history.jsonl

# Show how every shared metric changed between two recorded evaluations
# (--format text, json, markdown or html)
openbench history compare eval_a1b2c3d4e5f6 eval_f6e5d4c3b2a1 --store results/history.jsonl
```

`history compare BASELINE_ID LATEST_ID` prints the baseline score, the latest score and the change
(latest minus baseline) for every metric both entries have. Metrics that only one entry has are
listed separately, without a change. An unknown ID is an error (exit code 1). The change is a
descriptive difference between two recorded results, not a significance test; use
`openbench analyze` for a paired comparison.

Since v0.6.0 it warns when the change can come from something else than the model: other versions or settings of a
metric, a changed task file, or another number of tasks. The JSON then has the sentences in `warnings`. Older
entries don't say which versions of the metrics they used, so for two different OpenBench versions the warning says
just that.

To write a self-contained HTML page, use `--output comparison.html` (or `.htm`); `.json` and
`.md` select JSON and Markdown respectively, and an explicit `--format` overrides the suffix.
Without a format or a recognized output suffix, the default is still text.

---

## 3. Programmatic Historical Comparison

Use `ModelComparator.compare_history([run_v1, run_v2])` to compute chronological score deltas between an earlier baseline run and the latest evaluation run.
