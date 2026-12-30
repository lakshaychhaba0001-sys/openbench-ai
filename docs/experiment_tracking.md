# Experiment Management & Run Storage

Every run is stored in a folder of its own, `experiments/run_<id>/`, with all that is needed to read, check and continue it. In Python, `ExperimentManager` (`openbench.experiments`) does this.

---

## 1. Run Directory Structure

Every experiment run creates a dedicated directory containing 7 standardized artifacts:

```text
experiments/
└── run_a1b2c3d4e5f6/
    ├── config.json          # Full experiment, dataset, metric, generation, and execution config
    ├── model_metadata.json  # Provider name, model name, revision, mock flag, and execution origin
    ├── responses.json       # Standardized model responses (compatible with `openbench evaluate`)
    ├── evaluation.json      # Complete EvaluationResult with category and difficulty breakdowns
    ├── performance.json     # Latency percentiles (P50/P95/P99), throughput, retries, and token usage
    ├── reproducibility.json # SHA-256 checksums for all files, dataset, and configurations
    └── logs.jsonl           # Per-request execution event stream
```

---

## 2. CLI Experiment Lifecycle Commands

A `.yaml` profile needs PyYAML: `pip install "openbench-ai[config]"`.

```bash
# 1. Create and execute a new run
openbench run --config configs/mock_experiment.yaml

# 2. List all stored runs (optionally filter by --status, --provider, --model or --dataset)
openbench runs list

# 3. Inspect a specific run's summary and integrity status
openbench runs show run_a1b2c3d4e5f6

# 4. Verify SHA-256 checksums and provenance of all artifacts in a run
openbench runs verify run_a1b2c3d4e5f6

# 5. Resume an interrupted or partial run (skips already completed items)
openbench runs resume run_a1b2c3d4e5f6

# 6. Compare two or more runs side-by-side
openbench runs compare run_a1b2c3d4e5f6 run_998877665544 --output results/run_comparison.md
```

`runs list` shows the date of each run, and `runs show` its date and time (UTC).

**A score says how many answers it rests on** if some have none. A judge can fail, and then the score is
the mean over the answers it did mark. `run`, `runs resume`, `runs list` and `runs show` write that beside the
score, and "no marks" if there are none:

```text
scores={'checklist_solved': 1.0 (5 of 60 marked), 'checklist': no marks}
```

- `run` and `runs resume` also say why marks are missing, with the first error, print the command that asks
  the judge only for those, and end with exit code 1.
- Metrics without a judge that leave out tasks, such as `number_match`, show "5 of 60 scored". That is no
  fault, so the exit code stays 0.
- With `--format json`, a run whose metrics can leave answers out has a field `scored_answers`, such as
  `{"checklist": {"scored": 5, "answered": 60}}`. The other fields are as before. In
  `runs list --wide --format csv`, a score without any mark is empty.

Terminal output from `openbench runs compare` (`--format text` and `--format markdown`) also prints a **Tokens and estimated cost** section per run ID after the comparison (`json`, `csv`, and `--output` files are unchanged).

## Lineage and repeat groups

New runs record a `lineage` block in `config.json` and `reproducibility.json` (schema `0.4.0`). It holds the experiment and parent IDs, repeat group, repetition index and count, seeds and seed status, selected record IDs, per-record content hashes and cache provenance.

`openbench run --repetitions N` creates a repeat group (`grp_<id>`) with a rebuildable index file `experiments/grp_<id>.json`. `runs list --group`, `runs show grp_...`, `runs verify grp_...` and `runs resume grp_...` operate on groups.

Use `openbench runs delete RUN_ID [RUN_ID ...]` to remove stored runs. It lists the runs and asks for confirmation; use `--yes` for non-interactive deletion. All IDs are checked before deletion, and repeat-group indexes are rebuilt for deleted members.

Runs from older versions, back to v0.3.0, stay readable and are never rewritten. See [repeated_runs.md](repeated_runs.md) and [reproducibility.md](reproducibility.md).
