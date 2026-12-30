# Backward compatibility

Commands, public Python names, stored runs, datasets and scores of an older version keep working in the next one. When a release has to make an exception, mostly for safety, the [changelog](https://github.com/lakshaychhaba0001-sys/openbench-ai/blob/main/CHANGELOG.md) names it. Tests check this against lists and outputs kept from the older versions.

This page lists what is kept from the first version, `v0.1.0`. The [v0.3 page](v0_3_compatibility.md) lists what changed in `v0.3.1`.

---

## 1. Preserved Public Python APIs

All `v0.1.0` import paths continue to work identically:

- `openbench`:
  - `__version__`
  - `Dataset`, `DatasetLoader`, `DatasetRecord`
  - `Evaluator`, `EvaluationConfig`, `EvaluationResult`, `ItemEvaluationResult`, `ModelResponseSet`, `ResponseItem`, `ResponseLoader`
  - `ModelComparator`, `ComparisonResult`
  - `ReportGenerator`
  - `OpenBenchError`, `DatasetValidationError`, `EmptyDatasetError`, `ResponseValidationError`, `MetricError`, `ConfigurationError`
- `openbench.metrics`:
  - `METRIC_REGISTRY`, `BaseMetric`, `MetricResult`, `AggregateMetricResult`
  - `NormalizationConfig`, `normalize_text`
  - `ExactMatchMetric`, `AccuracyMetric`, `KeywordCoverageMetric`
  - `create_metric`, `register_metric`

---

## 2. Preserved CLI Commands & Arguments

Every `v0.1.0` command works with its exact `v0.1.0` syntax and exit code semantics (`0` success, `1` validation/runtime error, `2` CLI usage error):

- `openbench --version`
- `openbench validate-dataset datasets/reasoning/sample.jsonl`
- `openbench evaluate --dataset datasets/reasoning/sample.jsonl --responses examples/sample_responses.json --metrics exact_match accuracy keyword_coverage --output results/`
- `openbench compare --results results/model_a.json --results results/model_b.json --output results/comparison.md`

---

## 3. Preserved Input Schemas & Built-in Datasets

- **Dataset JSONL Schema**: Only `id`, `category`, `prompt`, and `expected_answer` are required, and since v0.6.0 a record with a [checklist](checklists.md) can leave out `expected_answer`. All `v0.2.0` metadata fields (`language`, `source`, `version`, `rationale`, `required_keys`, `field_types`, `expected_schema`) are optional.
- **Original 48 Examples**: All 48 evaluation examples from `v0.1.0` (`reasoning_001`–`012`, `coding_001`–`012`, `instruction_001`–`012`, `safety_001`–`012`) are preserved verbatim in their original files.
- **Response JSON Schema**: `model_name`, `model_version`, and `responses: [{"id": ..., "response": ...}]` work unchanged. New telemetry fields (`latency_ms`, `token_usage`, `model_provider`, `inference_config`) are strictly optional.

---

## 4. Preserved Metric Behavior

- `exact_match`, `accuracy`, and `keyword_coverage` (including its `keyword_match` alias) retain their exact normalization defaults (`strip_whitespace=True`, `case_sensitive=False`, `collapse_whitespace=True`, `strip_punctuation=False`) and scoring formulas.
- Missing responses continue to be penalized as `0.0` in aggregate scores (`total_score_sum / total_dataset_items`) while recording `evaluated_only_score` in `details`.

---

## 5. Preserved Report Schemas

- `EvaluationResult.from_dict()` reads the JSON reports of every version since `v0.1.0`.
- All `v0.1.0` top-level JSON report keys (`project_version`, `evaluation_timestamp`, `dataset`, `model`, `configuration`, `metrics_used`, `aggregate_results`, `individual_results`, `missing_responses`, `unknown_response_ids`, `warnings`, `limitations`, `reproducibility_card`) remain intact.

---

## 6. Deprecations

**None.** No API, CLI option or schema field of `v0.1.0` has been removed.
