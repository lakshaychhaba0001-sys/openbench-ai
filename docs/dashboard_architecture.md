# Data formats for your own dashboard

OpenBench has a read-only dashboard, `openbench serve`, and makes HTML reports: see [HTML reports and dashboard](dashboard.md). To show results in a page or a tool of your own, read the JSON files described here. Their fields are only added to, so what you build keeps working.

---

## 1. Core Data Contracts

1. **Single-Model Evaluation Contract (`EvaluationResult.to_dict()`)**:
   - Contains `evaluation_id`, `project_version`, `evaluation_timestamp`, `dataset` (with SHA-256 `checksum`), `model`, `aggregate_results`, `category_breakdown`, `difficulty_breakdown`, `missing_breakdown`, `invalid_response_breakdown`, `performance_summary`, `individual_results`, and `reproducibility_card`.
2. **Multi-Model Comparison Contract (`ComparisonResult.to_dict()`)**:
   - Contains `comparison_timestamp`, `dataset_name`, `metrics_compared`, `models`, `highest_by_metric`, `category_comparison`, `difficulty_comparison`, `score_differences`, and `relative_performance`.
3. **Longitudinal History Contract (`results/history.jsonl`)**:
   - Append-only JSONL stream of `HistoryEntry` objects indexed by `evaluation_id`.

---

## 2. If you build your own page

- **Read only.** Take `results/*.json` and `results/history.jsonl` as your source and leave them as they are.
- **Keep it safe.**
  - `ReportGenerator.build_reproducibility_card()` automatically redacts any configuration key containing `"key"`, `"token"`, `"secret"`, `"password"`, `"credential"`, or `"auth"`.
  - Escape every `model_response` and `prompt` before you put it on a page. A model's answer can hold HTML that would otherwise run in the reader's browser.
