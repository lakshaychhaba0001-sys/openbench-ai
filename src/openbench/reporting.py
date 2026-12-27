"""Report generation (JSON, Markdown, CSV, and Benchmark Reproducibility Card) for OpenBench AI."""

from __future__ import annotations

import csv
import io
import json
import platform
import re
from pathlib import Path
from typing import Any

from openbench.compare_notes import CSV_COLUMN, highest_note, unfair_notes
from openbench.comparison import ComparisonResult, no_result_column
from openbench.evaluator import EvaluationResult
from openbench.filewrite import write_text
from openbench.places import file_name, map_settings
from openbench.points import (
    MISSED_POINTS_SHOWN,
    NOT_MARKED,
    compare_missed_points,
    evidence,
    marks_by_metric,
    point_label,
    point_summary,
    shorten,
    task_list,
)
from openbench.security import csv_safe, redact_sensitive_data

#: Where an HTML tag or a link in angle brackets begins.
_TAG_START = re.compile(r"<(?=[A-Za-z/!?])")


def _one_line(value: Any) -> str:
    text = str(value) if value is not None else ""
    return text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def _markdown_line(value: Any) -> str:
    """A value for a line of text: links, pictures and HTML tags in it show as they are written."""
    return _TAG_START.sub("&lt;", _one_line(value)).replace("](", r"]\(")


def escape_markdown_cell(value: Any) -> str:
    """Keep a table cell valid: escape pipe characters (`|`) and newlines.

    Since v0.6.0, links, pictures and HTML tags in the value show as they are written, because a
    viewer would load a picture as soon as the report is opened. For a value in backticks, use
    :func:`markdown_code`.
    """
    return _markdown_line(value).replace("|", r"\|")


def markdown_code(value: Any, *, in_table: bool = True) -> str:
    """Return a value as a code span on one line. Nothing in it can end the span (v0.6.0)."""
    text = _one_line(value)
    if in_table:
        text = text.replace("|", r"\|")
    if "`" not in text:
        return f"`{text}`"
    fence = "`" * (1 + max(map(len, re.findall("`+", text))))
    return f"{fence} {text} {fence}"


def _plain_cell(value: Any) -> str:
    """Escape a table cell so that text from a task or a model shows as written, with no formatting."""
    text = re.sub(r"([\\`*_\[\]<>~])", r"\\\1", str(redact_sensitive_data(value)))
    return _one_line(text).replace("|", r"\|")  # links and tags are taken care of above


class _SafeCsvWriter:
    """csv.writer wrapper that neutralises formula-like text cells (v0.4.0 security fix)."""

    def __init__(self, writer: Any) -> None:
        self._writer = writer

    def writerow(self, row: list[Any]) -> Any:
        return self._writer.writerow([csv_safe(cell) for cell in row])


def _without_full_paths(payload: dict[str, Any]) -> dict[str, Any]:
    """An evaluation as it is saved: files by name only, since a full path can hold a person's name."""
    out = {**payload, **{part: map_settings(payload[part], file_name) for part in ("configuration", "metrics_used")}}
    for part in ("dataset", "id_filter"):
        if isinstance(out.get(part), dict) and "source_path" in out[part]:
            out[part] = {**out[part], "source_path": file_name(out[part]["source_path"])}
    return out


class ReportGenerator:
    """Generates machine-readable JSON, CSV, and human-readable Markdown evaluation reports."""

    @staticmethod
    def to_json(result: EvaluationResult | ComparisonResult, indent: int = 2) -> str:
        """Serialize an EvaluationResult or ComparisonResult to a formatted JSON string."""
        payload = redact_sensitive_data(result.to_dict())
        if isinstance(result, EvaluationResult):
            payload = _without_full_paths(payload)
            payload["reproducibility_card"] = ReportGenerator.build_reproducibility_card(result)
        return json.dumps(payload, indent=indent, sort_keys=False) + "\n"

    @staticmethod
    def save_json(result: EvaluationResult | ComparisonResult, output_path: str | Path) -> Path:
        """Write JSON report to disk and return the resolved path."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_text(target, ReportGenerator.to_json(result))
        return target

    @staticmethod
    def to_csv(
        result: EvaluationResult | ComparisonResult,
        mode: str = "individual",
    ) -> str:
        """Serialize an EvaluationResult or ComparisonResult to CSV format."""
        buf = io.StringIO()
        writer = _SafeCsvWriter(csv.writer(buf))

        if isinstance(result, ComparisonResult):
            headers = [
                "model_name",
                "model_version",
                "dataset_name",
                "evaluated_items",
                "total_dataset_items",
                "missing_responses_count",
                *result.metrics_compared,
            ]
            if result.weights_used is not None:
                headers.append("weighted_score")
            notes = " ".join(unfair_notes(result.warnings))
            if notes:
                headers.append(CSV_COLUMN)
            writer.writerow(headers)

            for entry in result.models:
                row: list[Any] = [
                    entry.model_name,
                    entry.model_version,
                    entry.dataset_name,
                    entry.evaluated_items,
                    entry.total_dataset_items,
                    entry.missing_responses_count,
                ]
                for m_name in result.metrics_compared:
                    sc = entry.metric_scores.get(m_name)
                    row.append(f"{sc:.6f}" if sc is not None else "")
                if result.weights_used is not None:
                    row.append(
                        f"{entry.weighted_score:.6f}"
                        if entry.weighted_score is not None
                        else ""
                    )
                if notes:
                    row.append(redact_sensitive_data(notes))
                writer.writerow(row)
            return buf.getvalue()

        if mode == "aggregate":
            writer.writerow(
                [
                    "evaluation_id",
                    "model_name",
                    "model_version",
                    "dataset_name",
                    "metric_name",
                    "metric_version",
                    "score",
                    "passed_items",
                    "evaluated_items",
                    "total_items",
                ]
            )
            ds_name = result.dataset_summary.get("name", "unknown")
            for m_name, agg in result.aggregate_results.items():
                writer.writerow(
                    [
                        result.evaluation_id,
                        result.model_name,
                        result.model_version,
                        ds_name,
                        m_name,
                        agg.metric_version,
                        f"{agg.score:.6f}",
                        agg.passed_items,
                        agg.evaluated_items,
                        agg.total_items,
                    ]
                )
            return buf.getvalue()

        metric_names = list(result.aggregate_results.keys())
        headers = [
            "id",
            "category",
            "difficulty",
            "status",
            "is_valid_response",
            "latency_ms",
        ]
        for m_name in metric_names:
            headers.extend([f"{m_name}_score", f"{m_name}_passed"])
        headers.extend(["expected_answer", "model_response"])
        writer.writerow(headers)

        for item in result.individual_results:
            row = [
                item.id,
                item.category,
                item.difficulty,
                item.status,
                item.is_valid_response,
                f"{item.latency_ms:.3f}" if item.latency_ms is not None else "",
            ]
            for m_name in metric_names:
                m_res = item.metrics.get(m_name)
                if m_res is not None:
                    row.extend([f"{m_res.score:.6f}", m_res.passed])
                else:
                    row.extend(["", ""])
            row.extend([item.expected_answer, item.model_response or ""])
            writer.writerow(row)
        return buf.getvalue()

    @staticmethod
    def save_csv(
        result: EvaluationResult | ComparisonResult,
        output_path: str | Path,
        mode: str = "individual",
    ) -> Path:
        """Write CSV report to disk and return the resolved path."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_text(target, ReportGenerator.to_csv(result, mode=mode), newline="")
        return target

    @staticmethod
    def build_reproducibility_card(result: EvaluationResult) -> dict[str, Any]:
        """Construct the structured Benchmark Reproducibility Card data dictionary."""
        ds = result.dataset_summary
        safe_inference_cfg = redact_sensitive_data(result.inference_config)
        safe_eval_cfg = map_settings(redact_sensitive_data(result.config), file_name)

        card: dict[str, Any] = {
            "evaluation_id": result.evaluation_id,
            "model_name": result.model_name,
            "model_version": result.model_version,
            "model_provider": result.model_provider,
            "dataset_name": ds.get("name", "unknown"),
            "dataset_identifier": ds.get("name", "unknown"),
            "dataset_version": ds.get("version", "0.1.0"),
            "dataset_source": file_name(ds.get("source_path", "unknown")),
            "dataset_checksum": ds.get("checksum", "unknown"),
            "metrics": [
                {"name": m.get("name"), "version": m.get("version", "0.1.0")}
                for m in result.metrics_used
            ],
            "metric_configurations": map_settings(redact_sensitive_data(list(result.metrics_used)), file_name),
            "evaluation_timestamp": result.evaluation_timestamp,
            "python_version": platform.python_version(),
            "openbench_version": result.project_version,
            "operating_system": f"{platform.system()} {platform.release()}",
            "evaluation_configuration": safe_eval_cfg,
            "inference_configuration": safe_inference_cfg,
            "number_of_test_cases": result.total_dataset_items,
            "evaluated_test_cases": result.evaluated_items_count,
            "missing_responses": result.missing_responses_count,
            "warnings": [redact_sensitive_data(w) for w in result.warnings],
            "results": {
                m_name: round(agg.score, 6)
                for m_name, agg in result.aggregate_results.items()
            },
            "known_limitations": list(result.limitations),
        }
        if result.id_filter_summary is not None:
            card["selected_ids_count"] = result.id_filter_summary.get("selected_ids_count")
            card["excluded_ids_count"] = result.id_filter_summary.get("excluded_ids_count")
            card["selected_ids_checksum"] = result.id_filter_summary.get("selected_ids_checksum")
        return card

    @staticmethod
    def format_reproducibility_card_markdown(result: EvaluationResult) -> str:
        """Render the Benchmark Reproducibility Card as a self-contained Markdown section."""
        card = ReportGenerator.build_reproducibility_card(result)
        metrics_str = ", ".join(
            f"{markdown_code(m['name'])} (v{escape_markdown_cell(m['version'])})"
            for m in card["metrics"]
        )
        results_str = ", ".join(
            f"**{escape_markdown_cell(k)}**: {v:.4f} ({v * 100:.2f}%)"
            for k, v in card["results"].items()
        )
        norm_cfg = card["evaluation_configuration"].get("normalization", {})
        norm_summary = (
            f"strip_whitespace={norm_cfg.get('strip_whitespace', True)}, "
            f"case_sensitive={norm_cfg.get('case_sensitive', False)}, "
            f"collapse_whitespace={norm_cfg.get('collapse_whitespace', True)}, "
            f"strip_punctuation={norm_cfg.get('strip_punctuation', False)}"
        )

        esc_model = markdown_code(card["model_name"])
        esc_mver = markdown_code(card["model_version"])
        esc_prov = markdown_code(card["model_provider"])
        esc_ds = markdown_code(card["dataset_name"])
        esc_dver = markdown_code(card["dataset_version"])
        esc_dsrc = markdown_code(card["dataset_source"])

        lines = [
            "## Benchmark Reproducibility Card",
            "",
            "| Field | Value |",
            "| :--- | :--- |",
            f"| **Evaluation ID** | {markdown_code(card['evaluation_id'])} |",
            f"| **Model Name & Version** | {esc_model} (v{esc_mver}) |",
            f"| **Model Provider** | {esc_prov} |",
            f"| **Dataset Name & Version** | {esc_ds} (v{esc_dver}) |",
            f"| **Dataset Source Path** | {esc_dsrc} |",
            f"| **Dataset SHA-256 Checksum** | {markdown_code(card['dataset_checksum'])} |",
        ]
        if "selected_ids_checksum" in card:
            lines.append(
                f"| **ID Filter (Selected / Excluded)** | {card['selected_ids_count']} selected, "
                f"{card['excluded_ids_count']} excluded (SHA-256: `{card['selected_ids_checksum']}`) |"
            )
        lines.extend(
            [
                f"| **Metrics & Versions** | {metrics_str} |",
                f"| **Evaluation Timestamp (UTC)** | {markdown_code(card['evaluation_timestamp'])} |",
                f"| **Python Environment** | Python {markdown_code(card['python_version'])} on {markdown_code(card['operating_system'])} |",
                f"| **OpenBench AI Version** | `v{escape_markdown_cell(card['openbench_version'])}` |",
                f"| **Normalization Config** | {markdown_code(norm_summary)} |",
                f"| **Number of Test Cases** | {card['number_of_test_cases']} total ({card['evaluated_test_cases']} evaluated, {card['missing_responses']} missing) |",
                f"| **Aggregate Results** | {results_str} |",
                "",
                "### Known Limitations",
            ]
        )
        for lim in card["known_limitations"]:
            lines.append(f"- {lim}")
        return "\n".join(lines)

    @staticmethod
    def to_markdown(result: EvaluationResult) -> str:
        """Generate a comprehensive human-readable Markdown report for an EvaluationResult."""
        def code(value: Any) -> str:
            return markdown_code(value, in_table=False)

        ds = result.dataset_summary
        lines: list[str] = [
            f"# OpenBench AI Evaluation Report: {_markdown_line(result.model_name)} (v{_markdown_line(result.model_version)})",
            "",
            "## Evaluation Summary",
            "",
            f"- **Evaluation ID**: {code(result.evaluation_id)}",
            f"- **Model**: {code(result.model_name)} (version {code(result.model_version)}, provider {code(result.model_provider)})",
            f"- **Dataset**: {code(ds.get('name', 'unknown'))} (version {code(ds.get('version', '0.1.0'))})",
            f"- **Evaluation Timestamp**: `{result.evaluation_timestamp}`",
            f"- **OpenBench AI Version**: `v{result.project_version}`",
            f"- **Test Cases Evaluated**: {result.evaluated_items_count} / {result.total_dataset_items} "
            f"(Missing responses: {result.missing_responses_count})",
        ]
        if result.id_filter_summary is not None:
            idf = result.id_filter_summary
            lines.append(
                f"- **ID Filter Applied**: {idf['selected_ids_count']} selected, "
                f"{idf['excluded_ids_count']} excluded "
                f"(Selected IDs SHA-256: `{idf['selected_ids_checksum']}`)"
            )

        lines.extend(
            [
                "",
                "## Dataset Details",
                "",
                f"- **Source Path**: {code(file_name(ds.get('source_path', 'unknown')))}",
                f"- **SHA-256 Checksum**: {code(ds.get('checksum', 'unknown'))}",
                f"- **Total Records**: {ds.get('total_records', 0)}",
                f"- **Categories**: {', '.join(f'{code(k)} ({v})' for k, v in ds.get('categories', {}).items()) or 'N/A'}",
                f"- **Difficulty Breakdown**: {', '.join(f'{code(k)} ({v})' for k, v in ds.get('difficulties', {}).items()) or 'N/A'}",
                "",
                "## Model Details",
                "",
                f"- **Model Name**: {code(result.model_name)}",
                f"- **Model Version**: {code(result.model_version)}",
                f"- **Model Provider**: {code(result.model_provider)}",
                f"- **Evaluated Items**: {result.evaluated_items_count}",
                f"- **Missing Responses**: {result.missing_responses_count}",
                f"- **Unknown Response IDs Ignored**: {len(result.unknown_response_ids)}",
                "",
                "## Metric Results",
                "",
                "| Metric | Version | Aggregate Score | Percentage | Passed Items | Evaluated Items | Total Items |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )

        for m_name, agg in result.aggregate_results.items():
            pct = agg.score * 100.0
            lines.append(
                f"| {markdown_code(m_name)} | {markdown_code(agg.metric_version)} | "
                f"{agg.score:.4f} | {pct:.2f}% | "
                f"{agg.passed_items} | {agg.evaluated_items} | {agg.total_items} |"
            )

        metric_cols = list(result.aggregate_results.keys())
        if result.category_breakdown:
            lines.extend(["", "## Category-Wise Breakdown", ""])
            header = "| Category | Evaluated / Total | Missing | " + " | ".join(
                markdown_code(m) for m in metric_cols
            ) + " |"
            sep = "| :--- | ---: | ---: | " + " | ".join("---:" for _ in metric_cols) + " |"
            lines.extend([header, sep])
            for cat_name, c_info in result.category_breakdown.items():
                m_cells = [
                    "n/a"
                    if c_info["metrics"].get(m, 0.0) is None
                    else f"{c_info['metrics'].get(m, 0.0) * 100:.2f}% ({c_info['metrics'].get(m, 0.0):.4f})"
                    for m in metric_cols
                ]
                lines.append(
                    f"| {markdown_code(cat_name)} | {c_info['evaluated_items']} / {c_info['total_items']} | "
                    f"{c_info['missing_items']} | " + " | ".join(m_cells) + " |"
                )

        if result.difficulty_breakdown:
            lines.extend(["", "## Difficulty-Wise Breakdown", ""])
            header = "| Difficulty | Evaluated / Total | Missing | " + " | ".join(
                markdown_code(m) for m in metric_cols
            ) + " |"
            sep = "| :--- | ---: | ---: | " + " | ".join("---:" for _ in metric_cols) + " |"
            lines.extend([header, sep])
            for diff_name, d_info in result.difficulty_breakdown.items():
                m_cells = [
                    "n/a"
                    if d_info["metrics"].get(m, 0.0) is None
                    else f"{d_info['metrics'].get(m, 0.0) * 100:.2f}% ({d_info['metrics'].get(m, 0.0):.4f})"
                    for m in metric_cols
                ]
                lines.append(
                    f"| {markdown_code(diff_name)} | {d_info['evaluated_items']} / {d_info['total_items']} | "
                    f"{d_info['missing_items']} | " + " | ".join(m_cells) + " |"
                )

        lines.extend(ReportGenerator._points_markdown(result))

        if result.warnings:
            lines.extend(["", "## Warnings", ""])
            for warn in result.warnings:
                lines.append(f"- **Warning**: {_markdown_line(redact_sensitive_data(warn))}")

        if result.statistics:
            lines.extend(ReportGenerator._statistics_markdown(result.statistics))

        lines.extend(["", "## Limitations", ""])
        for lim in result.limitations:
            lines.append(f"- {lim}")

        from openbench.reporting_v040 import report_doc_markdown

        lines.extend(
            ["", ReportGenerator.format_reproducibility_card_markdown(result), "", report_doc_markdown("evaluation"), ""]
        )
        return "\n".join(lines)

    @staticmethod
    def _points_markdown(result: EvaluationResult) -> list[str]:
        """v0.6.0: why answers passed or failed. Empty for a result without checklist marks."""
        summary = point_summary(result)
        if summary is None:
            return []
        from openbench.reporting_v040 import MD_DISPLAY_LIMIT

        answers = marks_by_metric(result)[summary["metric"]]
        judge = f" by {markdown_code(summary['judge'], in_table=False)}" if summary["judge"] else ""
        counts = [f"{summary['solved']} solved", f"{summary['not_solved']} not solved"]
        if summary["no_result"]:
            counts.append(f"{summary['no_result']} with no result, because a point that decides it couldn't be marked")
        if summary["tasks"] > len(answers):
            counts.append(f"{summary['tasks'] - len(answers)} with no answer")
        lines = [
            "",
            "## Points",
            "",
            f"Marked{judge}. Of {summary['tasks']} task(s): {', '.join(counts)}.",
            "",
            "### Points missed most often",
            "",
        ]
        missed = [row for row in summary["points"] if row["missed"]]
        if missed:
            lines.extend(["| Point | Missed | Not marked | Marks lost | Missed in |", "| :--- | ---: | ---: | ---: | :--- |"])
            for row in missed[:MISSED_POINTS_SHOWN]:
                lines.append(
                    f"| {_plain_cell(point_label(row, 90))} | {row['missed']} of {row['marked']} | "
                    f"{row['not_marked']} | {row['marks_lost']} | {_plain_cell(task_list(row['missed_in']))} |"
                )
            if len(missed) > MISSED_POINTS_SHOWN:
                lines.extend(["", f"The first {MISSED_POINTS_SHOWN} of {len(missed)} missed points are shown."])
        else:
            lines.append("No marked answer missed a point.")
        if summary["not_judged"]:
            lines.extend(["", f"{summary['not_judged']} empty or invalid answer(s) had no point marked and aren't in these counts."])

        lines.extend(["", "### Each answer", "", "| Task | Result | Marks | Why |", "| :--- | :--- | ---: | :--- |"])
        order: dict[bool | None, int] = {False: 0, None: 1, True: 2}
        ranked = sorted(answers.items(), key=lambda entry: order[entry[1]["solved"]])
        for task_id, marks in ranked[:MD_DISPLAY_LIMIT]:
            solved = {True: "Solved", False: "Not solved", None: "No result"}[marks["solved"]]
            lines.append(
                f"| {markdown_code(task_id)} | {solved} | {marks['marks_earned']} of {marks['marks_available']} | "
                f"{'; '.join(ReportGenerator._reasons(marks))} |"
            )
        if len(ranked) > MD_DISPLAY_LIMIT:
            lines.extend(["", f"The first {MD_DISPLAY_LIMIT} of {len(ranked)} answers are shown, unsolved ones first."])
        lines.extend(["", "For a stored run, `openbench runs show RUN_ID --item TASK_ID` shows one answer with all its points."])
        return lines

    @staticmethod
    def _reasons(marks: dict[str, Any]) -> list[str]:
        """What held an answer back, must-pass points first, as escaped Markdown."""
        if marks.get("judged") is False:
            return ["Empty or invalid answer"]
        broken, missed, not_marked = [], [], []
        for point in marks["points"]:
            label = _plain_cell(point_label(point, 90))
            if point["kept"] is None:
                reason = NOT_MARKED.get(str(point.get("reason")), "no decision")
                not_marked.append(f"Not marked: {label} ({reason})")
            elif not point["kept"]:
                quote = evidence(point)
                proof = f' (in the answer: "{_plain_cell(shorten(quote, 90))}")' if quote else ""
                if point.get("must_pass"):
                    broken.append(f"**Broken:** {label}{proof}")
                else:
                    missed.append(f"Missed: {label}{proof}")
        return [*broken, *missed, *not_marked] or ["Every point kept"]

    @staticmethod
    def _statistics_markdown(stats: dict[str, Any]) -> list[str]:
        """v0.4.0 optional statistics section (only when `--confidence-intervals` was used)."""
        level = f"{round(float(stats.get('confidence_level', 0.95)) * 100, 3):g}%"
        lines = [
            "",
            "## Confidence Intervals (v0.4.0, opt-in)",
            "",
            f"Percentile bootstrap over items; {stats.get('resamples')} resamples; analysis seed "
            f"{stats.get('analysis_seed')}. Intervals are not adjusted for multiple comparisons.",
            "",
            f"| Metric | Headline (missing = 0) | {level} CI | n | Evaluated only | {level} CI | n |",
            "| :--- | ---: | :---: | ---: | ---: | :---: | ---: |",
        ]

        def _f(v: Any) -> str:
            return "n/a" if v is None else f"{float(v):.4f}"

        for name, block in stats.get("metrics", {}).items():
            h, e = block.get("headline", {}), block.get("evaluated_only", {})
            lines.append(
                f"| {markdown_code(name)} | {_f(h.get('estimate'))} | [{_f(h.get('lower'))}, {_f(h.get('upper'))}] | "
                f"{h.get('sample_count')} | {_f(e.get('estimate'))} | [{_f(e.get('lower'))}, {_f(e.get('upper'))}] | {e.get('sample_count')} |"
            )
        lines.extend(["", f"_{stats.get('interpretation', '')}_"])
        return lines

    @staticmethod
    def comparison_to_markdown(comparison: ComparisonResult) -> str:
        """Generate a readable Markdown report for a multi-model ComparisonResult."""
        lines: list[str] = [
            f"# OpenBench AI Model Comparison Report: {comparison.dataset_name}",
            "",
            "## Comparison Summary",
            "",
            f"- **Dataset**: {markdown_code(comparison.dataset_name, in_table=False)} ({comparison.total_dataset_items} test cases)",
            f"- **Models Compared**: {len(comparison.models)}",
            f"- **Metrics Evaluated**: {', '.join(f'`{m}`' for m in comparison.metrics_compared)}",
            f"- **Comparison Timestamp**: `{comparison.comparison_timestamp}`",
            "",
        ]
        notes = unfair_notes(comparison.warnings)
        for note in notes:
            lines += [f"**Warning:** {_markdown_line(redact_sensitive_data(note))}", ""]
        lines += ["## Model Comparison Table", ""]

        extra_metrics = [
            m for m in comparison.metrics_compared
            if m not in {"exact_match", "accuracy", "keyword_coverage"}
        ]
        headers = [
            "Model",
            "Version",
            "Evaluated / Total",
            "Missing",
            "Exact Match",
            "Accuracy",
            "Keyword Coverage",
            *[markdown_code(m) for m in extra_metrics],
        ]
        if comparison.weights_used is not None:
            headers.append("User-Weighted Score")

        aligns = [":---", ":---", "---:", "---:", "---:", "---:", "---:", *["---:" for _ in extra_metrics]]
        if comparison.weights_used is not None:
            aligns.append("---:")

        no_result = no_result_column(comparison.models)
        if no_result is not None:
            headers.append("Without a result")
            aligns.append(":---")

        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(aligns) + " |")

        for index, entry in enumerate(comparison.models):
            em = (
                f"{entry.exact_match_score * 100:.2f}% ({entry.exact_match_score:.4f})"
                if entry.exact_match_score is not None
                else "N/A"
            )
            acc = (
                f"{entry.accuracy_score * 100:.2f}% ({entry.accuracy_score:.4f})"
                if entry.accuracy_score is not None
                else "N/A"
            )
            kw = (
                f"{entry.keyword_coverage_score * 100:.2f}% ({entry.keyword_coverage_score:.4f})"
                if entry.keyword_coverage_score is not None
                else "N/A"
            )
            row_cells = [
                markdown_code(entry.model_name),
                markdown_code(entry.model_version),
                f"{entry.evaluated_items} / {entry.total_dataset_items}",
                str(entry.missing_responses_count),
                em,
                acc,
                kw,
            ]
            for m in extra_metrics:
                sc = entry.metric_scores.get(m)
                row_cells.append(f"{sc * 100:.2f}% ({sc:.4f})" if sc is not None else "N/A")
            if comparison.weights_used is not None:
                ws = entry.weighted_score
                row_cells.append(f"{ws * 100:.2f}% ({ws:.4f})" if ws is not None else "N/A")
            if no_result is not None:
                row_cells.append(_plain_cell(no_result[index]))

            lines.append("| " + " | ".join(row_cells) + " |")

        lines.extend(
            [
                "",
                "## Highest Score by Metric",
                "",
                *([highest_note(notes), ""] if notes else []),
                "| Metric | Highest Score | Percentage | Margin Over Runner-Up | Leading Model(s) |",
                "| :--- | ---: | ---: | ---: | :--- |",
            ]
        )

        for m_name, leader in comparison.highest_by_metric.items():
            pct = leader.highest_score * 100.0
            models_str = ", ".join(markdown_code(m) for m in leader.leading_models)
            margin_str = f"+{leader.score_margin:.4f}" if not (len(leader.leading_models) > 1) else "Tie (0.0000)"
            lines.append(
                f"| {markdown_code(m_name)} | {leader.highest_score:.4f} | {pct:.2f}% | {margin_str} | {models_str} |"
            )

        missed = compare_missed_points([(entry.model_name, entry.checklist_points) for entry in comparison.models])
        if missed is not None:
            headers, rows, note = missed
            lines.extend(["", "## Points Missed Most Often", "", _plain_cell(note)])
            if rows:
                lines.extend(["", "| " + " | ".join(_plain_cell(h) for h in headers) + " |"])
                lines.append("| :--- |" + " ---: |" * (len(headers) - 2) + " :--- |")
                lines.extend("| " + " | ".join(_plain_cell(cell) for cell in row) + " |" for row in rows)

        if comparison.relative_performance:
            lines.extend(["", "## Relative Performance Summary", ""])
            for summary_line in comparison.relative_performance:
                lines.append(f"- {_markdown_line(summary_line)}")

        other_warnings = [w for w in comparison.warnings if w not in notes]
        if other_warnings:
            lines.extend(["", "## Warnings", ""])
            for warn in other_warnings:
                lines.append(f"- **Warning**: {_markdown_line(redact_sensitive_data(warn))}")

        lines.extend(
            [
                "",
                "## Methodology & Limitations",
                "",
                f"- {comparison.methodology_note}",
                "- Keyword coverage measures lexical overlap only and does not imply semantic correctness.",
                "- Reference-based deterministic metrics do not capture stylistic quality or open-ended reasoning depth.",
                "",
            ]
        )
        from openbench.reporting_v040 import report_doc_markdown

        lines.extend([report_doc_markdown("comparison"), ""])
        return "\n".join(lines)

    @staticmethod
    def save_markdown(
        result: EvaluationResult | ComparisonResult,
        output_path: str | Path,
    ) -> Path:
        """Write Markdown report to disk and return the resolved path."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(result, ComparisonResult):
            content = ReportGenerator.comparison_to_markdown(result)
        else:
            content = ReportGenerator.to_markdown(result)
        write_text(target, content)
        return target
