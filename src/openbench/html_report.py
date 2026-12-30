"""Self-contained HTML reports (v0.5.0, issue #18).

``openbench analyze --format html`` and ``openbench rank --format html`` render the same payload
as the JSON and Markdown reports into one HTML file: no external assets, no scripts, no new
dependencies. Every value from the payload, including model names and model output, is escaped
with :func:`html.escape`, and the page sets a restrictive Content-Security-Policy.

Differences with confidence intervals are drawn as inline SVG bars.
"""

from __future__ import annotations

import html
import math
import re
from typing import Any

from openbench.compare_notes import highest_note
from openbench.comparison import ComparisonResult, no_result_column
from openbench.cost_difference import cost_block
from openbench.gaps import warnings_once
from openbench.points import compare_missed_points
from openbench.reporting_v040 import (
    MD_DISPLAY_LIMIT,
    PREFERENCE_WARNING,
    REPORT_DOC_LINKS,
    REPORT_PAGE_DOC_LINKS,
    _annotator_table,
    _arms_table,
    _bradley_terry_summary,
    _bradley_terry_table,
    _cluster_cells,
    _preference_summary,
    _variability_summary,
    arm_names,
    fmt,
    fmt_ci,
    fmt_p,
    name_with_id,
    settings_lines,
    split_warnings,
    tests_note,
)
from openbench.reporting_v050 import NOT_TOLD_APART, told_apart
from openbench.security import redact_sensitive_data

CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src data:"

STYLE = """
:root { color-scheme: light dark; --bg:#ffffff; --fg:#1d1d1f; --muted:#5f6368; --line:#d9dce1; --accent:#2f6fde; --warn:#a05f00; --zero:#9aa0a6; --soft:#f4f6f9; }
@media (prefers-color-scheme: dark) { :root { --bg:#16181c; --fg:#e8eaed; --muted:#a0a6ad; --line:#3a3f45; --accent:#7aa7ff; --warn:#f0b35a; --zero:#6b7178; --soft:#1f2227; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 24px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 32px 0 8px; } h3 { font-size: 15px; margin: 20px 0 6px; } h4 { font-size: 14px; margin: 16px 0 4px; }
.meta { color: var(--muted); font-size: 13px; }
.banner { border:1px solid var(--warn); color: var(--warn); padding: 10px 12px; border-radius: 6px; margin: 16px 0; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin: 8px 0; }
th, td { border-bottom: 1px solid var(--line); padding: 6px 8px; text-align: left; vertical-align: top; }
th { background: var(--soft); font-weight: 600; }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
ul { padding-left: 20px; } li { margin: 2px 0; }
code { font-size: 12px; background: var(--soft); padding: 1px 4px; border-radius: 3px; }
svg text { fill: var(--muted); font-size: 11px; }
.footer { color: var(--muted); font-size: 12px; margin-top: 32px; }
"""


def esc(value: Any) -> str:
    if value is None:
        return "n/a"
    return html.escape(str(value), quote=True)


def _table(headers: list[str], rows: list[list[Any]], numeric: set[int] | None = None) -> str:
    numeric = numeric or set()
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    num_attr = ' class="num"'
    body = "".join(
        "<tr>"
        + "".join(f"<td{num_attr if i in numeric else ''}>{esc(c)}</td>" for i, c in enumerate(row))
        + "</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _ci_chart(items: list[tuple[str, float | None, float | None, float | None]]) -> str:
    """Horizontal dot-and-whisker chart of estimates with CIs, with a zero line."""
    usable = [
        (label, est, lo, hi)
        for label, est, lo, hi in items
        if est is not None and lo is not None and hi is not None
    ]
    if not usable:
        return ""
    lo_all = min(min(lo, est) for _, est, lo, _ in usable)
    hi_all = max(max(hi, est) for _, est, _, hi in usable)
    lo_all, hi_all = min(lo_all, 0.0), max(hi_all, 0.0)
    span = (hi_all - lo_all) or 1.0
    pad = span * 0.05
    lo_all, hi_all = lo_all - pad, hi_all + pad
    width, label_w, row_h = 760, 260, 26
    plot_w = width - label_w - 20
    height = row_h * len(usable) + 30

    def x(v: float) -> float:
        return label_w + (v - lo_all) / (hi_all - lo_all) * plot_w

    parts = [
        f'<svg role="img" aria-label="Differences with confidence intervals" viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg">'
    ]
    zx = x(0.0)
    parts.append(
        f'<line x1="{zx:.1f}" y1="4" x2="{zx:.1f}" y2="{height - 22}" stroke="var(--zero)" stroke-dasharray="3 3"/>'
    )
    for i, (label, est, lo, hi) in enumerate(usable):
        y = 14 + i * row_h
        short = label if len(label) <= 38 else label[:37] + "…"
        parts.append(f'<text x="0" y="{y + 4}">{esc(short)}</text>')
        parts.append(
            f'<line x1="{x(lo):.1f}" y1="{y}" x2="{x(hi):.1f}" y2="{y}" stroke="var(--accent)" stroke-width="2"/>'
        )
        parts.append(f'<circle cx="{x(est):.1f}" cy="{y}" r="4" fill="var(--accent)"/>')
    for v in (lo_all + pad, 0.0, hi_all - pad):
        parts.append(f'<text x="{x(v):.1f}" y="{height - 6}" text-anchor="middle">{v:.3g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _page(title: str, body: str) -> str:
    documentation = " · ".join(
        f'<a href="{esc(url)}">{esc(label)}</a>' for label, url in REPORT_DOC_LINKS
    )
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{CSP}">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{esc(title)}</title><style>{STYLE}</style></head><body><main>{body}"
        '<p class="footer">Generated by OpenBench AI. Every value is computed from the analysis payload; no model was called to make this page.</p>'
        f"<p>{documentation}</p>"
        "</main></body></html>\n"
    )


def _provenance(prov: dict[str, Any] | None) -> str:
    if not prov:
        return ""
    rows = [
        ["OpenBench version", prov.get("openbench_version")],
        ["Python", prov.get("python_version")],
        ["Platform", prov.get("platform")],
        ["Generated at", prov.get("generated_at")],
        ["Analysis seed", prov.get("analysis_seed")],
        ["Parameters SHA-256", prov.get("parameters_sha256")],
        ["Provider calls", prov.get("provider_calls")],
    ]
    return "<h2>Provenance</h2>" + _table(["Field", "Value"], rows)


def _with_code(text: str) -> str:
    """Escaped text, with a command between backticks set as code."""
    return re.sub(r"`(openbench [a-z ]+)`", r"<code>\1</code>", esc(text))


def render_paired_html(p: dict[str, Any]) -> str:
    return _page("OpenBench paired comparison", paired_html_body(p))


def paired_html_body(p: dict[str, Any]) -> str:
    """Escaped report content shared by the standalone page and dashboard."""
    params = p["parameters"]
    level = f"{round(params['confidence_level'] * 100, 3):g}%"
    names = arm_names(p)
    out = [
        "<h1>Paired model comparison</h1>",
        f'<p class="meta">Analysis <code>{esc(p["analysis_id"])}</code> · mode {esc(p["analysis_mode"])} · '
        f"missing-data policy {esc(params['missing_policy'])} · correction {esc(params['correction'])} · alpha {esc(params['alpha'])} · seed {esc(p['analysis_seed'])}</p>",
    ]
    if p["analysis_mode"] == "exploratory":
        out.append(
            f'<div class="banner"><strong>{esc(p.get("banner"))}</strong><br>Reason given: {esc(p.get("exploratory_reason"))}</div>'
        )
    out.extend(f"<p>{esc(line)}</p>" for line in settings_lines(p))
    out.append(
        "<p>Difference = challenger − baseline; higher is better for every metric. "
        "A difference that is not significant is not evidence that the models are equivalent.</p>"
    )
    out.append("<h2>Arms</h2>" + _table(*_arms_table(p["arms"]), numeric={5, 7, 8}))
    notes, costs = cost_block(p.get("cost_differences") or [], names)
    if notes:
        out.append("<h2>Difference in cost per task</h2>" + (_table(*costs, numeric={2, 3, 4}) if costs else ""))
        out.append("<ul>" + "".join(f"<li>{esc(note)}</li>" for note in notes) + "</ul>")
    out.append("<h2>Results</h2>")
    chart = _ci_chart(
        [
            (
                f"{c['metric']['name']}: {names[c['baseline']]} → {names[c['challenger']]}",
                c.get("point_estimate"),
                (c.get("confidence_interval") or {}).get("lower"),
                (c.get("confidence_interval") or {}).get("upper"),
            )
            for c in p["comparisons"]
        ]
    )
    if chart:
        out.append(
            f'<p class="meta">Differences with {esc(level)} CIs (not multiplicity-adjusted); dashed line = no difference.</p>{chart}'
        )
    out.append(
        _table(
            [
                "Metric",
                "Pair",
                "n",
                "Baseline mean",
                "Challenger mean",
                "Difference",
                f"{level} CI",
                "Test",
                "p",
                "Adjusted p",
            ],
            [
                [
                    c["metric"]["name"],
                    f"{names[c['baseline']]} → {names[c['challenger']]}",
                    c["sample_count"],
                    fmt(c["arm_means"][c["baseline"]]),
                    fmt(c["arm_means"][c["challenger"]]),
                    fmt(c["point_estimate"]),
                    fmt_ci(c.get("confidence_interval")),
                    (c.get("test") or {}).get("test") or "n/a",
                    fmt_p(c.get("p_value")),
                    fmt_p(c.get("adjusted_p_value")),
                ]
                for c in p["comparisons"]
            ],
            numeric={2, 3, 4, 5, 8, 9},
        )
    )
    if tests_note(p):
        out.append(f"<p>{_with_code(tests_note(p))}</p>")
    for c, notes in zip(p["comparisons"], warnings_once(p["comparisons"]), strict=True):
        items = [esc(c.get("interpretation", ""))]
        _, others = split_warnings(c.get("warnings"))
        items.extend(f'<strong>Warning:</strong> {_with_code(note)}' for note in notes)
        if params.get("cluster_by"):
            method = (c.get("confidence_interval") or {}).get("method")
            items.append(
                f"Clusters: {esc(c['cluster_count'])} by <code>{esc(params['cluster_by'])}</code> "
                f"({esc(c['sample_count'])} paired items). Missing cluster IDs: {esc(c.get('missing_cluster_id_count', 0))}. "
                f"CI method: {esc(method)}."
            )
        wlt = c["wins_losses_ties"]
        items.append(
            f"Wins / losses / ties (challenger vs baseline): {wlt['challenger_better']} / {wlt['baseline_better']} / {wlt['ties']}"
        )
        eq = c.get("equivalence")
        if eq:
            items.append(
                esc(
                    f"Equivalence (margin {fmt(eq.get('margin'))}, {eq.get('procedure')}): familywise {eq.get('familywise_result')}; "
                    f"unadjusted {eq.get('result_unadjusted')}"
                    + (f"; reason {eq['reason']}" if eq.get("reason") else "")
                )
            )
        for w in others:
            items.append(f"Warning <code>{esc(w['code'])}</code>: {esc(w['message'])}")
        for key, reason in sorted(c.get("unavailable", {}).items()):
            items.append(f"Unavailable <code>{esc(key)}</code>: {esc(reason)}")
        out.append(
            f"<h3>{esc(c['metric']['name'])}: {esc(names[c['baseline']])} → {esc(names[c['challenger']])}</h3><ul>"
            + "".join(f"<li>{i}</li>" for i in items)
            + "</ul>"
        )
        for dim in ("by_category", "by_difficulty"):
            bd = c.get("breakdowns", {}).get(dim) or {}
            if bd:
                label = (
                    "tests included in the family" if params.get("stratum_tests") else "descriptive"
                )
                out.append(f"<h4>{esc(dim.replace('_', ' ').capitalize())} ({esc(label)})</h4>")
                out.append(
                    _table(
                        [
                            "Group",
                            "n",
                            "Baseline mean",
                            "Challenger mean",
                            "Difference",
                            "CI",
                            "p",
                            "Adjusted p",
                            *(
                                ["Clusters", "Missing cluster IDs", "Warnings"]
                                if params.get("cluster_by")
                                else []
                            ),
                        ],
                        [
                            [
                                k,
                                v["sample_count"],
                                fmt(v["baseline_mean"]),
                                fmt(v["challenger_mean"]),
                                fmt(v["point_estimate"]),
                                fmt_ci(v.get("confidence_interval")),
                                fmt_p(v.get("p_value")),
                                fmt_p(v.get("adjusted_p_value")),
                                *(_cluster_cells(v) if params.get("cluster_by") else []),
                            ]
                            for k, v in bd.items()
                        ],
                        numeric={1, 2, 3, 4, 6, 7, 8, 9},
                    )
                )
        rows = c.get("top_disagreements") or c.get("disagreements") or []
        if rows:
            out.append(
                _table(
                    ["Record", "Baseline", "Challenger", "Difference"],
                    [
                        [
                            r.get("id"),
                            fmt(r.get("baseline")),
                            fmt(r.get("challenger")),
                            fmt(r.get("difference")),
                        ]
                        for r in rows[:20]
                    ],
                    numeric={1, 2, 3},
                )
            )
    failure_comparisons = p.get("failure_rate_comparisons") or []
    if failure_comparisons:
        out.append("<h2>Failure-rate comparisons</h2>")
        out.append(
            _table(
                [
                    "Pair",
                    "n",
                    "Baseline failure rate",
                    "Challenger failure rate",
                    "Difference",
                    "CI",
                    "p",
                    "Adjusted p (Holm)",
                    *(
                        ["Clusters", "Missing cluster IDs", "Warnings"]
                        if params.get("cluster_by")
                        else []
                    ),
                ],
                [
                    [
                        f"{names[f['baseline']]} → {names[f['challenger']]}",
                        f["sample_count"],
                        fmt(f["failure_rate"][f["baseline"]]),
                        fmt(f["failure_rate"][f["challenger"]]),
                        fmt(f["difference"]),
                        fmt_ci(f.get("confidence_interval")),
                        fmt_p(f.get("p_value")),
                        fmt_p(f.get("adjusted_p_value")),
                        *(_cluster_cells(f) if params.get("cluster_by") else []),
                    ]
                    for f in failure_comparisons
                ],
                numeric={1, 2, 3, 4, 6, 7, 8, 9},
            )
        )
    out.append("<h2>Compatibility</h2>")
    for pair in p["pairs"]:
        comp = pair["compatibility"]
        status = (
            "compatible for inference"
            if comp["compatible_for_inference"]
            else "NOT compatible for inference"
        )
        entries = [
            f"{label} <code>{esc(e['code'])}</code>: {esc(e['message'])}"
            for label, key in (
                ("Hard incompatibility", "hard_incompatibilities"),
                ("Warning", "warnings"),
                ("Info", "info"),
            )
            for e in comp[key]
        ]
        out.append(
            f"<p><strong>{esc(names[pair['baseline']])} vs {esc(names[pair['challenger']])}</strong>: {esc(status)}</p>"
        )
        if entries:
            out.append("<ul>" + "".join(f"<li>{e}</li>" for e in entries) + "</ul>")
    limitations = p.get("limitations") or []
    if limitations:
        out.append(
            "<h2>Limitations</h2><ul>"
            + "".join(f"<li>{esc(x)}</li>" for x in limitations)
            + "</ul>"
        )
    out.append(_provenance(p.get("provenance")))
    return "".join(out)


def render_run_comparison_html(
    comparison: ComparisonResult, usage: list[tuple[str, ...]],
) -> str:
    """Render stored runs with their formatted token, cost, and latency columns in input order."""
    metrics = comparison.metrics_compared
    headers = ["Run", "Model", "Version", "Evaluated / Total", "Missing", *metrics]
    rows = []
    for model, usage_row in zip(comparison.models, usage, strict=True):
        run_id = usage_row[0]
        scores = [model.metric_scores.get(metric) for metric in metrics]
        rows.append([
            run_id, model.model_name, model.model_version,
            f"{model.evaluated_items} / {model.total_dataset_items}", model.missing_responses_count,
            *[f"{s * 100:.2f}% ({s:.4f})" if s is not None else "N/A" for s in scores],
        ])

    no_result = no_result_column(comparison.models)
    if no_result is not None:
        headers.append("Without a result")
        rows = [[*row, cell] for row, cell in zip(rows, no_result, strict=True)]
    has_latency_and_per_item = any(len(row) >= 6 for row in usage)
    if has_latency_and_per_item:
        usage_headers = [
            "Run", "Tokens", "Estimated cost", "Cost / item", "Median latency", "p95 latency",
        ]
        usage_rows = [
            list(row[:6]) if len(row) >= 6 else [*row[:3], "n/a", "n/a", "n/a"]
            for row in usage
        ]
        usage_numeric = {3, 4, 5}
    else:
        usage_headers = ["Run", "Tokens", "Estimated cost"]
        usage_rows = [list(row[:3]) for row in usage]
        usage_numeric = set()

    title = f"Run comparison: {comparison.dataset_name}"
    body = [
        f"<h1>{esc(title)}</h1>",
        f"<p>{esc(len(rows))} runs · {esc(comparison.total_dataset_items)} test cases · "
        f"{esc(comparison.comparison_timestamp)}</p>",
    ]
    for warning in comparison.warnings:
        body.append(f'<p class="warn">Warning: {esc(redact_sensitive_data(warning))}</p>')
    body.extend([
        "<h2>Model Comparison Table</h2>",
        _table(headers, rows, numeric=set(range(3, 5 + len(metrics)))),
        "<h2>Tokens and estimated cost</h2>",
        _table(usage_headers, usage_rows, numeric=usage_numeric),
        "<h2>Highest Score by Metric</h2>",
        f"<p>{esc(beside_highest)}</p>" if (beside_highest := highest_note(comparison.warnings)) else "",
        _table(
            ["Metric", "Highest Score", "Margin Over Runner-Up", "Leading Model(s)"],
            [
                [
                    name, f"{leader.highest_score * 100:.2f}% ({leader.highest_score:.4f})",
                    "Tie (0.0000)" if len(leader.leading_models) > 1
                    else f"+{leader.score_margin:.4f}",
                    ", ".join(leader.leading_models),
                ]
                for name, leader in comparison.highest_by_metric.items()
            ],
            numeric={1, 2},
        ),
    ])
    missed = compare_missed_points([(model.model_name, model.checklist_points) for model in comparison.models])
    if missed is not None:
        point_headers, point_rows, note = missed
        body.append(f"<h2>Points Missed Most Often</h2><p>{esc(note)}</p>")
        if point_rows:
            body.append(
                _table(point_headers, redact_sensitive_data(point_rows), numeric=set(range(1, len(point_headers) - 1)))
            )
    if comparison.relative_performance:
        body.append("<h2>Relative Performance Summary</h2>")
        body.extend(f"<p>{esc(line)}</p>" for line in comparison.relative_performance)
    body.extend([
        "<h2>Methodology &amp; Limitations</h2>",
        f"<p>{esc(comparison.methodology_note)}</p>",
        "<p>Keyword coverage measures lexical overlap only and does not imply semantic "
        "correctness. Reference-based deterministic metrics do not capture stylistic quality "
        "or open-ended reasoning depth.</p>",
    ])
    return _page(title, "".join(body))


def render_ranking_html(p: dict[str, Any]) -> str:
    return _page("OpenBench model ranking", ranking_html_body(p))


def ranking_html_body(p: dict[str, Any]) -> str:
    """Escaped report content shared by the standalone page and dashboard."""
    names = arm_names(p)
    out = [
        "<h1>Model ranking</h1>",
        f'<p class="meta">Metric <code>{esc(p["metric"])}</code> ({esc(p["score_kind"])}) · {esc(p["items"])} items · '
        f"Holm-corrected pairwise tests, alpha {esc(p['alpha'])}</p>",
    ]
    if p.get("banner"):
        out.append(f'<div class="banner"><strong>{esc(p["banner"])}</strong></div>')
    out.extend(f"<p>{esc(line)}</p>" for line in settings_lines(p))
    chart = _ci_chart(
        [
            (
                names[m["model"]],
                m["mean"],
                (m["mean_confidence_interval"] or {}).get("lower"),
                (m["mean_confidence_interval"] or {}).get("upper"),
            )
            for m in p["models"]
        ]
    )
    if chart:
        out.append(
            f'<p class="meta">Mean score with {esc(round(p["confidence_level"] * 100))}% CI.</p>{chart}'
        )
    out.append(
        _table(
            ["Rank", "Rank interval", "Model", "Mean", "CI", NOT_TOLD_APART, "p(best), bootstrap"],
            [
                [
                    fmt(m["observed_rank"], 1),
                    f"{m['rank_interval'][0]}–{m['rank_interval'][1]}",
                    name_with_id(names, m["model"]),
                    fmt(m["mean"]),
                    fmt_ci(m["mean_confidence_interval"]),
                    told_apart(p, m),
                    fmt(m["p_best_bootstrap"], 3),
                ]
                for m in p["models"]
            ],
            numeric={0, 3, 6},
        )
    )
    notes, others = split_warnings(p.get("warnings"))
    out.extend(f'<p class="warn">Warning: {_with_code(note)}</p>' for note in notes)
    out.append(f"<p>{esc(p['interpretation'])}</p>")
    if p.get("baseline_comparisons"):
        ci_label = f"{int(round(p['confidence_level'] * 100))}% CI (unadjusted)"
        out.append(f"<h2>Comparisons against baseline <code>{esc(names[p['baseline']])}</code></h2>")
        out.append(f"<p>{esc(p['baseline_interpretation'])}</p>")
        out.append(
            _table(
                [
                    "Challenger",
                    "Difference (challenger - baseline)",
                    ci_label,
                    "Test",
                    "p",
                    "Adjusted p (Holm)",
                    "Verdict",
                ],
                [
                    [
                        names[c["challenger"]],
                        fmt(c["mean_difference_challenger_minus_baseline"]),
                        fmt_ci(c["difference_confidence_interval"]),
                        c["test"],
                        fmt_p(c["p_value"]),
                        fmt_p(c.get("adjusted_p_value")),
                        c["verdict"],
                    ]
                    for c in p["baseline_comparisons"]
                ],
                numeric={1, 4, 5},
            )
        )
    out.append(
        "<h2>Pairwise tests</h2>"
        + _table(
            ["Model A", "Model B", "Difference (B − A)", "Test", "p", "Adjusted p", "Significant"],
            [
                [
                    names[t["model_a"]],
                    names[t["model_b"]],
                    fmt(t["mean_difference_b_minus_a"]),
                    t["test"],
                    fmt_p(t["p_value"]),
                    fmt_p(t.get("adjusted_p_value")),
                    fmt(t.get("significant")),
                ]
                for t in p["pairwise_tests"]
            ],
            numeric={2, 4, 5},
        )
    )
    if others:
        out.append(
            "<h2>Warnings</h2><ul>"
            + "".join(
                f"<li><code>{esc(w['code'])}</code>: {esc(w['message'])}</li>"
                for w in others
            )
            + "</ul>"
        )
    out.append(_provenance(p.get("provenance")))
    return "".join(out)


def render_variability_html(p: dict[str, Any]) -> str:
    """Render the analysis of one repeat group, including per-repetition diagnostics."""
    title = "Repeated-run variability"
    out = [f"<h1>{title}</h1>"]
    arm = p.get("arm")
    if arm:
        out.append(
            f'<p>Model <strong>{esc(arm.get("model_name"))}</strong> · '
            f'group <code>{esc(arm.get("arm_id"))}</code></p>'
        )
    headers, rows = _variability_summary(p)
    out.extend([
        f'<p class="meta">Repetitions {esc(p["repetitions"])} · '
        f'analysis seed {esc(p["analysis_seed"])} · '
        f'unit of analysis {esc(p["parameters"]["unit_of_analysis"])}</p>',
        "<h2>Metrics</h2>",
        _table(headers, rows, numeric=set(range(1, len(headers)))),
    ])

    identity = p["response_identity"]
    out.append(
        "<p>Exact response identity across repetitions: "
        f'{esc(fmt(identity["exact_response_identity_rate"]))} '
        f'({esc(identity["items_with_identical_responses"])}/'
        f'{esc(identity["items_with_response_in_every_repetition"])} items)</p>'
    )
    failures = p["failures"]
    latency = (p.get("latency_and_tokens") or {}).get("latency_ms") or {}
    means = latency.get("per_repetition_mean") if latency.get("available") else None
    columns = ["Repetition", "Missing", "Invalid"]
    if means:
        columns.append("Mean latency (ms)")
    repetitions = []
    for rep in failures["per_repetition"]:
        index = rep["repetition_index"]
        row = [f"#{index}", rep["missing"], rep["invalid"]]
        if means:
            row.append(fmt(means[index] if index < len(means) else None, 2))
        repetitions.append(row)
    out.append("<h2>Failures per repetition</h2>")
    out.append(_table(columns, repetitions, numeric=set(range(1, len(columns)))))
    failed = failures["items_failing_in_some_repetitions"]
    if failed:
        ids = ", ".join(esc(item) for item in failed[:MD_DISPLAY_LIMIT])
        out.append(f"<p>Items failing in some repetitions: {ids}</p>")

    out.append(f'<h2>Interpretation</h2><p>{esc(p["interpretation"])}</p>')
    if p.get("limitations"):
        notes = "".join(f"<li>{esc(note)}</li>" for note in p["limitations"])
        out.append(f"<h2>Limitations</h2><ul>{notes}</ul>")
    out.append(_provenance(p.get("provenance")))
    return _page(title, "".join(out))


def render_html(payload: dict[str, Any]) -> str:
    kind = payload.get("analysis")
    if kind == "paired_comparison":
        return render_paired_html(payload)
    if kind == "model_ranking":
        return render_ranking_html(payload)
    if kind == "repeated_run_variability":
        return render_variability_html(payload)
    if kind == "preference_analysis":
        return render_preferences_html(payload)
    return render_generic_html(str(kind or "OpenBench report"), payload)


def _preference_agreement(agreement: dict[str, Any]) -> str:
    summary = []
    pairs = []
    for space in ("display_space", "model_space"):
        label = space.replace("_", " ")
        a = agreement[space]
        summary.append([
            label, fmt(a["percent_agreement"]), a["annotator_pairs_compared"],
            fmt(a["fleiss_kappa"]), a["fleiss_tasks_used"], a["fleiss_ratings_per_task"],
        ])
        for pair in a["cohens_kappa_pairs"]:
            pairs.append([
                label, *pair["annotators"], fmt(pair["cohens_kappa"]), pair["shared_tasks"],
            ])
    out = _table([
        "Space", "Percent agreement", "Pairs compared", "Fleiss' kappa",
        "Tasks", "Ratings per task",
    ], summary)
    if pairs:
        out += _table([
            "Space", "Annotator 1", "Annotator 2", "Cohen's kappa", "Shared tasks",
        ], pairs)
    return out + f"<p>{esc(agreement['note'])}</p>"


def _bradley_terry_html(bt: dict[str, Any]) -> str:
    out = ["<h2>Bradley-Terry ratings (optional, relative)</h2>"]
    if bt.get("available"):
        out.append(_table(*_bradley_terry_table(bt)))
        out.append(f"<p>{esc(_bradley_terry_summary(bt))}</p>")
    else:
        out.append(
            "<p>Bradley-Terry ratings are <strong>unavailable</strong> for this pool. "
            "No ratings or ranks are shown.</p>"
        )
        for problem in bt.get("problems", []):
            out.append(f"<p><code>{esc(problem['code'])}</code> {esc(problem['message'])}</p>")
        components = bt.get("components") or []
        out.append("<h3>Comparison graph components</h3>")
        if components:
            out.append("<ul>")
            out.extend(f"<li>{esc(', '.join(group))}</li>" for group in components)
            out.append("</ul>")
        else:
            out.append("<p>None</p>")
    out.append(f"<p><em>{esc(bt['limitations'])}</em></p>")
    return "".join(out)


def render_preferences_html(p: dict[str, Any]) -> str:
    """Render the unblinded analysis, keeping the warning above all model identities."""
    title = "OpenBench AI human preference analysis"
    outcomes = p["outcome_distribution_display_space"]
    models = []
    for pair in p["pairs"]:
        a, b = pair["model_a"], pair["model_b"]
        models.append([a["source_id"], a.get("model_name"), b["source_id"], b.get("model_name")])
    bias = p["position_bias"]
    body = [
        f"<h1>{title}</h1>",
        f'<p class="banner">{esc(PREFERENCE_WARNING)}</p>',
        _table(["Annotations", "Annotators", "Tasks", "Unannotated tasks"], [[
            p["annotation_count"], p["annotator_count"], p["task_count"], p["unannotated_tasks"],
        ]]),
        "<h2>Outcome distribution (display space)</h2>",
        _table(list(outcomes), [list(outcomes.values())]),
        "<h2>Win rates</h2>",
        _table(["Source ID (A)", "Model name (A)", "Source ID (B)", "Model name (B)"], models),
        _table(*_preference_summary(p), numeric=set(range(4, 11))),
        "<h2>Position bias</h2>",
        _table(["Share of decisive choices for response_1", "CI"], [[
            fmt(bias["share_choosing_response_1"]), fmt_ci(bias["confidence_interval"]),
        ]]),
    ]
    warnings = bias.get("warnings", []) + p.get("warnings", [])
    if warnings:
        body.extend(["<h2>Warnings</h2>", _table(["Code", "Message"], [
            [w["code"], w["message"]] for w in warnings
        ])])
    body.extend([
        "<h2>Agreement</h2>", _preference_agreement(p["agreement"]),
        "<h2>Annotators</h2>", _table(*_annotator_table(p)),
    ])
    if elo := p.get("elo"):
        body.extend([
            "<h2>Elo (optional, relative)</h2>",
            _table(["Model", "Rating", "Comparisons"], [
                [m, fmt(r, 1), elo["comparisons_per_model"][m]] for m, r in elo["ratings"].items()
            ]),
            f"<p><em>{esc(elo['limitations'])}</em></p>",
        ])
    if bt := p.get("bradley_terry"):
        body.append(_bradley_terry_html(bt))
    if metric := p.get("metric_agreement"):
        body.extend([
            f"<h2>Agreement of {esc(metric['automatic'])} with the human majority</h2>",
            _table([
                "Tasks compared", "Percent agreement", "95% CI", "Cohen's kappa",
                "Decisive-task agreement",
            ], [[
                metric["tasks_compared"], fmt(metric["percent_agreement"]),
                fmt_ci(metric["percent_agreement_confidence_interval"]),
                fmt(metric["cohens_kappa_vs_human_majority"]), fmt(metric["decisive_agreement"]),
            ]]),
            f"<p>{esc(metric['note'])}</p>",
        ])
    body.extend([
        "<h2>Methodology</h2>",
        _table(["Topic", "Method"], [
            [k.replace("_", " "), v] for k, v in p["methodology"].items()
        ]),
    ])
    if provenance := p.get("provenance"):
        body.append(_provenance(provenance))
        body.append(f"<p><em>{esc(provenance.get('integrity_disclaimer', ''))}</em></p>")
    label, url = REPORT_PAGE_DOC_LINKS["preferences"]
    body.append(f'<p><a href="{esc(url)}">{esc(label)}</a></p>')
    return _page(title, "".join(body))


def render_history_compare_html(p: dict[str, Any]) -> str:
    """Render the same descriptive history comparison as the JSON and Markdown reports."""
    title = "OpenBench AI history comparison"
    runs = [
        [label, entry["evaluation_id"], entry["model_name"], entry["dataset_name"]]
        for label, entry in (("Baseline", p["baseline"]), ("Latest", p["latest"]))
    ]
    rows = [
        [r["metric"], f"{r['baseline']:.4f}", f"{r['latest']:.4f}", f"{r['change']:+.4f}"]
        for r in p["metrics"]
    ]
    body = [
        f"<h1>{esc(title)}</h1>",
        _table(["Run", "Evaluation ID", "Model", "Dataset"], runs),
        *(f'<p class="warn">Warning: {esc(redact_sensitive_data(note))}</p>' for note in p.get("warnings") or []),
        "<h2>Metrics</h2>",
        _table(["Metric", "Baseline", "Latest", "Change"], rows, numeric={1, 2, 3}),
    ]
    if not rows:
        body.append("<p>Metrics: none in common.</p>")
    for key, label in (("only_in_baseline", "baseline"), ("only_in_latest", "latest")):
        scores = p[key]
        if scores:
            body.extend([
                f"<h2>Only in the {esc(label)} (no change shown)</h2>",
                _table(["Metric", "Score"], [[m, f"{v:.4f}"] for m, v in scores.items()], numeric={1}),
            ])
    body.append(f"<p>{_with_code(p['note'])}</p>")
    return _page(title, "".join(body))


def render_audit_html(p: dict[str, Any]) -> str:
    """Render a read-only dataset or experiment audit, escaping all displayed values."""
    title = f"OpenBench AI quality audit ({p['kind']})"
    subject = p["subject"]
    subject_name = subject.get("path") or subject.get("run_id") or subject.get("repeat_group_id")
    summary = p["summary"]
    rows = [
        [
            f["check_id"], f["severity"], f["title"],
            " ".join(f["record_ids"] + f["run_ids"]), f.get("classification") or "",
            f["message"], f.get("remediation") or "",
        ]
        for f in p["findings"]
    ]
    body = [
        f"<h1>{esc(title)}</h1>",
        f"<p>Subject: {esc(subject_name)}</p>",
        f"<p>Findings: {esc(summary['errors'])} error(s), {esc(summary['warnings'])} warning(s), "
        f"{esc(summary['info'])} info</p>",
        f'<p class="banner">{esc(p["non_mutation"])}</p>',
        "<h2>Findings</h2>",
        _table(
            [
                "Check", "Severity", "Title", "Records / runs", "Classification", "Message",
                "Remediation",
            ],
            rows,
        ),
        "<h2>Parameters</h2>",
        _table(["Parameter", "Value"], [[k, v] for k, v in p["parameters"].items()]),
    ]
    return _page(title, "".join(body))


def render_judge_html(p: dict[str, Any]) -> str:
    """Render a stored pairwise judge result without calling the provider."""
    j = p["judge"]
    title = "OpenBench AI LLM-judge report"
    body = [
        f"<h1>{title}</h1><blockquote>{esc(p['limitations'])}</blockquote>",
        _table(["Provider", "Judge", "Prompt version", "Prompt SHA256", "Criteria"],
               [[j["provider"], j["model_name"], j["prompt_version"], j["prompt_sha256"], j.get("criteria", "")]]),
        _table(["Side", "Run", "Model"], [
            [side, model["source_id"], model["model_name"]]
            for side, model in [("A", p["model_a"]), ("B", p["model_b"])]
        ]),
        _table(["Pairs judged", "Judge calls", "Cached calls"],
               [[p["pairs_judged"], p["judge_calls"], p["cached_judge_calls"]]]),
        "<h2>Measures</h2>",
        _table(["Measure", "Value", "95% CI"], [
            ["Win rate of A (A = 1, tie = 0.5)", fmt(p["win_rate_a"]), fmt_ci(p["win_rate_a_confidence_interval"])],
            ["Position consistency (same verdict in both orders)", fmt(p["position_consistency_rate"]), ""],
            ["Share of decisive verdicts for the first-shown response", fmt(p["position_bias"]["share_first_shown_wins"]),
             fmt_ci(p["position_bias"]["confidence_interval"])],
            ["Share of consistent decisive wins by the longer response", fmt(p["length_bias"]["share_longer_wins"]),
             fmt_ci(p["length_bias"]["confidence_interval"])],
        ]),
        "<h2>Outcomes</h2>",
        _table(["A", "B", "Tie", "Inconsistent pairs included in ties"],
               [[p["outcome_counts"][key] for key in ("A", "B", "tie")] + [p["inconsistent_pairs_scored_as_tie"]]]),
    ]
    if "pairs_available" in p:
        body.insert(4, f"<p>Coverage: {esc(p['pairs_judged'])} of {esc(p['pairs_available'])} matched pairs</p>")
    agreement = p.get("human_agreement")
    if agreement:
        body.extend([
            "<h2>Agreement with human annotations</h2>",
            _table(["Tasks", "Percent agreement", "95% CI", "Cohen's kappa"], [[
                agreement["tasks_compared"], fmt(agreement["percent_agreement"]),
                fmt_ci(agreement["percent_agreement_confidence_interval"]),
                fmt(agreement["cohens_kappa_vs_human_majority"]),
            ]]),
            f"<p>{esc(agreement['note'])}</p>",
        ])
    if p.get("warnings"):
        body.extend(["<h2>Warnings</h2>", _table(["Code", "Message"], [
            [w["code"], w["message"]] for w in p["warnings"]
        ])])
    body.extend([
        "<h2>Per-pair results</h2>",
        _table(["Record", "Category", "AB", "BA", "Status", "Verdict", "Length A", "Length B"], [
            [t["record_id"], t["category"], t["verdict_order_ab"], t["verdict_order_ba"],
             t["status"], t["verdict"], t["response_lengths"]["A"], t["response_lengths"]["B"]]
            for t in p["tasks"]
        ]),
        f"<h2>Method</h2><p>{esc(p['methodology'])}</p>",
    ])
    return _page(title, "".join(body))


def render_generic_html(title: str, payload: dict[str, Any]) -> str:
    """Escaped, readable dump of any payload (used for report types without a dedicated page)."""
    return _page(title, generic_html_body(title, payload))


def generic_html_body(title: str, payload: dict[str, Any]) -> str:
    import json

    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    return f'<h1>{esc(title)}</h1><div class="scroll"><pre>{esc(text)}</pre></div>'


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
