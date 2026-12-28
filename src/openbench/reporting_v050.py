"""Renderers for v0.5.0 reports: model ranking, sample-size plans and LLM-judge results.

Same rules as :mod:`openbench.reporting_v040`: JSON is the source of truth; Markdown and CSV
are rendered from the same payload; CSV cells are protected against formula injection; model
text is escaped.
"""

from __future__ import annotations

from typing import Any

from openbench.exceptions import ConfigurationError
from openbench.reporting import escape_markdown_cell, markdown_code
from openbench.reporting_v040 import (
    REPORT_DOC_MARKDOWN,
    _csv,
    _provenance_md,
    _table,
    arm_names,
    fmt,
    fmt_ci,
    fmt_p,
    name_with_id,
    report_doc_markdown,
    settings_lines,
    split_warnings,
    to_json,
)

#: The heading of the ``tied_with_top`` column. Without a difference that was found, two models
#: aren't "tied": nobody showed that they are equally good.
NOT_TOLD_APART = "Not told apart from the top"


def told_apart(payload: dict[str, Any], model: dict[str, Any]) -> str:
    """The cell of that column. The top model itself is named as such."""
    return "top" if model["model"] == payload.get("top_model") else fmt(model["tied_with_top"])


def _check_format(fmt_name: str) -> str:
    if fmt_name not in ("json", "markdown", "csv"):
        raise ConfigurationError(f"Unsupported format '{fmt_name}'")
    return fmt_name


def render_ranking(payload: dict[str, Any], fmt_name: str) -> str:
    _check_format(fmt_name)
    if fmt_name == "json":
        return to_json(payload)
    # The CSV keeps the column name it has had since v0.5.0, because programs read it.
    tied = "Tied with top" if fmt_name == "csv" else NOT_TOLD_APART
    headers = ["Rank", "Rank interval", "Model", "Mean", "95% CI", tied, "p(best), bootstrap"]
    rows = [
        [
            fmt(m["observed_rank"], 1),
            f"{m['rank_interval'][0]}-{m['rank_interval'][1]}",
            m["model"],
            fmt(m["mean"]),
            fmt_ci(m["mean_confidence_interval"]),
            fmt(m["tied_with_top"]),
            fmt(m["p_best_bootstrap"], 3),
        ]
        for m in payload["models"]
    ]
    baseline_comparisons = payload.get("baseline_comparisons") or []
    if fmt_name == "csv":
        if baseline_comparisons:
            by_challenger = {c["challenger"]: c for c in baseline_comparisons}
            headers = headers + [
                "Baseline",
                "Difference vs baseline (challenger - baseline)",
                "Difference CI lower (unadjusted)",
                "Difference CI upper (unadjusted)",
                "Adjusted p vs baseline (Holm)",
                "Verdict vs baseline",
            ]
            for row, model in zip(rows, payload["models"], strict=True):
                comparison = by_challenger.get(model["model"])
                if comparison is None:
                    row.extend([payload["baseline"], "", "", "", "", "baseline"])
                    continue
                ci = comparison["difference_confidence_interval"]
                row.extend(
                    [
                        payload["baseline"],
                        fmt(comparison["mean_difference_challenger_minus_baseline"]),
                        fmt(ci.get("lower")),
                        fmt(ci.get("upper")),
                        fmt_p(comparison.get("adjusted_p_value")),
                        comparison["verdict"],
                    ]
                )
        if any(arm.get("variant") for arm in payload.get("arms") or []):
            labels = {arm["arm_id"]: arm["label"] for arm in payload["arms"]}
            headers = headers + ["Label"]
            for row, model in zip(rows, payload["models"], strict=True):
                row.append(labels.get(model["model"]))
        return _csv(headers, rows)
    names = arm_names(payload)
    for row, model in zip(rows, payload["models"], strict=True):
        row[2] = name_with_id(names, model["model"])
        row[5] = told_apart(payload, model)
    lines = ["# OpenBench AI model ranking", ""]
    if payload.get("banner"):
        lines += [f"> **{payload['banner']}**", ""]
    lines += [f"- {escape_markdown_cell(line)}" for line in settings_lines(payload)]
    lines += [
        f"- Metric: `{payload['metric']}` ({payload['score_kind']}); items: {payload['items']} "
        f"(excluded as incomplete: {payload.get('items_excluded_incomplete', 0)})",
        f"- Rank intervals: pairwise paired tests with Holm correction, alpha = {payload['alpha']}",
        "- Higher scores rank higher; equal means share the average rank.",
        "",
    ]
    lines += _table(headers, rows)
    notes, others = split_warnings(payload.get("warnings"))
    lines += [text for note in notes for text in ("", f"**Warning:** {escape_markdown_cell(note)}")]
    lines += ["", payload["interpretation"], ""]
    if baseline_comparisons:
        ci_label = f"{int(round(payload['confidence_level'] * 100))}% CI (unadjusted)"
        lines += [f"## Comparisons against baseline {markdown_code(names[payload['baseline']])}", ""]
        lines += [payload["baseline_interpretation"], ""]
        lines += _table(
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
                for c in baseline_comparisons
            ],
        )
        lines.append("")
    lines += ["## Pairwise tests", ""]
    lines += _table(
        ["Model A", "Model B", "Mean difference (B - A)", "Test", "p", "Adjusted p (Holm)", "Significant"],
        [[names[t["model_a"]], names[t["model_b"]], fmt(t["mean_difference_b_minus_a"]), t["test"], fmt_p(t["p_value"]),
          fmt_p(t.get("adjusted_p_value")), fmt(t.get("significant"))] for t in payload["pairwise_tests"]],
    )
    if others:
        lines += ["", "## Warnings", ""] + [f"- `{w['code']}`: {w['message']}" for w in others]
    lines += [""] + _provenance_md(payload.get("provenance"))
    lines.append(REPORT_DOC_MARKDOWN)
    return "\n".join(lines) + "\n"


def _plan_cost_rows(cost: dict[str, Any]) -> list[list[Any]]:
    if "unknown_reason" in cost:
        return [["Cost", f"Unknown: {cost['unknown_reason']}."]]
    currency = cost["currency"]
    rows = [[f"Cost per item ({run['run_id']})", f"{run['cost_per_item']:.10g} {currency}"] for run in cost["runs"]]
    rows.append([f"Estimated cost for {cost['planned_items']} items on both models", f"{cost['estimated_total_cost']:.10g} {currency}"])
    rows.append(["Cost note", cost["note"]])
    return rows


def _plan_pilot_rows(pilot: dict[str, Any]) -> list[list[Any]]:
    """Render repeat-group pilot details without changing the single-run report."""
    repetitions = pilot.get("pilot_repetitions")
    if not isinstance(repetitions, list):
        return []
    return [
        ["Pilot items", pilot.get("pilot_items")],
        ["Pilot repetitions", ", ".join(str(value) for value in repetitions)],
        ["Pilot planning method", pilot.get("planning_method", "")],
    ]


def render_plan(payload: dict[str, Any], fmt_name: str) -> str:
    pilot_rows = _plan_pilot_rows(payload.get("pilot") or {})
    if fmt_name == "html":
        from openbench.html_report import _page, esc
        from openbench.html_report import _table as html_table

        rows = [[k, fmt(v) if isinstance(v, float) else v]
                for k, v in payload.items() if not isinstance(v, (dict, list))]
        rows += pilot_rows
        body = "<h1>OpenBench AI sample-size plan</h1>"
        if payload.get("items_needed") is not None:
            body += (f"<p><strong>{esc(payload['items_needed'])} paired items</strong> are needed to detect a difference of "
                     f"{esc(fmt(payload.get('difference')))} with {esc(fmt(payload.get('target_power'), 2))} power "
                     f"at alpha = {esc(payload.get('alpha'))}.</p>")
        elif payload.get("minimum_detectable_difference") is not None:
            body += (f"<p>With <strong>{esc(payload['items'])} items</strong>, the smallest difference detectable with "
                     f"{esc(fmt(payload.get('target_power'), 2))} power is "
                     f"<strong>{esc(fmt(payload['minimum_detectable_difference']))}</strong>.</p>")
        body += html_table(["Field", "Value"], rows)
        if payload.get("cost"):
            body += "<h2>Estimated cost</h2>" + html_table(["Field", "Value"], _plan_cost_rows(payload["cost"]))
        if payload.get("assumption"):
            body += f"<p>Assumption: {esc(payload['assumption'])}.</p>"
        body += "<p>Plans are approximate: they assume the items you will use behave like the inputs given here.</p>"
        return _page("OpenBench AI sample-size plan", body)
    _check_format(fmt_name)
    if fmt_name == "json":
        return to_json(payload)
    rows = [[k, fmt(v) if isinstance(v, float) else v] for k, v in payload.items() if not isinstance(v, (dict, list))]
    rows += pilot_rows
    if fmt_name == "csv":
        if payload.get("cost"):
            rows += _plan_cost_rows(payload["cost"])
        return _csv(["Field", "Value"], rows)
    lines = ["# OpenBench AI sample-size plan", ""]
    if payload.get("items_needed") is not None:
        lines += [f"**{payload['items_needed']} paired items** are needed to detect a difference of "
                  f"{fmt(payload.get('difference'))} with {fmt(payload.get('target_power'), 2)} power at alpha = {payload.get('alpha')}.", ""]
    elif payload.get("minimum_detectable_difference") is not None:
        lines += [f"With **{payload['items']} items**, the smallest difference detectable with "
                  f"{fmt(payload.get('target_power'), 2)} power is **{fmt(payload['minimum_detectable_difference'])}**.", ""]
    lines += _table(["Field", "Value"], rows)
    if payload.get("cost"):
        lines += ["", "## Estimated cost", ""] + _table(["Field", "Value"], _plan_cost_rows(payload["cost"]))
    if payload.get("assumption"):
        lines += ["", f"Assumption: {payload['assumption']}."]
    lines += ["", "Plans are approximate: they assume the items you will use behave like the inputs given here.", ""]
    lines.append(REPORT_DOC_MARKDOWN)
    return "\n".join(lines) + "\n"


def render_judge(payload: dict[str, Any], fmt_name: str) -> str:
    if fmt_name == "html":
        from openbench.html_report import render_judge_html

        return render_judge_html(payload)

    _check_format(fmt_name)
    if fmt_name == "json":
        return to_json(payload)
    if fmt_name == "csv":
        limited = "pairs_available" in payload
        return _csv(
            ["record_id", "category", "verdict_order_ab", "verdict_order_ba", "status", "verdict", "length_a", "length_b"]
            + (["pairs_judged", "pairs_available"] if limited else []),
            [[t["record_id"], t["category"], t["verdict_order_ab"], t["verdict_order_ba"], t["status"], t["verdict"],
              t["response_lengths"]["A"], t["response_lengths"]["B"]]
             + ([payload["pairs_judged"], payload["pairs_available"]] if limited else []) for t in payload["tasks"]],
        )
    j = payload["judge"]
    lines = [
        "# OpenBench AI LLM-judge report",
        "",
        f"> {payload['limitations']}",
        "",
        f"- Judge: {markdown_code(j['provider'] + ':' + j['model_name'], in_table=False)} (prompt {j['prompt_version']}, sha256 {j['prompt_sha256'][:12]})",
        f"- Model A: {markdown_code(payload['model_a']['source_id'], in_table=False)} ({escape_markdown_cell(payload['model_a']['model_name'])}); "
        f"model B: {markdown_code(payload['model_b']['source_id'], in_table=False)} ({escape_markdown_cell(payload['model_b']['model_name'])})",
        f"- Pairs judged: {payload['pairs_judged']} ({payload['judge_calls']} judge calls, {payload['cached_judge_calls']} from cache)",
        "",
    ]
    if "pairs_available" in payload:
        lines.insert(-1, f"- Coverage: {payload['pairs_judged']} of {payload['pairs_available']} matched pairs")
    lines += _table(
        ["Measure", "Value", "95% CI"],
        [
            ["Win rate of A (A = 1, tie = 0.5)", fmt(payload["win_rate_a"]), fmt_ci(payload["win_rate_a_confidence_interval"])],
            ["Position consistency (same verdict in both orders)", fmt(payload["position_consistency_rate"]), ""],
            ["Share of decisive verdicts for the first-shown response", fmt(payload["position_bias"]["share_first_shown_wins"]),
             fmt_ci(payload["position_bias"]["confidence_interval"])],
            ["Share of consistent decisive wins by the longer response", fmt(payload["length_bias"]["share_longer_wins"]),
             fmt_ci(payload["length_bias"]["confidence_interval"])],
        ],
    )
    c = payload["outcome_counts"]
    lines += ["", f"Outcomes: A {c['A']}, B {c['B']}, tie {c['tie']} (including {payload['inconsistent_pairs_scored_as_tie']} inconsistent pairs scored as ties).", ""]
    agreement = payload.get("human_agreement")
    if agreement:
        lines += ["## Agreement with human annotations", ""]
        lines += _table(
            ["Tasks compared", "Percent agreement", "95% CI", "Cohen's kappa vs human majority"],
            [[agreement["tasks_compared"], fmt(agreement["percent_agreement"]),
              fmt_ci(agreement["percent_agreement_confidence_interval"]), fmt(agreement["cohens_kappa_vs_human_majority"])]],
        )
        lines += ["", agreement["note"], ""]
    if payload.get("warnings"):
        lines += ["## Warnings", ""] + [f"- `{w['code']}`: {escape_markdown_cell(w['message'])}" for w in payload["warnings"]] + [""]
    lines += ["## Method", "", payload["methodology"], ""]
    lines.append(report_doc_markdown("judge"))
    return "\n".join(lines) + "\n"


def render_agreement_md(agreement: dict[str, Any]) -> list[str]:
    lines = [f"## Agreement of `{agreement['automatic']}` with the human majority", ""]
    lines += _table(
        ["Tasks compared", "Percent agreement", "95% CI", "Cohen's kappa", "Decisive-task agreement"],
        [[agreement["tasks_compared"], fmt(agreement["percent_agreement"]), fmt_ci(agreement["percent_agreement_confidence_interval"]),
          fmt(agreement["cohens_kappa_vs_human_majority"]), fmt(agreement["decisive_agreement"])]],
    )
    lines += ["", agreement["note"], ""]
    return lines
