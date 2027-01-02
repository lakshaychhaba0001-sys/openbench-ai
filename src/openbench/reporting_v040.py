"""Renderers for v0.4.0 reports: paired comparison, repeated-run variability, human
preference analysis and quality audits, in JSON, Markdown and CSV.

* JSON is the source of truth (strict: no NaN or infinity).
* Markdown is rendered from the same payload, so numbers agree with the JSON (formatted to
  4 decimal places; p-values to 4 significant digits).
* CSV cells go through :func:`openbench.security.csv_safe` (formula-injection protection).

Wording rules: a non-significant difference is never described as equivalence; intervals
are labelled as not multiplicity-adjusted; exploratory reports carry a banner; unavailable
statistics are shown as ``n/a`` with their reason.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from openbench.cost_difference import cost_block
from openbench.exceptions import ConfigurationError
from openbench.gaps import MISSING_COULD_CHANGE, warnings_once
from openbench.performance import format_cost_amount
from openbench.places import without_folder
from openbench.reporting import escape_markdown_cell, markdown_code
from openbench.security import csv_safe

MD_DISPLAY_LIMIT = 50
DOCS_BASE_URL = "https://lakshaychhaba0001-sys.github.io/openbench-ai"
REPORT_DOC_LINKS = (
    ("Reading guide", f"{DOCS_BASE_URL}/reading_a_report/"),
    ("Glossary", f"{DOCS_BASE_URL}/glossary/"),
)
REPORT_DOC_MARKDOWN = " · ".join(f"[{label}]({url})" for label, url in REPORT_DOC_LINKS)
REPORT_PAGE_DOC_LINKS = {
    "preferences": ("Human preferences guide", f"{DOCS_BASE_URL}/human_preferences/"),
    "judge": ("LLM-as-a-judge guide", f"{DOCS_BASE_URL}/llm_judge/"),
    "contamination": ("Benchmark tools guide", f"{DOCS_BASE_URL}/benchmark_tools/"),
    "dataset_card": ("Benchmark tools guide", f"{DOCS_BASE_URL}/benchmark_tools/"),
    "evaluation": ("Metrics guide", f"{DOCS_BASE_URL}/metrics/"),
    "comparison": ("Model comparison guide", f"{DOCS_BASE_URL}/model_comparison/"),
}


def report_doc_markdown(page: str | None = None) -> str:
    """Return the shared documentation footer line, optionally with a report-specific guide."""
    if page and page in REPORT_PAGE_DOC_LINKS:
        label, url = REPORT_PAGE_DOC_LINKS[page]
        return f"[{label}]({url}) · {REPORT_DOC_MARKDOWN}"
    return REPORT_DOC_MARKDOWN


def to_json(payload: dict[str, Any]) -> str:
    """Serialise strictly (no NaN or infinity)."""
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def fmt_p(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.4g}"


def fmt_ci(ci: dict[str, Any] | None) -> str:
    if not ci or ci.get("lower") is None or ci.get("upper") is None:
        reason = (ci or {}).get("unavailable_reason")
        return f"n/a ({reason})" if reason else "n/a"
    return f"[{fmt(ci['lower'])}, {fmt(ci['upper'])}]"


def _cell(value: Any) -> str:
    return escape_markdown_cell(value)


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(_cell(h) for h in headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        out.append("| " + " | ".join(_cell(c) for c in row) + " |")
    return out


def _csv(headers: list[str], rows: list[list[Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    for row in rows:
        writer.writerow(["" if c is None else csv_safe(c) for c in row])
    return buf.getvalue()


_SETTING_WORDS = {
    "system_prompt": "system prompt", "temperature": "temperature", "max_tokens": "max tokens", "top_p": "top-p",
    "reasoning_effort": "reasoning effort",
}


class _ArmNames(dict[str, str]):
    """Names by arm ID. An arm that the payload doesn't list is called by its ID."""

    def __missing__(self, arm_id: str) -> str:
        return arm_id


def arm_names(payload: dict[str, Any]) -> dict[str, str]:
    """What a report calls each arm (v0.6.0): ``MODEL [NAME]`` for an arm with a variant name.

    Other arms keep their arm ID. A label that fits more than one arm gets the arm ID behind it.
    """
    arms = payload.get("arms") or []
    labels = [arm.get("label") for arm in arms]
    names = _ArmNames()
    for arm in arms:
        if arm.get("variant"):
            label = arm["label"]
            names[arm["arm_id"]] = label if labels.count(label) == 1 else f"{label} ({arm['arm_id']})"
    return names


def name_with_id(names: dict[str, str], arm_id: str) -> str:
    """An arm's name together with its ID, for the one table that links the two."""
    name = names[arm_id]
    return name if arm_id in name else f"{name} ({arm_id})"


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def settings_lines(payload: dict[str, Any]) -> list[str]:
    """One plain-text line for each model that several arms share: which settings differ (v0.6.0)."""
    names = arm_names(payload)
    lines = []
    for entry in payload.get("settings_differences") or []:
        arms = [names[arm_id] for arm_id in entry["arms"]]
        parts = []
        for difference in entry["differences"]:
            text = _SETTING_WORDS.get(difference["setting"], difference["setting"])
            if "values" in difference:
                values = ["not set" if value is None else value for value in difference["values"]]
                text += f" ({', '.join(f'{v} for {a}' for a, v in zip(arms, values, strict=True))})"
            parts.append(text)
        line = f"{_and(arms)} use the same model ({entry['model_name']}). "
        if parts:
            line += f"Settings that differ: {'; '.join(parts)}."
        elif entry["same"]:
            line += f"Their {_and([_SETTING_WORDS.get(s, s) for s in entry['same']])} are the same."
        else:
            line += "Their settings can't be compared."
        if entry["not_stored"]:
            line += f" Not stored for every arm: {_and([_SETTING_WORDS.get(s, s) for s in entry['not_stored']])}."
        if entry.get("hidden"):
            line += (
                f" Can't be compared, because a possible secret was cut from it: "
                f"{_and([_SETTING_WORDS.get(s, s) for s in entry['hidden']])}."
            )
        lines.append(line)
    return lines


def tests_note(payload: dict[str, Any]) -> str:
    """That several metrics were tested, if they were (v0.6.0)."""
    return str(((payload.get("families") or {}).get("difference") or {}).get("note") or "")


def split_warnings(warnings: list[dict[str, Any]] | None) -> tuple[list[str], list[dict[str, Any]]]:
    """What missing results could change, which belongs next to the result, and the other warnings (v0.6.0)."""
    warnings = warnings or []
    notes = [w["message"] for w in warnings if w["code"] == MISSING_COULD_CHANGE]
    return notes, [w for w in warnings if w["code"] != MISSING_COULD_CHANGE]


def _provenance_md(prov: dict[str, Any] | None) -> list[str]:
    if not prov:
        return []
    lines = ["## Provenance", ""]
    lines += _table(
        ["Field", "Value"],
        [
            ["OpenBench version", prov.get("openbench_version")],
            ["Python", prov.get("python_version")],
            ["Platform", prov.get("platform")],
            ["Generated at", prov.get("generated_at")],
            ["Analysis seed", prov.get("analysis_seed")],
            ["Parameters SHA-256", prov.get("parameters_sha256")],
            ["Provider calls", prov.get("provider_calls")],
        ],
    )
    files = [(i.get("arm_id", ""), f["path"], f["sha256"]) for i in prov.get("inputs", []) for f in i.get("files", [])]
    if files:
        lines += ["", "Input files:", ""]
        lines += _table(["Arm", "File", "SHA-256"], [list(f) for f in files])
    lines += ["", f"_{prov.get('integrity_disclaimer', '')}_", ""]
    return lines


# ---------------------------------------------------------------------------
# Analysis (paired comparison and variability)
# ---------------------------------------------------------------------------


def render_analysis(payload: dict[str, Any], fmt_name: str) -> str:
    if fmt_name == "json":
        return to_json(payload)
    kind = payload.get("analysis")
    if fmt_name == "markdown":
        if kind == "paired_comparison":
            return f"{paired_markdown(payload)}\n{REPORT_DOC_MARKDOWN}\n"
        if kind == "repeated_run_variability":
            return f"{variability_markdown(payload)}\n{REPORT_DOC_MARKDOWN}\n"
    if fmt_name == "csv":
        if kind == "paired_comparison":
            return paired_csv(payload)
        if kind == "repeated_run_variability":
            return variability_csv(payload)
    raise ConfigurationError(f"Unsupported analysis format '{fmt_name}' for '{kind}'")


PAIRED_CSV_HEADERS = [
    "comparison_id", "metric", "metric_version", "score_kind", "baseline", "challenger",
    "sample_count", "excluded_count", "baseline_mean", "challenger_mean", "point_estimate",
    "ci_lower", "ci_upper", "confidence_level", "test", "p_value", "adjusted_p_value",
    "correction", "family_size", "challenger_better", "baseline_better", "ties",
    "practical_classification", "equivalence_margin", "p_tost", "adjusted_p_tost",
    "equivalence_unadjusted", "equivalence_familywise", "equivalence_reason", "analysis_mode",
    "missing_policy", "analysis_seed",
]


def _cluster_cells(result: dict[str, Any]) -> list[Any]:
    if "cluster_count" not in result:
        return []
    warnings = " | ".join(f"{w['code']}: {w['message']}" for w in result.get("warnings", []))
    return [result["cluster_count"], result.get("missing_cluster_id_count", 0), warnings]


def paired_rows(payload: dict[str, Any]) -> list[list[Any]]:
    rows = []
    has_variants = any(arm.get("variant") for arm in payload.get("arms", []))
    params = payload.get("parameters", {})
    for c in payload["comparisons"]:
        ci = c.get("confidence_interval") or {}
        eq = c.get("equivalence") or {}
        wlt = c["wins_losses_ties"]
        rows.append([
            c["comparison_id"], c["metric"]["name"], c["metric"]["version"], c["metric"]["score_kind"],
            c["baseline"], c["challenger"], c["sample_count"], c["excluded_count"],
            c["arm_means"][c["baseline"]], c["arm_means"][c["challenger"]], c["point_estimate"],
            ci.get("lower"), ci.get("upper"), ci.get("confidence_level"),
            (c.get("test") or {}).get("test"), c.get("p_value"), c.get("adjusted_p_value"),
            (c.get("family") or {}).get("correction"), (c.get("family") or {}).get("size"),
            wlt["challenger_better"], wlt["baseline_better"], wlt["ties"],
            c.get("practical_classification"), eq.get("margin"), eq.get("p_tost"), eq.get("adjusted_p_tost"),
            eq.get("result_unadjusted"), eq.get("familywise_result"), eq.get("reason"),
            payload["analysis_mode"], params.get("missing_policy"), payload.get("analysis_seed"),
        ])
        if params.get("cluster_by"):
            rows[-1].extend([params["cluster_by"], ci.get("method"), *_cluster_cells(c)])
        if has_variants:
            rows[-1].extend([c["baseline_label"], c["challenger_label"]])
    return rows


def paired_csv(payload: dict[str, Any]) -> str:
    headers = PAIRED_CSV_HEADERS
    if payload.get("parameters", {}).get("cluster_by"):
        headers = [*headers, "cluster_by", "ci_method", "cluster_count", "missing_cluster_id_count", "warnings"]
    if any(arm.get("variant") for arm in payload.get("arms", [])):
        headers = [*headers, "baseline_label", "challenger_label"]
    return _csv(headers, paired_rows(payload))


def _arms_table(arms: list[dict[str, Any]]) -> tuple[list[str], list[list[Any]]]:
    """Keep the Markdown and HTML columns in sync, including for older saved reports."""
    headers = ["Arm", "Model", "Version", "Provider", "Source", "Repetitions", "Mock"]
    show_performance = any("estimated_cost" in arm for arm in arms)
    if show_performance:
        headers.extend(["Est. cost", "Median latency (ms)"])
    rows = []
    for arm in arms:
        row = [
            arm["arm_id"], arm["label"] if arm.get("variant") else arm["model_name"], arm["model_version"], arm["model_provider"],
            arm["source"], arm["repetitions"], fmt(arm["is_mock_provider"]),
        ]
        if show_performance:
            cost = "-"
            amount = arm.get("estimated_cost")
            if amount is not None:
                cost = f"{format_cost_amount(amount)} {arm.get('cost_currency') or ''}".strip()
                priced = arm.get("priced_runs", arm["repetitions"])
                if priced < arm["repetitions"]:
                    cost += f" ({priced}/{arm['repetitions']} runs)"
            latency = arm.get("median_latency_ms")
            row.extend([cost, latency if latency is not None else "-"])
        rows.append(row)
    return headers, rows


def paired_markdown(p: dict[str, Any]) -> str:
    params = p["parameters"]
    cluster_headers = ["Clusters", "Missing cluster IDs", "Warnings"] if params.get("cluster_by") else []
    level = f"{round(params['confidence_level'] * 100, 3):g}%"
    names = arm_names(p)
    lines = ["# OpenBench AI paired comparison", ""]
    if p["analysis_mode"] == "exploratory":
        lines += [f"> **{p['banner']}**", ">", f"> Reason given: {escape_markdown_cell(p.get('exploratory_reason'))}", "> Only descriptive values are shown; every inferential field is unavailable.", ""]
    lines += [f"- {escape_markdown_cell(line)}" for line in settings_lines(p)]
    lines += [
        f"- Analysis ID: `{p['analysis_id']}` (schema {p['schema_version']}, mode **{p['analysis_mode']}**)",
        f"- Missing-data policy: `{params['missing_policy']}`; multiplicity correction: `{params['correction']}`; alpha = {params['alpha']}",
        f"- Confidence level: {level}; bootstrap resamples: {params['resamples']}; permutations: {params['permutations']}; analysis seed: {p['analysis_seed']}",
        f"- Practical threshold: {fmt(params.get('min_practical_difference'))}; pre-specified equivalence margin: {fmt(params.get('equivalence_margin'))}",
        "- Difference = challenger - baseline (higher is better for every metric).",
        "",
        "## Arms",
        "",
    ]
    lines += _table(*_arms_table(p["arms"]))
    notes, costs = cost_block(p.get("cost_differences") or [], names)
    if notes:
        lines += ["", "## Difference in cost per task", ""]
        lines += [*_table(*costs), ""] if costs else []
        lines += [f"- {escape_markdown_cell(note)}" for note in notes]
    lines += ["", "## Compatibility", ""]
    for pair in p["pairs"]:
        comp = pair["compatibility"]
        lines.append(f"**{_cell(names[pair['baseline']])} vs {_cell(names[pair['challenger']])}**: {'compatible for inference' if comp['compatible_for_inference'] else 'NOT compatible for inference'}")
        for level_name, key in (("Hard incompatibility", "hard_incompatibilities"), ("Warning", "warnings"), ("Info", "info")):
            for e in comp[key]:
                lines.append(f"- {level_name} `{e['code']}`: {escape_markdown_cell(e['message'])}")
        lines.append("")
    lines += ["## Results", ""]
    rows = []
    for c in p["comparisons"]:
        rows.append([
            c["metric"]["name"], f"{names[c['baseline']]} -> {names[c['challenger']]}", c["sample_count"], c["excluded_count"],
            fmt(c["arm_means"][c["baseline"]]), fmt(c["arm_means"][c["challenger"]]), fmt(c["point_estimate"]),
            fmt_ci(c.get("confidence_interval")), (c.get("test") or {}).get("test") or "n/a",
            fmt_p(c.get("p_value")), fmt_p(c.get("adjusted_p_value")),
        ])
    lines += _table(["Metric", "Pair", "n", "Excluded", "Baseline mean", "Challenger mean", "Difference", f"{level} CI (not multiplicity-adjusted)", "Test", "p", "Adjusted p"], rows)
    lines.append("")
    if tests_note(p):
        lines += [tests_note(p), ""]
    for c, notes in zip(p["comparisons"], warnings_once(p["comparisons"]), strict=True):
        lines += [f"### {c['metric']['name']}: {_cell(names[c['baseline']])} -> {_cell(names[c['challenger']])}", ""]
        lines.append(f"- {escape_markdown_cell(c.get('interpretation', ''))}")
        _, others = split_warnings(c.get("warnings"))
        lines += [f"- **Warning:** {escape_markdown_cell(note)}" for note in notes]
        if params.get("cluster_by"):
            method = (c.get("confidence_interval") or {}).get("method")
            lines.append(
                f"- Clusters: {c['cluster_count']} by {markdown_code(params['cluster_by'])} "
                f"({c['sample_count']} paired items). Missing cluster IDs: {c.get('missing_cluster_id_count', 0)}. "
                f"CI method: {fmt(method)}."
            )
        test = c.get("test") or {}
        if test.get("description"):
            lines.append(f"- Test: {escape_markdown_cell(test['description'])}")
        if test.get("permutation_distribution"):
            lines.append(f"- Permutation distribution: {test['permutation_distribution']}; validity: {test.get('validity')}")
        eff = c.get("effect_size") or {}
        cont = eff.get("continuous") or {}
        if cont:
            lines.append(f"- Effect sizes: mean difference {fmt(cont.get('mean_difference'))}, d_z {fmt(cont.get('d_z'))} (descriptive), probability of superiority {fmt(cont.get('probability_of_superiority'))}")
        if eff.get("binary"):
            b = eff["binary"]
            lines.append(f"- Discordant pairs: challenger-only correct {b['b_challenger_only_correct']}, baseline-only correct {b['c_baseline_only_correct']}; risk difference {fmt(b.get('risk_difference'))}")
        wlt = c["wins_losses_ties"]
        lines.append(f"- Wins/losses/ties (challenger vs baseline): {wlt['challenger_better']} / {wlt['baseline_better']} / {wlt['ties']}")
        eb = c["excluded_breakdown"]
        lines.append(f"- Exclusions: missing {eb['missing_in']}, invalid {eb['invalid_in']}, metric unavailable {eb['metric_unavailable_in']}, not in all arms {eb['not_in_all_arms']}, filtered out {eb['filtered_out']}")
        if c.get("counted_as_not_solved"):
            lines.append(f"- Counted as not solved (refused, empty or broken answers): {c['counted_as_not_solved']}")
        cov = c["coverage"]
        lines.append("- Coverage: " + "; ".join(f"{arm} {fmt(v['coverage_rate'])} ({v['with_valid_value']}/{v['items']})" for arm, v in cov.items()))
        if c.get("practical_classification") is not None:
            lines.append(f"- Practical importance (descriptive, not equivalence): `{c['practical_classification']}`")
        eq = c.get("equivalence")
        if eq:
            interval = eq.get("interval") or {}
            lines.append(f"- Equivalence (TOST, margin {fmt(eq.get('margin'))}): familywise **{eq.get('familywise_result')}** (Holm-adjusted p_TOST {fmt_p(eq.get('adjusted_p_tost'))}); unadjusted {eq.get('result_unadjusted')} (p_TOST {fmt_p(eq.get('p_tost'))}){'; reason: ' + str(eq['reason']) if eq.get('reason') else ''}")
            if interval:
                lines.append(f"  - {escape_markdown_cell(interval.get('label', ''))}: [{fmt(interval.get('lower'))}, {fmt(interval.get('upper'))}]")
            if eq.get("decision_disagreement"):
                lines.append(f"  - {eq['decision_disagreement']}")
        for w in others:
            lines.append(f"- Warning `{w['code']}`: {escape_markdown_cell(w['message'])}")
        for key, reason in sorted(c.get("unavailable", {}).items()):
            lines.append(f"- Unavailable `{key}`: {reason}")
        for dim in ("by_category", "by_difficulty"):
            bd = c.get("breakdowns", {}).get(dim) or {}
            if bd:
                lines += ["", f"{dim.replace('_', ' ').capitalize()} ({'tests included in the family' if params.get('stratum_tests') else 'descriptive'}):", ""]
                lines += _table(
                    ["Group", "n", "Baseline mean", "Challenger mean", "Difference", "CI", "p", "Adjusted p", *cluster_headers],
                    [[k, v["sample_count"], fmt(v["baseline_mean"]), fmt(v["challenger_mean"]), fmt(v["point_estimate"]), fmt_ci(v.get("confidence_interval")), fmt_p(v.get("p_value")), fmt_p(v.get("adjusted_p_value")), *_cluster_cells(v)] for k, v in bd.items()],
                )
        dis = c.get("disagreements", [])
        if dis:
            lines += ["", f"Largest disagreements ({min(len(dis), MD_DISPLAY_LIMIT)} of {len(dis)} shown):", ""]
            lines += _table(["Record", "Baseline", "Challenger", "Difference"], [[d["id"], fmt(d["baseline"]), fmt(d["challenger"]), fmt(d["difference"])] for d in dis[:MD_DISPLAY_LIMIT]])
        lines.append("")
    lines += ["## Failure-rate comparisons", ""]
    lines += _table(
        ["Pair", "n", "Baseline failure rate", "Challenger failure rate", "Difference", "CI", "p", "Adjusted p (Holm)", *cluster_headers],
        [[f"{names[f['baseline']]} -> {names[f['challenger']]}", f["sample_count"], fmt(f["failure_rate"][f["baseline"]]), fmt(f["failure_rate"][f["challenger"]]), fmt(f["difference"]), fmt_ci(f.get("confidence_interval")), fmt_p(f.get("p_value")), fmt_p(f.get("adjusted_p_value")), *_cluster_cells(f)] for f in p["failure_rate_comparisons"]],
    )
    fam = p.get("families") or {}
    if fam.get("difference"):
        d = fam["difference"]
        lines += ["", f"Difference-test family: {d['size']} member(s), correction `{d['correction']}`."]
        for w in d.get("warnings", []):
            lines.append(f"- Warning `{w['code']}`: {w['message']}")
    if fam.get("equivalence"):
        lines.append(f"Equivalence family: {fam['equivalence']['size']} member(s), correction `holm` (separate from the difference family).")
    variability = p.get("variability") or {}
    for arm_id, var in variability.items():
        lines += ["", f"## Repeated-run variability: {_cell(names[arm_id])}", ""]
        lines += variability_markdown(var, heading=False).splitlines()
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in p.get("limitations", [])]
    lines.append("")
    lines += _provenance_md(p.get("provenance"))
    return "\n".join(lines).rstrip() + "\n"


def variability_rows(v: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for metric, m in v["metrics"].items():
        for e in m["per_item"]:
            rows.append([metric, e["id"], e["category"], e["difficulty"], e["repetitions_used"], e["mean"], e["sd"], e["min"], e["max"], e["changed"], " ".join("" if x is None else f"{x:g}" for x in e["repetition_values"]), " ".join(e["repetition_statuses"])])
    return rows


def variability_csv(v: dict[str, Any]) -> str:
    return _csv(["metric", "record_id", "category", "difficulty", "repetitions_used", "mean", "sd", "min", "max", "changed", "repetition_values", "repetition_statuses"], variability_rows(v))


def _variability_summary(v: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
    """The per-metric summary shared by the Markdown and HTML reports."""
    headers = [
        "Metric", "Items", "Mean of item means", "Question-level CI", "Item spread (SD)",
        "Within-item variance", "Items changing", "Pairwise agreement", "Run mean", "Run SD",
        "Run range",
    ]
    rows = []
    for metric, m in v["metrics"].items():
        gen, item = m["generation_variability"], m["item_variation"]
        rd = m["run_distribution"]["headline_summary"]
        rows.append([
            metric, m["items_with_valid_values"], fmt(item["mean_of_item_means"]),
            fmt_ci(item["question_level_confidence_interval"]), fmt(item["item_spread_sd"]),
            fmt(gen["within_item_variance_mean"]), fmt(gen["items_with_any_change_rate"]),
            fmt(gen.get("mean_pairwise_agreement")), fmt(rd["mean"]), fmt(rd["sd"]),
            f"{fmt(rd['min'])} to {fmt(rd['max'])}",
        ])
    return headers, rows


def variability_markdown(v: dict[str, Any], heading: bool = True) -> str:
    lines = []
    if heading:
        lines += ["# OpenBench AI repeated-run variability", ""]
    lines += [
        f"- Repetitions: {v['repetitions']}; analysis seed: {v['analysis_seed']}; "
        f"unit of analysis: {v['parameters']['unit_of_analysis']}", "",
    ]
    lines += _table(*_variability_summary(v))
    ri = v["response_identity"]
    lines += ["", f"- Exact response identity across repetitions: {fmt(ri['exact_response_identity_rate'])} ({ri['items_with_identical_responses']}/{ri['items_with_response_in_every_repetition']} items)"]
    fail = v["failures"]
    lines.append("- Failures per repetition (missing + invalid): " + ", ".join(f"#{r['repetition_index']}: {r['missing']} + {r['invalid']}" for r in fail["per_repetition"]))
    if fail["items_failing_in_some_repetitions"]:
        lines.append(f"- Items failing in some repetitions: {', '.join(fail['items_failing_in_some_repetitions'][:MD_DISPLAY_LIMIT])}")
    lat = v["latency_and_tokens"]["latency_ms"]
    if lat["available"]:
        lines.append(f"- Latency (ms), mean per repetition: {', '.join(fmt(x, 2) for x in lat['per_repetition_mean'])}")
    lines += ["", f"_{v['interpretation']}_", ""]
    lines += [f"- {item}" for item in v.get("limitations", [])]
    if heading:
        lines += [""] + _provenance_md(v.get("provenance"))
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Preferences
# ---------------------------------------------------------------------------


def _pref_rows(p: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for pair in p["pairs"]:
        a, b = pair["model_a"]["source_id"], pair["model_b"]["source_id"]
        groups = [("overall", "all", pair["overall"])]
        groups += [("category", k, v) for k, v in pair["by_category"].items()]
        groups += [("difficulty", k, v) for k, v in pair["by_difficulty"].items()]
        for dim, label, s in groups:
            ci = s["win_rate_a_confidence_interval"]
            oc = s["outcome_counts"]
            rows.append([a, b, dim, label, s["tasks_in_win_rate"], s["annotations"], s["win_rate_a_task_weighted"], ci.get("lower"), ci.get("upper"), s["win_rate_a_annotation_weighted"], s["tie_rate"], s["neither_rate"], oc["A"], oc["B"], oc["tie"], oc["neither"]])
    return rows


PREF_HEADERS = ["model_a", "model_b", "breakdown", "group", "tasks_in_win_rate", "annotations", "win_rate_a_task_weighted", "ci_lower", "ci_upper", "win_rate_a_annotation_weighted", "tie_rate", "neither_rate", "a_wins", "b_wins", "ties", "neither"]


PREFERENCE_WARNING = (
    "Unblinded analysis: it joins annotations with the identity key. "
    "Do not share it with annotators who are still annotating."
)


def _preference_summary(p: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
    """Display rows for Markdown and HTML. CSV keeps the raw values and counts."""
    headers = [
        "Model A", "Model B", "Breakdown", "Group", "Tasks", "Annotations",
        "A win rate (task-weighted)", "CI (bootstrap over tasks)",
        "A win rate (annotation-weighted)", "Tie rate", "Neither rate",
    ]
    rows = [
        [*r[:6], fmt(r[6]), f"[{fmt(r[7])}, {fmt(r[8])}]", fmt(r[9]), fmt(r[10]), fmt(r[11])]
        for r in _pref_rows(p)
    ]
    return headers, rows


def _annotator_table(p: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
    headers = ["Annotator", "Annotations", "Tasks", "A", "B", "Tie", "Neither", "A win rate"]
    rows = []
    for name, stats in p["per_annotator"].items():
        counts = stats["outcome_counts"]
        rows.append([
            name, stats["annotations"], stats["tasks"], counts["A"], counts["B"],
            counts["tie"], counts["neither"], fmt(stats["win_rate_a_annotation_weighted"]),
        ])
    return headers, rows


def _bradley_terry_table(bt: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
    headers = ["Rank", "Model", "Log strength", "Strength", "Comparisons"]
    rows = [
        [bt["ranks"][m], m, fmt(bt["ratings"][m], 4), fmt(bt["strengths"][m], 4),
         bt["comparisons_per_model"][m]]
        for m in bt["order"]
    ]
    return headers, rows


def _bradley_terry_summary(bt: dict[str, Any]) -> str:
    cv = bt["convergence"]
    return (
        f"Comparisons used: {bt['comparisons']}; ties (half a win each): {bt.get('ties', 0)}; "
        f"'neither' excluded: {bt.get('excluded_neither', 0)}. MM converged in {cv['iterations']} "
        f"iteration(s) (tolerance {cv['tolerance']}, limit {cv['max_iterations']})."
    )


def render_preferences(payload: dict[str, Any], fmt_name: str) -> str:
    if fmt_name == "html":
        from openbench.html_report import render_preferences_html

        return render_preferences_html(payload)
    if fmt_name == "json":
        return to_json(payload)
    if fmt_name == "csv":
        return _csv(PREF_HEADERS, _pref_rows(payload))
    if fmt_name != "markdown":
        raise ConfigurationError(f"Unsupported preference report format '{fmt_name}'")
    p = payload
    lines = ["# OpenBench AI human preference analysis", "", f"> {PREFERENCE_WARNING}", ""]
    lines += [f"- Annotations: {p['annotation_count']}; annotators: {p['annotator_count']}; tasks: {p['task_count']}; unannotated tasks: {p['unannotated_tasks']}", f"- Outcome distribution (display space): {p['outcome_distribution_display_space']}", ""]
    lines += _table(*_preference_summary(p))
    pb = p["position_bias"]
    lines += ["", f"- Position bias: share of decisive choices for response_1 = {fmt(pb['share_choosing_response_1'])}, CI {fmt_ci(pb['confidence_interval'])}"]
    for w in pb.get("warnings", []) + p.get("warnings", []):
        lines.append(f"- Warning `{w['code']}`: {w['message']}")
    lines += ["", "## Agreement", ""]
    for space in ("display_space", "model_space"):
        a = p["agreement"][space]
        lines.append(f"- {space.replace('_', ' ')}: percent agreement {fmt(a['percent_agreement'])} over {a['annotator_pairs_compared']} pair(s); Fleiss' kappa {fmt(a['fleiss_kappa'])} ({a['fleiss_tasks_used']} task(s) with {a['fleiss_ratings_per_task']} ratings)")
        for pair in a["cohens_kappa_pairs"]:
            lines.append(f"  - Cohen's kappa {pair['annotators'][0]} vs {pair['annotators'][1]}: {fmt(pair['cohens_kappa'])} over {pair['shared_tasks']} shared task(s)")
    lines.append(f"- {p['agreement']['note']}")
    lines += ["", "## Annotators", ""]
    lines += _table(*_annotator_table(p))
    if p.get("elo"):
        e = p["elo"]
        lines += ["", "## Elo (optional, relative)", ""]
        lines += _table(["Model", "Rating", "Comparisons"], [[m, fmt(r, 1), e["comparisons_per_model"][m]] for m, r in e["ratings"].items()])
        lines += ["", f"_{e['limitations']}_"]
    if p.get("bradley_terry"):
        bt = p["bradley_terry"]
        lines += ["", "## Bradley-Terry ratings (optional, relative)", ""]
        if bt.get("available"):
            lines += _table(*_bradley_terry_table(bt))
            lines += ["", f"- {_bradley_terry_summary(bt)}"]
        else:
            lines += ["Bradley-Terry ratings are **unavailable** for this pool; no ratings or ranks are shown."]
            for problem in bt.get("problems", []):
                lines.append(f"- `{problem['code']}`: {problem['message']}")
            components = bt.get("components") or []
            if components:
                lines.append("- Comparison graph components:")
                for component in components:
                    lines.append(f"  - {', '.join(component)}")
            else:
                lines.append("- Comparison graph components: none")
        lines += ["", f"_{bt['limitations']}_"]
    if p.get("metric_agreement"):
        from openbench.reporting_v050 import render_agreement_md

        lines += [""] + render_agreement_md(p["metric_agreement"])
    lines += ["", "## Methodology", ""] + [f"- {k.replace('_', ' ')}: {v}" for k, v in p["methodology"].items()]
    lines += [""] + _provenance_md(p.get("provenance"))
    lines += ["", report_doc_markdown("preferences")]
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Audits
# ---------------------------------------------------------------------------


AUDIT_HEADERS = ["check_id", "severity", "title", "message", "record_ids", "run_ids", "classification", "remediation"]


def render_audit(payload: dict[str, Any], fmt_name: str) -> str:
    path = payload["subject"].get("path")
    if path:
        # A report is passed on more often than the data, and a full path can hold a person's name.
        payload = without_folder(payload, Path(path).parent)
    if fmt_name == "html":
        from openbench.html_report import render_audit_html

        return render_audit_html(payload)
    if fmt_name == "json":
        return to_json(payload)
    rows = [[f["check_id"], f["severity"], f["title"], f["message"], " ".join(f["record_ids"]), " ".join(f["run_ids"]), f.get("classification"), f.get("remediation")] for f in payload["findings"]]
    if fmt_name == "csv":
        return _csv(AUDIT_HEADERS, rows)
    if fmt_name != "markdown":
        raise ConfigurationError(f"Unsupported audit report format '{fmt_name}'")
    s = payload["summary"]
    lines = [f"# OpenBench AI quality audit ({payload['kind']})", "", f"- Subject: {escape_markdown_cell(payload['subject'].get('path') or payload['subject'].get('run_id') or payload['subject'].get('repeat_group_id'))}", f"- Findings: {s['errors']} error(s), {s['warnings']} warning(s), {s['info']} info", f"- {payload['non_mutation']}", ""]
    lines += _table(["Check", "Severity", "Title", "Records / runs", "Classification", "Message"], [[r[0], r[1], r[2], (r[4] or r[5])[:200], r[6] or "", r[3]] for r in rows])
    lines += ["", "## Parameters", ""] + [f"- {k}: {v}" for k, v in payload["parameters"].items()]
    return "\n".join(lines).rstrip() + "\n"
