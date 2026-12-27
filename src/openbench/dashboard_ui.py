"""HTML components for the local dashboard. No client scripts or remote assets."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable
from importlib.resources import files
from typing import Any
from urllib.parse import urlencode

from openbench.dashboard_messages import MESSAGES
from openbench.experiments import ExperimentRecord
from openbench.html_report import CSP, esc
from openbench.looks import planned_tasks
from openbench.metrics import METRIC_REGISTRY
from openbench.reporting_v040 import fmt

# All paths in this set are authored locally and use the same 24-unit grid.
_ICONS = {
    "overview": "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
    "compare": "M3 7h17m-5-5 5 5-5 5M21 17H4m5-5-5 5 5 5",
    "groups": "M12 3 2 8l10 5 10-5z M2 12l10 5 10-5M2 16l10 5 10-5",
    "reports": "M5 3h10l4 4v14H5z M14 3v5h5M9 12h6m-6 4h4",
    "search": "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6",
    "filter": "M3 7h8m5 0h5M3 17h3m5 0h10 M16 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0ZM11 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0Z",
    "back": "M21 12H4m7-7-7 7 7 7",
    "arrow": "M4 12h16m-6-6 6 6-6 6",
    "down": "m6 9 6 6 6-6",
    "language": "M3 5h11M8 2v3m4 0Q11 13 3 17m2-9q2 5 7 7m1 6 4-11 5 11m-7-4h5",
    "data": "M4 6c0-5 16-5 16 0s-16 5-16 0Zm0 0v12c0 5 16 5 16 0V6M4 12c0 5 16 5 16 0",
    "runs": "M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0Zm7-4 6 4-6 4z",
    "check": "m5 12 5 5L20 6",
    "sort": "M9 19V4m0 0L4 9m5-5 5 5m1-4v15m0 0 5-5m-5 5-5-5",
    "close": "M6 6l12 12M6 18 18 6",
}
_LOGO = """<svg class="logo" viewBox="0 0 36 36" aria-hidden="true">
<path fill="#5847dc" d="M2 12 18 3l16 9v12l-16 9L2 24Z"/>
<path fill="#8a81ff" d="m2 12 16-9 16 9-16 9Z"/>
<path fill="white" d="m9 12 9-5 9 5-9 5zm-7 4 16 10 16-10v4L18 30 2 20Z"/></svg>"""


def icon(name: str) -> str:
    return (
        '<svg class="icon" aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" '
        f'stroke-width="1.8"><path d="{_ICONS[name]}"/></svg>'
    )


def score_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def metric_name(metric: str) -> str:
    return metric.replace("_", " ").capitalize()


def metric_names(records: Iterable[ExperimentRecord]) -> list[str]:
    names = {name for rec in records for name in (rec.aggregate_scores or {})}
    return sorted(names, key=lambda n: (n != "exact_match", n))


def select(name: str, label: str, options: Iterable[tuple[str, str]], value: str) -> str:
    choices = "".join(
        f'<option value="{esc(k)}"{" selected" if k == value else ""}>{esc(v)}</option>'
        for k, v in options
    )
    return f'<select aria-label="{esc(label)}" name="{name}">{choices}</select>'


def status_label(status: str, view: View) -> str:
    key = f"status_{status}"
    return view.tr(key) if key in MESSAGES["en"] else status.capitalize()


def status_badge(status: str, view: View) -> str:
    kind = {"completed": "success", "failed": "danger"}.get(status, "muted")
    return f'<span class="badge {kind}"><i></i>{esc(status_label(status, view))}</span>'


def _use_percent(metric: str, values: Iterable[float]) -> bool:
    """Don't infer units from a small sample or load plugins for a saved report."""
    kind = getattr(METRIC_REGISTRY.get(metric), "score_kind", "unknown")
    return kind in ("binary", "bounded_continuous") and all(0 <= v <= 1 for v in values)


class View:
    """The language and current query live in links, never in cookies or global state."""

    def __init__(self, lang: str = "", **query: str):
        self.lang = lang if lang in MESSAGES else "en"
        self.query = query

    def tr(self, key: str, **values: Any) -> str:
        template = MESSAGES[self.lang].get(key, MESSAGES["en"][key])
        return template.format(**values)

    def items(self, run: ExperimentRecord) -> str:
        """Answered and asked tasks. A test that may stop early also says how many it planned."""
        planned = planned_tasks(run)
        counts = f"{run.completed_items}/{run.total_items}"
        return self.tr("items_of_planned", items=counts, planned=planned) if planned else counts

    def run_count(self, count: int) -> str:
        return self.tr("one_run" if count == 1 else "run_count", count=count)

    def _params(self, query: dict[str, str]) -> dict[str, str]:
        params = {k: v for k, v in query.items() if v and k != "lang"}
        if self.lang != "en":
            params["lang"] = self.lang
        return params

    def url(self, path: str = "/", **query: str) -> str:
        params = self._params(query)
        return esc(path + ("?" + urlencode(params) if params else ""))

    def current(self, path: str = "/", **changes: str) -> str:
        return self.url(path, **{**self.query, **changes})

    def group_url(self, group_id: str) -> str:
        return self.url("/groups/" + group_id, metric=self.query.get("metric", ""))

    def hidden(self, *exclude: str) -> str:
        return "".join(
            f'<input type="hidden" name="{k}" value="{esc(v)}">'
            for k, v in self._params(self.query).items()
            if k not in exclude
        )

    def search(self, path: str, label: str) -> str:
        value = self.query.get("q", "")
        clear = ""
        if value:
            clear = (
                f'<a aria-label="{esc(self.tr("clear_search"))}" '
                f'href="{self.current(path, q="", page="")}">{icon("close")}</a>'
            )
        return (
            f'<form class="search" role="search" action="{esc(path)}" method="get">'
            f'{self.hidden("q", "page")}<button aria-label="{esc(self.tr("search"))}">'
            f'{icon("search")}</button><input aria-label="{esc(label)}" type="text" name="q" '
            f'value="{esc(value)}" placeholder="{esc(label)}">{clear}</form>'
        )

    def picker(
        self,
        path: str,
        key: str,
        label: str,
        choices: list[tuple[str, str]],
        *,
        prefix: str = "",
    ) -> str:
        links = "".join(
            f'<a href="{self.current(path, **{key: value, "page": ""})}">'
            f"{esc(text)}{icon('check') if label == text else ''}</a>"
            for value, text in choices
        )
        return (
            f'<details name="menus" class="picker"><summary class="btn">{icon(prefix) if prefix else ""}'
            f'<span>{esc(label)}</span>{icon("down")}</summary><div class="popup">{links}</div></details>'
        )

    def _language_switch(self, path: str) -> str:
        links = []
        for code, messages in MESSAGES.items():
            if code == self.lang:
                continue
            url = View(code).url(path, **self.query)
            tag = esc(messages.get("html_lang", code))
            name = esc(messages.get("language_name", code))
            if len(MESSAGES) == 2:
                return f'<a class="lang" href="{url}" lang="{tag}">{icon("language")}{name}</a>'
            links.append(f'<a href="{url}" lang="{tag}">{name}</a>')
        if not links:
            return ""
        current = esc(MESSAGES[self.lang].get("language_name", self.lang))
        return (
            f'<details name="menus" class="picker"><summary class="lang" aria-label="{esc(self.tr("language"))}">'
            f"{icon('language')}{current}{icon('down')}</summary>"
            f'<div class="popup">{"".join(links)}</div></details>'
        )

    def frame(self, title: str, body: str, *, active: str = "overview", path: str = "/") -> str:
        t = self.tr
        nav = []
        for key, route, text in [
            ("overview", "/", t("overview")),
            ("compare", "/compare", t("nav_compare")),
            ("groups", "/groups", t("nav_groups")),
            ("reports", "/reports", t("reports")),
        ]:
            selected = ' aria-current="page"' if key == active else ""
            nav.append(f'<a href="{self.url(route)}"{selected}>{icon(key)}{text}</a>')
        html_lang = MESSAGES[self.lang].get("html_lang", self.lang)
        # Narrow screens show these labels next to cells instead of a table header.
        labels = ";".join(
            f"--label-{key}:{json.dumps(t(key), ensure_ascii=False)}"
            for key in ("cost", "tokens", "response", "reference")
        )
        styles = files("openbench").joinpath("dashboard.css").read_text(encoding="utf-8")
        return (
            f'<!doctype html><html lang="{esc(html_lang)}"><head><meta charset="utf-8">'
            f'<meta http-equiv="Content-Security-Policy" content="{CSP}">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{esc(title)} · OpenBench</title><style>{styles}</style></head><body style="{esc(labels)}">'
            f'<a href="#main" class="skip">{t("skip_to_content")}</a>'
            f'<header><div class="wrap bar"><a class="brand" href="{self.url()}">'
            f'{_LOGO}OpenBench</a><nav aria-label="{esc(t("workspace"))}">{"".join(nav)}</nav>'
            f'<div class="tools"><span class="local"><i></i>{t("read_only")}</span>'
            f"{self._language_switch(path)}</div>"
            f'</div></header><main id="main" class="wrap">{body}</main></body></html>'
        )

    def title(self, name: str, subtitle: str = "", actions: str = "") -> str:
        return (
            f'<div class="page-head"><div><h1>{esc(name)}</h1>{subtitle}</div>'
            f'<div class="actions">{actions}</div></div>'
        )

    def pagination(self, path: str, page: str, total: int, size: int) -> tuple[int, str]:
        count = max(1, (total + size - 1) // size)
        if count == 1:
            return 0, ""
        try:
            number = int(page)
        except ValueError:
            number = 1
        if not 1 <= number <= count:
            number = 1
        parts = []
        if number > 1:
            parts.append(
                f'<a href="{self.current(path, page=str(number - 1))}">{self.tr("previous")}</a>'
            )
        parts.append(f"<span>{self.tr('page_number', number=number, count=count)}</span>")
        if number < count:
            parts.append(
                f'<a href="{self.current(path, page=str(number + 1))}">{self.tr("next")}</a>'
            )
        label = esc(self.tr("pages"))
        pager = f'<nav class="pager" aria-label="{label}">{" ".join(parts)}</nav>'
        return (number - 1) * size, pager

    def empty(self, message: str, note: str = "") -> str:
        return f'<div class="empty">{icon("data")}<strong>{esc(message)}</strong>{esc(note)}</div>'


def _stability(view: View, analysis: dict[str, Any], metric: str) -> str:
    """A text match across all rounds and a score change have different denominators."""
    t = view.tr
    identity = analysis["response_identity"]
    changes = analysis["metrics"][metric]["generation_variability"]
    eligible = changes["items_with_two_or_more_valid_repetitions"]
    change_rate = changes["items_with_any_change_rate"]
    rows = [
        (
            t("identical_responses"),
            t("every_run"),
            identity["items_with_identical_responses"],
            identity["items_with_response_in_every_repetition"],
        ),
        (
            t("score_changed"),
            t("valid_scores"),
            round(eligible * change_rate) if change_rate is not None else 0,
            eligible,
        ),
    ]
    return (
        '<div class="stability">'
        + "".join(
            f'<div class="row"><span>{title}<small>{hint}</small></span>'
            f"<b>{str(count) + ' / ' + str(total) if total else '—'}</b></div>"
            for title, hint, count, total in rows
        )
        + "</div>"
    )


def score_panel(
    view: View,
    records: list[ExperimentRecord],
    path: str = "/",
    *,
    analysis: dict[str, Any] | None = None,
) -> str:
    """Compare runs on one metric. Connect only adjacent repetitions of the same group."""
    t = view.tr
    metrics = metric_names(records)
    if not metrics:
        return ""
    metric = view.query.get("metric", "")
    if metric not in metrics:
        metric = metrics[0]
    name = metric_name(metric)
    picker = view.picker(path, "metric", name, [(k, metric_name(k)) for k in metrics])
    series: dict[str, list[tuple[int, float, ExperimentRecord]]] = defaultdict(list)
    for rec in records:
        value = score_number((rec.aggregate_scores or {}).get(metric))
        if value is not None:
            group = rec.repeat_group_id or rec.run_id
            series[group].append((getattr(rec, "repetition_index", 0), value, rec))
    if not series:
        return ""
    # One chart must never join runs on different datasets or invent missing observations.
    datasets = {
        getattr(r, "dataset_checksum", None) or getattr(r, "dataset_identifier", "")
        for r in records
    }
    if len(datasets) > 1:
        return f'<div class="notice">{t("select_dataset")}</div>'
    # Independent runs have no position on a repetition axis. Keep them in the table.
    grouped = [line for line in series.values() if line[0][2].repeat_group_id]
    repeats = any(len({i for i, _, _ in line}) > 1 for line in grouped)
    candidates = grouped if repeats else [[point] for line in series.values() for point in line]
    selected = candidates[:4]
    values = [y for line in selected for _, y, _ in line]
    percent = _use_percent(metric, values)
    low = min(values)
    high = max(values)
    if percent:
        bottom = 0.6 if low >= 0.6 else 0.2 if low >= 0.2 else 0.0
        top = 1.0
    else:
        bottom, top = min(low, 0.0), max(high, 0.0)
    if top == bottom:
        top = bottom + 1
    span = top - bottom
    first = min(i for line in selected for i, _, _ in line)
    last = max(i for line in selected for i, _, _ in line)
    # Scatter independent runs along a categorical axis, without any interpolated line.
    if not repeats:
        selected = [[(i, y, rec)] for i, line in enumerate(selected) for _, y, rec in line[:1]]
        first, last = 0, len(selected) - 1
    left, right = 6, 94

    def x(i: int) -> float:
        return 50.0 if first == last else left + (right - left) * (i - first) / (last - first)

    def y_coord(v: float) -> float:
        return 10 + 82 * (top - v) / span

    def label(v: float) -> str:
        return f"{v:g}" if not percent else f"{v:.0%}"

    def score_label(v: float) -> str:
        return f"{v:.1%}" if percent else fmt(v)

    parts = []
    for tick in range(5):
        at = 10 + 82 * tick / 4
        parts.append(
            f'<div class="gridline" style="top:{at}%"><span>{label(top - span * tick / 4)}</span></div>'
        )
    indices = sorted({i for line in selected for i, _, _ in line})
    for i in indices[:: max(1, math.ceil(len(indices) / 6))]:
        caption = t("rep") if repeats else t("run")
        parts.append(f'<span class="tick" style="left:{x(i):.3f}%">{caption} {i + 1}</span>')
    lines: list[str] = []
    points: list[str] = []
    summaries: list[str] = []
    legend: list[str] = []
    multiple = len(candidates) > len(selected)
    for j, series_data in enumerate(selected):
        series_data.sort(key=lambda row: row[0])
        rec = series_data[0][2]
        group_id = rec.repeat_group_id if repeats else None
        target = view.group_url(group_id) if group_id else view.url("/runs/" + rec.run_id)
        name_html = esc(rec.model_name)
        if sum(line[0][2].model_name == rec.model_name for line in selected) > 1:
            name_html += f" · {esc((group_id or rec.run_id)[-6:])}"
        coords: list[str] = []
        prev = None
        for index, score, run in series_data:
            if prev is not None and index != prev + 1:
                coords.append("M")
            px, py = x(index), y_coord(score)
            coords.append(f"{px:.3f},{py:.3f}")
            prev = index
            desc = f"{run.model_name} · {run.run_id} · {metric} {fmt(score)}"
            # Keep the axis legible on narrow screens and label only sparse, distinct points.
            collision = (
                any(
                    i == index and other.run_id != run.run_id and abs(y_coord(v) - py) < 14
                    for other_line in selected
                    for i, v, other in other_line
                )
                if len(indices) <= 4
                else True
            )
            if not collision:
                points.append(
                    f'<text x="{px:.3f}%" y="{py:.3f}%" dy="-10" class="s{j}" '
                    f'text-anchor="middle">{label(score) if percent and score * 100 == round(score * 100) else score_label(score)}</text>'
                )
            points.append(
                f'<a href="{view.url("/runs/" + run.run_id)}" class="s{j}" aria-label="{esc(desc)}">'
                f'<circle cx="{px:.3f}%" cy="{py:.3f}%" r="4.5"><title>{esc(desc)}</title></circle></a>'
            )
        if len(coords) > 1:
            line = "M" + " ".join(coords)
            lines.append(f'<path class="s{j}" d="{line}" vector-effect="non-scaling-stroke"/>')
            if j == 0 and "M" not in coords:
                a, b = x(series_data[0][0]), x(series_data[-1][0])
                lines.insert(
                    0,
                    (
                        '<defs><linearGradient id="area" x2="0" y2="1">'
                        '<stop stop-color="var(--c0)" stop-opacity=".16"/>'
                        '<stop offset="1" stop-color="var(--c0)" stop-opacity=".01"/>'
                        "</linearGradient></defs>"
                        f'<path d="{line} L{b:.3f},92 L{a:.3f},92 Z" fill="url(#area)" stroke="none"/>'
                    ),
                )
        series_values = [v for _, v, _ in series_data]
        avg = sum(series_values) / len(series_values)
        count = len(series_values)
        summary = view.run_count(count)
        spread = ""
        if count > 1 and min(series_values) == max(series_values):
            spread = t("same_score")
        elif count > 1:
            spread = (
                t("range")
                + f" {score_label(min(series_values))} – {score_label(max(series_values))}"
            )
        key = f'<span class="swatch s{j}"></span>'
        legend.append(
            f'<a href="{target}" title="{esc(group_id or rec.run_id)}">{key}{name_html}</a>'
        )
        bar = f'<div class="track"><i style="width:{avg * 100:.4f}%"></i></div>' if percent else ""
        summaries.append(
            f'<a href="{target}" class="series s{j}" title="{esc(group_id or rec.run_id)}">'
            f"<div><b>{name_html}</b><strong>{score_label(avg)}</strong></div>{bar}"
            f'<div class="muted"><span>{summary}</span><span>{spread}</span></div></a>'
        )
    caption = t("score_by_repetition") if repeats else t("run_scores")
    alt = t("metric_by_repetition" if repeats else "metric_by_run", metric=name)
    notes = []
    if multiple:
        notes.append(t("first_groups" if repeats else "first_runs"))
    if repeats and len(grouped) < len(series):
        notes.append(t("independent_runs"))
    hint = " · ".join(notes)
    side_title = t("group_averages") if repeats else t("run_summary")
    if repeats and analysis and metric in analysis["metrics"]:
        side_title = t("group_stability")
        summaries.append(_stability(view, analysis, metric))
    return (
        '<div class="insights"><section class="panel trend">'
        f'<div class="row"><h2>{caption}</h2>{picker}</div>'
        f'<div class="plot">{"".join(parts)}'
        f'<svg aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">{"".join(lines)}</svg>'
        f'<svg aria-label="{esc(alt)}">{"".join(points)}</svg></div>'
        f'<div class="legend">{"".join(legend)}<small>{hint}</small></div></section>'
        f'<section class="panel means"><div class="row"><h2>{side_title}</h2>'
        f'<span class="muted">{esc(name)}</span></div><div class="series-list">{"".join(summaries)}</div></section></div>'
    )


def report_scores(view: View, payload: dict[str, Any]) -> str:
    """Use scores in the saved analysis, which can differ from runs on disk."""
    scores = {k: m["run_distribution"]["headline_scores"] for k, m in payload["metrics"].items()}
    count = max((len(line) for line in scores.values()), default=0)
    if not count:
        return ""
    t = view.tr
    identity = payload.get("response_identity")
    note = ""
    if identity:
        identical = identity["items_with_identical_responses"]
        complete = identity["items_with_response_in_every_repetition"]
        label = t("exact_response_identity")
        ratio = f"{esc(identical)} / {esc(complete)}" if complete else "—"
        note = f"<small>{label} · {ratio}</small>"
    columns = "".join(f"<th>{t('rep')} {i + 1}</th>" for i in range(count))
    rows: list[str] = []
    for name, values in scores.items():
        cells = []
        percent = _use_percent(name, (v for raw in values if (v := score_number(raw)) is not None))
        for index in range(count):
            value = score_number(values[index]) if index < len(values) else None
            if value is None:
                cells.append("<td>—</td>")
                continue
            bar = ""
            if percent:
                bar = f'<div class="track"><i style="width:{value * 100:.4f}%"></i></div>'
            label = f"{value:.1%}" if percent else fmt(value)
            cells.append(f"<td><b>{label}</b>{bar}</td>")
        rows.append(
            f'<tr class="s{len(rows) % 4}"><td>{esc(metric_name(name))}</td>{"".join(cells)}</tr>'
        )
    return (
        f'<section class="panel"><div class="table-top"><h2>{t("scores_by_repetition")}</h2>{note}</div>'
        f'<div class="scroll"><table class="score-matrix"><thead><tr><th>{t("metric")}</th>{columns}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div></section>"
    )
