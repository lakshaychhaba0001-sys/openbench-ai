"""``openbench serve``: a read-only local dashboard (v0.5.0, issue #36).

A small standard-library web server (``http.server``) that lists stored runs and repeat groups,
shows each run's scores and per-item results, a group's variability summary, and analysis
reports saved as JSON or HTML in a reports directory.

Safety rules:

* **Read-only.** It only reads the experiments and reports directories; it never writes,
  creates or deletes files (only ``GET`` and ``HEAD`` are answered).
* **Local by default.** It listens on ``127.0.0.1``. Any other address needs ``--allow-remote``.
* **Escaped output.** Dataset prompts and model answers are untrusted text; every value is
  HTML-escaped and every page carries a Content-Security-Policy that blocks scripts.
* **No path traversal.** Run, group and report names are validated, and report files must
  resolve inside the reports directory.
"""

from __future__ import annotations

import ipaddress
import re
import threading
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from openbench.dashboard_compare import compare_runs, same_scoring, same_tasks
from openbench.dashboard_ui import (
    View,
    icon,
    metric_name,
    metric_names,
    report_scores,
    score_number,
    score_panel,
    status_badge,
    status_label,
)
from openbench.exceptions import OpenBenchError
from openbench.experiments import ExperimentManager, ExperimentRecord
from openbench.html_report import (
    CSP,
    _page,
    _table,
    esc,
    generic_html_body,
    paired_html_body,
    ranking_html_body,
    render_html,
)
from openbench.jsonread import read_json
from openbench.looks import planned_tasks
from openbench.performance import (
    extract_run_latency_and_cost_per_item,
    format_cost_amount,
    format_performance_lines,
)
from openbench.points import (
    NOT_MARKED,
    evidence,
    judge_name,
    marks_by_metric,
    marks_needed,
    marks_of_task,
    open_marks,
    point_earned,
    point_state,
    verdict_of,
)
from openbench.reporting_v040 import fmt

RUN_ID_RE = re.compile(r"^run_[A-Za-z0-9_-]{1,80}$")
GROUP_ID_RE = re.compile(r"^grp_[A-Za-z0-9_-]{1,80}$")
REPORT_RE = re.compile(r"^[A-Za-z0-9_.-]{1,160}\.(json|html)$")
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_HOST = re.compile(r"(\[[^\[\]@/\s]+\]|[^\[\]:@/\s]+)(?::\d{0,5})?")
MAX_ITEMS_SHOWN = 500
MAX_TEXT = 600


def _created(record: ExperimentRecord) -> str:
    when = esc(record.created_at)
    date = esc(record.created_at.split("T")[0])
    clock = esc(record.created_at[11:19]) if "T" in record.created_at else ""
    return f'<time datetime="{when}" title="{when}">{date}<small>{clock}</small></time>'


def _points(v: View, names: list[str], judge: str | None, marks: dict[str, Any]) -> str:
    """The checklist points of one answer, in the words of ``runs show --item``.

    The texts of points, the quotes and the judge's name come from outside: each is escaped, and kept
    apart with ``<bdi>`` so that direction marks in it can't turn the words around it.
    """
    t = v.tr
    metrics = esc(", ".join(map(metric_name, names)))
    source = t("points_of", metrics=metrics)
    if judge:
        source = t("points_marked_by", metrics=metrics, judge=f"<bdi>{esc(judge)}</bdi>")
    kind = verdict_of(marks)
    if kind == "not_judged":
        return f'<div class="verdict">{t("points_not_judged")}<small>{source}</small></div>'

    not_marked = open_marks(marks)
    counts = t(
        "points_counts_open" if not_marked else "points_counts",
        earned=esc(marks["marks_earned"]),
        available=esc(marks["marks_available"]),
        needed=marks_needed(marks),
        open=esc(not_marked),
    )
    broken = len(marks["must_pass_broken"])
    verdict = t(
        "points_one_broken" if kind == "broken" and broken == 1 else f"points_{kind}",
        counts=counts,
        broken=broken,
    )
    rows = []
    for point in marks["points"]:
        state = point_state(point)
        look = {"kept": "success", "not marked": "muted"}.get(state, "danger")
        text = f"<bdi>{esc(' '.join(str(point['text']).split()))}</bdi>"
        if point.get("avoid"):
            text = t("point_must_not" if point.get("must_pass") else "point_avoid", text=text)
        elif point.get("must_pass"):
            text = t("point_must", text=text)
        note = ""
        quote = evidence(point)
        if quote is not None:
            note = t("point_quote", quote=f"<bdi>{esc(' '.join(quote.split()))}</bdi>")
        elif point["kept"] is None:
            reason = str(point.get("reason"))
            note = t("point_why", reason=t(f"point_{reason if reason in NOT_MARKED else 'no_decision'}"))
            if reason == "quote_too_short":
                note += f': "<bdi>{esc(point.get("quote"))}</bdi>"'
        earned = t("point_marks", earned=esc(point_earned(point)), marks=esc(point["marks"])) if point["marks"] else ""
        rows.append(
            f'<li><span class="badge {look}">{t("point_" + state.replace(" ", "_"))}</span>'
            f"<span>{earned}</span><div>{text}{f'<small>{note}</small>' if note else ''}</div></li>"
        )
    return (
        f'<details class="verdict"><summary>{icon("down")}<span>{verdict}<small>{source}</small></span></summary>'
        f"<ul>{''.join(rows)}</ul></details>"
    )


def _long(text: str) -> str:
    """A long text with its first part as the button that opens the rest.

    It is cut between two words where it can be, and the dots go away once it is open, so that the
    open text reads as it was written.
    """
    cut = next((i for i in range(MAX_TEXT, MAX_TEXT - 80, -1) if text[i].isspace()), None)
    first, rest = (text[:MAX_TEXT], text[MAX_TEXT:]) if cut is None else (text[:cut], text[cut + 1 :])
    return (
        f'<details><summary>{esc(first)}<span class="more"> …</span></summary>{esc(rest)}</details>'
    )


class Dashboard:
    """Builds the pages; separate from the HTTP handler so it can be tested directly."""

    def __init__(self, experiments_dir: str | Path, reports_dir: str | Path | None = None) -> None:
        self.manager = ExperimentManager(experiments_root=experiments_dir)
        self.experiments_dir = Path(experiments_dir)
        self.reports_dir = Path(reports_dir) if reports_dir else None

    # -- pages ---------------------------------------------------------------------------------
    def index(
        self,
        status: str = "",
        provider: str = "",
        group: str = "",
        model: str = "",
        dataset: str = "",
        *,
        q: str = "",
        metric: str = "",
        sort: str = "",
        lang: str = "",
    ) -> str:
        filters = {
            "status": status.strip(),
            "provider": provider.strip(),
            "group": group.strip(),
            "model": model.strip(),
            "dataset": dataset.strip(),
        }
        q = q.strip()
        v = View(lang, **filters, q=q, metric=metric, sort=sort)
        t = v.tr
        all_runs = self.manager.list_runs()
        runs = (
            self.manager.list_runs(
                status=filters["status"] or None,
                provider=filters["provider"] or None,
                repeat_group_id=filters["group"] or None,
                model=filters["model"] or None,
                dataset=filters["dataset"] or None,
            )
            if any(filters.values())
            else list(all_runs)
        )
        if q:
            runs = [
                r
                for r in runs
                if q.casefold()
                in " ".join(
                    (
                        r.run_id,
                        r.model_name,
                        r.model_provider,
                        r.repeat_group_id or "",
                        getattr(r, "dataset_identifier", ""),
                    )
                ).casefold()
            ]
        runs.sort(
            key=lambda r: (r.created_at, getattr(r, "repetition_index", 0), r.run_id),
            reverse=sort != "oldest",
        )
        labels = {
            "status": (t("status"), "status"),
            "provider": (t("provider"), "model_provider"),
            "model": (t("model"), "model_name"),
            "dataset": (t("dataset"), "dataset_identifier"),
            "group": (t("group"), "repeat_group_id"),
        }
        options = {}
        quick = []
        for key, (caption, attr) in labels.items():
            values = sorted({getattr(r, attr) for r in all_runs if getattr(r, attr, None)})
            options[key] = values
            if values:
                links = " · ".join(
                    f'<a href="{v.current(**{key: value})}">'
                    f"{esc(status_label(value, v).lower() if key == 'status' else value)}</a>"
                    for value in values
                )
                quick.append(f"<p>{caption}: {links}</p>")
        active = [f"{k}={esc(val)}" for k, val in filters.items() if val]
        if q:
            active.append("q=" + esc(q))
        active_line = ""
        if active:
            active_line = (
                f'<p class="active-filters">{t("active_filters")}: {", ".join(active)}. '
                f'<a href="{v.url()}">{t("show_all_runs")}</a></p>'
            )
        filter_menu = (
            f'<details name="menus" class="picker"><summary class="btn">{icon("filter")}{t("filters")}'
            f"{' · ' + str(len(active)) if active else ''}</summary>"
            f'<div class="popup filters">{"".join(quick) or t("no_filters")}</div></details>'
        )
        all_datasets = t("all_datasets")
        datasets = v.picker(
            "/",
            "dataset",
            filters["dataset"] or all_datasets,
            [("", all_datasets)] + [(d, d) for d in options["dataset"]],
            prefix="data",
        )
        # A filtered view should open the visible runs, even when displayed oldest first.
        base = candidate = ""
        if runs and active:
            recent = runs[::-1] if sort == "oldest" else runs
            latest = recent[0]
            candidate = latest.run_id
            base = next(
                (r.run_id for r in recent[1:] if r.dataset_checksum == latest.dataset_checksum),
                "",
            )
        compare = (
            f'<a class="btn primary" href="{v.url("/compare", base=base, candidate=candidate, metric=metric)}">'
            f"{icon('compare')}{t('compare_runs')}</a>"
        )
        models = len({(r.model_provider, r.model_name) for r in runs})
        items = sum(r.completed_items for r in runs)
        counts = [
            ("runs", v.run_count(len(runs))),
            ("groups", t("one_model" if models == 1 else "model_count", count=models)),
            ("data", t("one_item" if items == 1 else "item_count", count=items)),
        ]
        summary = (
            '<div class="facts">'
            + "".join(f"<span>{icon(key)}{label}</span>" for key, label in counts)
            + "</div>"
        )
        title = t("evaluation_overview")
        body = [v.title(title, summary, datasets + compare), score_panel(v, runs)]
        if filters["model"] and filters["dataset"]:
            body.append(self._trend(v, runs))
        sort_picker = v.picker(
            "/",
            "sort",
            t("oldest_first") if sort == "oldest" else t("newest_first"),
            [
                ("", t("newest_first")),
                ("oldest", t("oldest_first")),
            ],
            prefix="sort",
        )
        body.append(
            f'<section class="panel runs" id="runs"><div class="row table-top">'
            f'<h2>{t("runs")} ({len(runs)})</h2><div class="actions">'
            f"{v.search('/', t('search_runs'))}{filter_menu}{sort_picker}</div>"
            f"</div>{active_line}"
        )
        if not runs:
            body.append(
                v.empty(
                    t("no_runs"),
                    t("no_runs_hint"),
                )
            )
        else:
            body.append(self._runs_table(v, runs))
        body.append("</section>")
        if runs:
            body.append(self._collections(v, runs))
        elif self.reports_dir:
            body.append(self._collections(v, [], "reports"))
        return v.frame(title, "".join(body))

    def _trend(self, v: View, runs: list[ExperimentRecord]) -> str:
        """Completed runs of one model on one dataset, oldest first, with each score's change."""
        runs = sorted(
            (r for r in runs if r.status == "completed"),
            key=lambda r: (r.created_at, r.repetition_index, r.run_id),
        )
        if len(runs) < 2:
            return ""
        t = v.tr
        metrics = metric_names(runs)
        heads = [t("created"), t("run"), *map(metric_name, metrics), t("est_cost")]
        many_providers = len({r.model_provider for r in runs}) > 1
        rows = []
        before: ExperimentRecord | None = None
        for r in runs:
            name = f'<a href="{v.url("/runs/" + r.run_id)}"><code>{esc(r.run_id)}</code></a>'
            if many_providers:
                name += f'<span class="rep">{esc(r.model_provider)}</span>'
            if r.repeat_group_id:
                name += f'<span class="rep">{t("rep_number", number=r.repetition_index + 1)}</span>'
            if r.variant:
                name += f'<span class="rep">{esc(r.variant)}</span>'
            if planned_tasks(r):
                name += f'<span class="rep">{esc(v.items(r))}</span>'
            cells = [_created(r), name]
            for metric in metrics:
                score = score_number((r.aggregate_scores or {}).get(metric))
                cell = "—" if score is None else f"<b>{esc(fmt(score))}</b>"
                if score is not None and before is not None:
                    cell += self._score_change(before, r, metric)
                cells.append(cell)
            cells.append(esc(self._estimated_cost(self.manager.load_performance(r.run_id))))
            rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
            before = r
        return (
            f'<section class="panel" id="trend"><div class="table-top"><h2>{t("trend")}</h2>'
            f"<small>{t('trend_hint')} {t('paired_hint')}</small></div>"
            '<div class="scroll"><table class="trend-table"><thead><tr>'
            f"{''.join(f'<th>{esc(head)}</th>' for head in heads)}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div></section>"
        )

    def _score_change(self, before: ExperimentRecord, after: ExperimentRecord, metric: str) -> str:
        """The change in one score since the run before, or a dash if the two can't be compared."""
        old = score_number((before.aggregate_scores or {}).get(metric))
        new = score_number((after.aggregate_scores or {}).get(metric))
        if (
            old is None
            or new is None
            or not same_tasks(before, after)
            or not same_scoring(self.manager, before, after, metric)
        ):
            return ' <span class="change">—</span>'
        shift = round(new - old, 6)
        kind = "higher" if shift > 0 else "lower" if shift < 0 else "same"
        text = f"{shift:+.4f}".replace("-", "−") if shift else "0.0000"
        return f' <span class="change {kind}">{text}</span>'

    def _runs_table(self, v: View, runs: list[ExperimentRecord]) -> str:
        headers = (
            "model_run",
            "status",
            "dataset",
            "items",
            "scores",
            "est_cost",
            "tokens",
            "group",
            "created",
        )
        head = "".join(f"<th>{esc(v.tr(key))}</th>" for key in headers)
        rows = []
        allow_selection = len(runs) > 1
        for r in runs:
            perf = self.manager.load_performance(r.run_id)
            scores = "".join(
                f'<div class="score"><span>{esc(metric_name(k))}</span><b>{esc(fmt(value))}</b></div>'
                for k, value in sorted((r.aggregate_scores or {}).items())
            )
            provider = esc(r.model_provider)
            model = f"<b>{esc(r.model_name)}</b>"
            group = "-"
            if r.repeat_group_id:
                gid = r.repeat_group_id
                rep = r.repetition_index + 1
                label = v.tr("rep_number", number=rep)
                model += f'<span class="rep">{label}</span>'
                group = f'<a href="{v.group_url(gid)}">{esc(gid)}</a>'
            run = (
                f'<a href="{v.url("/runs/" + r.run_id)}">{model}<small>{esc(r.run_id)}</small></a>'
            )
            if allow_selection:
                run += (
                    f'<input form="select-runs" type="checkbox" name="pick" value="{esc(r.run_id)}" '
                    f'aria-label="{esc(v.tr("select"))} {esc(r.run_id)}">'
                )
            cells = [
                run,
                status_badge(r.status, v),
                f"{esc(getattr(r, 'dataset_identifier', '') or '—')}<small>{provider}</small>",
                esc(v.items(r)),
                scores or "—",
                esc(self._estimated_cost(perf)),
                esc(self._token_total(perf, v)),
                group,
                _created(r),
            ]
            rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        control = ""
        if allow_selection:
            control = (
                '<form class="selection" action="/compare" method="get" id="select-runs">'
                f"{v.hidden('status', 'provider', 'group', 'model', 'dataset', 'q', 'sort')}"
                f"<span>{v.tr('selected')}</span>"
                f'<button type="reset" aria-label="{esc(v.tr("clear_selection"))}">{icon("close")}</button>'
                f'<button type="submit" class="btn primary">{icon("compare")}{v.tr("compare_selected")}</button></form>'
            )
        return (
            f'<div class="scroll"><table class="run-table"><thead><tr>{head}</tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table></div>{control}"
        )

    def _collections(self, v: View, runs: list[ExperimentRecord], section: str = "") -> str:
        t = v.tr
        panels = []
        if section != "reports":
            groups: dict[str, list[ExperimentRecord]] = {}
            for r in runs:
                if r.repeat_group_id:
                    groups.setdefault(r.repeat_group_id, []).append(r)
            entries = []
            only_label = t("only_group")
            for gid, members in groups.items():
                link = v.group_url(gid)
                only = v.current(group=gid) if not section else v.url(group=gid)
                entries.append(
                    f'<div class="entry"><a href="{link}">{icon("groups")}<span>'
                    f"<b>{esc(members[0].model_name)}</b><small>{esc(gid)} · "
                    f"{v.run_count(len(members))}</small></span></a>"
                    f'<small>(<a href="{only}">{only_label}</a>)</small></div>'
                )
            panels.append(
                f'<section class="panel collection"><h2>{t("repeat_groups")} ({len(groups)})</h2>'
                + ("".join(entries) or v.empty(t("no_groups")))
                + "</section>"
            )
        if section == "reports" or (self.reports_dir and not section):
            reports = self._reports()
            entries = []
            for name in sorted(reports, key=lambda f: not f.endswith(".json")):
                detail = (
                    t("dashboard_view") + " · JSON"
                    if name.endswith(".json")
                    else t("static_snapshot") + " · HTML"
                )
                entries.append(
                    f'<div class="entry"><a href="{v.url("/reports/" + name)}">{icon("reports")}'
                    f"<span><b>{esc(name)}</b><small>{detail}</small></span>{icon('arrow')}</a></div>"
                )
            panels.append(
                f'<section class="panel collection"><h2>{t("reports")} ({len(reports)})</h2>'
                + (
                    "".join(entries)
                    or v.empty(
                        t("no_reports"),
                        t("no_reports_hint"),
                    )
                )
                + "</section>"
            )
        return f'<div class="collections">{"".join(panels)}</div>'

    def collection(self, section: str, lang: str = "") -> str:
        v = View(lang)
        title = v.tr("nav_groups") if section == "groups" else v.tr("saved_reports")
        runs = self.manager.list_runs() if section == "groups" else []
        return v.frame(
            title,
            v.title(title) + self._collections(v, runs, section),
            active=section,
            path="/" + section,
        )

    def compare(
        self,
        base: str = "",
        candidate: str = "",
        metric: str = "",
        change: str = "",
        q: str = "",
        page: str = "",
        lang: str = "",
        pick: list[str] | None = None,
    ) -> str:
        view = View(
            lang, base=base, candidate=candidate, metric=metric, change=change, q=q, page=page
        )
        return compare_runs(
            self.manager, view, base, candidate, metric, change, q.strip(), page, pick
        )

    def run(
        self,
        run_id: str,
        page: str = "",
        *,
        q: str = "",
        outcome: str = "",
        lang: str = "",
    ) -> str | None:
        if not RUN_ID_RE.fullmatch(run_id):
            return None
        try:
            rec = self.manager.load_run_record(run_id)
            ev = self.manager.load_evaluation(run_id)
        except (OSError, KeyError, ValueError, OpenBenchError):
            return None
        v = View(lang, q=q.strip(), outcome=outcome, page=page)
        t = v.tr
        path = "/runs/" + run_id
        perf = self.manager.load_performance(run_id)
        tokens_text, cost_text = format_performance_lines(perf)
        median_text, p95_text = self._latency(perf)
        # The texts shared with the terminal are English; the two fixed ones have a translation.
        fixed = {"unavailable": t("unavailable"), "not estimated (no prices given)": t("not_estimated")}
        tokens_text, cost_text, median_text, p95_text = (
            fixed.get(text, text) for text in (tokens_text, cost_text, median_text, p95_text)
        )
        meta = [
            [t("status"), status_label(rec.status, v).lower()],
            [t("model"), f"{rec.model_provider}:{rec.model_name} ({rec.model_version})"],
            [t("mock_provider"), t("yes" if rec.is_mock_provider else "no")],
            [t("dataset"), f"{rec.dataset_identifier} v{rec.dataset_version}"],
            [t("dataset_checksum"), rec.dataset_checksum],
            [t("items"), v.items(rec)],
            [t("tokens"), tokens_text],
            [t("estimated_cost"), cost_text],
            [t("median_latency"), median_text],
            [t("p95_latency"), p95_text],
            [t("repeat_group"), rec.repeat_group_id or "-"],
            [t("created"), rec.created_at],
            [t("openbench_version"), rec.openbench_version],
        ]
        compare = f'<a class="btn primary" href="{v.url("/compare", candidate=run_id)}">{icon("compare")}{t("compare_run")}</a>'
        group_link = ""
        if rec.repeat_group_id:
            group_link = (
                f'<a class="btn" href="{v.url("/groups/" + rec.repeat_group_id)}">'
                f"{icon('groups')}{t('group_link')}</a>"
            )
        subtitle = (
            f'<div class="facts">{status_badge(rec.status, v)}<code>{esc(rec.run_id)}</code>'
            f"<span>{esc(rec.dataset_identifier)}</span></div>"
        )
        body = [
            f'<a class="back" href="{v.url()}">{icon("back")}{t("all_runs")}</a>',
            v.title(rec.model_name, subtitle, group_link + compare),
        ]
        scores = "".join(
            f"<div><span>{esc(metric_name(k))}</span><b>{esc(fmt(val))}</b></div>"
            for k, val in sorted((rec.aggregate_scores or {}).items())
        )
        body.append(
            f'<section class="panel summary">{scores}'
            f"<div><span>{t('tokens')}</span><b>{esc(self._token_total(perf, v))}</b></div>"
            f"<div><span>{t('estimated_cost')}</span><b>{esc(self._estimated_cost(perf))}</b></div>"
            f"<div><span>{t('median_latency')}</span><b>{esc(median_text)}</b></div>"
            f"<div><span>{t('p95_latency')}</span><b>{esc(p95_text)}</b></div></section>"
            f'<details class="panel metadata"><summary>{icon("data")}{t("run_details")}{icon("down")}</summary>'
            + _table([t("field"), t("value")], meta)
            + "</details>"
        )
        filtered = []
        needle = q.strip().casefold()
        for item in ev.individual_results:
            if needle and not any(
                needle in str(value).casefold()
                for value in (
                    item.id,
                    item.category,
                    item.prompt,
                    item.model_response,
                    item.expected_answer,
                )
            ):
                continue
            valid = (
                item.status == "evaluated"
                and item.is_valid_response
                and item.model_response is not None
            )
            if outcome == "miss" and not (
                valid and any(not m.passed for m in item.metrics.values())
            ):
                continue
            if outcome == "invalid" and valid:
                continue
            filtered.append(item)
        start, pager = v.pagination(path, page, len(filtered), MAX_ITEMS_SHOWN)
        rows = []
        points = marks_by_metric(ev)
        for item in filtered[start : start + MAX_ITEMS_SHOWN]:
            metrics = "".join(
                f'<div class="score"><span>{esc(metric_name(key))}</span><b class="{"positive" if m.passed else "negative"}">'
                f"{esc(fmt(m.score))}</b></div>"
                for key, m in sorted(item.metrics.items())
            )
            cells = [esc(item.id), esc(item.category)]
            for value in (item.prompt, item.model_response, item.expected_answer):
                text = "" if value is None else str(value)
                cells.append(_long(text) if len(text) > MAX_TEXT else esc(text) or "—")
            if item.right_refusal:
                cells[3] = f"<b>{esc(t('right_refusal'))}</b>"
            if item.blocked_reason:
                cells[3] = f"<p><b>{esc(t('blocked_halfway'))}</b></p>{cells[3]}"
            cells.append(metrics or "—")
            rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
            shown = []
            for names, marks in marks_of_task(points, item.id):
                # Damaged marks must not take the rest of the page away.
                with suppress(KeyError, TypeError, ValueError, AttributeError):
                    shown.append(_points(v, names, judge_name(ev, names[0]), marks))
            if shown:
                rows.append(f'<tr class="points"><td colspan="{len(cells)}">{"".join(shown)}</td></tr>')
        modes = [
            ("", t("all_samples")),
            ("miss", t("failed_metric")),
            ("invalid", t("invalid_answer")),
        ]
        pick = v.picker(
            path, "outcome", dict(modes).get(outcome, modes[0][1]), modes, prefix="filter"
        )
        body.append(
            f'<section class="panel"><div class="row table-top"><h2>{t("samples")} ({len(filtered)})</h2>'
            f'<div class="actions">{v.search(path, t("search_samples"))}{pick}</div></div>'
        )
        headers = ("item_id", "category", "prompt", "response", "reference", "metrics")
        head = "".join(f"<th>{esc(t(key))}</th>" for key in headers)
        body.append(
            f'<div class="scroll"><table class="items"><thead><tr>{head}</tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table></div>{pager}"
            if rows
            else v.empty(t("no_matching_samples"))
        )
        body.append("</section>")
        return v.frame(rec.model_name, "".join(body), path=path)

    def group(self, group_id: str, *, metric: str = "", lang: str = "") -> str | None:
        if not GROUP_ID_RE.fullmatch(group_id):
            return None
        try:
            evaluations = self.manager.load_group_evaluations(group_id)
            members = self.manager.list_runs(repeat_group_id=group_id)
        except (OSError, KeyError, ValueError, OpenBenchError):
            return None
        from openbench.stats import decompose_variability

        v = View(lang, metric=metric)
        t = v.tr
        path = "/groups/" + group_id
        analysis = decompose_variability(evaluations, resamples=1_000, arm_label=group_id)
        rows = []
        for name, m in analysis["metrics"].items():
            vc = m.get("variance_components") or {}
            ci = m["item_variation"]["question_level_confidence_interval"]
            components = vc.get("components") or {}
            share = components.get("share_repetition")
            if share is not None:
                explanation = t("variation_split", repeat=share, items=1 - share)
            elif "share_repetition" in components and not components.get("unavailable_reason"):
                # The estimator returns an explicit null share when total variance is zero.
                explanation = t("no_variation")
            else:
                explanation = t("insufficient_data")
            rows.append(
                [
                    metric_name(name),
                    fmt(m["item_variation"]["mean_of_item_means"]),
                    f"[{fmt(ci.get('lower'))}, {fmt(ci.get('upper'))}]",
                    fmt(share),
                    explanation,
                ]
            )
        members.sort(key=lambda r: r.repetition_index)
        headers = [
            t("metric"),
            t("mean_of_item_means"),
            t("question_ci"),
            t("repetition_share"),
            t("summary"),
        ]
        info = (
            f"<p>{esc(group_id)} · {len(evaluations)} {t('repetitions')} · "
            f"{t('bootstrap_settings')}</p>"
        )
        link = ""
        if len(members) > 1:
            url = v.url(
                "/compare", base=members[0].run_id, candidate=members[-1].run_id, metric=metric
            )
            link = f'<a class="btn primary" href="{url}">{icon("compare")}{t("compare_first_last")}</a>'
        title = members[0].model_name if members else group_id
        body = (
            f'<a class="back" href="{v.url("/groups")}">{icon("back")}{t("repeat_groups")}</a>'
            + v.title(title, info, link)
            + score_panel(v, members, path, analysis=analysis)
            + f'<section class="panel"><h2 class="table-top">{t("variability")}</h2>'
            + _table(headers, rows)
            + "</section>"
            + f'<section class="panel"><h2 class="table-top">{t("members")}</h2>'
            + self._runs_table(v, members)
            + "</section>"
        )
        return v.frame(title, body, active="groups", path=path)

    def report(self, name: str, *, lang: str = "", view: str = "") -> tuple[str, str] | None:
        """Return ``(content_type, body)`` for a report file, or ``None``."""
        if self.reports_dir is None or not REPORT_RE.match(name):
            return None
        root = self.reports_dir.resolve()
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
        if name.endswith(".html"):
            return "text/html; charset=utf-8", text
        v = View(lang)
        link = f'<a class="back" href="{v.url("/reports")}">{icon("back")}{v.tr("reports")} / {esc(name)}</a>'
        route = "/reports/" + name

        try:
            payload = read_json(text)
            if not isinstance(payload, dict):
                return None
            if view == "standalone":
                return "text/html; charset=utf-8", render_html(payload)

            actions = (
                f'<a class="btn" href="{v.url(route, view="standalone")}">'
                f"{v.tr('standalone_report')}{icon('arrow')}</a>"
            )
            kind = payload.get("analysis")
            if kind == "repeated_run_variability":
                content = report_scores(v, payload) or v.empty(v.tr("no_saved_scores"))
                gid = (payload.get("arm") or {}).get("repeat_group_id")
                if (
                    isinstance(gid, str)
                    and GROUP_ID_RE.fullmatch(gid)
                    and self.manager.list_runs(repeat_group_id=gid)
                ):
                    actions += (
                        f'<a class="btn" href="{v.url("/groups/" + gid)}">{icon("groups")}'
                        f"{v.tr('view_current_group')}{icon('arrow')}</a>"
                    )
            else:
                if kind == "paired_comparison":
                    report = paired_html_body(payload)
                elif kind == "model_ranking":
                    report = ranking_html_body(payload)
                else:
                    report = generic_html_body(str(kind or "OpenBench report"), payload)
                content = f'<article class="report panel" lang="en">{report}</article>'
            body = (
                f'<div class="row report-links">{link}<div class="actions">{actions}</div></div>'
                + content
            )
            rendered = v.frame(name, body, active="reports", path=route)
        except (KeyError, ValueError, IndexError, TypeError, AttributeError, OverflowError):
            warning = v.tr("incomplete_report")
            rendered = v.frame(name, link + v.empty(warning), active="reports", path=route)
        return "text/html; charset=utf-8", rendered

    # -- helpers -------------------------------------------------------------------------------
    def _reports(self) -> list[str]:
        if self.reports_dir is None or not self.reports_dir.is_dir():
            return []
        return sorted(
            p.name for p in self.reports_dir.iterdir() if p.is_file() and REPORT_RE.match(p.name)
        )

    @staticmethod
    def _token_total(perf_data: dict[str, Any], view: View) -> str:
        usage = perf_data.get("token_usage_summary")
        if not isinstance(usage, dict) or usage.get("total_tokens") is None:
            return "-"
        total = str(usage["total_tokens"])
        if usage.get("source") in ("locally_estimated", "mixed_provider_and_estimated"):
            return view.tr("estimated_tokens", total=total)
        return total

    @staticmethod
    def _latency(perf_data: dict[str, Any]) -> tuple[str, str]:
        """Median and p95 request latency text, read the same way as `runs show`."""
        stats = extract_run_latency_and_cost_per_item(perf_data, 0)
        if stats["median_latency_ms"] is None and stats["p95_latency_ms"] is None:
            return "unavailable", "unavailable"
        return stats["median_latency_text"], stats["p95_latency_text"]

    @staticmethod
    def _estimated_cost(perf_data: dict[str, Any]) -> str:
        cost = perf_data.get("estimated_cost")
        if not isinstance(cost, dict):
            return "-"
        amount = cost.get("estimated_total_cost")
        if amount is None:
            return "-"
        currency = cost.get("currency")
        formatted = format_cost_amount(amount)
        if currency is None:
            return formatted
        return f"{formatted} {currency}".strip()


def names_this_computer(host_header: str) -> bool:
    """Whether the ``Host`` header of a request names this computer: ``localhost`` or a loopback address (v0.6.1)."""
    found = _HOST.fullmatch(host_header.strip())
    if found is None:
        return False
    host = found[1].lower().strip("[]").rstrip(".")
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost" or host.endswith(".localhost")


def make_handler(dashboard: Dashboard, *, local_only: bool = False) -> type[BaseHTTPRequestHandler]:
    """The handler for ``dashboard``. ``local_only``: answer only requests to an address of this computer."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "OpenBenchDashboard"
        sys_version = ""

        def log_message(self, fmt_str: str, *args: Any) -> None:  # quiet by default
            pass

        def _send(
            self,
            status: int,
            body: str,
            content_type: str = "text/html; charset=utf-8",
            head: bool = False,
        ) -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head:
                self.wfile.write(data)

        def _route(self, head: bool = False) -> None:
            if local_only and not all(map(names_this_computer, self.headers.get_all("Host") or [])):
                # A page elsewhere can have its own name lead to this computer, to read what is here.
                port = self.server.server_address[1]
                return self._send(
                    403,
                    _page(
                        "Not at this address",
                        f"<h1>Not at this address</h1><p>Open <code>http://localhost:{port}/</code> on the computer "
                        "that runs <code>openbench serve</code>. To use another name or address, start it with "
                        "<code>--allow-remote</code>.</p>",
                    ),
                    head=head,
                )
            target = urlparse(self.path)
            path = unquote(target.path)
            query = parse_qs(target.query, keep_blank_values=True)

            def parameters(*names: str) -> dict[str, str]:
                return {key: query[key][0] for key in (*names, "lang") if key in query}

            page: str | None
            try:
                if path in ("/", "/index.html"):
                    page = dashboard.index(
                        **parameters(
                            "status",
                            "provider",
                            "group",
                            "model",
                            "dataset",
                            "q",
                            "metric",
                            "sort",
                        )
                    )
                elif path == "/compare":
                    page = dashboard.compare(
                        pick=query.get("pick"),
                        **parameters("base", "candidate", "metric", "q", "change", "page"),
                    )
                elif path in {"/groups", "/reports"}:
                    page = dashboard.collection(path[1:], **parameters())
                elif path.startswith("/runs/"):
                    page = dashboard.run(
                        path[len("/runs/") :], **parameters("page", "q", "outcome")
                    )
                elif path.startswith("/groups/"):
                    page = dashboard.group(path[len("/groups/") :], **parameters("metric"))
                elif path.startswith("/reports/"):
                    found = dashboard.report(path[len("/reports/") :], **parameters("view"))
                    if found:
                        return self._send(200, found[1], found[0], head=head)
                    page = None
                else:
                    page = None
            except Exception as exc:  # never leak a traceback to the browser
                return self._send(
                    500,
                    _page("Error", f"<h1>Error</h1><p>{esc(type(exc).__name__)}</p>"),
                    head=head,
                )
            if page is None:
                return self._send(
                    404,
                    _page(
                        "Not found",
                        '<h1>Not found</h1><p><a href="/">Back to the dashboard</a></p>',
                    ),
                    head=head,
                )
            return self._send(200, page, head=head)

        def do_GET(self) -> None:  # noqa: N802
            self._route()

        def do_HEAD(self) -> None:  # noqa: N802
            self._route(head=True)

        def _refuse(self) -> None:
            self._send(
                405,
                _page(
                    "Read-only",
                    "<h1>Read-only</h1><p>This dashboard only answers GET requests.</p>",
                ),
            )

        do_POST = do_PUT = do_DELETE = do_PATCH = _refuse  # noqa: N815

    return Handler


def create_server(
    experiments_dir: str | Path,
    reports_dir: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    allow_remote: bool = False,
) -> ThreadingHTTPServer:
    if host not in LOOPBACK and not allow_remote:
        raise ValueError(
            f"Refusing to listen on {host}: the dashboard is local-only unless --allow-remote is given"
        )
    handler = make_handler(Dashboard(experiments_dir, reports_dir), local_only=not allow_remote)
    return ThreadingHTTPServer((host, port), handler)


def serve_in_thread(server: ThreadingHTTPServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread
