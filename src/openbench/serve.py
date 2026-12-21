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

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from openbench.dashboard_compare import compare_runs
from openbench.dashboard_ui import View, icon, metric_name, report_scores, score_panel, status_badge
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
from openbench.performance import format_cost_amount, format_performance_lines
from openbench.reporting_v040 import fmt

RUN_ID_RE = re.compile(r"^run_[A-Za-z0-9_-]{1,80}$")
GROUP_ID_RE = re.compile(r"^grp_[A-Za-z0-9_-]{1,80}$")
REPORT_RE = re.compile(r"^[A-Za-z0-9_.-]{1,160}\.(json|html)$")
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
MAX_ITEMS_SHOWN = 500
MAX_TEXT = 600


def _short(text: Any) -> str:
    s = "" if text is None else str(text)
    return s if len(s) <= MAX_TEXT else s[:MAX_TEXT] + " …"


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
            "status": (t("Status", "状态"), "status"),
            "provider": (t("Provider", "提供方"), "model_provider"),
            "model": (t("Model", "模型"), "model_name"),
            "dataset": (t("Dataset", "数据集"), "dataset_identifier"),
            "group": (t("Group", "评测组"), "repeat_group_id"),
        }
        options = {}
        quick = []
        for key, (caption, attr) in labels.items():
            values = sorted({getattr(r, attr) for r in all_runs if getattr(r, attr, None)})
            options[key] = values
            if values:
                links = " · ".join(
                    f'<a href="{v.current(**{key: value})}">{esc(value)}</a>' for value in values
                )
                quick.append(f"<p>{caption}: {links}</p>")
        active = [f"{k}={esc(val)}" for k, val in filters.items() if val]
        if q:
            active.append("q=" + esc(q))
        active_line = ""
        if active:
            active_line = (
                f'<p class="active-filters">{t("Active filters", "已筛选")}: {", ".join(active)}. '
                f'<a href="{v.url()}">{t("Show all runs", "显示全部运行")}</a></p>'
            )
        filter_menu = (
            f'<details name="menus" class="picker"><summary class="btn">{icon("filter")}{t("Filters", "筛选")}'
            f"{' · ' + str(len(active)) if active else ''}</summary>"
            f'<div class="popup filters">{"".join(quick) or t("No filters", "暂无选项")}</div></details>'
        )
        all_datasets = t("All datasets", "全部数据集")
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
            f"{icon('compare')}{t('Compare runs', '对比运行')}</a>"
        )
        models = len({(r.model_provider, r.model_name) for r in runs})
        items = sum(r.completed_items for r in runs)
        counts = [
            ("runs", len(runs), t("run" if len(runs) == 1 else "runs", "次运行")),
            ("groups", models, t("model" if models == 1 else "models", "个模型")),
            ("data", items, t("item evaluated" if items == 1 else "items evaluated", "条评测记录")),
        ]
        summary = (
            '<div class="facts">'
            + "".join(f"<span>{icon(key)}{value:,} {label}</span>" for key, value, label in counts)
            + "</div>"
        )
        title = t("Evaluation overview", "评测概览")
        body = [v.title(title, summary, datasets + compare), score_panel(v, runs)]
        sort_picker = v.picker(
            "/",
            "sort",
            t("Oldest first", "最早优先") if sort == "oldest" else t("Newest first", "最新优先"),
            [
                ("", t("Newest first", "最新优先")),
                ("oldest", t("Oldest first", "最早优先")),
            ],
            prefix="sort",
        )
        body.append(
            f'<section class="panel runs" id="runs"><div class="row table-top">'
            f'<h2>{t("Runs", "运行记录")} ({len(runs)})</h2><div class="actions">'
            f"{v.search('/', t('Search runs or models', '搜索运行或模型'))}{filter_menu}{sort_picker}</div>"
            f"</div>{active_line}"
        )
        if not runs:
            body.append(
                v.empty(
                    t("No runs found.", "没有找到运行记录。"),
                    t(
                        "Clear the filters or open a directory containing saved evaluations.",
                        "清除筛选条件，或选择有评测记录的目录。",
                    ),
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

    def _runs_table(self, v: View, runs: list[ExperimentRecord]) -> str:
        headers = (
            [
                "模型 / 运行",
                "状态",
                "数据集",
                "题量",
                "得分",
                "预估费用",
                "Tokens",
                "评测组",
                "创建时间",
            ]
            if v.zh
            else [
                "Model / Run",
                "Status",
                "Dataset",
                "Items",
                "Scores",
                "Est. cost",
                "Tokens",
                "Group",
                "Created",
            ]
        )
        head = "".join(f"<th>{h}</th>" for h in headers)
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
                label = v.tr(f"Rep {rep}", f"第 {rep} 轮")
                model += f'<span class="rep">{label}</span>'
                group = f'<a href="{v.group_url(gid)}">{esc(gid)}</a>'
            run = (
                f'<a href="{v.url("/runs/" + r.run_id)}">{model}<small>{esc(r.run_id)}</small></a>'
            )
            if allow_selection:
                run += (
                    f'<input form="select-runs" type="checkbox" name="pick" value="{esc(r.run_id)}" '
                    f'aria-label="{v.tr("Select", "选择")} {esc(r.run_id)}">'
                )
            when = esc(r.created_at)
            date = esc(r.created_at.split("T")[0])
            clock = esc(r.created_at[11:19]) if "T" in r.created_at else ""
            cells = [
                run,
                status_badge(r.status, v.zh),
                f"{esc(getattr(r, 'dataset_identifier', '') or '—')}<small>{provider}</small>",
                f"{esc(r.completed_items)}/{esc(r.total_items)}",
                scores or "—",
                esc(self._estimated_cost(perf)),
                esc(self._token_total(perf)),
                group,
                f'<time datetime="{when}" title="{when}">{date}<small>{clock}</small></time>',
            ]
            rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        control = ""
        if allow_selection:
            control = (
                '<form class="selection" action="/compare" method="get" id="select-runs">'
                f"{v.hidden('status', 'provider', 'group', 'model', 'dataset', 'q', 'sort')}"
                f"<span>{v.tr('Selected', '已选')}</span>"
                f'<button type="reset" aria-label="{v.tr("Clear selection", "取消选择")}">{icon("close")}</button>'
                f'<button type="submit" class="btn primary">{icon("compare")}{v.tr("Compare", "对比选中的运行")}</button></form>'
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
            only_label = t("show only this group's runs", "只看该组")
            for gid, members in groups.items():
                link = v.group_url(gid)
                only = v.current(group=gid) if not section else v.url(group=gid)
                entries.append(
                    f'<div class="entry"><a href="{link}">{icon("groups")}<span>'
                    f"<b>{esc(members[0].model_name)}</b><small>{esc(gid)} · {len(members)} "
                    f"{t('runs', '次运行')}</small></span></a>"
                    f'<small>(<a href="{only}">{only_label}</a>)</small></div>'
                )
            panels.append(
                f'<section class="panel collection"><h2>{t("Repeat groups", "重复评测组")} ({len(groups)})</h2>'
                + ("".join(entries) or v.empty(t("No repeat groups.", "暂无重复评测组。")))
                + "</section>"
            )
        if section == "reports" or (self.reports_dir and not section):
            reports = self._reports()
            entries = []
            for name in sorted(reports, key=lambda f: not f.endswith(".json")):
                detail = (
                    t("Dashboard view", "仪表盘视图") + " · JSON"
                    if name.endswith(".json")
                    else t("Static snapshot", "静态快照") + " · HTML"
                )
                entries.append(
                    f'<div class="entry"><a href="{v.url("/reports/" + name)}">{icon("reports")}'
                    f"<span><b>{esc(name)}</b><small>{detail}</small></span>{icon('arrow')}</a></div>"
                )
            panels.append(
                f'<section class="panel collection"><h2>{t("Reports", "报告")} ({len(reports)})</h2>'
                + (
                    "".join(entries)
                    or v.empty(
                        t("No saved reports", "暂无报告"),
                        t(
                            "Pass a folder of JSON or HTML files to --reports-dir.",
                            "可通过 --reports-dir 指定保存 JSON 或 HTML 报告的目录。",
                        ),
                    )
                )
                + "</section>"
            )
        return f'<div class="collections">{"".join(panels)}</div>'

    def collection(self, section: str, lang: str = "") -> str:
        v = View(lang)
        title = (
            v.tr("Repeat groups", "重复评测")
            if section == "groups"
            else v.tr("Saved reports", "评测报告")
        )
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
        meta = [
            [t("Status", "状态"), rec.status],
            [t("Model", "模型"), f"{rec.model_provider}:{rec.model_name} ({rec.model_version})"],
            [t("Mock provider", "模拟模型"), fmt(rec.is_mock_provider)],
            [t("Dataset", "数据集"), f"{rec.dataset_identifier} v{rec.dataset_version}"],
            [t("Dataset checksum", "数据集校验值"), rec.dataset_checksum],
            [t("Items", "题量"), f"{rec.completed_items}/{rec.total_items}"],
            ["Tokens", tokens_text],
            [t("Estimated cost", "预估费用"), cost_text],
            [t("Repeat group", "评测组"), rec.repeat_group_id or "-"],
            [t("Created", "创建时间"), rec.created_at],
            [t("OpenBench version", "OpenBench 版本"), rec.openbench_version],
        ]
        compare = f'<a class="btn primary" href="{v.url("/compare", candidate=run_id)}">{icon("compare")}{t("Compare", "对比运行")}</a>'
        group_link = ""
        if rec.repeat_group_id:
            group_link = (
                f'<a class="btn" href="{v.url("/groups/" + rec.repeat_group_id)}">'
                f"{icon('groups')}{t('Repeat group', '所在评测组')}</a>"
            )
        subtitle = (
            f'<div class="facts">{status_badge(rec.status, v.zh)}<code>{esc(rec.run_id)}</code>'
            f"<span>{esc(rec.dataset_identifier)}</span></div>"
        )
        body = [
            f'<a class="back" href="{v.url()}">{icon("back")}{t("All runs", "所有运行")}</a>',
            v.title(rec.model_name, subtitle, group_link + compare),
        ]
        scores = "".join(
            f"<div><span>{esc(metric_name(k))}</span><b>{esc(fmt(val))}</b></div>"
            for k, val in sorted((rec.aggregate_scores or {}).items())
        )
        body.append(
            f'<section class="panel summary">{scores}'
            f"<div><span>Tokens</span><b>{esc(self._token_total(perf))}</b></div>"
            f"<div><span>{t('Estimated cost', '预估费用')}</span><b>{esc(self._estimated_cost(perf))}</b></div></section>"
            f'<details class="panel metadata"><summary>{icon("data")}{t("Run details", "运行详情")}{icon("down")}</summary>'
            + _table([t("Field", "字段"), t("Value", "值")], meta)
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
        for item in filtered[start : start + MAX_ITEMS_SHOWN]:
            metrics = "".join(
                f'<div class="score"><span>{esc(metric_name(key))}</span><b class="{"positive" if m.passed else "negative"}">'
                f"{esc(fmt(m.score))}</b></div>"
                for key, m in sorted(item.metrics.items())
            )
            cells = [esc(item.id), esc(item.category)]
            for value in (item.prompt, item.model_response, item.expected_answer):
                text = "" if value is None else str(value)
                if len(text) > MAX_TEXT:
                    cells.append(
                        f"<details><summary>{esc(_short(text))}</summary>{esc(text[MAX_TEXT:])}</details>"
                    )
                else:
                    cells.append(esc(text) if text else "—")
            cells.append(metrics or "—")
            rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
        modes = [
            ("", t("All samples", "全部样本")),
            ("miss", t("Failed a metric", "指标未通过")),
            ("invalid", t("Missing or invalid", "缺失或无效")),
        ]
        pick = v.picker(
            path, "outcome", dict(modes).get(outcome, modes[0][1]), modes, prefix="filter"
        )
        body.append(
            f'<section class="panel"><div class="row table-top"><h2>{t("Items", "样本")} ({len(filtered)})</h2>'
            f'<div class="actions">{v.search(path, t("Search samples", "搜索问题或回答"))}{pick}</div></div>'
        )
        headers = (
            ["题号", "类别", "问题", "模型回答", "参考答案", "指标"]
            if v.zh
            else [
                "ID",
                "Category",
                "Prompt",
                "Response",
                "Reference",
                "Metrics",
            ]
        )
        head = "".join(f"<th>{h}</th>" for h in headers)
        body.append(
            f'<div class="scroll"><table class="items"><thead><tr>{head}</tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table></div>{pager}"
            if rows
            else v.empty(t("No matching samples", "没有符合条件的样本"))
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
            share = (vc.get("components") or {}).get("share_repetition")
            explanation = vc.get("summary", "n/a")
            if v.zh:
                if share is not None:
                    explanation = (
                        f"重复运行解释了 {share:.0%} 的得分波动，题目差异解释了 {1 - share:.0%}。"
                    )
                elif vc.get("summary"):
                    explanation = "各次得分相同，没有可分解的波动。"
                else:
                    explanation = "有效数据不足。"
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
        headers = (
            ["指标", "逐题均分的均值", "95% 置信区间", "重复运行贡献", "说明"]
            if v.zh
            else [
                "Metric",
                "Mean of item means",
                "95% CI (questions)",
                "Share from re-running",
                "Summary",
            ]
        )
        info = (
            f"<p>{esc(group_id)} · {len(evaluations)} {t('repetitions', '轮')} · "
            f"{t('1,000 bootstrap resamples, seed 0', '自助抽样 1,000 次，种子 0')}</p>"
        )
        link = ""
        if len(members) > 1:
            url = v.url(
                "/compare", base=members[0].run_id, candidate=members[-1].run_id, metric=metric
            )
            link = f'<a class="btn primary" href="{url}">{icon("compare")}{t("Compare first & last", "对比首末轮")}</a>'
        title = members[0].model_name if members else group_id
        body = (
            f'<a class="back" href="{v.url("/groups")}">{icon("back")}{t("Repeat groups", "重复评测组")}</a>'
            + v.title(title, info, link)
            + score_panel(v, members, path, analysis=analysis)
            + f'<section class="panel"><h2 class="table-top">{t("Variability", "波动分析")}</h2>'
            + _table(headers, rows)
            + "</section>"
            + f'<section class="panel"><h2 class="table-top">{t("Members", "各轮运行")}</h2>'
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
        link = f'<a class="back" href="{v.url("/reports")}">{icon("back")}{v.tr("Reports", "报告")} / {esc(name)}</a>'
        route = "/reports/" + name

        try:
            payload = json.loads(text)
            if not isinstance(payload, dict):
                return None
            if view == "standalone":
                return "text/html; charset=utf-8", render_html(payload)

            actions = (
                f'<a class="btn" href="{v.url(route, view="standalone")}">'
                f"{v.tr('Standalone report', '独立报告')}{icon('arrow')}</a>"
            )
            kind = payload.get("analysis")
            if kind == "repeated_run_variability":
                content = report_scores(v, payload) or v.empty(
                    v.tr("No saved repetition scores.", "未保存各轮得分。")
                )
                gid = (payload.get("arm") or {}).get("repeat_group_id")
                if (
                    isinstance(gid, str)
                    and GROUP_ID_RE.fullmatch(gid)
                    and self.manager.list_runs(repeat_group_id=gid)
                ):
                    actions += (
                        f'<a class="btn" href="{v.url("/groups/" + gid)}">{icon("groups")}'
                        f"{v.tr('View current group', '查看当前评测组')}{icon('arrow')}</a>"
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
            warning = v.tr("Incomplete report", "报告数据不完整")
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
    def _token_total(perf_data: dict[str, Any]) -> str:
        usage = perf_data.get("token_usage_summary")
        if not isinstance(usage, dict) or usage.get("total_tokens") is None:
            return "-"
        total = str(usage["total_tokens"])
        if usage.get("source") in ("locally_estimated", "mixed_provider_and_estimated"):
            return f"{total} (est.)"
        return total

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


def make_handler(dashboard: Dashboard) -> type[BaseHTTPRequestHandler]:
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
    return ThreadingHTTPServer((host, port), make_handler(Dashboard(experiments_dir, reports_dir)))


def serve_in_thread(server: ThreadingHTTPServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread
