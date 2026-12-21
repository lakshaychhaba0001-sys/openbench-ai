"""Descriptive comparison of two saved evaluations. Does not rerun or rescore models."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from openbench.dashboard_ui import View, icon, metric_name, score_number, select
from openbench.evaluator import EvaluationResult, ItemEvaluationResult
from openbench.exceptions import OpenBenchError
from openbench.experiments import ExperimentManager, ExperimentRecord
from openbench.html_report import esc
from openbench.itemscores import metric_version_of
from openbench.reporting_v040 import fmt


def _unique(items: Iterable[ItemEvaluationResult]) -> dict[str, ItemEvaluationResult | None]:
    """Keep duplicates visible, but never choose an arbitrary response for them."""
    result: dict[str, ItemEvaluationResult | None] = {}
    for item in items:
        result[item.id] = item if item.id and item.id not in result else None
    return result


def _delta(
    a: ItemEvaluationResult | None, b: ItemEvaluationResult | None, metric: str
) -> float | None:
    if not a or not b or (a.prompt, a.expected_answer) != (b.prompt, b.expected_answer):
        return None
    if any(
        item.status != "evaluated"
        or not item.is_valid_response
        or item.model_response is None
        or metric not in item.metrics
        or score_number(item.metrics[metric].score) is None
        for item in (a, b)
    ):
        return None
    return round(b.metrics[metric].score - a.metrics[metric].score, 6)


def _same_dataset(a: ExperimentRecord, b: ExperimentRecord) -> bool:
    return (
        a.dataset_checksum not in ("", "unknown", None) and a.dataset_checksum == b.dataset_checksum
    )


def _compatible(a: EvaluationResult, b: EvaluationResult, metric: str) -> bool:
    """Compare only settings relevant to the selected metric, not generation or other scores."""
    return (
        metric_version_of(a, metric) == metric_version_of(b, metric)
        and a.config.get("normalization") == b.config.get("normalization")
        and (a.config.get("metric_options") or {}).get(metric, {})
        == (b.config.get("metric_options") or {}).get(metric, {})
    )


def _pair_selector(view: View, records: list[ExperimentRecord], a: str, b: str) -> str:
    t = view.tr
    choices = []
    for r in records:
        rep = ""
        if r.repeat_group_id:
            rep = f"{t('Repetition', '轮次')} {r.repetition_index + 1} · "
        choices.append((r.run_id, f"{rep}{r.model_name} · {r.run_id} · {r.dataset_identifier}"))
    baseline, candidate = t("Baseline", "基准运行"), t("Candidate", "对比运行")
    return (
        '<form class="pair panel" action="/compare" method="get">'
        f"{view.hidden('base', 'candidate', 'page', 'q', 'change')}"
        f"<label><span>A · {baseline}</span>{select('base', baseline, choices, a)}</label>"
        f'<a class="btn" aria-label="{t("Swap runs", "交换两次运行")}" '
        f'href="{view.current("/compare", base=b, candidate=a, page="")}">{icon("compare")}</a>'
        f"<label><span>B · {candidate}</span>{select('candidate', candidate, choices, b)}</label>"
        f'<button class="btn primary">{t("Compare", "对比")}{icon("arrow")}</button></form>'
    )


def _response(item: ItemEvaluationResult | None, side: str, metric: str, view: View) -> str:
    if item is None:
        return f'<div class="response">{side} · {view.tr("Missing or duplicate ID", "缺失或重复 ID")}</div>'
    score = item.metrics.get(metric)
    valid = (
        item.status == "evaluated" and item.is_valid_response and item.model_response is not None
    )
    value = fmt(score.score) if valid and score and score_number(score.score) is not None else "—"
    text = (
        item.model_response
        if item.model_response is not None
        else view.tr("No response", "未返回回答")
    )
    return (
        f'<div class="response"><div class="row"><b>{side}</b><code>{esc(value)}</code></div>'
        f'<div class="answer" dir="auto">{esc(text)}</div></div>'
    )


def compare_runs(
    manager: ExperimentManager,
    view: View,
    base: str,
    candidate: str,
    metric: str,
    change: str,
    q: str,
    page: str,
    pick: list[str] | None = None,
) -> str:
    t = view.tr
    records = sorted(
        manager.list_runs(),
        key=lambda r: (r.created_at, r.repetition_index, r.run_id),
        reverse=True,
    )
    title = t("Compare runs", "运行对比")
    body = view.title(
        title,
        f"<p>{t('Compare saved answers and scores on the same dataset.', '在同一数据集上对照两次运行的回答与得分。')}</p>",
    )

    def render(contents: str) -> str:
        return view.frame(title, body + contents, active="compare", path="/compare")

    if len(records) < 2:
        return render(
            view.empty(t("Save at least two runs to compare.", "需要至少两次已保存的运行。"))
        )
    by_id = {r.run_id: r for r in records}
    if pick is not None:
        selected = [r.run_id for r in records if r.run_id in pick]
        if len(pick) != 2 or len(selected) != 2:
            message = t("Select two distinct runs", "请选择两次不同的运行")
            first = selected[0] if selected else records[0].run_id
            return render(
                f'<p class="notice">{message}</p>' + _pair_selector(view, records, first, first)
            )
        candidate, base = selected
    right = (
        by_id.get(candidate) if candidate else next((r for r in records if r.run_id != base), None)
    )
    left = by_id.get(base) if base else None
    if base and left and not candidate:
        right = next((r for r in records if r != left and _same_dataset(r, left)), right)
    if right and not base:
        others = [r for r in records if r != right]
        left = next((r for r in others if _same_dataset(r, right)), others[0])
    if not left or not right:
        return render(view.empty(t("Run not found.", "找不到指定的运行。")))
    view.query.update(base=left.run_id, candidate=right.run_id)
    body += _pair_selector(view, records, left.run_id, right.run_id)
    if left.run_id == right.run_id:
        return render(view.empty(t("Choose two different runs.", "请选择两次不同的运行。")))
    if not _same_dataset(left, right):
        return render(
            view.empty(
                t(
                    "Choose runs from the same dataset. The dataset checksums must match.",
                    "请选择数据校验值相同的两次运行。",
                )
            )
        )
    try:
        saved_a = manager.load_evaluation(left.run_id)
        saved_b = manager.load_evaluation(right.run_id)
        a = _unique(saved_a.individual_results)
        b = _unique(saved_b.individual_results)
    except (OSError, ValueError, KeyError, TypeError, OpenBenchError):
        return render(view.empty(t("A saved evaluation is unavailable.", "一份评测结果不可用。")))
    # Even if every ID is ambiguous, the runs can still share metrics.
    metrics = sorted(
        {k for row in saved_a.individual_results for k in row.metrics}
        & {k for row in saved_b.individual_results for k in row.metrics},
        key=lambda k: (k != "exact_match", k),
    )
    if not metrics:
        return render(view.empty(t("No shared item metrics.", "没有可对比的共同指标。")))
    if metric not in metrics:
        metric = metrics[0]
    view.query["metric"] = metric
    picker = view.picker(
        "/compare", "metric", metric_name(metric), [(m, metric_name(m)) for m in metrics]
    )
    compatible = _compatible(saved_a, saved_b, metric)
    if not compatible:
        warning = t(
            "Scoring settings differ. Compare the answers below or select another metric. Score changes are unavailable.",
            "两次运行的评分设置或指标版本不同。可以对照原始回答，或切换指标查看差值。",
        )
        body += f'<p class="notice">{warning}</p>'
        change = ""
        view.query["change"] = ""
    pairs = []
    counts: Counter[str] = Counter()
    needle = q.casefold()
    for key in dict.fromkeys([*a, *b]):
        x, y = a.get(key), b.get(key)
        if (
            needle
            and needle not in str(key).casefold()
            and not any(
                needle in str(v).casefold()
                for item in (x, y)
                if item
                for v in (item.prompt, item.model_response, item.expected_answer)
            )
        ):
            continue
        delta = _delta(x, y, metric) if compatible else None
        kind = (
            "unpaired"
            if delta is None
            else "lower"
            if delta < 0
            else "higher"
            if delta > 0
            else "same"
        )
        counts[kind] += 1
        pairs.append((key, x, y, delta, kind))
    tabs = {
        "": t("All", "全部"),
        "lower": t("Lower", "下降"),
        "higher": t("Higher", "上升"),
        "same": t("Unchanged", "不变"),
        "unpaired": t("Unpaired", "未配对"),
    }
    if change not in tabs:
        change = ""
    counts[""] = len(pairs)
    links = "".join(
        f'<a class="{"active" if k == change else ""}" '
        f'href="{view.current("/compare", change=k, page="")}">{v} <span>{counts[k]}</span></a>'
        for k, v in tabs.items()
    )
    paired = [
        (x.metrics[metric].score, y.metrics[metric].score)
        for _, x, y, d, _ in pairs
        if x and y and d is not None
    ]
    if paired:
        mean_a = sum(x for x, _ in paired) / len(paired)
        mean_b = sum(y for _, y in paired) / len(paired)
        shift = round(mean_b - mean_a, 6)
        direction = "higher" if shift > 0 else "lower" if shift < 0 else "same"
        delta_label = f"{shift:+.4f}".replace("-", "−") if shift else "0.0000"
        body += (
            f'<div class="paired-info"><span>{t("Paired mean", "配对均分")} · {esc(metric_name(metric))} '
            f"({len(paired)})</span><b>A &nbsp;{fmt(mean_a)}</b>{icon('arrow')}<b>B &nbsp;{fmt(mean_b)}</b>"
            f'<span class="change {direction}">{delta_label}</span></div>'
        )
    if change:
        pairs = [p for p in pairs if p[-1] == change]
    pairs.sort(key=lambda p: (p[3] is None, p[3]))
    body += (
        f'<div class="row toolbar"><div class="tabs">{links}</div><div class="actions">'
        f"{view.search('/compare', t('Find a sample', '查找样本'))}{picker}</div></div>"
        f'<p class="aside">{t("Change = B − A. Only matching IDs, prompts and references with valid scores are paired.", "变化量 = B − A。仅对题号、题目、参考答案一致且有有效分数的回答计算差值。")}</p>'
    )
    if not pairs:
        return render(view.empty(t("No matching samples", "没有符合条件的样本")))
    offset, pager = view.pagination("/compare", page, len(pairs), 50)
    cards = []
    for key, x, y, delta, kind in pairs[offset : offset + 50]:
        delta_text = (
            "—" if delta is None else f"{delta:+.4f}".replace("-", "−") if delta else "0.0000"
        )
        prompt = ""
        for side, item in (("A", x), ("B", y)):
            if not item:
                continue
            same = x and y and (x.prompt, x.expected_answer) == (y.prompt, y.expected_answer)
            if same and side == "B":
                continue
            label = "" if same else side + " · "
            prompt += (
                f'<div class="question">{label}{esc(item.prompt)}</div>'
                f'<div class="reference">{t("Reference", "参考答案")} · {esc(item.expected_answer)}</div>'
            )
        cards.append(
            f'<article class="panel match"><div class="row"><code>{esc(key)}</code>'
            f'<span class="change {kind}">{tabs[kind]} {esc(delta_text)}</span></div>'
            f'{prompt}<div class="answers">{_response(x, "A", metric, view)}'
            f"{_response(y, 'B', metric, view)}</div></article>"
        )
    return render("".join(cards) + pager)
