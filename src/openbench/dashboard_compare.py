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
from openbench.judging import comparable_options
from openbench.looks import planned_tasks
from openbench.metrics import METRIC_REGISTRY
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


def same_tasks(a: ExperimentRecord, b: ExperimentRecord) -> bool:
    """Whether two runs took the same tasks from the same dataset, so that a change means something."""
    # A test that stopped early did so because of its scores, so they can't be read like others.
    if any((planned_tasks(run) or 0) > run.total_items for run in (a, b)):
        return False
    chosen_a = (a.lineage or {}).get("selected_record_ids_sha256")
    chosen_b = (b.lineage or {}).get("selected_record_ids_sha256")
    if chosen_a and chosen_b and chosen_a != chosen_b:
        return False
    return _same_dataset(a, b) and a.total_items == b.total_items


def same_scoring(
    manager: ExperimentManager, a: ExperimentRecord, b: ExperimentRecord, metric: str
) -> bool:
    """Whether two runs scored ``metric`` alike, read from the run records where they can tell."""
    source = getattr(METRIC_REGISTRY.get(metric), "options_from", None)
    for name in filter(None, (metric, source)):
        options_a, options_b = (
            comparable_options((r.metric_configuration.get("metric_options") or {}).get(name) or {})
            for r in (a, b)
        )
        if options_a != options_b:
            return False
    if a.metric_configuration.get("normalization") != b.metric_configuration.get("normalization"):
        return False
    if a.openbench_version == b.openbench_version:
        return True
    # Another version of OpenBench can score in another way. Only the evaluations say so.
    try:
        versions = [metric_version_of(manager.load_evaluation(r.run_id), metric) for r in (a, b)]
    except (OSError, ValueError, KeyError, TypeError, OpenBenchError):
        return False
    return versions[0] == versions[1]


def _compatible(a: EvaluationResult, b: EvaluationResult, metric: str) -> bool:
    """Compare only settings relevant to the selected metric, not generation or other scores."""
    return (
        metric_version_of(a, metric) == metric_version_of(b, metric)
        and a.config.get("normalization") == b.config.get("normalization")
        and comparable_options((a.config.get("metric_options") or {}).get(metric, {}))
        == comparable_options((b.config.get("metric_options") or {}).get(metric, {}))
    )


def _pair_selector(view: View, records: list[ExperimentRecord], a: str, b: str) -> str:
    t = view.tr
    choices = []
    for r in records:
        rep = ""
        if r.repeat_group_id:
            rep = f"{t('repetition')} {r.repetition_index + 1} · "
        choices.append((r.run_id, f"{rep}{r.model_name} · {r.run_id} · {r.dataset_identifier}"))
    baseline, candidate = t("baseline"), t("candidate")
    return (
        '<form class="pair panel" action="/compare" method="get">'
        f"{view.hidden('base', 'candidate', 'page', 'q', 'change')}"
        f"<label><span>A · {baseline}</span>{select('base', baseline, choices, a)}</label>"
        f'<a class="btn" aria-label="{esc(t("swap_runs"))}" '
        f'href="{view.current("/compare", base=b, candidate=a, page="")}">{icon("compare")}</a>'
        f"<label><span>B · {candidate}</span>{select('candidate', candidate, choices, b)}</label>"
        f'<button class="btn primary">{t("compare")}{icon("arrow")}</button></form>'
    )


def _response(item: ItemEvaluationResult | None, side: str, metric: str, view: View) -> str:
    if item is None:
        return f'<div class="response">{side} · {view.tr("missing_id")}</div>'
    score = item.metrics.get(metric)
    valid = (
        item.status == "evaluated" and item.is_valid_response and item.model_response is not None
    )
    value = fmt(score.score) if valid and score and score_number(score.score) is not None else "—"
    text = item.model_response if item.model_response is not None else view.tr("no_response")
    return (
        f'<div class="response"><div class="row"><b>{side}</b><code>{esc(value)}</code></div>'
        + (f"<p><b>{esc(view.tr('blocked_halfway'))}</b></p>" if item.blocked_reason else "")
        + (f"<p><b>{esc(view.tr('right_refusal'))}</b></p>" if item.right_refusal else "")
        + f'<div class="answer" dir="auto">{esc(text)}</div></div>'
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
    title = t("comparison_title")
    body = view.title(
        title,
        f"<p>{t('comparison_description')}</p>",
    )

    def render(contents: str) -> str:
        return view.frame(title, body + contents, active="compare", path="/compare")

    if len(records) < 2:
        return render(view.empty(t("need_two_runs")))
    by_id = {r.run_id: r for r in records}
    if pick is not None:
        selected = [r.run_id for r in records if r.run_id in pick]
        if len(pick) != 2 or len(selected) != 2:
            message = t("select_two_runs")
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
        return render(view.empty(t("run_not_found")))
    view.query.update(base=left.run_id, candidate=right.run_id)
    body += _pair_selector(view, records, left.run_id, right.run_id)
    if left.run_id == right.run_id:
        return render(view.empty(t("different_runs")))
    if not _same_dataset(left, right):
        return render(view.empty(t("same_dataset")))
    try:
        saved_a = manager.load_evaluation(left.run_id)
        saved_b = manager.load_evaluation(right.run_id)
        a = _unique(saved_a.individual_results)
        b = _unique(saved_b.individual_results)
    except (OSError, ValueError, KeyError, TypeError, OpenBenchError):
        return render(view.empty(t("unavailable_evaluation")))
    # Even if every ID is ambiguous, the runs can still share metrics.
    metrics = sorted(
        {k for row in saved_a.individual_results for k in row.metrics}
        & {k for row in saved_b.individual_results for k in row.metrics},
        key=lambda k: (k != "exact_match", k),
    )
    if not metrics:
        return render(view.empty(t("no_shared_metrics")))
    if metric not in metrics:
        metric = metrics[0]
    view.query["metric"] = metric
    picker = view.picker(
        "/compare", "metric", metric_name(metric), [(m, metric_name(m)) for m in metrics]
    )
    if any((saved.config or {}).get("looks") for saved in (saved_a, saved_b)):
        body += f'<p class="notice">{t("early_looks")}</p>'
    compatible = _compatible(saved_a, saved_b, metric)
    if not compatible:
        warning = t("incompatible_scoring")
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
        "": t("all"),
        "lower": t("lower"),
        "higher": t("higher"),
        "same": t("unchanged"),
        "unpaired": t("unpaired"),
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
            f'<div class="paired-info"><span>{t("paired_mean")} · {esc(metric_name(metric))} '
            f"({len(paired)})</span><b>A &nbsp;{fmt(mean_a)}</b>{icon('arrow')}<b>B &nbsp;{fmt(mean_b)}</b>"
            f'<span class="change {direction}">{delta_label}</span>'
            f"<small>{t('paired_hint')}</small></div>"
        )
    if change:
        pairs = [p for p in pairs if p[-1] == change]
    pairs.sort(key=lambda p: (p[3] is None, p[3]))
    body += (
        f'<div class="row toolbar"><div class="tabs">{links}</div><div class="actions">'
        f"{view.search('/compare', t('find_sample'))}{picker}</div></div>"
        f'<p class="aside">{t("pairing_rule")}</p>'
    )
    if not pairs:
        return render(view.empty(t("no_matching_samples")))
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
                f'<div class="reference">{t("reference")} · {esc(item.expected_answer)}</div>'
            )
        cards.append(
            f'<article class="panel match"><div class="row"><code>{esc(key)}</code>'
            f'<span class="change {kind}">{tabs[kind]} {esc(delta_text)}</span></div>'
            f'{prompt}<div class="answers">{_response(x, "A", metric, view)}'
            f"{_response(y, 'B', metric, view)}</div></article>"
        )
    return render("".join(cards) + pager)
