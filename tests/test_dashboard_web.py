"""Real stored runs exercise the read-only dashboard and comparison routes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import pytest

from openbench.cli import main
from openbench.serve import Dashboard, create_server, serve_in_thread


@pytest.fixture()
def workspace(tmp_path: Path):
    """Two repeated evaluations and a matching dataset, with reordered answers."""
    dataset = tmp_path / "tiny.jsonl"
    dataset.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"id_{i}",
                    "category": "numbers",
                    "prompt": f"Question {i}",
                    "expected_answer": f"answer {i}",
                }
            )
            + "\n"
            for i in range(3)
        ),
        encoding="utf-8",
    )
    root = tmp_path / "experiments"
    assert (
        main(
            [
                "run",
                "--dataset",
                str(dataset),
                "--provider",
                "mock",
                "--model",
                "test-model",
                "--repetitions",
                "2",
                "--experiments-dir",
                str(root),
                "--no-cache",
                "--metrics",
                "exact_match",
                "keyword_coverage",
            ]
        )
        == 0
    )
    dashboard = Dashboard(root, tmp_path / "reports")
    a, b = sorted(dashboard.manager.list_runs(), key=lambda r: r.repetition_index)
    artifact = root / b.run_id / "evaluation.json"
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    items = payload["individual_results"]
    items[0]["model_response"] = "<script>wrong</script>"
    items[0]["metrics"]["exact_match"].update(score=0.0, passed=False)
    items.reverse()
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    return dashboard, a, b


@pytest.fixture()
def http(workspace):
    dashboard, _, _ = workspace
    server = create_server(dashboard.experiments_dir, dashboard.reports_dir, port=0)
    thread = serve_in_thread(server)

    def get(path, **params):
        url = f"http://127.0.0.1:{server.server_port}{path}"
        if params:
            url += "?" + urlencode(params)
        with urlopen(url, timeout=10) as response:
            assert "default-src 'none'" in response.headers["Content-Security-Policy"]
            text = response.read().decode("utf-8")
            assert "<script" not in text.lower()
            return text

    try:
        yield get
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_overview_search_and_locale_keep_matching_run_links(workspace, http):
    _, a, b = workspace
    page = http("/", q=b.run_id.upper(), lang="zh")
    assert 'lang="zh-CN"' in page and "评测概览" in page
    assert f"/runs/{b.run_id}?lang=zh" in page
    assert a.run_id not in page
    assert "No runs found." in http("/", q="no match")
    assert "&lt;script&gt;" in http("/", q="<script>")


def test_language_switch_uses_the_catalog_and_preserves_filters(workspace, http, monkeypatch):
    from openbench.dashboard_messages import MESSAGES

    _, a, b = workspace
    monkeypatch.setitem(
        MESSAGES,
        "fr",
        {
            "language_name": "Français",
            "overview": "Aperçu",
            "status": "État",
            "response": "Réponse",
        },
    )
    page = http("/", lang="fr", q="test-model")
    assert '<html lang="fr">' in page and "Aperçu" in page and "<th>État</th>" in page
    assert "Evaluation overview" in page and "<th>Dataset</th>" in page  # English fallback
    assert 'href="/?q=test-model&amp;lang=zh"' in page and 'href="/?q=test-model"' in page
    assert f'href="/runs/{a.run_id}?lang=fr"' in page
    assert 'name="lang" value="fr"' in page
    run = http(f"/runs/{a.run_id}", lang="fr")
    assert "<th>Réponse</th>" in run and "--label-response:&quot;Réponse&quot;" in run
    params = dict(base=a.run_id, candidate=b.run_id, metric="exact_match", change="lower")
    compare = http("/compare", **params, lang="zh")
    target = urlencode({**params, "lang": "fr"}).replace("&", "&amp;")
    assert "Français" in compare and f'href="/compare?{target}"' in compare
    assert http("/", lang="unregistered") == http("/")


@pytest.mark.parametrize(
    ("components", "english", "chinese"),
    [
        (
            {"share_repetition": 0.25},
            "Re-running explains 25% of the variation in scores. The choice of questions explains 75%.",
            "重复运行解释了 25% 的得分波动，题目差异解释了 75%。",
        ),
        ({"share_repetition": 0.0}, "Re-running explains 0%", "重复运行解释了 0%"),
        ({"share_repetition": None}, "All scores are identical", "各次得分相同"),
        ({"unavailable_reason": "too few items"}, "Not enough data", "有效数据不足"),
    ],
)
def test_group_translates_variability_without_a_summary(
    workspace, monkeypatch, components, english, chinese
):
    from openbench import stats

    dashboard, run, _ = workspace
    decompose = stats.decompose_variability

    def without_summary(*args, **kwargs):
        analysis = decompose(*args, **kwargs)
        for metric in analysis["metrics"].values():
            metric["variance_components"] = {"components": components}
        return analysis

    monkeypatch.setattr(stats, "decompose_variability", without_summary)
    assert english in dashboard.group(run.repeat_group_id)
    assert chinese in dashboard.group(run.repeat_group_id, lang="zh")


def test_overview_metric_switch_uses_saved_scores_and_repetition_indices(workspace):
    dashboard, a, b = workspace
    html = dashboard.index(metric="keyword_coverage")
    assert 'href="/?metric=exact_match"' in html
    assert 'aria-label="Keyword coverage by repetition"' in html
    points = re.findall(r'<a href="/runs/(run_\w+)"[^>]*aria-label="[^"]*"><circle', html)
    assert points == [a.run_id, b.run_id]
    assert f'href="/groups/{a.repeat_group_id}?metric=keyword_coverage"' in html
    filtered = dashboard.index(group=a.repeat_group_id, metric="keyword_coverage", sort="oldest")
    target = f"/compare?base={a.run_id}&amp;candidate={b.run_id}&amp;metric=keyword_coverage"
    assert f'href="{target}"' in filtered


def test_run_filters_full_set_before_pagination_and_escapes_answers(workspace, http):
    _, _, b = workspace
    page = http(f"/runs/{b.run_id}", outcome="miss")
    assert "Question 0" in page and "Question 1" not in page
    assert "&lt;script&gt;wrong&lt;/script&gt;" in page
    matched = http(f"/runs/{b.run_id}", q="QUESTION 2")
    assert "Question 2" in matched and "Question 0" not in matched


def test_compare_matches_ids_even_if_items_were_reordered(workspace, http):
    _, a, b = workspace
    page = http("/compare", base=a.run_id, candidate=b.run_id, change="lower")
    assert "Question 0" in page and "answer 0" in page
    assert "&lt;script&gt;wrong&lt;/script&gt;" in page
    assert "Question 1" not in page and "Question 2" not in page
    assert "−1.0000" in page
    swapped = http("/compare", base=b.run_id, candidate=a.run_id, change="higher")
    assert "Question 0" in swapped and "+1.0000" in swapped
    assert "Question 1" not in swapped


@pytest.mark.parametrize("field", ["prompt", "expected_answer", "duplicate", "metric", "missing"])
def test_compare_does_not_score_unmatched_or_incomplete_rows(workspace, field):
    dashboard, a, b = workspace
    path = dashboard.experiments_dir / b.run_id / "evaluation.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload["individual_results"]
    if field == "duplicate":
        items.append(items[-1])
    elif field == "metric":
        items[-1]["metrics"].pop("exact_match")
    elif field == "missing":
        items[-1]["status"] = "missing"
    else:
        items[-1][field] = "changed"
    path.write_text(json.dumps(payload), encoding="utf-8")
    page = dashboard.compare(base=a.run_id, candidate=b.run_id, change="lower")
    assert "No matching samples" in page
    assert "−1.0000" not in page
    assert "id_0" in dashboard.compare(base=a.run_id, candidate=b.run_id, change="unpaired")


def test_duplicate_ids_on_both_sides_remain_searchable_as_unpaired(workspace):
    dashboard, a, b = workspace
    for run in (a, b):
        path = dashboard.experiments_dir / run.run_id / "evaluation.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["individual_results"] *= 2
        path.write_text(json.dumps(payload), encoding="utf-8")

    page = dashboard.compare(a.run_id, b.run_id, change="unpaired")
    assert page.count('class="panel match"') == 3 and "Paired mean" not in page
    assert "openbench analyze" not in page
    found = dashboard.compare(a.run_id, b.run_id, change="unpaired", q="ID_0")
    assert "id_0" in found and "id_1" not in found and "Missing or duplicate ID" in found


def test_compare_refuses_other_datasets_and_invalid_run_ids(workspace, http):
    dashboard, a, b = workspace
    cfg = dashboard.experiments_dir / b.run_id / "config.json"
    d = json.loads(cfg.read_text(encoding="utf-8"))
    d["dataset_checksum"] = "a" * 64
    cfg.write_text(json.dumps(d), encoding="utf-8")
    assert "same dataset" in http("/compare", base=a.run_id, candidate=b.run_id)
    assert "Question 0" not in http("/compare", base="../oops", candidate=b.run_id)


def test_groups_reports_empty_and_not_found(workspace, http):
    dashboard, a, _ = workspace
    assert f"/groups/{a.repeat_group_id}" in http("/groups")
    assert "No saved reports" in http("/reports")
    reports = dashboard.reports_dir
    reports.mkdir()
    (reports / "result.json").write_text('{"analysis":"test","value":"<script>"}', encoding="utf-8")
    assert "/reports/result.json" in http("/reports")
    assert "&lt;script&gt;" in http("/reports/result.json")
    with pytest.raises(HTTPError) as error:
        http("/reports/../result.json")
    assert error.value.code == 404


def test_table_selection_has_a_deterministic_direction_and_preserves_metric(workspace, http):
    _, a, b = workspace
    page = http("/", metric="keyword_coverage")
    assert page.count('name="pick"') == 2
    # DOM order can be newest first. Always use the earlier repetition as baseline.
    picked = http(f"/compare?pick={b.run_id}&pick={a.run_id}&metric=keyword_coverage")
    assert f'<option value="{a.run_id}" selected>' in picked.split('name="candidate"')[0]
    assert "Repetition 1" in picked and "Repetition 2" in picked
    assert "Keyword coverage" in picked
    assert "Select two distinct runs" in http(f"/compare?pick={b.run_id}")
    assert "Select two distinct runs" in http(f"/compare?pick={b.run_id}&pick={b.run_id}")
    assert "Select two distinct runs" in http("/compare?pick=bad&pick=unknown")


def test_chart_exposes_values_and_does_not_join_different_datasets(workspace):
    dashboard, _, b = workspace
    first = dashboard.index()
    assert "100.0%" in first
    assert "87.5%" in first or "90%" in first
    cfg = dashboard.experiments_dir / b.run_id / "config.json"
    d = json.loads(cfg.read_text(encoding="utf-8"))
    d["dataset_checksum"] = "000"
    cfg.write_text(json.dumps(d), encoding="utf-8")
    page = dashboard.index()
    assert "Select one dataset" in page and "<circle" not in page


def test_saved_json_uses_dashboard_navigation_and_preserves_html(workspace, http):
    from openbench.html_report import render_html

    dashboard, run, _ = workspace
    folder = dashboard.reports_dir
    folder.mkdir()
    assert (
        main(
            [
                "analyze",
                "--runs",
                run.repeat_group_id,
                "--experiments-dir",
                str(dashboard.experiments_dir),
                "--resamples",
                "200",
                "--output",
                str(folder / "scores.json"),
            ]
        )
        == 0
    )
    original = (folder / "scores.json").read_bytes()
    html = http("/reports/scores.json", lang="zh")
    assert 'href="/reports?lang=zh"' in html
    assert "得分明细" in html and "Exact match" in html
    assert "各轮回答一致 · 2 / 3" in html
    assert "Exact response identity · 2 / 3" in http("/reports/scores.json")
    assert 'href="/reports/scores.json?view=standalone' in html
    assert http("/reports/scores.json", view="standalone") == render_html(json.loads(original))
    assert (folder / "scores.json").read_bytes() == original
    snapshot = "<!doctype html><main>archived</main>"
    (folder / "saved.html").write_text(snapshot, encoding="utf-8")
    assert http("/reports/saved.html") == snapshot
    assert http("/reports/saved.html", view="standalone") == snapshot


def test_report_view_handles_malformed_saved_data(workspace, http):
    dashboard, _, _ = workspace
    reports = dashboard.reports_dir
    reports.mkdir()
    (reports / "partial.json").write_text(
        '{"analysis":"repeated_run_variability"}', encoding="utf-8"
    )
    assert "Incomplete report" in http("/reports/partial.json")


def test_comparison_separates_invalid_items_and_reports_paired_means(workspace, http):
    _, a, b = workspace
    page = http("/compare", base=a.run_id, candidate=b.run_id)
    assert "Paired mean" in page
    assert "confidence intervals and tests" in page and "openbench analyze" in page
    assert "置信区间和检验" in http("/compare", base=a.run_id, candidate=b.run_id, lang="zh")
    assert "0.6667" in page and "1.0000" in page
    assert "−0.3333" in page
    # Filtering the card list by direction must not change the displayed comparison baseline.
    assert "−0.3333" in http("/compare", base=a.run_id, candidate=b.run_id, change="lower")


def test_report_list_distinguishes_dashboard_pages_from_snapshots(workspace, http):
    dashboard, _, _ = workspace
    folder = dashboard.reports_dir
    folder.mkdir()
    (folder / "archive.html").write_text("<main>Original</main>", encoding="utf-8")
    (folder / "result.json").write_text("{}", encoding="utf-8")
    page = http("/reports", lang="zh")
    assert page.index("result.json") < page.index("archive.html")
    assert "仪表盘视图" in page and "静态快照" in page


def test_chart_only_uses_percentages_for_normalized_metrics(workspace):
    from openbench.dashboard_ui import View, report_scores, score_panel

    _, a, b = workspace
    a.aggregate_scores = {"custom_error": 0.0}
    b.aggregate_scores = {"custom_error": 0.5}
    chart = score_panel(View(), [a, b])
    assert "<strong>0.2500</strong>" in chart and "25.0%" not in chart
    report = {"metrics": {"custom_error": {"run_distribution": {"headline_scores": [0.0, 0.5]}}}}
    assert "<b>0.5000</b>" in report_scores(View(), report)
    assert "<strong>0.0000</strong>" in score_panel(View(), [a])


def test_repetition_chart_does_not_plot_an_independent_run_as_repetition_one(workspace):
    from dataclasses import replace

    from openbench.dashboard_ui import View, score_panel

    _, a, b = workspace
    independent = replace(b, run_id="run_solo", lineage={})
    chart = score_panel(View(), [a, independent, b])
    assert "run_solo" not in chart and "Independent runs" in chart
    assert chart.count("<circle") == 2
    assert "run_solo" in score_panel(View(), [independent])


@pytest.mark.parametrize("field", ["normalization", "metric_options", "version"])
def test_comparison_flags_incompatible_scoring_settings(workspace, field):
    dashboard, a, b = workspace
    file = dashboard.experiments_dir / b.run_id / "evaluation.json"
    result = json.loads(file.read_text(encoding="utf-8"))
    if field == "version":
        result["aggregate_results"]["exact_match"]["metric_version"] = "2.0.0"
        for metric in result["metrics_used"]:
            if metric["name"] == "exact_match":
                metric["version"] = "2.0.0"
    elif field == "metric_options":
        result["configuration"]["metric_options"] = {"exact_match": {"threshold": 0.8}}
    else:
        result["configuration"]["normalization"]["case_sensitive"] = True
    file.write_text(json.dumps(result), encoding="utf-8")
    page = dashboard.compare(base=a.run_id, candidate=b.run_id)
    assert "Scoring settings differ" in page and "Paired mean" not in page
    assert "−1.0000" not in page and "Question 0" in page
    if field != "normalization":
        # A different metric's options or version do not affect this comparison.
        assert "Paired mean" in dashboard.compare(a.run_id, b.run_id, "keyword_coverage")


def test_run_list_identifies_repetitions_even_with_same_timestamp(workspace):
    dashboard, _, _ = workspace
    page = dashboard.index(lang="zh").split('class="run-table"')[1]
    assert "第 1 轮" in page and "第 2 轮" in page


def test_group_distinguishes_response_identity_from_score_changes(workspace):
    dashboard, run, _ = workspace
    group = run.repeat_group_id
    page = dashboard.group(group, lang="zh")
    assert "各轮回答一致" in page and "2 / 3" in page
    assert "得分有变化" in page and "1 / 3" in page
    assert "Re-running explains" not in page
    # One saved answer changed, while the other metric's scores remained unchanged.
    switched = dashboard.group(group, lang="zh", metric="keyword_coverage")
    assert "2 / 3" in switched and "0 / 3" in switched
    assert "Identical responses" in dashboard.group(group)


def test_variability_view_links_to_live_group_only_when_present(workspace, http):
    dashboard, run, _ = workspace
    folder = dashboard.reports_dir
    folder.mkdir()
    assert (
        main(
            [
                "analyze",
                "--runs",
                run.repeat_group_id,
                "--experiments-dir",
                str(dashboard.experiments_dir),
                "--resamples",
                "200",
                "--output",
                str(folder / "stats.json"),
            ]
        )
        == 0
    )
    page = http("/reports/stats.json", lang="zh")
    assert f'href="/groups/{run.repeat_group_id}?lang=zh"' in page and "查看当前评测组" in page
    offline = Dashboard(folder / "absent", folder)
    assert 'href="/reports/stats.json?lang=zh"' in offline.index(lang="zh")
    archived = offline.report("stats.json", lang="zh")
    assert "查看当前评测组" not in archived[1] and "得分明细" in archived[1]
    assert "各轮回答一致 · 2 / 3" in archived[1]
