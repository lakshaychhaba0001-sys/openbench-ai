"""The trend of one model on one dataset, above the dashboard's runs table (#362)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.dashboard_messages import MESSAGES
from openbench.serve import Dashboard

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "datasets" / "reasoning" / "sample.jsonl"
PRICES = ("--prompt-cost-per-1k", "0.5", "--completion-cost-per-1k", "1.5")
FILTERS = {"model": "m", "dataset": "reasoning/sample"}


@pytest.fixture
def runs(tmp_path: Path):
    """Make a stored run with chosen scores. Each one is a day older than the one made before."""
    root = tmp_path / "runs"
    made: list[str] = []

    def make(scores: dict | None = None, *extra: str, **changes: object) -> str:
        before = set(root.glob("run_*"))
        command = ["run", "--dataset", str(SAMPLE), "--provider", "mock", "--model", "m", "--no-cache"]
        assert main([*command, "--metrics", "exact_match", "--experiments-dir", str(root), *extra]) == 0
        (run_dir,) = set(root.glob("run_*")) - before
        path = run_dir / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["created_at"] = f"2026-12-{28 - len(made):02d}T09:30:00+00:00"
        config["aggregate_scores"] = {"exact_match": 0.5} if scores is None else scores
        config.update(changes)
        path.write_text(json.dumps(config), encoding="utf-8")
        made.append(run_dir.name)
        return run_dir.name

    make.root = root
    return make


def _trend(runs, lang: str = "", **filters: str) -> str | None:
    page = Dashboard(runs.root).index(**(filters or FILTERS), lang=lang)
    found = re.search(r'<section class="panel" id="trend">.*?</section>', page, re.DOTALL)
    return found.group() if found else None


def _rows(section: str | None) -> list[list[str]]:
    assert section is not None
    body = section.split("<tbody>")[1]
    return [
        [re.sub(r"<[^>]+>", "", cell).strip() for cell in re.findall(r"<td>(.*?)</td>", row, re.DOTALL)]
        for row in re.findall(r"<tr>(.*?)</tr>", body, re.DOTALL)
    ]


def test_runs_are_listed_oldest_first_with_the_change_from_the_run_before(runs) -> None:
    newest = runs({"exact_match": 0.6})
    middle = runs({"exact_match": 0.75}, *PRICES)
    oldest = runs({"exact_match": 0.75})
    first = runs({"exact_match": 0.5}, *PRICES)

    section = _trend(runs)
    assert re.findall(r"<th>(.*?)</th>", section or "") == ["Created", "Run", "Exact match", "Est. cost"]
    assert _rows(section) == [
        ["2026-12-2509:30:00", first, "0.5000", "0.283 USD"],
        ["2026-12-2609:30:00", oldest, "0.7500 +0.2500", "-"],
        ["2026-12-2709:30:00", middle, "0.7500 0.0000", "0.283 USD"],
        ["2026-12-2809:30:00", newest, "0.6000 −0.1500", "-"],
    ]
    assert f'<a href="/runs/{first}">' in (section or "")
    # The order chosen for the runs table doesn't turn the trend around.
    page = Dashboard(runs.root).index(**FILTERS, sort="newest")
    assert page.index('id="trend"') < page.index('id="runs"')
    assert _rows(_trend(runs, **FILTERS, sort="oldest")) == _rows(section)


def test_there_is_no_trend_without_two_completed_runs_and_both_filters(runs) -> None:
    runs()
    assert _trend(runs) is None
    runs(None, status="partial")
    assert _trend(runs) is None
    runs()
    assert len(_rows(_trend(runs))) == 2
    assert _trend(runs, model="m") is None
    assert _trend(runs, dataset="reasoning/sample") is None
    assert _trend(runs, status="completed") is None
    assert _trend(runs, **FILTERS, status="partial") is None
    assert _trend(runs, model="other", dataset="reasoning/sample") is None


def test_a_run_without_a_performance_file_shows_its_cost_like_the_runs_table(runs) -> None:
    runs(None, *PRICES)
    broken = runs(None, *PRICES)
    (runs.root / broken / "performance.json").unlink()
    assert [row[-1] for row in _rows(_trend(runs))] == ["-", "0.283 USD"]


def test_runs_on_other_tasks_show_a_dash_in_place_of_a_change(runs, tmp_path) -> None:
    ids = tmp_path / "ids.txt"
    ids.write_text("reasoning_001\nreasoning_002\n", encoding="utf-8")
    profile = tmp_path / "profile.yaml"
    profile.write_text(f"name: two\ndataset:\n  ids_file: {json.dumps(str(ids))}\n", encoding="utf-8")

    runs()
    runs(None, "--limit", "5")
    runs()
    runs(None, "--config", str(profile))
    runs(None, dataset_checksum="unknown")
    runs(None, dataset_checksum="unknown")
    assert [row[2] for row in _rows(_trend(runs))] == ["0.5000", *["0.5000 —"] * 5]


def test_a_test_that_stopped_early_is_marked_and_shows_no_change(runs) -> None:
    def planned(name: str, tasks: int) -> None:
        path = runs.root / name / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["lineage"]["looks"] = {"looks": 3, "tasks": tasks}
        path.write_text(json.dumps(config), encoding="utf-8")

    names = [runs() for _ in range(4)][::-1]  # oldest first
    planned(names[1], 60)  # it asked 20
    planned(names[3], 20)
    assert [row[1:3] for row in _rows(_trend(runs))] == [
        [names[0], "0.5000"],
        [f"{names[1]}20/20 of 60 planned", "0.5000 —"],
        [names[2], "0.5000 —"],
        [f"{names[3]}20/20 of 20 planned", "0.5000 0.0000"],
    ]


def test_other_scoring_shows_a_dash_and_another_judge_price_does_not(runs) -> None:
    def scored(**options: object) -> dict:
        return {
            "metric_names": ["checklist_solved", "exact_match"],
            "normalization": {"case_sensitive": False},
            "metric_options": {"checklist": {"model": "judge", "pass_mark": 0.7, **options}},
        }

    scores = {"checklist_solved": 0.4, "exact_match": 0.5}
    runs(scores, metric_configuration={**scored(pass_mark=0.9), "normalization": {"case_sensitive": True}})
    runs(scores, metric_configuration=scored(pass_mark=0.9))
    runs(scores, metric_configuration=scored(prompt_cost_per_1k_tokens=2.0, price_source="profile"))
    runs(scores, metric_configuration=scored())

    rows = _rows(_trend(runs))
    assert [row[2:4] for row in rows] == [  # exact match comes first
        ["0.5000", "0.4000"],
        ["0.5000 0.0000", "0.4000 0.0000"],  # only the judge's price changed
        ["0.5000 0.0000", "0.4000 —"],  # the pass mark changed, which exact match doesn't use
        ["0.5000 —", "0.4000 —"],  # the normalization changed
    ]


def test_another_version_of_a_metric_shows_a_dash(runs) -> None:
    changed, same, lost = (runs(None, openbench_version=version) for version in ("0.9.0", "0.8.0", "0.7.0"))
    runs(None, openbench_version="0.6.0")
    path = runs.root / changed / "evaluation.json"
    evaluation = json.loads(path.read_text(encoding="utf-8"))
    (metric,) = evaluation["metrics_used"]
    metric["version"] = "9.9.9"
    path.write_text(json.dumps(evaluation), encoding="utf-8")
    assert [row[2] for row in _rows(_trend(runs))] == ["0.5000", "0.5000 0.0000", "0.5000 0.0000", "0.5000 —"]

    (runs.root / lost / "evaluation.json").write_text("{broken", encoding="utf-8")
    assert [row[2] for row in _rows(_trend(runs))] == ["0.5000", "0.5000 —", "0.5000 —", "0.5000 —"]
    assert same in (_trend(runs) or "")


def test_missing_and_damaged_scores(runs) -> None:
    runs({"exact_match": 0.5, "accuracy": 1.0})
    runs({"accuracy": 0.5})
    runs({"exact_match": None, "accuracy": True})
    runs({"exact_match": 0.5, "accuracy": float("nan")})
    assert [row[2:4] for row in _rows(_trend(runs))] == [
        ["0.5000", "—"],
        ["—", "—"],
        ["—", "0.5000 —"],
        ["0.5000 —", "1.0000 +0.5000"],
    ]


def test_repetitions_and_variants_are_named(tmp_path) -> None:
    root = tmp_path / "runs"
    command = ["run", "--dataset", str(SAMPLE), "--provider", "mock", "--model", "m", "--no-cache"]
    command += ["--experiments-dir", str(root), "--metrics", "exact_match"]
    assert main([*command, "--repetitions", "2", "--variant", "short"]) == 0
    page = Dashboard(root).index(**FILTERS)
    section = page.split('id="trend"')[1].split("</section>")[0]
    assert section.index("Rep 1</span>") < section.index("Rep 2</span>")
    assert section.count('<span class="rep">short</span>') == 2


def test_the_provider_is_named_only_when_there_is_more_than_one(runs) -> None:
    runs()
    runs()
    assert "mock" not in (_trend(runs) or "")
    other = runs(None, model_provider="<other>")
    assert [row[1] for row in _rows(_trend(runs))][0] == f"{other}&lt;other&gt;"
    assert (_trend(runs) or "").count('<span class="rep">mock</span>') == 2
    assert "mock" not in (_trend(runs, **FILTERS, provider="mock") or "")


def test_values_are_escaped_and_the_page_loads_nothing(runs) -> None:
    for _ in range(2):
        name = runs({"<script>x</script>": 0.5}, *PRICES, created_at='2026-12-01"><script>T09:30:00')
        path = runs.root / name / "performance.json"
        performance = json.loads(path.read_text(encoding="utf-8"))
        performance["estimated_cost"]["currency"] = "<b>USD</b>"
        path.write_text(json.dumps(performance), encoding="utf-8")
    section = _trend(runs) or ""
    assert "&lt;script&gt;x&lt;/script&gt;" in section and "&lt;b&gt;USD&lt;/b&gt;" in section
    assert "<script" not in section and "<b>USD" not in section
    assert " src=" not in section and "http" not in section


def test_the_trend_is_shown_in_chinese_and_the_tables_have_the_same_keys(runs) -> None:
    runs()
    runs()
    section = _trend(runs, lang="zh") or ""
    assert "<h2>趋势</h2>" in section and "Oldest first" not in section
    assert "?lang=zh" in section
    assert set(MESSAGES["en"]) == set(MESSAGES["zh"])
