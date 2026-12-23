"""The difference in cost per task between two models (openbench.cost_difference)."""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter

import pytest

import _verdict_examples as ex
from openbench import ExperimentManager, PricingConfig, ResponseItem
from openbench.cli import main
from openbench.cost_difference import (
    COVERS,
    CURRENCIES,
    EXPLORATORY,
    FEW_TASKS,
    GROUPED,
    MIN_TASKS,
    SAME_ON_EVERY_TASK,
    TOO_FEW_DIFFER,
    UNKNOWN,
    cost_block,
    cost_difference,
    cost_sentences,
    money,
)
from openbench.metrics import METRIC_REGISTRY
from openbench.report_verdict import render_verdict, verdict_report
from openbench.spend import TaskCost, task_costs

NAMES = {"a": "model-a", "b": "model-b", "c": "model-c"}
HEADING = "Difference in cost per task"


@pytest.fixture(autouse=True)
def _stand_in_metrics(monkeypatch):
    monkeypatch.setitem(METRIC_REGISTRY, "checklist_solved", ex.SolvedStandIn)
    monkeypatch.setitem(METRIC_REGISTRY, "checklist", ex.MarksStandIn)


def known(amounts, currency="USD", estimated=False):
    return {f"t{i:03d}": TaskCost(value, frozenset({currency}), estimated) for i, value in enumerate(amounts)}


def skewed(seed, tasks=60, scale=0.001):
    rng = random.Random(seed)
    return known([scale * rng.lognormvariate(0, 1) for _ in range(tasks)])


def compare(a, b, **options):
    options = {"arm_a": "a", "arm_b": "b", "task_ids": {*a, *b}, "resamples": 500, **options}
    return cost_difference(a, b, **options)


def said(row):
    return " ".join(cost_sentences(row, NAMES))


# --- the numbers ------------------------------------------------------------------------------


def test_a_task_counts_only_if_both_costs_are_known() -> None:
    a = {**known([1.0, 2.0, 3.0]), "t003": TaskCost(None, frozenset(), False)}
    b = {**known([2.0, 5.0, 4.0]), "t003": TaskCost(9.0, frozenset({"USD"}), False)}
    row = compare(a, b, task_ids=[*a, "never_asked"])
    assert (row["cost_a"], row["cost_b"]) == (2.0, pytest.approx(11 / 3))
    assert row["difference"] == pytest.approx(5 / 3)  # (1 + 3 + 1) / 3, not a price of 0 for the fourth
    assert (row["tasks"], row["tasks_left_out"], row["currency"]) == (3, 2, "USD")
    assert (row["interval"], row["unavailable_reason"]) == (None, FEW_TASKS)
    assert "This counts 3 of 5 tasks. The cost of the other 2 isn't known for both models." in said(row)


def test_no_shared_cost_means_no_difference_and_no_words() -> None:
    a, b = known([1.0, 2.0]), {"t000": TaskCost(None, frozenset(), False)}
    row = compare(a, b)
    assert (row["difference"], row["interval"], row["unavailable_reason"], row["tasks"]) == (None, None, UNKNOWN, 0)
    assert cost_block([row], NAMES) == ([], None)


def test_different_currencies_are_never_compared() -> None:
    row = compare(skewed(1), known([0.5] * 60, "EUR"))
    assert row["unavailable_reason"] == CURRENCIES
    assert row["difference"] is row["cost_a"] is row["cost_b"] is row["currency"] is None
    assert "can't be compared" in said(row)
    mixed = known([1.0, 1.0])
    mixed["t001"] = TaskCost(1.0, frozenset({"USD", "EUR"}), False)
    assert compare(mixed, known([2.0, 3.0]))["unavailable_reason"] == CURRENCIES


def test_the_range_needs_enough_tasks() -> None:
    assert compare(skewed(1, MIN_TASKS - 1), skewed(2, MIN_TASKS - 1))["interval"] is None
    row = compare(skewed(1, MIN_TASKS), skewed(2, MIN_TASKS))
    assert row["interval"][0] < row["difference"] < row["interval"][1]
    assert row["unavailable_reason"] is None and row["method"]


def test_same_numbers_every_time_and_mirrored_when_swapped() -> None:
    a, b = skewed(1), skewed(2, scale=0.003)
    row = compare(a, b)
    assert compare(dict(reversed(a.items())), b) == row
    swapped = compare(b, a, arm_a="b", arm_b="a")
    assert swapped["difference"] == -row["difference"]
    assert swapped["interval"] == [-row["interval"][1], -row["interval"][0]]
    assert said(swapped) == said(row)
    assert compare(a, b, analysis_seed=1)["interval"] != row["interval"]


def test_a_wider_level_gives_a_wider_range() -> None:
    a, b = skewed(1), skewed(2)
    (low, high), (lower, higher) = (compare(a, b, confidence_level=c)["interval"] for c in (0.8, 0.99))
    assert lower < low < high < higher


def test_the_same_difference_on_every_task_has_no_range() -> None:
    row = compare(known([0.1 * i for i in range(60)]), known([0.1 * i + 0.2 for i in range(60)]))
    assert (row["difference"], row["unavailable_reason"]) == (0.2, SAME_ON_EVERY_TASK)
    assert said(row) == "model-b costs 0.2 USD more per task than model-a, on every task."
    free = compare(known([0.0] * 3), known([0.0] * 3))
    assert said(free) == "model-b costs as much per task as model-a, on every task."


def test_one_task_that_makes_the_difference() -> None:
    row = compare(known([1.0] * 60), known([1.0] * 59 + [50.0]))
    assert (row["interval"], row["unavailable_reason"]) == (None, TOO_FEW_DIFFER)
    assert "very few tasks" in said(row)
    a, b = skewed(1), skewed(2)
    b["t007"] = TaskCost(1.0, frozenset({"USD"}), False)
    row = compare(a, b)
    assert row["most_spread_from"] == "t007"
    assert "More than half of the spread comes from one task: t007." in said(row)


def test_more_tasks_get_fewer_draws(monkeypatch) -> None:
    monkeypatch.setattr("openbench.cost_difference._MOST_DRAWS", 60 * 1_500)
    a, b = skewed(1), skewed(2)
    assert compare(a, b, resamples=10_000)["resamples"] == 1_500
    assert compare(a, b, resamples=200)["resamples"] == 200


@pytest.mark.parametrize("reason", [EXPLORATORY, GROUPED])
def test_a_caller_can_hold_the_range_back(reason) -> None:
    row = compare(skewed(1), skewed(2), no_range_because=reason)
    assert row["interval"] is None and row["difference"] is not None
    assert "No range is given because" in said(row)


# --- the words --------------------------------------------------------------------------------


def test_the_sentences_say_which_model_costs_more() -> None:
    dear = compare(skewed(1), skewed(2, scale=0.01))
    low, high = dear["interval"]
    assert low > 0
    assert said(dear) == (
        f"model-b costs {money(dear['difference'], 'USD')} more per task than model-a. "
        f"The 95% range is {money(low, None)} to {money(high, 'USD')} more."
    )
    close = compare(skewed(1), skewed(2))
    assert close["interval"][0] < 0 < close["interval"][1]
    assert "either could cost less" in said(close)
    for row in (dear, close):
        assert not any(word in said(row).lower() for word in ("better", "win", "value for", "tie"))


def test_several_pairs_stand_in_a_table() -> None:
    a, b, c = skewed(1), skewed(2, scale=0.01), skewed(3, scale=0.0001)
    del a["t000"]
    rows = [
        compare(a, b), compare(a, c, arm_b="c"),
        compare(b, known([1.0] * 60, "EUR"), arm_a="b", arm_b="c"),
    ]
    lines, (headers, table) = cost_block(rows, NAMES)
    assert headers == ["Model", "Compared with", "Cost per task", "95% range", "Tasks"]
    assert table[0][:2] == ["model-b", "model-a"] and table[0][2].endswith("USD more") and table[0][4] == "59 of 60"
    assert table[1][2].endswith("USD less") and table[1][3].endswith("USD less")
    ends = [float(part.split()[0]) for part in table[1][3].split(" to ")]
    assert ends == sorted(ends)
    assert table[2][2:4] == ["different currencies", "none"]
    either_way = compare(skewed(1), skewed(2))
    _, (_, table) = cost_block([either_way, rows[0]], NAMES)
    low, high = either_way["interval"]
    assert table[0][3] == f"{money(-low, 'USD')} less to {money(high, 'USD')} more"
    assert lines[-1] == COVERS and any("for its pair alone" in line for line in lines)


def test_estimated_token_counts_are_named() -> None:
    row = compare(skewed(1), known([0.001 * i for i in range(60)], estimated=True))
    assert row["estimated_tokens_for"] == ["b"]
    lines, _ = cost_block([row], NAMES)
    assert any(line.startswith("The token counts of model-b were estimated") for line in lines)


@pytest.mark.parametrize(("amount", "text"), [(0, "0.00 USD"), (12.345, "12.35 USD"), (0.0012345, "0.00123 USD")])
def test_amounts(amount, text) -> None:
    assert money(amount, "USD") == text


# --- stored runs ------------------------------------------------------------------------------


class Lengths(ex.Invented):
    """Replies of a different length on every task. ``unknown`` tasks have no token counts."""

    asked: Counter[str] = Counter()  # over all copies, so that a repetition has another length

    def __init__(self, name, replies, *, longer=1.0, unknown=(), fails=(), **kwargs):
        super().__init__(name, replies, **kwargs)
        self.longer, self.unknown, self.fails = longer, unknown, fails

    def generate_one(self, record):
        self.asked[record.id] += 1
        reply = super().generate_one(record).response
        if record.id in self.fails:
            return ResponseItem(record.id, "", 1000.0, None, error="no answer")
        tokens = int(200 * self.longer * random.Random(f"{self.model_name}{record.id}{self.asked[record.id]}").lognormvariate(0, 0.8))
        usage = {"prompt_tokens": 500, "completion_tokens": tokens, "total_tokens": 500 + tokens}
        return ResponseItem(record.id, reply, 1000.0, None if record.id in self.unknown else usage)


@pytest.fixture
def store(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    Lengths.asked.clear()

    def add(run, model, tasks=60, *, store_options=None, **options):
        path = ex.write_tasks(tmp_path / f"tasks{tasks}.jsonl", tasks)
        provider = Lengths(model, ex.replies(tasks, {1, 5}), **options)
        return ex.store_run(manager, path, run, provider, **(store_options or {}))

    return manager, add


def verdict(manager, runs, **options):
    return verdict_report(ex.load(manager, runs), manager, gap=0.1, resamples=500, **options)


def analyze(manager, runs, tmp_path, *options, fmt="json"):
    out = tmp_path / f"analysis.{fmt}"
    assert main([
        "analyze", "--runs", *runs, "--experiments-dir", str(manager.root), "--metrics", "checklist_solved",
        "--resamples", "500", "--format", fmt, "--output", str(out), *options,
    ]) == 0
    text = out.read_text(encoding="utf-8")
    return json.loads(text) if fmt == "json" else text


def test_repetitions_count_as_one_task_with_their_average(store) -> None:
    manager, add = store
    add("grp_a", "model-a", 4, store_options={"repetitions": 3, "price": 1.0})
    [arm] = ex.load(manager, ["grp_a"])
    found = {}
    for record in arm.run_records:
        for row in manager.load_performance(record["run_id"])["per_request_telemetry"]:
            found.setdefault(row["record_id"], []).append((row["prompt_tokens"] + 2 * row["completion_tokens"]) / 1000)
    costs = task_costs(arm, manager)
    assert len(costs) == 4 and all(len(set(values)) == 3 for values in found.values())
    for task, values in found.items():
        assert costs[task].amount == pytest.approx(math.fsum(values) / 3)


def test_a_failed_request_costs_nothing_and_an_unpriced_answer_leaves_its_task_out(store) -> None:
    manager, add = store
    add("grp_a", "model-a", 4, store_options={"repetitions": 2}, fails={"support_000"}, unknown={"support_001"})
    [arm] = ex.load(manager, ["grp_a"])
    costs = task_costs(arm, manager)
    assert [costs[f"support_00{i}"].amount is None for i in range(4)] == [True, True, False, False]
    # One of two repetitions failed: the task has the cost of the answer that came.
    path = manager.root / arm.run_records[0]["run_id"] / "performance.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    rows = {row["record_id"]: row for row in stored["per_request_telemetry"]}
    rows["support_002"]["status"] = "failed"
    rows["support_003"]["completion_tokens"] = None
    path.write_text(json.dumps(stored), encoding="utf-8")
    second = manager.load_performance(str(arm.run_records[1]["run_id"]))["per_request_telemetry"]
    [kept] = [row for row in second if row["record_id"] == "support_002"]
    costs = task_costs(arm, manager)
    assert costs["support_002"].amount == pytest.approx((3 * kept["prompt_tokens"] + 6 * kept["completion_tokens"]) / 1e6)
    assert costs["support_003"].amount is None


def test_new_prices_take_the_place_of_stored_ones(store) -> None:
    manager, add = store
    add("run_a1", "model-a", 3, store_options={"price": None})
    [arm] = ex.load(manager, ["run_a1"])
    assert all(cost.amount is None for cost in task_costs(arm, manager).values())
    costs = task_costs(arm, manager, pricing=PricingConfig(1.0, 0.0, "EUR"))
    assert {(cost.amount, cost.currencies) for cost in costs.values()} == {(0.5, frozenset({"EUR"}))}
    assert task_costs(arm, None) == {}


def test_verdict_and_analyze_show_the_same_difference(store, tmp_path) -> None:
    manager, add = store
    add("run_a1", "model-a")
    add("run_b1", "model-b", longer=4, unknown={"support_002"})
    report = verdict(manager, ["run_b1", "run_a1"])
    [row] = report["cost_differences"]
    assert (row["a"], row["b"], row["tasks"], row["tasks_left_out"]) == ("run_a1", "run_b1", 59, 1)
    assert row["interval"][0] > 0
    analysis = analyze(manager, ["run_a1", "run_b1"], tmp_path)
    assert analysis["cost_differences"] == [row]
    for fmt in ("markdown", "html"):
        page = render_verdict(report, fmt)
        assert f"model-b costs {money(row['difference'], 'USD')} more per task than model-a." in page
        assert HEADING in page and COVERS in page and "This counts 59 of 60 tasks." in page
        other = analyze(manager, ["run_a1", "run_b1"], tmp_path, fmt=fmt)
        assert HEADING in other and COVERS in other and money(row["difference"], "USD") in other


def test_the_result_never_depends_on_the_cost_difference(store, monkeypatch) -> None:
    manager, add = store
    runs = [add("run_a1", "model-a"), add("run_b1", "model-b", longer=4)]
    report = verdict(manager, runs)
    monkeypatch.setattr("openbench.report_verdict._cost_differences", lambda *_: [])
    without = verdict(manager, runs)
    assert HEADING not in render_verdict(without, "markdown")
    for key in ("outcome", "recommended", "recommended_because", "sentences", "warnings", "spend", "models"):
        assert report[key] == without[key]


def test_three_models_and_more(store) -> None:
    manager, add = store
    runs = [add(f"run_{x}1", f"model-{x}", longer=i) for i, x in enumerate("abcd", 1)]
    page = render_verdict(verdict(manager, runs[:3]), "markdown")
    assert "| model-c | model-a | " in page.split("Details for checking")[0]
    before, after = render_verdict(verdict(manager, runs), "markdown").split("Details for checking")
    assert HEADING not in before and after.count("| model-d | model-") >= 3 and HEADING in after


def test_analyze_leaves_the_range_out_when_its_own_ranges_are_missing(store, tmp_path) -> None:
    manager, add = store
    runs = [add("run_a1", "model-a"), add("run_b1", "model-b", longer=4)]
    [row] = analyze(manager, runs, tmp_path, "--exploratory", "--exploratory-reason", "a look")["cost_differences"]
    assert (row["interval"], row["unavailable_reason"]) == (None, EXPLORATORY)


def test_analyze_uses_the_chosen_tasks_level_and_seed(store, tmp_path) -> None:
    manager, add = store
    runs = [add("run_a1", "model-a"), add("run_b1", "model-b", longer=4)]
    plain = analyze(manager, runs, tmp_path)
    ids = tmp_path / "ids.txt"
    ids.write_text("".join(f"support_{i:03d}\n" for i in range(10)), encoding="utf-8")
    [row] = analyze(manager, runs, tmp_path, "--ids-file", str(ids))["cost_differences"]
    assert (row["tasks"], row["tasks_left_out"], row["unavailable_reason"]) == (10, 0, FEW_TASKS)
    [row] = analyze(manager, runs, tmp_path, "--confidence-level", "0.8", "--seed", "3")["cost_differences"]
    assert (row["confidence_level"], row["analysis_seed"]) == (0.8, 3)
    assert row["interval"] != plain["cost_differences"][0]["interval"]


def test_runs_without_prices_say_nothing(store, tmp_path) -> None:
    manager, add = store
    runs = [add("run_a1", "model-a", store_options={"price": None}), add("run_b1", "model-b")]
    assert HEADING not in render_verdict(verdict(manager, runs), "markdown")
    assert HEADING not in analyze(manager, runs, tmp_path, fmt="markdown")
    assert analyze(manager, runs, tmp_path)["cost_differences"][0]["unavailable_reason"] == UNKNOWN


def test_analyze_by_group_and_from_files(store, tmp_path) -> None:
    manager, add = store
    runs = [add("run_a1", "model-a"), add("run_b1", "model-b")]
    files = [str(path) for path in sorted(manager.root.glob("run_*/evaluation.json"))]
    out = tmp_path / "files.json"
    assert len(files) == len(runs)
    assert main(["analyze", "--results", *files, "--metrics", "checklist_solved", "--resamples", "100",
                 "--format", "json", "--output", str(out)]) == 0
    assert "cost_differences" not in json.loads(out.read_text(encoding="utf-8"))


def test_pick_and_suite_reports_show_it(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tasks.jsonl").write_text("".join(
        json.dumps({"id": f"q{i:02d}", "category": "c", "prompt": "Say it.", "expected_answer": "blue " * (1 + i * i % 37)}) + "\n"
        for i in range(60)
    ), encoding="utf-8")
    prices = {
        name: {"prompt_cost_per_1k_tokens": 0.1, "completion_cost_per_1k_tokens": price}
        for name, price in (("first", 0.2), ("second", 0.6))
    }
    (tmp_path / "prices.json").write_text(json.dumps(prices), encoding="utf-8")
    (tmp_path / "suite.json").write_text(json.dumps({
        "suite_version": 1, "name": "shop", "tasks": "tasks.jsonl", "gap": 0.1, "metrics": ["accuracy"],
        "models": [{"id": "now", "provider": "mock", "model": "first"}, {"id": "next", "provider": "mock", "model": "second"}],
        "pricing_file": "prices.json",
    }), encoding="utf-8")
    assert main(["pick", "--tasks", "tasks.jsonl", "--models", "mock=first", "mock=second", "--gap", "0.1",
                 "--pricing-file", "prices.json", "--yes", "--resamples", "300", "--output", "pick.md"]) == 0
    assert main(["suite", "run", "suite.json", "--yes", "--experiments-dir", "suite"]) == 0
    assert main(["suite", "report", "suite.json", "--experiments-dir", "suite", "--output", "suite.md"]) == 0
    for file, dear, cheap in (("pick.md", "second", "first"), ("suite.md", "next (second)", "now (first)")):
        page = (tmp_path / file).read_text(encoding="utf-8")
        assert re.search(rf"- {re.escape(dear)} \(mock\) costs 0\.\d+ USD more per task than {re.escape(cheap)} \(mock\)\. "
                         r"The 95% range is 0\.\d+ to 0\.\d+ USD more\.", page), page


def test_one_task_has_no_section_of_its_own(store) -> None:
    manager, add = store
    runs = [add("run_a1", "model-a", 1), add("run_b1", "model-b", 1)]
    report = verdict(manager, runs)
    assert report["cost_differences"][0]["unavailable_reason"] == FEW_TASKS
    assert HEADING not in render_verdict(report, "markdown")
