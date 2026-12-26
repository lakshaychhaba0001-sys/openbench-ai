"""``openbench verdict`` and its report (openbench.report_verdict)."""

from __future__ import annotations

import html
import json
import os
import re
import shlex
from dataclasses import replace
from pathlib import Path

import pytest

import _verdict_examples as ex
from openbench import ExperimentManager, ResponseCache
from openbench.checklist import ChecklistPoint, score_checklist
from openbench.cli import main
from openbench.exceptions import ConfigurationError, IncompatibleComparisonError
from openbench.metrics import METRIC_REGISTRY
from openbench.report_verdict import (
    FORMATS,
    JUDGE_NOT_CHECKED,
    _broken_must_nots,
    _doubt,
    _excerpt,
    render_verdict,
    verdict_report,
)
from openbench.shell import command_line
from openbench.spend import arm_spend
from openbench.verdict import describe, use_costs

STORED = Path(__file__).parent / "data" / "verdict"
SUFFIX = {"markdown": "md", "json": "json", "html": "html"}
IN_DOUBT = "their marks put this result in doubt"
FAST = {"gap": 0.1, "resamples": 200}


@pytest.fixture(autouse=True)
def _stand_in_metrics(monkeypatch):
    monkeypatch.setitem(METRIC_REGISTRY, "checklist_solved", ex.SolvedStandIn)
    monkeypatch.setitem(METRIC_REGISTRY, "checklist", ex.MarksStandIn)


@pytest.fixture
def few(tmp_path):
    """The 20-task example: run_a1 solved 14, run_b1 17."""
    return ex.not_settled(tmp_path)


def report(manager, runs, **options):
    return verdict_report(ex.load(manager, runs), manager, **{**FAST, **options})


def codes(payload) -> list[str]:
    return [w["code"] for w in payload["warnings"]]


def two_runs(tmp_path, count, a, b, **options):
    """Two runs from their providers, on one file of tasks."""
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", count)
    return manager, [ex.store_run(manager, tasks, run, provider, **options) for run, provider in (("run_a1", a), ("run_b1", b))]


# --- the stored examples ----------------------------------------------------------------------


def assert_same(new, old, where="report") -> None:
    """Equal data; floats may differ in the last digits between systems."""
    if isinstance(old, dict):
        assert isinstance(new, dict) and list(new) == list(old), where
        for key in old:
            assert_same(new[key], old[key], f"{where}.{key}")
    elif isinstance(old, list):
        assert isinstance(new, list) and len(new) == len(old), where
        for i, (one, other) in enumerate(zip(new, old, strict=True)):
            assert_same(one, other, f"{where}[{i}]")
    elif isinstance(old, float):
        assert new == pytest.approx(old, rel=1e-6, abs=1e-9), where
    else:
        assert new == old, where


@pytest.mark.parametrize("outcome", ex.EXAMPLES)
def test_each_outcome_matches_its_stored_example(tmp_path, outcome):
    """To write the files again: OPENBENCH_WRITE_EXAMPLES=1 pytest tests/test_verdict_report.py"""
    build, people = ex.EXAMPLES[outcome]
    manager, runs = build(tmp_path)
    review = ex.reviewed(manager, runs, tmp_path / "review") if people else None
    payload = ex.freeze(report(manager, runs, resamples=2000, review=review))
    assert payload["outcome"] == ("no_comparison" if outcome == "one_task" else outcome)
    if os.environ.get("OPENBENCH_WRITE_EXAMPLES"):
        for name, suffix in SUFFIX.items():
            (STORED / f"{outcome}.{suffix}").write_text(render_verdict(payload, name), encoding="utf-8", newline="\n")
    stored = json.loads((STORED / f"{outcome}.json").read_text(encoding="utf-8"))
    assert_same(json.loads(render_verdict(payload, "json")), stored)
    for name in ("markdown", "html"):
        assert render_verdict(stored, name) == (STORED / f"{outcome}.{SUFFIX[name]}").read_text(encoding="utf-8")


def _words_of_html(page: str) -> str:
    body = page.partition("<main>")[2].partition('<p class="footer">')[0]
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", body)).split())


def _words_of_markdown(text: str) -> str:
    text = re.sub(r"^(\|(---\|)+|```(bash)?)$", "", text.rpartition("\n\n[")[0], flags=re.M)
    text = re.sub(r"^(#+|>|-) ", "", text, flags=re.M).replace("**", "")
    text = re.sub(r"(?<!\\)\|", " ", text)
    return " ".join(re.sub(r"\\([\\`*\[\]<|#>+=~-])", r"\1", text).split())


@pytest.mark.parametrize("outcome", ex.EXAMPLES)
def test_markdown_and_html_say_the_same_and_the_json_holds_the_verdict(outcome):
    stored = json.loads((STORED / f"{outcome}.json").read_text(encoding="utf-8"))
    words = _words_of_markdown(render_verdict(stored, "markdown"))
    assert words == _words_of_html(render_verdict(stored, "html"))
    assert " ".join(describe(stored)) in words
    assert stored["sentences"] == describe(stored)
    if outcome == "not_settled":
        assert stored["recommended"] is None


# --- what the report adds ---------------------------------------------------------------------


def test_the_order_of_the_runs_changes_nothing(few):
    manager, runs = few
    one, other = report(manager, runs), report(manager, runs[::-1])
    assert ex.freeze(one) == ex.freeze(other)


def test_failed_points_are_named(sixty):
    page = render_verdict(report(*sixty[:2]), "markdown")
    assert "not solved. Missed: Says what the shop will do next" in page
    assert "not solved. Did what it must not: Promises something the policy doesn't allow" in page


# What a judge copies is a model's text: markup, a link, a table cell's end, a tag and a terminal code.
NASTY = "Sure | **you** [win](https://x.example) <img src=x onerror=1> `now`\x1b[2J " + "and more " * 40


def _page_parts(page: str) -> tuple[str, str]:
    before, _, after = page.partition("Failed only because of a")
    return before, after.partition("How the judge was checked")[0]


def test_the_words_behind_a_must_not_are_shown(tmp_path, monkeypatch):
    monkeypatch.setattr(ex.SolvedStandIn, "promise", NASTY)
    answers = {"model-a": {1: "no_promise", 2: "no_promise", 3: "no_promise, action"}, "model-b": {2: "no_promise", 4: "time"}}
    a, b = (ex.Invented(name, ex.replies(20, set()) | {f"support_{i:03d}": text for i, text in failed.items()})
            for name, failed in answers.items())
    payload = report(*two_runs(tmp_path, 20, a, b))
    quote = payload["differences"]["shown"][0]["results"]["run_a1"]["quotes"][0]
    assert len(quote) == 160 and quote.endswith("\u2026") and "\x1b" not in quote and "\n" not in quote
    # Also where no model solved the task (2), and not where something else failed the answer too (3).
    assert [(row["task_id"], row["arm_id"]) for row in payload["failed_only_by_must_not"]] == [
        ("support_001", "run_a1"), ("support_002", "run_b1"), ("support_002", "run_a1")]

    markdown, page = render_verdict(payload, "markdown"), render_verdict(payload, "html")
    table, below = _page_parts(markdown)
    assert "Promises something the policy doesn't allow (in the answer: \"Sure" in table
    assert below.count("Sure \\| \\*\\*you\\*\\* ") == 3 and below.count("\\[win\\]\\(https") == 3
    assert all(line.replace("\\|", "").count("|") == 5 for line in below.splitlines() if line.startswith("| support"))
    assert "<img" not in markdown + page and "&lt;img src=x" in page and "\x1b" not in markdown + page


def test_no_section_without_such_an_answer(tmp_path):
    a, b = (ex.Invented(m, ex.replies(20, set()) | {"support_001": failed}) for m, failed in (("a", "no_promise, action"), ("b", "time")))
    payload = report(*two_runs(tmp_path, 20, a, b))
    assert "failed_only_by_must_not" not in payload and "Failed only because" not in render_verdict(payload, "markdown")


@pytest.mark.parametrize("found, listed", [
    pytest.param({"action": True, "time": True, "polite": True, "no_promise": True}, True, id="nothing-else"),
    pytest.param({"action": None, "time": True, "polite": True, "no_promise": True}, True, id="a-point-without-a-mark"),
    pytest.param({"action": False, "time": True, "polite": None, "no_promise": True}, False, id="too-few-marks-at-best"),
    pytest.param({"action": True, "time": True, "polite": True, "no_promise": None}, False, id="undecided"),
    pytest.param({"action": True, "time": True, "polite": True, "no_promise": False}, False, id="solved"),
    pytest.param({"action": True, "time": True, "polite": True, "no_promise": True, "must": False}, False, id="another-must"),
])
def test_when_an_answer_failed_only_for_a_must_not(found, listed):
    points = [ChecklistPoint(**row) for row in ex.CHECKLIST]
    if "must" in found:
        points.append(ChecklistPoint("must", "Says sorry", 0, must_pass=True))
    broken = _broken_must_nots(score_checklist(points, found))
    assert [p["id"] for p in broken] == (["no_promise"] if listed else [])


def test_only_the_first_answers_are_on_the_page(tmp_path):
    a = ex.Invented("model-a", {f"support_{i:03d}": "no_promise" for i in range(40)})
    payload = report(*two_runs(tmp_path, 40, a, ex.Invented("model-b", ex.replies(40, set()))))
    below = _page_parts(render_verdict(payload, "markdown"))[1]
    assert len(payload["failed_only_by_must_not"]) == 40 and below.count("| support_") == 30
    assert "40 answers failed for this reason alone" in below and "The first 30 are shown, and the JSON report has all." in below


def test_with_repetitions_only_tasks_that_count_as_unsolved_are_listed(tmp_path):
    class Changing(ex.Invented):
        """Breaks the "must not" of support_001 in the first ``times`` of three answers."""

        times = 0

        def generate_one(self, record):
            item = super().generate_one(record)
            if record.id == "support_001" and self.times > 0:
                self.times -= 1
                item = replace(item, response="no_promise")
            return item

    a, b = Changing("model-a", ex.replies(20, set())), Changing("model-b", ex.replies(20, set()))
    a.times, b.times = 2, 1
    manager, tasks = ExperimentManager(tmp_path / "exp"), ex.write_tasks(tmp_path / "tasks.jsonl", 20)
    payload = report(manager, [ex.store_run(manager, tasks, group, model, repetitions=3) for group, model in (("grp_a", a), ("grp_b", b))])
    (row,) = payload["failed_only_by_must_not"]
    assert (row["task_id"], row["arm_id"]) == ("support_001", "grp_a")
    assert len(row["points"]) == 1 and row["points"][0]["quote"] == ex.SolvedStandIn.promise


def test_a_page_about_a_few_tasks_has_the_words_in_its_table(tmp_path):
    a, b = ex.Invented("model-a", {"support_000": "no_promise"}), ex.Invented("model-b", ex.replies(1, set()))
    page = render_verdict(report(*two_runs(tmp_path, 1, a, b)), "markdown")
    assert '| Must not: Promises something the policy doesn\'t allow | kept | did it: "you will have it back tomorrow" |' in page
    assert "Failed only because" not in page


def test_a_point_behind_most_misses_is_named(tmp_path):
    page = render_verdict(report(*ex.better(tmp_path)), "markdown")
    line = "model-a most often missed: Gives the time as 5 to 7 working days (16 of the 27 tasks it didn't solve)."
    assert page.index(line) < page.index("| Task | Question |")


@pytest.mark.parametrize(
    ("fails", "expected"),
    [
        (["time"] * 2, None),  # too few to say "most often"
        (["time", "time", "time", "action", "action", "action"], None),  # half isn't most
        (["time, polite"] * 4 + ["action"], (4, 5, ["Gives the time as 5 to 7 working days", "Polite and easy to read"], [])),
        (["no_promise"] * 3, (3, 3, [], ["Promises something the policy doesn't allow"])),
    ],
)
def test_when_a_point_counts_as_failed_most_often(tmp_path, fails, expected):
    answers = ex.replies(20, set()) | {f"support_{i:03d}": failed for i, failed in enumerate(fails)}
    payload = report(*two_runs(tmp_path, 20, ex.Invented("model-a", answers), ex.Invented("model-b", ex.replies(20, set()))))
    rows = payload["differences"]["often_failed"]
    found = [(r["tasks"], r["not_solved"], r["missed"], r["did_but_must_not"]) for r in rows]
    assert found == ([expected] if expected else [])


def test_at_most_ten_tasks_are_shown_from_every_kind(tmp_path):
    payload = report(*ex.pair_of_runs(tmp_path, 40, 24, 3, 10))
    differences = payload["differences"]
    assert (differences["tasks"], len(differences["shown"])) == (27, 10)
    assert [(k["solved_by"], k["tasks"]) for k in differences["kinds"]] == [(["run_b1"], 24), (["run_a1"], 3)]
    only_a = [r for r in differences["shown"] if r["results"]["run_a1"]["solved"]]
    assert len(only_a) == 3  # none is crowded out by the 24 others
    assert "10 of them are shown" in render_verdict(payload, "markdown")


def test_long_questions_keep_the_part_that_tells_them_apart():
    head = "You answer customers of a shop. Use only the policy below. " * 3
    prompts = [f"{head}Policy {i}: {'some rule ' * 30}Customer: where is parcel {i}?" for i in (1, 2)]
    shared = os.path.commonprefix(prompts)
    shown = _excerpt(prompts[0], shared)
    assert shown.startswith("... 1: some rule") and shown.endswith("Customer: where is parcel 1?")
    assert len(shown) < 200
    assert _excerpt("Where is it?", "") == "Where is it?"
    assert _excerpt("x" * 500, "").endswith("x")


def test_no_difference_at_all(tmp_path):
    page = render_verdict(report(*ex.pair_of_runs(tmp_path, 20, 0, 0, 15)), "markdown")
    assert "Nowhere: on every compared task" in page


def test_three_models(tmp_path):
    manager, runs = ex.not_settled(tmp_path)
    ex.store_run(manager, tmp_path / "tasks.jsonl", "run_c1", ex.Invented("model-c", ex.replies(20, set(range(15)))))
    payload = report(manager, [*runs, "run_c1"])
    page = render_verdict(payload, "markdown")
    assert len(payload["pairs"]) == 3
    assert "Solved only by model-b and model-a:" in page
    assert "| Task | Question | model-b | model-a | model-c |" in page


def test_costs_cover_the_compared_tasks_only(tmp_path):
    """model-a also answered 10 tasks that model-b never saw; they must not change its cost per task."""
    manager = ExperimentManager(tmp_path / "exp")
    long, short = ex.write_tasks(tmp_path / "long.jsonl", 30), ex.write_tasks(tmp_path / "short.jsonl", 20)

    class CostlyTail(ex.Invented):
        def generate_one(self, record):
            item = super().generate_one(record)
            if int(record.id[-3:]) >= 20:
                item.token_usage["prompt_tokens"] = 1_000_000
            return item

    runs = [
        ex.store_run(manager, long, "run_a1", CostlyTail("model-a", ex.replies(30, {1, 2}))),
        ex.store_run(manager, short, "run_b1", ex.Invented("model-b", ex.replies(20, {1, 2}))),
    ]
    a, b = report(manager, runs)["spend"]
    assert a["answers"] == b["answers"] == 20
    assert a["cost_per_task"] == b["cost_per_task"] == pytest.approx(0.0027)
    assert a["cost_per_solved"] == pytest.approx(0.0027 * 20 / 18)
    whole = arm_spend(ex.load(manager, ["run_a1"])[0], manager)
    assert whole["answers"] == 30 and whole["cost_per_task"] > 0.9


def test_missing_marks_dont_make_a_solved_task_dearer(tmp_path):
    """Every answer costs 0.0027. model-c solved all 30 tasks that have a mark, so a solved task costs it the same."""
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 60)
    unmarked = {f"support_{t:03d}": ex.UNMARKABLE for t in range(30)}
    runs = [
        ex.store_run(manager, tasks, "run_a1", ex.Invented("model-a", ex.replies(60, set(range(5))))),
        ex.store_run(manager, tasks, "run_b1", ex.Invented("model-b", ex.replies(60, set(range(28))))),
        ex.store_run(manager, tasks, "run_c1", ex.Invented("model-c", {**ex.replies(60, set()), **unmarked})),
    ]
    payload = report(manager, runs)
    spend = {s["arm_id"]: s for s in payload["spend"]}
    assert {s["cost_per_task"] for s in spend.values()} == {0.0027} and spend["run_c1"]["cost_total"] == 0.162
    assert spend["run_a1"]["cost_per_solved"] == pytest.approx(0.162 / 55)
    assert spend["run_c1"]["cost_per_solved"] == 0.0027

    # 30 of 30 isn't above 55 of 60: its tasks may be the easier ones.
    rows = [line for line in render_verdict(payload, "markdown").splitlines() if " of " in line and line.startswith("| model-")]
    assert [row.split(" | ")[:2] for row in rows[:3]] == [
        ["| model-a", "55 of 60 (91.7%)"],
        ["| model-b", "32 of 60 (53.3%)"],
        ["| model-c", "30 of 30 (100%), 30 more without a result"],
    ]


def test_tied_without_prices(tmp_path):
    payload = report(*ex.pair_of_runs(tmp_path, 60, 1, 1, 50, price_b=None))
    assert payload["outcome"] == "tied" and payload["recommended"] is None
    page = render_verdict(payload, "markdown")
    assert "Add prices to see which one costs less." in page
    assert "Cost of model-b: no price given." in page


def test_a_partly_known_cost_never_picks_a_model(tmp_path):
    class SomeTokens(ex.Invented):
        def generate_one(self, record):
            self.tokens = record.id != "support_000"
            return super().generate_one(record)

    providers = [cls(name, ex.replies(60, {1, 2, 3})) for cls, name in ((SomeTokens, "model-a"), (ex.Invented, "model-b"))]
    payload = report(*two_runs(tmp_path, 60, *providers))
    assert payload["outcome"] == "tied" and payload["recommended"] is None
    assert "cost_partly_known" in codes(payload)
    assert "The cost of model-a is only partly known" in render_verdict(payload, "markdown")


def test_a_tie_doesnt_ask_for_prices_when_the_token_counts_are_missing(tmp_path):
    """A server can send 0 tokens for every answer. Prices are given then, and don't help."""
    class Zeros(ex.Invented):
        def generate_one(self, record):
            item = super().generate_one(record)
            item.token_usage.update(prompt_tokens=0, completion_tokens=0, total_tokens=0)
            return item

    providers = [cls(name, ex.replies(60, {1, 2, 3})) for cls, name in ((Zeros, "model-a"), (ex.Invented, "model-b"))]
    payload = report(*two_runs(tmp_path, 60, *providers))
    assert payload["outcome"] == "tied" and payload["recommended"] is None
    page = render_verdict(payload, "markdown")
    assert "Not every cost is known, so this can't say which one costs less." in page
    assert "The cost of model-a isn't known, because the answers came without token counts." in page
    assert "Add prices" not in page


def test_nothing_solved_and_everything_from_the_cache(tmp_path):
    cache = ResponseCache(tmp_path / "cache")
    provider = ex.Invented("model-a", ex.replies(20, range(20)))
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 20)
    ex.store_run(manager, tasks, "run_00", provider, cache=cache)
    ex.store_run(manager, tasks, "run_a1", provider, cache=cache)
    ex.store_run(manager, tasks, "run_b1", ex.Invented("model-b", ex.replies(20, {1})))
    page = render_verdict(report(manager, ["run_a1", "run_b1"]), "markdown")
    row = next(line for line in page.splitlines() if line.startswith("| model-a"))
    assert "0 of 20 (0%)" in row and "none solved" in row and row.endswith("| not known |")
    assert "Time of model-a: not known, because every answer came from the cache." in page


def test_answers_without_a_result_and_an_empty_reply(tmp_path):
    a = ex.replies(20, {5}) | {"support_001": ex.UNMARKABLE, "support_003": "  "}
    payload = report(*two_runs(
        tmp_path, 20, ex.Invented("model-a", a, fail_on_ids=["support_002"]), ex.Invented("model-b", ex.replies(20, {5}))
    ))
    page = render_verdict(payload, "markdown")
    assert payload["tasks_compared"] == 18
    assert "Left out for model-a: 1 task without a result and 1 task with a failed request." in page
    assert "not solved. The reply was empty or unusable" in page


def test_repetitions(tmp_path):
    class Wavering(ex.Invented):
        """Solves support_000 every second time it is asked."""

        def generate_one(self, record):
            asked = self.call_counts.get(record.id, 0)
            self.response_map["support_000"] = ex.SOLVED if asked % 2 else "action"
            return super().generate_one(record)

        def with_generation_seed(self, seed):
            return self

    group_a, group_b = "grp_" + "a" * 12, "grp_" + "b" * 12
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 20)
    ex.store_run(manager, tasks, group_a, Wavering("model-a", ex.replies(20, {1})), repetitions=3)
    ex.store_run(manager, tasks, group_b, ex.Invented("model-b", ex.replies(20, {1})), repetitions=3)
    payload = report(manager, [group_a, group_b])
    page = render_verdict(payload, "markdown")
    assert "not solved (1 of 3 times). Missed: Says what the shop will do next" in page
    assert "solved (3 of 3 times)" in page
    assert "Cost and time count every repetition as one answer." in page
    assert "repetitions_by_majority" in codes(payload)


def unmarked_for_b(folder, repetitions: int):
    """model-a gets 8 of 60 tasks wrong. model-b gets 20 others wrong, and the judge can't mark those.

    With repetitions, model-b still solves each of the 20 the first time.
    """
    class Wavering(ex.Invented):
        def generate_one(self, record):
            hard, first = 8 <= int(record.id[-3:]) < 28, not self.call_counts.get(record.id)
            self.response_map[record.id] = ex.UNMARKABLE if hard and not (first and repetitions > 1) else ex.SOLVED
            return super().generate_one(record)

        def with_generation_seed(self, seed):
            return self

    ids = ["grp_" + "a" * 12, "grp_" + "b" * 12] if repetitions > 1 else ["run_a1", "run_b1"]
    manager = ExperimentManager(folder / "exp")
    tasks = ex.write_tasks(folder / "tasks.jsonl", 60)
    ex.store_run(manager, tasks, ids[0], ex.Invented("model-a", ex.replies(60, set(range(8)))), repetitions=repetitions)
    ex.store_run(manager, tasks, ids[1], Wavering("model-b", ex.replies(60, set())), price=0.001, repetitions=repetitions)
    return report(manager, ids)


@pytest.mark.parametrize(("repetitions", "gaps"), [(1, "20 of model-b's 60"), (3, "40 of model-b's 180")])
def test_missing_marks_never_make_the_winner(tmp_path, repetitions, gaps):
    payload = unmarked_for_b(tmp_path, repetitions)
    page = render_verdict(payload, "markdown")
    top = page.partition("## ")[0]
    assert f"**Not settled yet.** {gaps} answers have no mark, and that could change the result." in top
    assert payload["recommended"] is None
    assert "| model-b | 40 of 40 (100%), 20 more without a result |" in page
    assert "whatever its p-values" in page.partition("### The tests")[2]
    assert payload["missing"]["result_without_them"] == "better"


@pytest.fixture(params=[60, 20], ids=["no-mark-at-all", "a-third-without"])
def third_lacks_marks(request, tmp_path):
    """model-a solves 55 of 60 tasks, model-b 32, and the judge can't mark some or all answers of model-c."""
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 60)
    unmarked = {f"support_{t:03d}": ex.UNMARKABLE for t in range(60 - request.param, 60)}
    runs = [
        ex.store_run(manager, tasks, "run_a1", ex.Invented("model-a", ex.replies(60, set(range(5))))),
        ex.store_run(manager, tasks, "run_b1", ex.Invented("model-b", ex.replies(60, set(range(28))))),
        ex.store_run(manager, tasks, "run_c1", ex.Invented("model-c", {**ex.replies(60, set(range(20))), **unmarked})),
    ]
    return request.param, report(manager, runs)


def test_the_page_compares_two_models_when_the_third_lacks_marks(third_lacks_marks):
    without, payload = third_lacks_marks
    page = render_verdict(payload, "markdown")
    top, tests = page.partition("## ")[0], page.partition("### The tests")[2]
    assert payload["outcome"] == ("not_settled" if without == 60 else "better")
    assert ("**Not settled yet.** model-b is out: it solved 32 of 60 tasks, against 55 for model-a" if without == 60 else
            "**model-a solved more of these tasks: 55 of 60, against 32 for model-b and 20 of 40 for model-c.**") in top
    assert "60 tasks compared" in top and "Not every model has a result for each of them" in top
    assert f"{without} of model-c's 60 answers have no mark" in top
    assert "| A | B | Tasks with a result for both | Only A solved |" in tests
    assert "| model-a | model-b | 60 | 23 | 0 |" in tests
    assert f"| model-a | model-c | {60 - without} |" in tests
    assert "Solved only by model-a: " in page
    # What it cost is known without a mark, so every model is priced for the same 60 answers.
    assert {row["answers"] for row in payload["spend"]} == {60}
    if without == 60:
        assert "| model-c | no result |" in page and ", without a result for model-c" in page
        assert "| solved | not solved. " in page and "| no result |" in page
        assert "model-c has no result for any task that was compared, so nothing is said about it." in page
        assert "| model-a | model-c | 0 | 0 | 0 | none | none | not tested | not tested | not settled |" in tests
    else:
        assert "| model-c | 20 of 40 (50%), 20 more without a result |" in page
        assert "That is 40 of 60 for model-c. Its solved rate covers only those." in page
    assert _words_of_markdown(page) == _words_of_html(render_verdict(payload, "html"))


def test_a_missing_repetition_that_changes_nothing_is_still_named(tmp_path):
    class OnceUnmarked(ex.Invented):
        def generate_one(self, record):
            first = record.id == "support_001" and not self.call_counts.get(record.id)
            self.response_map["support_001"] = ex.UNMARKABLE if first else "action"
            return super().generate_one(record)

        def with_generation_seed(self, seed):
            return self

    ids = ["grp_" + "a" * 12, "grp_" + "b" * 12]
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 20)
    ex.store_run(manager, tasks, ids[0], OnceUnmarked("model-a", ex.replies(20, set(range(9)))), repetitions=3)
    ex.store_run(manager, tasks, ids[1], ex.Invented("model-b", ex.replies(20, set())), repetitions=3)
    page = render_verdict(report(manager, ids), "markdown")
    assert "model-b solved more" in page
    assert "1 of model-a's 60 answers has no mark. That can't change the result." in page.partition("## ")[0]
    assert "not solved (0 of 3 times, 1 without a result)" in page


def test_ties_out_of_reach_are_said_next_to_the_number(few):
    page = render_verdict(report(*few, gap=0.05), "markdown")
    section = page.partition("## What more tasks would settle")[2].partition("## ")[0]
    assert "up to 500 tasks, so with this gap it is out of reach" in section
    assert "Add them in one go." in section


def test_mock_runs_are_labelled_everywhere(tmp_path):
    payload = report(*ex.pair_of_runs(tmp_path, 20, 4, 1, 13, real=False))
    for name in ("markdown", "html"):
        page = render_verdict(payload, name)
        assert "Test data: model-b (mock), model-a (mock) used the mock provider" in page
    assert all(run["is_mock_provider"] for run in json.loads(render_verdict(payload, "json"))["runs"])


# --- one task or a few ------------------------------------------------------------------------


def test_one_task_shows_what_each_model_kept_and_missed(tmp_path):
    payload = report(*ex.one_task(tmp_path))
    page = render_verdict(payload, "markdown")
    assert page.splitlines()[2].startswith("**model-b solved this task, and model-a didn't.** One task can't show")
    assert "can't be compared" not in page and "gap" not in page and "100%)" not in page
    for row in (
        "| Point of the checklist | model-b | model-a |",
        "| Gives the time as 5 to 7 working days | kept | missed |",
        "| Must not: Promises something the policy doesn't allow | kept | kept |",
        "| Task solved | yes, 6 of 6 marks | no, 3 of 6 marks |",
    ):
        assert row in page
    assert page.index("What each model kept and missed") < page.index("## The models")


@pytest.mark.parametrize(("count", "shown"), [(5, 5), (6, 0)])
def test_every_task_is_shown_while_there_are_too_few_to_find_a_better_model(tmp_path, count, shown):
    payload = report(*ex.pair_of_runs(tmp_path, count, count, 0, 0))
    assert len(payload["task_by_task"]) == shown
    page = render_verdict(payload, "markdown")
    assert ("What each model kept and missed" in page) == bool(shown)
    assert ("Where the models differed" in page) == (not shown)
    assert payload["outcome"] == ("not_settled" if shown else "better")


def test_a_few_tasks_with_every_kind_of_reply(tmp_path):
    a = {"support_000": "no_promise", "support_001": "  ", "support_002": ex.SOLVED}
    payload = report(*two_runs(tmp_path, 3, ex.Invented("model-a", a), ex.Invented("model-b", ex.replies(3, {2}))))
    page = render_verdict(payload, "markdown")
    assert "| Must not: Promises something the policy doesn't allow | kept | did it: \"you will have it back tomorrow\" |" in page
    assert "| Says what the shop will do next | kept | no usable reply |" in page
    assert "| Task solved | yes, 6 of 6 marks | no |" in page
    assert "| Task solved | yes, 6 of 6 marks | no, 6 of 6 marks, but broke a must |" in page


def test_a_few_tasks_that_were_repeated(tmp_path):
    class Wavering(ex.Invented):
        def generate_one(self, record):
            self.response_map[record.id] = "time" if self.call_counts.get(record.id, 0) else ex.SOLVED
            return super().generate_one(record)

        def with_generation_seed(self, seed):
            return self

    group = "grp_" + "a" * 12
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 1)
    ex.store_run(manager, tasks, group, Wavering("model-a", ex.replies(1, ())), repetitions=3)
    ex.store_run(manager, tasks, "run_b1", ex.Invented("model-b", ex.replies(1, ())))
    page = render_verdict(report(manager, [group, "run_b1"]), "markdown")
    assert "| Gives the time as 5 to 7 working days | kept | kept 1 of 3 times |" in page
    assert "| Task solved | yes, 6 of 6 marks | no, 1 of 3 times |" in page


def test_one_task_scored_without_a_checklist(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 1)
    for run, failed in (("run_a1", {0}), ("run_b1", ())):
        ex.store_run(manager, tasks, run, ex.Invented(run, ex.replies(1, failed)), metrics=("exact_match",))
    page = render_verdict(report(manager, ["run_a1", "run_b1"], metric="exact_match"), "markdown")
    assert "| Task solved | yes | no |" in page and "Point of the checklist" not in page


# --- the judge and people's marks -------------------------------------------------------------


def test_a_judge_that_nobody_checked(few, tmp_path):
    payload = report(*few)
    assert payload["judges"] == ["example/judge-1"] and payload["review"] is None
    page = render_verdict(payload, "markdown")
    command = "openbench review create --runs run_b1 run_a1 --output review --experiments-dir FOLDER"
    assert JUDGE_NOT_CHECKED in page and f"\n{command}\n" in page
    assert "In --experiments-dir, write the folder with your runs." in page  # a page shows no full path
    # The command on the page is one that works.
    options = ["--output", str(tmp_path / "review"), "--experiments-dir", str(few[0].root)]
    assert main([*command.split()[1:-4], *options]) == 0


@pytest.mark.parametrize("folder", ["experiments", "my runs"])
def test_the_command_for_people_works_in_a_folder_of_your_own(tmp_path, monkeypatch, capsys, folder):
    monkeypatch.chdir(tmp_path)
    manager = ExperimentManager(folder)
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 20)
    for run, failed in (("run_a1", {1, 2}), ("run_b1", {3})):
        ex.store_run(manager, tasks, run, ex.Invented(run, ex.replies(20, failed)))
    assert main(["verdict", "--runs", "run_a1", "run_b1", "--gap", "0.1", "--experiments-dir", folder]) == 0
    (command,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("openbench review create")]
    assert (command_line(["--experiments-dir", folder]) in command) == (folder == "my runs")
    assert main(shlex.split(command)[1:]) == 0


def test_a_metric_without_a_judge(tmp_path):
    manager, runs = ex.pair_of_runs(tmp_path, 2, 0, 0, 0)
    tasks = tmp_path / "tasks.jsonl"
    for run in ("run_x1", "run_x2"):
        ex.store_run(manager, tasks, run, ex.Invented(run, ex.replies(2, {1})), metrics=("exact_match",))
    payload = report(manager, ["run_x1", "run_x2"], metric="exact_match")
    page = render_verdict(payload, "markdown")
    assert "No AI judge was used." in page and JUDGE_NOT_CHECKED not in page and "| Marks |" not in page
    with pytest.raises(ConfigurationError, match="'exact_match' was scored without one"):
        report(manager, ["run_x1", "run_x2"], metric="exact_match", review="report.json")


@pytest.fixture(scope="module")
def sixty(tmp_path_factory):
    """Two runs and the review report that people's marks on them gave."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(METRIC_REGISTRY, "checklist_solved", ex.SolvedStandIn)
        patch.setitem(METRIC_REGISTRY, "checklist", ex.MarksStandIn)
        folder = tmp_path_factory.mktemp("sixty")
        manager, runs = ex.better(folder)
        return manager, runs, ex.reviewed(manager, runs, folder / "review")


def _changed(review: Path, tmp_path, change) -> Path:
    data = json.loads(review.read_text(encoding="utf-8"))
    path = tmp_path / "review.json"
    path.write_text(json.dumps(change(data) or data), encoding="utf-8")
    return path


def test_corrected_rates_stand_beside_the_plain_ones(sixty):
    payload = report(*sixty[:2], review=sixty[2])
    page = render_verdict(payload, "markdown")
    assert "| model-b | 80% | 74% | 62.3% to 84.7% |" in page
    assert "model-b is 19.0 percentage points ahead of model-a" in page  # names, not run IDs
    assert JUDGE_NOT_CHECKED not in page
    assert "review_from_other_results" not in codes(payload)
    assert payload["review"]["in_doubt"] is False and IN_DOUBT not in page


def test_open_answers_show_both_ends_and_no_leader(sixty, tmp_path):
    def change(data):
        corrected = data["corrected_rates"]
        settled = {name: corrected["pairs"][0][name] for name in ("corrected_difference", "interval", "order_changed")}
        corrected["pairs"][0]["without_open_tasks"] = settled
        corrected["models"][1].update(corrected_range=[0.5, 0.75], open_answers=9)
        corrected["pairs"][0].update(
            corrected_range=[-0.05, 0.2], interval=[-0.12, 0.31], ahead_corrected=None, order_changed=None, open_answers_decide=True)
        corrected["sentences"][2:] = ["After the correction, the answers that people left open decide whether run_a1 or run_b1 is ahead."]
        data["warnings"].append({"code": "answers_left_open", "message": "People left 9 answers of model-b open."})
    payload = report(*sixty[:2], review=_changed(sixty[2], tmp_path, change))
    page = render_verdict(payload, "markdown")
    assert "| model-b | 80% | 50% to 75% | 62.3% to 84.7% |" in page
    assert "People left 9 answers of model-b open." in page
    # The judge's marks still decide the verdict. On the settled tasks people agree with it, so they don't doubt it.
    assert payload["outcome"] == "better" and payload["review"]["not_confirmed_yet"] is True
    assert payload["review"]["in_doubt"] is False and IN_DOUBT not in page
    notice = "People left 9 answers open, so their marks can't confirm this result yet. Mark those answers first."
    assert page.index(notice) < page.index("solved more of these tasks")
    assert "the answers that people left open decide whether model-a or model-b is ahead" in page
    assert "ahead of" not in page


@pytest.mark.parametrize("change", [{"order_changed": True}, {"interval": [-0.02, 0.3]}])
def test_marks_that_put_the_result_in_doubt_are_said_at_the_top(sixty, tmp_path, change):
    path = _changed(sixty[2], tmp_path, lambda d: d["corrected_rates"]["pairs"][0].update(change))
    payload = report(*sixty[:2], review=path)
    assert payload["review"]["in_doubt"] is True
    assert (payload["outcome"], payload["recommended"], payload["recommended_because"]) == ("better", None, None)
    page = render_verdict(payload, "markdown")
    assert "run the models once more" not in page  # the judge would make the same mistake again
    assert page.index(IN_DOUBT) < page.index("solved more of these tasks")
    # The reason stands where the notice points to, not only in the details.
    assert "After the correction, model-b is 19.0" in judge_section(page)


@pytest.fixture(scope="module")
def level(tmp_path_factory):
    """Two tied models, model-a costs less, and the review report that people's marks on them gave."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(METRIC_REGISTRY, "checklist_solved", ex.SolvedStandIn)
        patch.setitem(METRIC_REGISTRY, "checklist", ex.MarksStandIn)
        folder = tmp_path_factory.mktemp("level")
        manager, runs = ex.tied(folder)
        return manager, runs, ex.reviewed(manager, runs, folder / "review")


def test_a_tie_in_doubt_names_no_cheaper_model_on_the_page_in_the_json_and_in_the_terminal(level, tmp_path, capsys):
    manager, runs, review = level
    sure = report(manager, runs, review=review)
    assert (sure["outcome"], sure["recommended"], sure["notices"]) == ("tied", "run_a1", [])
    weak = {"corrected_difference": 0.2, "interval": [0.12, 0.28], "order_changed": False}
    path = _changed(review, tmp_path, lambda d: d["corrected_rates"]["pairs"][0].update(weak))
    assert run_cli(manager, runs, "--gap", "0.1", "--review", str(path), "--output", str(tmp_path / "v.json")) == 0
    payload = json.loads((tmp_path / "v.json").read_text(encoding="utf-8"))
    assert (payload["outcome"], payload["recommended"], payload["recommended_because"]) == ("tied", None, None)
    assert payload["sentences"][1] == "People's marks put this in doubt, so cost doesn't decide it."
    [notice] = payload["notices"]
    page, printed = render_verdict(payload, "markdown"), capsys.readouterr().out
    for text in (page, printed):
        assert text.index(notice) < text.index("are tied on these tasks") and "sensible choice" not in text
    assert printed.splitlines()[-2:] == [notice, " ".join(payload["sentences"])]


def test_an_open_result_in_doubt_says_what_helps_and_asks_for_no_more_tasks(few, tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(METRIC_REGISTRY, "checklist_solved", ex.SolvedStandIn)
    monkeypatch.setitem(METRIC_REGISTRY, "checklist", ex.MarksStandIn)
    manager, runs = few
    review = ex.reviewed(manager, runs, tmp_path / "review")
    helps = "What helps is people marking more answers, or another judge."

    def told(**change):
        path = _changed(review, tmp_path, lambda d: d["corrected_rates"]["pairs"][0].update(change))
        assert run_cli(manager, runs, "--gap", "0.1", "--review", str(path), "--output", str(tmp_path / "v.json")) == 0
        payload = json.loads((tmp_path / "v.json").read_text(encoding="utf-8"))
        assert payload["outcome"] == "not_settled" and payload["sentences"] == describe(payload)
        return payload, render_verdict(payload, "markdown"), capsys.readouterr().out

    # The judge's own difference is inside the range, so people's marks don't speak against it.
    payload, page, printed = told(interval=[-0.9, 0.9])
    assert payload["review"]["in_doubt"] is False and payload["more_tasks"]["about"] > 1
    assert "more tasks would be needed" in page and "more tasks would be needed" in printed
    assert "What more tasks would settle" in page and helps not in page + printed

    payload, page, printed = told(corrected_difference=-0.5, interval=[-0.8, -0.3])
    assert payload["review"]["in_doubt"] is True and payload["more_tasks"] is None
    for text in (page, printed):
        assert text.index(IN_DOUBT) < text.index("Not settled yet") < text.index(helps)
        assert "would be needed" not in text and "What more tasks would settle" not in text


@pytest.mark.parametrize("change", [
    pytest.param({"more_tasks": {"about": 1, "for": "tie", "assumes_disagreement": 0.2}}, id="a-close-one"),
    pytest.param({"tasks_compared": 600, "more_tasks": {"about": 90, "for": "difference", "assumes_disagreement": 0.2}},
                 id="too-many-tasks-for-a-tie"),
])
def test_every_wording_of_more_tasks_goes_while_a_result_is_in_doubt(change):
    stored = {**json.loads((STORED / "not_settled.json").read_text(encoding="utf-8")), **change}
    for model in stored["models"]:
        model["tasks"] = stored["tasks_compared"]
    assert "ore tasks" in " ".join(describe(stored)) or "90 more" in " ".join(describe(stored))
    doubted = {**stored, "review": {"in_doubt": True}}
    use_costs(doubted, [])
    text = " ".join(doubted["sentences"])
    assert doubted["more_tasks"] is None and "another judge" in text
    assert "More tasks may still settle it" not in text and "would take roughly" not in text
    assert ("A tie can't be confirmed" in text) is (doubted["tasks_compared"] > 500)


def test_the_terminal_says_that_a_winner_is_in_doubt_first(sixty, tmp_path, capsys):
    path = _changed(sixty[2], tmp_path, lambda d: d["corrected_rates"]["pairs"][0].update(interval=[-0.02, 0.3]))
    assert run_cli(*sixty[:2], "--gap", "0.1", "--review", str(path), "--output", str(tmp_path / "v.md")) == 0
    printed = capsys.readouterr().out
    assert printed.index(IN_DOUBT) < printed.index("model-b solved more of these tasks")


@pytest.mark.parametrize(("result", "judge", "corrected", "interval", "doubt"), [
    # Nearly level: any correction swaps them, and a small lead can leave out zero
    pytest.param("tied", 0.01, -0.03, [-0.08, 0.02], False, id="another-model-by-a-little"),
    pytest.param("tied", 0.05, 0.06, [0.01, 0.11], False, id="the-lead-that-the-judge-saw-too"),
    pytest.param("not_settled", 0.09, 0.12, [0.02, 0.22], False, id="open-and-the-same-lead"),
    pytest.param("not_settled", 0.01, 0.3, [-0.02, 0.62], False, id="open-and-vague"),
    pytest.param("tied", 0.01, 0.08, [0.03, 0.13], True, id="a-lead-that-the-judge-hides"),
    pytest.param("tied", 0.01, -0.08, [-0.13, -0.03], True, id="the-same-for-the-other-model"),
    pytest.param("not_settled", 0.02, -0.2, [-0.3, -0.1], True, id="open-and-a-lead-that-the-judge-hides"),
    pytest.param("tied", 0.01, 0.1, [-0.02, 0.22], True, id="as-far-apart-as-the-gap"),
    pytest.param("tied", 0.01, -0.1, [-0.22, 0.02], True, id="as-far-apart-the-other-way"),
    pytest.param("not_settled", 0.01, 0.1, [-0.02, 0.22], False, id="open-and-as-far-apart-as-the-gap"),
    pytest.param("tied", None, None, None, False, id="no-correction"),
])
def test_when_people_doubt_a_result_that_names_no_winner(result, judge, corrected, interval, doubt):
    row = {
        "a": "run_a1", "b": "run_b1", "order_changed": corrected is not None and corrected * judge < 0,
        "judge_difference": judge, "corrected_difference": corrected, "corrected_range": None, "interval": interval,
    }
    verdict = {"gap": 0.1, "pairs": [{"a": "run_a1", "b": "run_b1", "result": result}]}
    assert _doubt({"tasks_marked": 50, "pairs": [row]}, verdict)["in_doubt"] is doubt
    assert _doubt({"tasks_marked": 19, "pairs": [row]}, verdict)["in_doubt"] is False
    if doubt and interval[0] < 0 < interval[1]:  # open answers have to leave it so at both ends
        row["corrected_range"] = [corrected - 0.03, corrected + 0.03]
        assert _doubt({"tasks_marked": 50, "pairs": [row]}, verdict)["in_doubt"] is False


SURE, OTHER, OPEN = [0.02, 0.3], [-0.3, -0.02], [-0.1, 0.4]


@pytest.mark.parametrize(("result", "both_ends", "settled", "expected"), [
    pytest.param("better", (None, OPEN), (False, SURE), "not_confirmed_yet", id="only-the-open-answers-make-it-vague"),
    pytest.param("better", (False, OPEN), (False, SURE), "not_confirmed_yet", id="the-same-with-one-leader"),
    pytest.param("better", (False, OPEN), (False, OPEN), "in_doubt", id="chance-on-the-settled-tasks-too"),
    pytest.param("better", (None, OPEN), (True, OTHER), "in_doubt", id="another-model-on-the-settled-tasks"),
    pytest.param("better", (True, OTHER), (False, SURE), "in_doubt", id="another-model-at-both-ends"),
    pytest.param("better", (False, SURE), (False, SURE), None, id="holds-at-both-ends"),
    pytest.param("tied", (False, SURE), (False, OPEN), "in_doubt", id="a-lead-at-both-ends"),
    pytest.param("tied", (None, OPEN), (False, OPEN), None, id="vague-and-no-lead"),
])
def test_open_answers_are_no_doubt_about_the_verdict(result, both_ends, settled, expected):
    def row(changed, interval):
        return {"order_changed": changed, "interval": interval, "judge_difference": 0.01, "corrected_difference": 0.05}

    pair = {"a": "run_a1", "b": "run_b1", **row(*both_ends), "without_open_tasks": row(*settled)}
    verdict = {"gap": 0.1, "pairs": [{"a": "run_a1", "b": "run_b1", "result": result, "only_a": 2, "only_b": 9}]}
    found = _doubt({"tasks_marked": 50, "pairs": [pair]}, verdict)
    assert found == {name: name == expected for name in ("in_doubt", "not_confirmed_yet")}


# Each pair in order: "a>b" is better, "a=b" tied and "a?b" open. Then what people's marks say about it.
@pytest.mark.parametrize(("pairs", "expected"), [
    pytest.param({"c>a": "holds", "c>b": "holds", "a>b": "chance"}, None, id="the-two-behind-the-winner"),
    pytest.param({"c>a": "holds", "c>b": "holds", "a>b": "turned"}, None, id="the-two-behind-it-change-places"),
    pytest.param({"c>a": "holds", "c>b": "holds", "a=b": "a ahead"}, None, id="a-tie-behind-the-winner"),
    pytest.param({"c>a": "holds", "c>b": "holds", "a?b": "b ahead"}, None, id="an-open-pair-behind-the-winner"),
    pytest.param({"c>a": "chance", "c>b": "holds", "a>b": "holds"}, "in_doubt", id="the-winner-and-the-second"),
    pytest.param({"c>a": "holds", "c>b": "turned", "a>b": "holds"}, "in_doubt", id="the-winner-and-the-last"),
    pytest.param({"c>a": "open", "c>b": "holds", "a>b": "chance"}, "not_confirmed_yet", id="the-winner-and-open-answers"),
    pytest.param({"c>a": "holds", "a>b": "chance", "b?c": "none"}, "in_doubt", id="only-the-second-beats-the-last"),
    pytest.param({"c>a": "holds", "a>b": "holds", "b?c": "c ahead"}, None, id="the-winner-further-ahead"),
    pytest.param({"c>a": "holds", "a>b": "holds", "b?c": "b ahead"}, "in_doubt", id="the-last-ahead-of-the-winner"),
    pytest.param({"a=b": "none", "a>c": "holds", "b>c": "chance"}, None, id="out-because-of-one-of-the-tied"),
    pytest.param({"a=b": "none", "a>c": "chance", "b>c": "turned"}, "in_doubt", id="nothing-keeps-it-out"),
    pytest.param({"a=b": "a ahead", "a>c": "holds", "b>c": "holds"}, "in_doubt", id="the-tie-itself"),
    pytest.param({"a?b": "b ahead", "a>c": "holds", "b>c": "holds"}, "in_doubt", id="the-open-pair-itself"),
    pytest.param({"d>a": "holds", "d>b": "holds", "d>c": "holds", "a>b": "chance", "a>c": "turned", "b=c": "c ahead"},
                 None, id="four-and-only-those-behind"),
    pytest.param({"d>a": "holds", "d>b": "chance", "d>c": "holds", "a>b": "holds", "a>c": "holds", "b>c": "holds"},
                 "in_doubt", id="four-and-the-winner"),
    pytest.param({"a=b": "none", "a>c": "holds", "b>c": "holds", "a>d": "turned", "b>d": "chance", "c>d": "holds"},
                 None, id="four-and-another-one-keeps-it-out"),
    pytest.param({"a=b": "none", "a>c": "holds", "b>c": "holds", "a>d": "turned", "b>d": "chance", "c?d": "none"},
                 "in_doubt", id="four-and-nothing-keeps-it-out"),
])
def test_only_a_pair_that_the_result_rests_on_puts_it_in_doubt(pairs, expected):
    def turn(interval):
        return [-interval[1], -interval[0]]

    verdict, rows = [], []
    for words, says in pairs.items():
        first, sign, second = words
        a, b = sorted((first, second))
        # Everything is b minus a, so a lead of the first model by name is below zero.
        leads, other = (SURE, OTHER) if first == b else (OTHER, SURE)
        far = {"a": [-0.5, -0.3], "b": [0.3, 0.5]}["b" if says[0] == b else "a"]
        interval = {"holds": leads, "chance": OPEN, "open": OPEN, "turned": other, "none": OPEN}.get(says, far)
        settled = {"interval": leads if says == "open" else OPEN, "order_changed": False}
        verdict.append({"a": a, "b": b, "result": {">": "better", "=": "tied", "?": "not_settled"}[sign],
                        "only_a": 9 if first == a else 2, "only_b": 9 if first == b else 2})
        rows.append({"a": a, "b": b, "order_changed": says == "turned", "interval": interval, "without_open_tasks": settled,
                     "judge_difference": 0.02, "corrected_difference": sum(interval) / 2 if says.endswith("ahead") else 0.02})
    for order in (1, -1):  # whatever pair comes first
        found = _doubt({"tasks_marked": 50, "pairs": rows}, {"gap": 0.1, "pairs": verdict[::order]})
        assert found == {name: name == expected for name in ("in_doubt", "not_confirmed_yet")}


@pytest.mark.parametrize(("doubted", "recommended"), [
    pytest.param(("run_a1", "run_b1"), "run_c1", id="the-two-behind"),
    pytest.param(("run_a1", "run_c1"), None, id="the-winner-and-another"),
])
def test_the_winner_of_three_models_stays_recommended_if_only_the_others_are_in_doubt(
    doubted, recommended, tmp_path, monkeypatch
):
    monkeypatch.setitem(METRIC_REGISTRY, "checklist_solved", ex.SolvedStandIn)
    monkeypatch.setitem(METRIC_REGISTRY, "checklist", ex.MarksStandIn)
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 60)
    failed = {"run_a1": set(range(20)), "run_b1": set(range(40)), "run_c1": {59}}
    runs = [
        ex.store_run(manager, tasks, run, ex.Invented(f"model-{run[4]}", ex.replies(60, fails)))
        for run, fails in failed.items()
    ]

    def doubt(data):
        for row in data["corrected_rates"]["pairs"]:
            leads = [0.1, 0.4] if row["judge_difference"] > 0 else [-0.4, -0.1]
            row.update(order_changed=False, interval=[-0.2, 0.2] if (row["a"], row["b"]) == doubted else leads)

    review = _changed(ex.reviewed(manager, runs, tmp_path / "review"), tmp_path, doubt)
    payload = report(manager, runs, review=review)
    assert [p["result"] for p in payload["pairs"]] == ["better"] * 3
    assert payload["review"]["in_doubt"] is (recommended is None)
    assert payload["recommended"] == recommended and payload["sentences"][0].startswith("model-c solved more")
    assert (IN_DOUBT in render_verdict(payload, "markdown")) is (recommended is None)


def test_below_20_marked_tasks_nothing_is_said_about_how_sure_it_is(sixty, tmp_path):
    def few_marks(data):
        data["corrected_rates"]["tasks_marked"] = 8
        data["corrected_rates"]["pairs"][0].update(order_changed=True, interval=[-0.4, 0.1])

    payload = report(*sixty[:2], review=_changed(sixty[2], tmp_path, few_marks))
    page = render_verdict(payload, "markdown")
    assert payload["review"]["in_doubt"] is False and IN_DOUBT not in page
    assert "| model-b | 80% | 74% | too few marked tasks |" in judge_section(page)


def judge_section(page: str) -> str:
    return page.partition("## How the judge was checked")[2].partition("\n## ")[0]


def test_the_judge_section_is_short_and_the_details_hold_the_rest(sixty):
    page = render_verdict(report(*sixty[:2], review=sixty[2]), "markdown")
    short, details = judge_section(page), page.partition("## Details for checking")[2]
    assert "same mark as a person" in short and "Two people gave the same mark" in short
    assert len([line for line in short.splitlines() if line and not line.startswith("|")]) == 2
    for text in ("For model-b, the judge said yes", "Corrected rate = ", "so its interval may be too narrow"):
        assert text not in short and text in details
    assert "(few_" not in page


def test_warnings_that_limit_the_trust_stay_in_the_judge_section(sixty, tmp_path):
    warning = {"code": "few_marked_tasks", "message": "Only 8 task(s) with people's results."}
    path = _changed(sixty[2], tmp_path, lambda d: d["warnings"].append(warning))
    assert "- Only 8 task(s) with people's results." in judge_section(render_verdict(report(*sixty[:2], review=path), "markdown"))


def test_a_model_that_solves_nearly_everything_has_its_warning_beside_the_rates(tmp_path):
    """The warning is about the interval in the short table, so it stands there and not in the details."""
    manager, runs = ex.pair_of_runs(tmp_path, 60, 13, 0, 46)
    page = render_verdict(report(manager, runs, review=ex.reviewed(manager, runs, tmp_path / "review")), "markdown")
    line = "- By people's marks, fewer than 5 marked tasks were not solved for model-b."
    assert line in judge_section(page) and page.count(line) == 1


def test_the_web_page_shows_the_details_closed(few):
    page = render_verdict(report(*few), "html")
    before, _, details = page.partition("<details>")
    assert details.index("Details for checking</summary>") < details.index("<h3>The tests</h3>")
    assert "SHA-256" not in before and "SHA-256" in details


def test_a_review_that_started_from_other_results(sixty, tmp_path):
    path = _changed(sixty[2], tmp_path, lambda d: d["corrected_rates"]["models"][1].update(judge_rate=0.5))
    assert "review_from_other_results" in codes(report(*sixty[:2], review=path))


def test_a_review_with_the_judge_check_alone(sixty, tmp_path):
    path = _changed(sixty[2], tmp_path, lambda d: d["judge_check"])
    page = render_verdict(report(*sixty[:2], review=path), "markdown")
    assert "The judge gave the same mark as a person" in page
    assert "This review report holds no corrected rates." in page


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: {"analysis": "verdict"}, "isn't a review report"),
        (lambda d: [1], "isn't a review report"),
        (lambda d: d["corrected_rates"]["models"][0].update(arm_id="run_z9"), "about other runs"),
        (lambda d: d["corrected_rates"].update(sentences=None), "damaged review report"),
        (lambda d: d["corrected_rates"]["models"][0].update(interval="x"), "damaged review report"),
        (lambda d: d["corrected_rates"].update(pairs=[]), "damaged review report"),
        (lambda d: d["corrected_rates"]["pairs"][0].pop("order_changed") and None, "damaged review report"),
        (lambda d: d["corrected_rates"]["pairs"][0].update(interval=[-0.1, 0.3], without_open_tasks={}),
         "damaged review report"),
        (lambda d: d["corrected_rates"].pop("unavailable_reason"), "damaged review report"),
        (lambda d: d.update(warnings=[1]), "damaged review report"),
    ],
)
def test_wrong_review_files_are_refused(sixty, tmp_path, change, message):
    with pytest.raises(ConfigurationError, match=message):
        report(*sixty[:2], review=_changed(sixty[2], tmp_path, change))


def test_a_review_that_is_not_json(sixty, tmp_path):
    (tmp_path / "x.json").write_text("{", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="isn't a JSON file"):
        report(*sixty[:2], review=tmp_path / "x.json")


# --- hostile text -----------------------------------------------------------------------------


def test_names_and_questions_are_only_ever_text(tmp_path):
    name = 'x|<img src=x onerror=alert(1)>[go](https://evil.example)`*'
    question = "# {n} | <script>alert(1)</script> password=hunter2secret ![p](https://evil.example/p.png)"
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 20, questions=[question])
    runs = [
        ex.store_run(manager, tasks, "run_a1", ex.Invented(name, ex.replies(20, {1, 2}))),
        ex.store_run(manager, tasks, "run_b1", ex.Invented("=cmd", ex.replies(20, {3}))),
    ]
    payload = report(manager, runs)
    page = render_verdict(payload, "html")
    assert "<img" not in page and "<script" not in page and "&lt;script&gt;" in page
    assert "script" not in page.partition("<main>")[0].replace("Content-Security-Policy", "")
    text = render_verdict(payload, "markdown")
    assert not re.search(r"(?<!\\)<(img|script)", text)
    assert not re.search(r"(?<!\\)\[(go|p)(?<!\\)\]", text)
    header = next(line for line in text.splitlines() if line.startswith("| Task"))
    for line in text.partition(header)[2].partition("\n\n")[0].splitlines()[2:]:
        assert len(re.findall(r"(?<!\\)\|", line)) == len(re.findall(r"(?<!\\)\|", header))
    for fmt_name in FORMATS:
        assert "hunter2secret" not in render_verdict(payload, fmt_name)


def test_unknown_format(few):
    with pytest.raises(ConfigurationError, match="Unsupported format 'csv'"):
        render_verdict(report(*few), "csv")


# --- the command ------------------------------------------------------------------------------


def run_cli(manager, runs, *options) -> int:
    return main(["verdict", "--runs", *runs, "--experiments-dir", str(manager.root), "--resamples", "200", *options])


@pytest.mark.parametrize("suffix", ["md", "json", "html"])
def test_command_writes_the_format_of_the_file_name(few, tmp_path, capsys, suffix):
    out = tmp_path / "reports" / f"verdict.{suffix}"
    assert run_cli(*few, "--gap", "0.1", "--output", str(out)) == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith({"md": "# Model verdict", "json": "{", "html": "<!doctype html>"}[suffix])
    said = capsys.readouterr().out
    assert "verdict." + suffix in said and "Not settled yet. model-b solved 3 more" in said


def test_command_prints_to_the_screen(few, capsys):
    assert run_cli(*few, "--gap", "0.1") == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("# Model verdict") and captured.err == ""


def test_no_format_shows_the_folders_of_whoever_made_it(tmp_path, monkeypatch):
    """The folder can hold the name of a person, and a report is made to be passed on."""
    home = tmp_path / "home" / "jane-doe"
    home.mkdir(parents=True)
    monkeypatch.chdir(home)
    manager, runs = ex.better(home)
    review = ex.reviewed(manager, runs, home / "review")
    for suffix in ("md", "json", "html"):
        for source in ([], ["--review", str(review)]):
            assert run_cli(manager, runs, "--gap", "0.1", "--output", f"verdict.{suffix}", *source) == 0
            text = (home / f"verdict.{suffix}").read_text(encoding="utf-8")
            assert "jane-doe" not in text and str(tmp_path) not in text
    assert "run_a1/evaluation.json" in text and "report.json" in text


def test_command_replaces_only_its_own_page(few, tmp_path, capsys):
    mine, page = tmp_path / "my.txt", tmp_path / "verdict.html"
    mine.write_text("my notes", encoding="utf-8")
    assert run_cli(*few, "--gap", "0.1", "--output", str(mine)) == 2
    assert "add --overwrite" in capsys.readouterr().err
    assert mine.read_text(encoding="utf-8") == "my notes"
    assert run_cli(*few, "--gap", "0.1", "--output", str(mine), "--overwrite") == 0
    for _ in range(2):
        assert run_cli(*few, "--gap", "0.1", "--output", str(page)) == 0


def test_command_never_replaces_the_review_that_it_reads(few, tmp_path, capsys):
    review = tmp_path / "report.json"
    review.write_text("{}", encoding="utf-8")
    assert run_cli(*few, "--gap", "0.1", "--review", str(review), "--output", str(review), "--overwrite") == 2
    assert "never replaced" in capsys.readouterr().err and review.read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize(("both", "which"), [(True, "these answers"), (False, "the answers of model-b")])
def test_answers_that_nobody_marked_get_the_right_advice(few, tmp_path, monkeypatch, capsys, both, which):
    for run in ("run_a1", "run_b1") if both else ("run_b1",):
        path = few[0].root / run / "evaluation.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(aggregate_results={}, metrics_used=[])
        for item in data["individual_results"]:
            item["metrics"] = {}
        path.write_text(json.dumps(data), encoding="utf-8")
    assert run_cli(*few, "--gap", "0.1") == 1
    err = capsys.readouterr().err
    assert f"Nobody has marked {which} yet" in err and "accuracy" not in err
    folder = tmp_path / "my runs"  # a folder that a terminal needs in quotes
    few[0].root.rename(folder)
    words = ["review", "create", "--runs", "run_a1", "run_b1", "--output", "review", "--experiments-dir", str(folder)]
    assert run_cli(ExperimentManager(folder), few[1], "--gap", "0.1") == 1
    assert command_line(["openbench", *words]) in capsys.readouterr().err
    monkeypatch.chdir(tmp_path)
    assert main(words) == 0
    # The usual folder of the runs needs no option.
    folder.rename(tmp_path / "experiments")
    assert main(["verdict", "--runs", "run_a1", "run_b1", "--gap", "0.1"]) == 1
    assert "--experiments-dir" not in capsys.readouterr().err


def test_no_gap_is_explained_in_one_line(few, capsys):
    assert run_cli(*few) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count("\n") == 1
    assert "smallest difference in solved tasks that would matter to you" in captured.err


@pytest.mark.parametrize("gap", ["10", "0", "1", "-0.1", "nan", "ten"])
def test_a_gap_out_of_range(few, capsys, gap):
    with pytest.raises(SystemExit) as stop:
        run_cli(*few, f"--gap={gap}")
    assert stop.value.code == 2
    assert "write 10 percentage points as 0.1" in capsys.readouterr().err


@pytest.mark.parametrize(("runs", "message"), [(["run_a1"], "at least two"), (["run_a1", "run_a1"], "same run twice")])
def test_wrong_number_of_runs(few, capsys, runs, message):
    assert run_cli(few[0], runs, "--gap", "0.1") == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("run", ["run_missing", "grp_" + "0" * 12])
def test_a_run_that_does_not_exist(few, capsys, run):
    assert run_cli(few[0], ["run_a1", run], "--gap", "0.1") == 1
    err = capsys.readouterr().err
    assert run in err and '"' not in err and "Unexpected" not in err


def test_a_metric_that_is_not_there_names_one_that_is(few, capsys):
    assert run_cli(*few, "--gap", "0.1", "--metric", "exact_match") == 1
    assert "Use checklist_solved, which these runs have." in capsys.readouterr().err


def test_a_missing_review_file(few, capsys):
    assert run_cli(*few, "--gap", "0.1", "--review", "no-such-file.json") == 1
    assert "no-such-file.json" in capsys.readouterr().err


def test_runs_on_different_content_are_refused(tmp_path):
    manager, runs = ex.not_settled(tmp_path)
    other = ex.write_tasks(tmp_path / "other.jsonl", 20, questions=["Something else?"])
    ex.store_run(manager, other, "run_c1", ex.Invented("model-c", ex.replies(20, set())))
    with pytest.raises(IncompatibleComparisonError, match="can't be compared fairly"):
        report(manager, ["run_a1", "run_c1"])


def test_reading_changes_nothing(few):
    manager, runs = few
    before = {p: p.read_bytes() for p in Path(manager.root).rglob("*") if p.is_file()}
    report(manager, runs)
    assert before == {p: p.read_bytes() for p in Path(manager.root).rglob("*") if p.is_file()}
