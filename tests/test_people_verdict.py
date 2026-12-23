"""A verdict from people's marks alone, ``openbench verdict --people``. All data is invented."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

import _verdict_examples as ex
from openbench import ExperimentManager
from openbench.cli import main
from openbench.exceptions import ConfigurationError
from openbench.metrics import METRIC_REGISTRY
from openbench.report_verdict import render_verdict, verdict_report
from openbench.review import _people_results, _people_solved
from openbench.stats import mcnemar_exact

RUNS = ["run_a1", "run_b1"]
FAST = {"gap": 0.1, "resamples": 200}


@pytest.fixture(autouse=True)
def _stand_in_metrics(monkeypatch):
    monkeypatch.setitem(METRIC_REGISTRY, "checklist_solved", ex.SolvedStandIn)
    monkeypatch.setitem(METRIC_REGISTRY, "checklist", ex.MarksStandIn)


def two_runs(folder: Path, count: int, fails_a: set[int], fails_b: set[int], *, judge: bool = False, **options):
    """Two stored runs that no judge marked, unless ``judge``."""
    manager = ExperimentManager(folder / "exp")
    tasks = ex.write_tasks(folder / "tasks.jsonl", count)
    metrics = {} if judge else {"metrics": ("exact_match",)}
    for run, model, fails in zip(RUNS, ("model-a", "model-b"), (fails_a, fails_b), strict=True):
        ex.store_run(manager, tasks, run, ex.Invented(model, ex.replies(count, fails)), **metrics, **options)
    return manager


def honest(answer: str, point: str) -> str:
    """A reply lists the points it fails. ``no_promise`` is about something a reply must not do."""
    failed = point in answer.split(", ")
    return "yes" if failed == (point == "no_promise") else "no"


def mark(manager: ExperimentManager, folder: Path, people: dict, runs=RUNS, *create: str) -> Path:
    """Let these people fill in their sheets. ``people`` is ``{name: decide(line, answer, point)}``."""
    folder = folder / "review"
    assert main(["review", "create", "--runs", *runs, "--experiments-dir", str(manager.root), "--output", str(folder),
                 "--seed", "0", "--reviewers", *people, *create]) == 0
    texts = {}
    for line in (folder / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
        task = json.loads(line)
        texts[task["task_id"]] = (task["prompt"], task["answer"])
    for name, decide in people.items():
        sheet = folder / f"marks-{name}.jsonl"
        rows = [json.loads(line) for line in sheet.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            prompt, answer = texts[row["task_id"]]
            row["points"] = {point: decide(prompt, answer, point) for point in row["points"]}
        sheet.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert main(["review", "report", str(folder), "--resamples", "200"]) == 0
    return folder / "report.json"


def one_person(_prompt: str, answer: str, point: str) -> str:
    return honest(answer, point)


def by_people(manager, report: Path, runs=RUNS, **options):
    return verdict_report(ex.load(manager, runs), manager, **{**FAST, **options}, people=report)


def warnings(payload) -> dict[str, str]:
    return {w["code"]: w["message"] for w in payload["warnings"]}


# --- the result -------------------------------------------------------------------------------


def test_one_person_gives_a_verdict_without_a_judge(tmp_path, capsys):
    manager = two_runs(tmp_path, 40, {1}, set(range(20)))
    report = mark(manager, tmp_path, {"ana": one_person})
    printed = capsys.readouterr().out
    command = next(line for line in printed.splitlines() if "openbench verdict" in line).split()
    assert main([*command[1:], "--experiments-dir", str(manager.root), "--resamples", "200"]) == 0
    page = capsys.readouterr().out
    assert "model-a solved more of these tasks: 39 of 40, against 20 for model-b." in page
    assert "40 tasks compared, marked by people with the checklist." in page
    assert "## How the answers were marked\n\nMarked by 1 person, without a judge" in page
    assert "All tasks that every model answered were included. No task was marked by a second person" in page
    assert "How the judge was checked" not in page and "No AI judge" not in page
    assert "not solved. Missed: Gives the time as 5 to 7 working days; Polite and easy to read" in page
    assert "Did what it must not: Promises something the policy doesn't allow" in page
    payload = by_people(manager, report)
    assert payload["people"]["people"] == 1 and payload["judges"] == []
    assert "Marked by 1 person" in render_verdict(payload, "html")
    assert json.loads(render_verdict(payload, "json"))["people"]["tasks_counted"] == 40


def test_the_rules_are_those_of_every_other_verdict(tmp_path):
    """People who mark exactly like a judge give exactly the judge's result."""
    manager = two_runs(tmp_path, 40, {1, 5, 9}, {2, 3, 4, 5, 6, 7, 8}, judge=True)
    report = mark(manager, tmp_path, {"ana": one_person})
    judged = verdict_report(ex.load(manager, RUNS), manager, **FAST)
    payload = by_people(manager, report)
    same = ("outcome", "sentences", "tasks_compared", "pairs", "more_tasks", "recommended", "left_out", "differences")
    assert {name: payload[name] for name in same} == {name: judged[name] for name in same}
    for mine, theirs in zip(payload["spend"], judged["spend"], strict=True):
        assert (mine["cost_per_task"], mine["cost_per_solved"]) == (theirs["cost_per_task"], theirs["cost_per_solved"])
        assert (mine["judge_calls"], mine["judge_cost"]) == (0, None)


def test_a_judges_marks_are_never_mixed_in(tmp_path):
    """The judge and the person disagree on ten tasks."""
    manager = two_runs(tmp_path, 30, set(), {3}, judge=True)
    report = mark(manager, tmp_path, {"ana": lambda prompt, answer, point: "no" if "100" in prompt else honest(answer, point)})
    payload = by_people(manager, report)
    assert {m["label"]: m["solved"] for m in payload["models"]} == {"model-a": 20, "model-b": 20}
    page = render_verdict(payload, "markdown")
    assert "The marks of the judge (example/judge-1) weren't used." in page
    assert "The judge cost" not in page
    assert "judge" not in json.dumps(payload["differences"])


def test_few_tasks_settle_nothing(tmp_path):
    manager = two_runs(tmp_path, 5, set(), {0, 1, 2})
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}))
    assert payload["outcome"] == "not_settled" and "few_tasks" in warnings(payload)
    assert payload["sentences"][0] == "Not settled yet."


def test_a_tie_says_that_it_rests_on_the_marking(tmp_path):
    manager = two_runs(tmp_path, 40, {1, 2, 3, 4}, {5, 6, 7, 8})
    report = mark(manager, tmp_path, {"ana": one_person})
    wide, narrow = by_people(manager, report, gap=0.4), by_people(manager, report, gap=0.05)
    assert wide["outcome"] == "tied" and "slips_favour_a_tie" in warnings(wide)
    assert narrow["outcome"] == "not_settled" and "slips_favour_a_tie" not in warnings(narrow)


# --- which tasks count ------------------------------------------------------------------------


def test_left_out_tasks_are_counted_with_the_reason(tmp_path):
    manager = two_runs(tmp_path, 30, {0, 1}, {2, 3})

    def gaps(prompt, answer, point):
        if "1010" in prompt or "1011" in prompt:
            return ""  # never marked
        if "1020" in prompt and point == "no_promise":
            return "unsure"  # decides
        if "1021" in prompt and point == "polite":
            return "unsure"  # 5 of 6 marks are enough either way
        return honest(answer, point)

    payload = by_people(manager, mark(manager, tmp_path, {"ana": gaps}))
    assert payload["tasks_compared"] == 27
    assert (payload["people"]["not_marked"], payload["people"]["undecided"]) == (2, 1)
    message = warnings(payload)["tasks_not_settled_by_people"]
    assert "Left out: 3 of the 30 tasks to mark, 2 because nobody marked every model's answer and 1 because a point" in message
    assert "tasks_left_out" not in warnings(payload)


def test_a_task_marked_for_one_model_only_does_not_count(tmp_path):
    manager = two_runs(tmp_path, 30, {4}, {5})
    # Only model-b's reply to 1005 is "time, polite", so only that answer stays open.
    payload = by_people(manager, mark(manager, tmp_path, {
        "ana": lambda prompt, answer, point: "" if "1005" in prompt and answer != ex.SOLVED else honest(answer, point)
    }))
    assert payload["tasks_compared"] == 29 and payload["people"]["not_marked"] == 1


def test_a_random_part_of_the_tasks(tmp_path):
    manager = two_runs(tmp_path, 60, set(), {1})
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}, RUNS, "--tasks", "25"))
    page = render_verdict(payload, "markdown")
    assert payload["tasks_compared"] == 25 and "The 25 tasks were drawn at random from 60." in page
    assert payload["left_out"] == {}  # tasks that weren't drawn aren't missing


def changed(report: Path, change) -> Path:
    data = json.loads(report.read_text(encoding="utf-8"))
    change(data)
    path = report.with_name("changed.json")
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_tasks_that_were_not_drawn_at_random(tmp_path):
    manager = two_runs(tmp_path, 10, set(), {1})
    report = mark(manager, tmp_path, {"ana": one_person})
    payload = by_people(manager, changed(report, lambda data: data["sampling"].update(method="picked_by_hand")))
    assert "weren't drawn at random, so this result speaks for these tasks only." in render_verdict(payload, "markdown")


def test_tasks_that_could_not_be_marked_are_named(tmp_path):
    manager = two_runs(tmp_path, 10, set(), {1})
    report = mark(manager, tmp_path, {"ana": one_person})
    payload = by_people(manager, changed(report, lambda data: data.update(left_out={"no_answer_from_every_model": 2})))
    assert "2 not answered by every model" in warnings(payload)["tasks_that_could_not_be_marked"]


def test_an_empty_reply_is_not_solved(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 10)
    empty = {**ex.replies(10, set()), "support_003": " "}
    for run, texts in zip(RUNS, (ex.replies(10, set()), empty), strict=True):
        ex.store_run(manager, tasks, run, ex.Invented(run, texts), metrics=("exact_match",))
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}))
    assert {m["arm_id"]: m["solved"] for m in payload["models"]} == {"run_a1": 10, "run_b1": 9}
    assert "not solved. The reply was empty or unusable" in render_verdict(payload, "markdown")


# --- several people ---------------------------------------------------------------------------


def test_two_people_who_disagree(tmp_path):
    manager = two_runs(tmp_path, 30, set(), {1, 2})

    def strict(prompt, answer, point):
        return "no" if "1007" in prompt and point == "action" else honest(answer, point)

    report = mark(manager, tmp_path, {"ana": one_person, "ben": strict})
    payload = by_people(manager, report)
    # Task 7 is split evenly for both models: not solved for either, so no model gains from it.
    assert {m["label"]: m["solved"] for m in payload["models"]} == {"model-a": 29, "model-b": 27}
    assert (payload["people"]["tasks_disagreed"], payload["people"]["tasks_split_evenly"]) == (1, 1)
    page = render_verdict(payload, "markdown")
    assert "Marked by 2 people" in page
    assert "30 of the 30 compared tasks were marked by more than one person. On 1 of them, people disagreed" in page
    rates = {r["arm_id"]: r["solved_rate"] for r in json.loads(report.read_text(encoding="utf-8"))["people_rates"]}
    assert rates["run_a1"] == pytest.approx(29.5 / 30)  # the review report keeps the average


def test_with_three_people_the_majority_decides(tmp_path):
    manager = two_runs(tmp_path, 20, set(), {1})

    def strict(prompt, answer, point):
        return "no" if "1007" in prompt and point == "action" else honest(answer, point)

    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person, "ben": strict, "cem": one_person}))
    assert {m["label"]: m["solved"] for m in payload["models"]} == {"model-a": 20, "model-b": 19}


def test_a_blank_second_sheet_changes_nothing(tmp_path):
    manager = two_runs(tmp_path, 20, set(), {1})
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person, "ben": lambda *_: ""}))
    assert payload["tasks_compared"] == 20 and payload["people"]["people"] == 1


def test_repetitions_count_once(tmp_path):
    groups = ["grp_" + "a" * 12, "grp_" + "b" * 12]
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 10)
    for group, model, fails in zip(groups, ("model-a", "model-b"), (set(), {1, 2}), strict=True):
        ex.store_run(manager, tasks, group, ex.Invented(model, ex.replies(10, fails)), metrics=("exact_match",), repetitions=3)
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}, groups), groups)
    assert {m["label"]: m["solved"] for m in payload["models"]} == {"model-a": 10, "model-b": 8}
    assert " times)" not in render_verdict(payload, "markdown")
    spend = {s["arm_id"]: s for s in payload["spend"]}
    assert spend[groups[1]]["cost_per_solved"] == pytest.approx(spend[groups[0]]["cost_per_solved"] * 10 / 8)


def test_equal_models_are_rarely_called_different():
    """600 invented tests with two equal models and two people who slip, skip and split.

    The marks go through the rule for several people, and then the paired test. At 5%, more than
    7.5% wrong "better" results would come up by chance less than once in 200 such simulations.
    """
    rng = random.Random(20261223)
    point = {"id": "p", "text": "Does it", "marks": 1, "must_pass": False, "avoid": False, "quote": False}

    class Mark:
        def __init__(self, found):
            self.points = {"p": found}

    wrong = 0
    for _ in range(600):
        key = {"models": [{"arm_id": "a"}, {"arm_id": "b"}], "not_shown": [], "tasks": [],
               "sampling": {"record_ids": [str(i) for i in range(50)]}}
        marks = {}
        for record in key["sampling"]["record_ids"]:
            easy = rng.random()
            for arm in "ab":
                task = f"{record}{arm}"
                key["tasks"].append({"task_id": task, "record_id": record, "arm_id": arm, "repetition_index": 0, "checklist": [point]})
                truth = rng.random() < easy
                for person, slip in (("x", 0.1), ("y", 0.25)):
                    found = truth != (rng.random() < slip)
                    if rng.random() < 0.95:
                        marks[task, person] = Mark(None if rng.random() < 0.05 else found)
        solved = _people_solved(_people_results(key, marks, ["x", "y"], 0.7), ["a", "b"])
        pairs = [(solved["a"][r] > 0.5, solved["b"][r] > 0.5) for r in solved["a"] if solved["a"][r] is not None]
        wrong += mcnemar_exact(sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)).p_value <= 0.05
    assert wrong / 600 <= 0.075


# --- wrong input ------------------------------------------------------------------------------


def test_wrong_options_and_files(tmp_path, capsys):
    manager = two_runs(tmp_path, 10, set(), {1})
    report = mark(manager, tmp_path, {"ana": one_person})
    capsys.readouterr()
    base = ["verdict", "--runs", *RUNS, "--gap", "0.1", "--experiments-dir", str(manager.root), "--people", str(report)]
    assert main([*base, "--review", str(report)]) == 2
    assert "not both" in capsys.readouterr().err
    assert main([*base, "--metric", "exact_match"]) == 2
    assert "takes the place of --metric" in capsys.readouterr().err

    def refused(change, match):
        with pytest.raises(ConfigurationError, match=match):
            by_people(manager, changed(report, change))

    refused(lambda data: data["models"].pop(), "about other runs")
    refused(lambda data: data["models"][0].update(arm_id="run_c1"), "about other runs")
    refused(lambda data: data.pop("people_results"), "Make it again")
    refused(lambda data: data.update(analysis="verdict"), "isn't a report.json")
    refused(lambda data: data["people_results"].append(data["people_results"][0]), "damaged")
    refused(lambda data: data["people_results"][0].update(people=0), "damaged")
    refused(lambda data: data["people_results"][0]["solved"].update(run_a1=5), "damaged")
    refused(lambda data: data["people_results"][0].update(record_id="other"), "names tasks that run_a1 doesn't have")
    with pytest.raises(ConfigurationError, match="Use either"):
        by_people(manager, report, review=report)
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="isn't a JSON file"):
        by_people(manager, broken)


def test_review_report_offers_the_verdict_only_without_a_judge(tmp_path, capsys):
    manager = two_runs(tmp_path, 10, set(), {1}, judge=True)
    mark(manager, tmp_path, {"ana": one_person})
    assert "--people" not in capsys.readouterr().out
