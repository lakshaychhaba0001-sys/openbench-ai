"""A verdict from people's marks alone, ``openbench verdict --people``. All data is invented."""

from __future__ import annotations

import json
import random
from collections import Counter
from itertools import product
from pathlib import Path

import pytest

import _verdict_examples as ex
from openbench import ExperimentManager
from openbench.cli import main
from openbench.exceptions import ConfigurationError
from openbench.metrics import METRIC_REGISTRY
from openbench.people_verdict import (
    METRIC,
    _chance_of_uneven,
    _result,
    _uneven,
    leans_to,
    not_asked,
    settled_against,
)
from openbench.report_verdict import render_verdict, result_in_short, verdict_report
from openbench.review import _people_results
from openbench.stats import mcnemar_exact
from openbench.verdict import LEFT_OPEN, SPLIT
from openbench.verdict import decide as verdict_on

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
    assert "If you chose those tasks yourself, the result speaks for them only. No task was marked by a second" in page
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
    for row in judged["differences"]["shown"]:
        for result in row["results"].values():
            result.pop("quotes", None)  # only a judge says where it saw something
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
    # All three tasks were skipped or left unsure for both models, in the middle of a finished sheet.
    assert payload["people"]["open_answers"] == {"run_a1": 3, "run_b1": 3}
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
    assert payload["people"]["open_answers"] == {"run_a1": 0, "run_b1": 1}


def test_a_random_part_of_the_tasks(tmp_path):
    manager = two_runs(tmp_path, 60, set(), {1})
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}, RUNS, "--sample", "25"))
    page = render_verdict(payload, "markdown")
    assert payload["tasks_compared"] == 25 and "The 25 tasks were drawn at random from 60. No task was marked" in page
    assert "If you chose those tasks" not in page and "could be compared" not in page
    assert payload["left_out"] == {}  # tasks that weren't drawn aren't missing
    assert payload["missing"] is None and payload["people"]["tasks_left_open"] == 0


def changed(report: Path, change) -> Path:
    data = json.loads(report.read_text(encoding="utf-8"))
    change(data)
    path = report.with_name("changed.json")
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_drawn_part_that_was_only_partly_marked(tmp_path):
    """Chance drew the tasks, but not the ones that got marked."""
    manager = two_runs(tmp_path, 60, set(), {1})
    prompts = {f"{1000 + i}" for i in range(0, 60, 2)}
    report = mark(manager, tmp_path, {
        "ana": lambda prompt, answer, point: "" if any(p in prompt for p in prompts) else honest(answer, point)
    }, RUNS, "--sample", "25")
    payload = by_people(manager, report)
    count = payload["tasks_compared"]
    assert 0 < count < 25
    assert (f"The 25 tasks were drawn at random from 60. {count} of the 25 could be compared. Chance didn't decide which "
            "ones, so the result speaks for those only.") in render_verdict(payload, "markdown")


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


# --- answers that people left open ------------------------------------------------------------


def not_sure_about(wrong_answers):
    """A person who can't decide on these answers, and marks all others well."""
    def person(_prompt, answer, point):
        return "unsure" if answer in wrong_answers else honest(answer, point)
    return person


def skips(wrong_answers):
    def person(_prompt, answer, point):
        return "" if answer in wrong_answers else honest(answer, point)
    return person


def hidden_winner(folder: Path, person):
    """model-a gets 8 of 60 tasks wrong and model-b 20, and people settle none of these 20."""
    manager = two_runs(folder, 60, set(range(8)), set())
    tasks = folder / "tasks.jsonl"
    texts = {**ex.replies(60, set()), **{f"support_{i:03d}": "action, time" for i in range(30, 50)}}
    ex.store_run(manager, tasks, "run_c1", ex.Invented("model-b", texts), metrics=("exact_match",))
    return manager, mark(manager, folder, person, ["run_a1", "run_c1"], "--sample", "60")


@pytest.mark.parametrize("person", [not_sure_about({"action, time"}), skips({"action, time"})], ids=["unsure", "skipped"])
def test_open_answers_cant_make_the_weaker_model_win(tmp_path, capsys, person):
    runs = ["run_a1", "run_c1"]
    manager, report = hidden_winner(tmp_path, {"ana": person})
    printed = capsys.readouterr().out
    payload = by_people(manager, report, runs)
    # On the 40 tasks with a result for both, model-b solved all and model-a 32.
    assert {m["label"]: (m["solved"], m["tasks"]) for m in payload["models"]} == {"model-b": (40, 40), "model-a": (32, 40)}
    assert payload["outcome"] == "not_settled" and payload["recommended"] is None
    assert payload["missing"]["could_change_result"] and payload["missing"]["result_without_them"] == "better"
    assert payload["missing"]["by_model"] == {
        "run_c1": {"answers": 60, "no_mark": 0, "request_failed": 0, "left_open": 20, "split": 0, "not_marked": 0, "tasks_open": 20},
    }
    assert payload["sentences"][:3] == [
        "Not settled yet.",
        "People left model-b's answer open or unsure on 20 of 60 tasks, and that could change the result.",
        "What helps: have another person look at those answers.",
    ]
    answers = payload["people"]["open_answers_to_settle"]
    assert len(answers) == 40  # both models' answers, because a person counts only with all of a task's answers
    settle = f"To settle these tasks, let one more person mark just answer {answers[0]}, {answers[1]},"
    for style in ("markdown", "html"):
        page = render_verdict(payload, style)
        assert settle in page and "40 of 40 (100%), 20 more without a result" in page
    advice = printed[printed.index("People left an answer open or unsure on 20 task"):].splitlines()[:2]
    assert advice[1].endswith(f"--reviewer NAME --only {' '.join(map(str, answers))}") and "model-" not in "".join(advice)

    # Another person looks at just these answers, and the true winner shows.
    named = {row["record_id"] for row in payload["people"]["results"] if row["left_open"]}
    numbers = {1000 + int(record[-3:]) for record in named}

    def second(prompt, answer, point):
        return honest(answer, point) if any(f"rder {n}" in prompt for n in numbers) else ""

    (tmp_path / "review").rename(tmp_path / "first")
    settled = mark(manager, tmp_path, {"ana": person, "ben": second}, runs, "--sample", "60")
    payload = by_people(manager, settled, runs)
    assert payload["outcome"] == "better" and payload["recommended"] == "run_a1"
    assert payload["missing"] is None and payload["tasks_compared"] == 60


def test_marking_only_the_skipped_answers_does_not_settle_them(tmp_path):
    """The second person marks model-b's skipped answers and passes over model-a's to the same tasks."""
    skipped = {"action, time"}
    manager, report = hidden_winner(tmp_path, {
        "ana": skips(skipped), "ben": lambda _prompt, answer, point: honest(answer, point) if answer in skipped else "",
    })
    payload = by_people(manager, report, ["run_a1", "run_c1"])
    assert payload["outcome"] == "not_settled" and payload["recommended"] is None
    assert payload["people"]["open_answers"]["run_c1"] == 20
    assert "Mark all the answers listed, not only the empty ones." in render_verdict(payload, "markdown")


def test_open_answers_cant_make_a_tie(tmp_path):
    """Both models solve what was marked. model-b's 12 other answers are open."""
    manager = two_runs(tmp_path, 60, set(), set())
    report = mark(manager, tmp_path, {"ana": one_person}, RUNS, "--sample", "60")
    assert by_people(manager, report, gap=0.15)["outcome"] == "tied"
    payload = by_people(manager, left_open(report, {"run_b1": set(range(12))}), gap=0.15)
    assert payload["outcome"] == "not_settled" and payload["recommended"] is None
    assert payload["missing"]["result_without_them"] == "tied"


def left_open(report: Path, open_answers: dict[str, set[int]]) -> Path:
    """Leave these answers open, straight in a report of one person."""
    def change(data):
        for row in data["people_results"]:
            open_for = {arm for arm, tasks in open_answers.items() if int(row["record_id"][-3:]) in tasks}
            if open_for:
                row["left_open"] = {
                    arm: "open" if arm in open_for else "solved" if count else "not_solved"
                    for arm, count in row["solved"].items()
                }
                row.update(people=0, reason="undecided", solved=None, failed_points={}, points={})
    return changed(report, change)


def test_open_answers_come_before_more_tasks(tmp_path):
    """The marked tasks show no winner, but the open answers could. Then the page names no number of tasks."""
    manager = two_runs(tmp_path, 60, {1, 2, 3}, {4, 5, 6, 7, 8})
    report = mark(manager, tmp_path, {"ana": one_person}, RUNS, "--sample", "60")
    assert any("more tasks would be needed" in text for text in by_people(manager, report)["sentences"])
    payload = by_people(manager, left_open(report, {"run_b1": set(range(20, 40))}))
    assert payload["missing"]["result_without_them"] == "not_settled" and payload["missing"]["could_change_result"]
    assert payload["more_tasks"] is None
    assert not any("more tasks" in text for text in payload["sentences"])


def test_a_clear_result_stands_with_a_few_open_answers(tmp_path):
    manager = two_runs(tmp_path, 40, {1}, set(range(20)))
    report = mark(manager, tmp_path, {"ana": one_person})
    payload = by_people(manager, left_open(report, {"run_a1": {30}, "run_b1": {30, 31}}))
    assert payload["outcome"] == "better" and payload["recommended"] == "run_a1"
    note = "People left model-a's answer open or unsure on 1 of 40 tasks and model-b's on 2. That can't change the result."
    assert note in payload["sentences"]
    assert "To settle these tasks" not in render_verdict(payload, "markdown")


def test_a_known_answer_beside_an_open_one_is_used(tmp_path):
    """model-b failed 20 tasks, and model-a's answers to four of them are open. These can only help model-a."""
    manager = two_runs(tmp_path, 40, set(range(30, 34)), set(range(20)))
    report = mark(manager, tmp_path, {"ana": one_person})
    payload = by_people(manager, left_open(report, {"run_a1": {0, 1, 2, 3}}))
    pair = payload["pairs"][0]
    assert pair["open_tasks"] == 4 and (pair["only_a"], pair["only_b"]) == (16, 4)
    assert payload["outcome"] == "better" and payload["recommended"] == "run_a1"


def test_only_open_answers_leave_nothing_to_compare(tmp_path):
    manager = two_runs(tmp_path, 8, set(), set(range(8)))
    payload = by_people(manager, mark(manager, tmp_path, {"ana": lambda prompt, answer, point: (
        honest(answer, point) if answer == ex.SOLVED else "unsure")}))
    assert payload["outcome"] == "no_comparison"
    assert payload["sentences"] == [
        "These runs can't be compared: there is no task that every model has a result for.",
        "People left model-b's answer open or unsure on 8 of 8 tasks.",
        "What helps: have another person look at those answers.",
    ]
    assert "let one more person mark just answer 1, 2," in render_verdict(payload, "markdown")


def test_open_answers_of_repeated_runs_count_once(tmp_path):
    groups = ["grp_" + "a" * 12, "grp_" + "b" * 12]
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 10)
    for group, model, fails in zip(groups, ("model-a", "model-b"), (set(), {1, 2}), strict=True):
        ex.store_run(manager, tasks, group, ex.Invented(model, ex.replies(10, fails)), metrics=("exact_match",), repetitions=3)
    person = {"ana": lambda prompt, answer, point: honest(answer, point) if answer == ex.SOLVED else "unsure"}
    payload = by_people(manager, mark(manager, tmp_path, person, groups), groups)
    assert payload["missing"]["by_model"][groups[1]]["left_open"] == 2
    assert "People left model-b's answer open or unsure on 2 of 10 tasks." in payload["sentences"]


def test_splits_and_open_answers_stay_apart(tmp_path):
    manager = two_runs(tmp_path, 40, set(range(30, 40)), set(range(20, 40)))
    report = mark(manager, tmp_path, {"ana": one_person, "ben": one_person})
    report = left_open(split_report(report, {"run_a1": {0, 1, 2}}), {"run_b1": {10, 11}})
    payload = by_people(manager, report)
    assert payload["tasks_compared"] == 35 and payload["people"]["split_answers"] == {"run_a1": 3, "run_b1": 0}
    assert payload["missing"]["by_model"] == {
        "run_b1": {"answers": 37, "no_mark": 0, "request_failed": 0, "left_open": 2, "split": 0, "not_marked": 0, "tasks_open": 2},
    }


class Sheet:
    """Marks for ``_people_results``: two models, one point for each answer, in the order of the file."""

    def __init__(self, tasks: int):
        point = {"id": "p", "text": "Does it", "marks": 1, "must_pass": False, "avoid": False, "quote": False}
        records = [str(i) for i in range(tasks)]
        self.key = {
            "models": [{"arm_id": "a"}, {"arm_id": "b"}], "not_shown": [], "sampling": {"record_ids": records},
            "tasks": [{"task_id": record + arm, "record_id": record, "arm_id": arm, "repetition_index": 0, "checklist": [point]}
                      for record in records for arm in "ab"],
        }

    def rows(self, *people: str):
        """One character for each answer: ``y``, ``n``, ``?`` for unsure and ``-`` for not marked."""
        class Mark:
            def __init__(self, found):
                self.points = {"p": found}

        marks = {
            (entry["task_id"], str(who)): Mark({"y": True, "n": False, "?": None}[mark])
            for who, sheet in enumerate(people)
            for entry, mark in zip(self.key["tasks"], sheet, strict=True) if mark != "-"
        }
        return _people_results(self.key, marks, [str(i) for i in range(len(people))], 0.7)


@pytest.mark.parametrize(("people", "expected"), [
    pytest.param(["yy" "yn"], [None, None], id="all-marked"),
    pytest.param(["y?" "nn"], [("solved", "open"), None], id="unsure"),
    pytest.param(["n-" "nn"], [("not_solved", "open"), None], id="skipped"),
    pytest.param(["--" "nn"], [("open", "open"), None], id="skipped-for-both"),
    pytest.param(["yy" "n-"], [None, None], id="not-got-to-the-end"),
    pytest.param(["yy" "--"], [None, None], id="not-got-to-the-last-task"),
    pytest.param(["y?" "--"], [("solved", "open"), None], id="unsure-then-stopped"),
    pytest.param(["y?" "yy", "yn" "yy"], [None, None], id="another-person-settled-it"),
    pytest.param(["y?" "yy", "?n" "yy"], [("open", "open"), None], id="each-settled-another-half"),
    pytest.param(["y?" "yy", "n?" "yy"], [("open", "open"), None], id="split-on-the-other-model"),
    pytest.param(["y?" "yy", "y?" "yy", "n?" "yy"], [("solved", "open"), None], id="most-of-three"),
    pytest.param(["y-" "y-", "-n" "-n"], [("solved", "open"), ("open", "not_solved")], id="one-model-each"),
    pytest.param(["yy" "y-", "--" "-n"], [None, None], id="shared-the-file-in-halves"),
    pytest.param(["y-" "yy", "-n" "--"], [("solved", "open"), None], id="marked-only-what-was-skipped"),
    pytest.param(["y?" "yy", "--" "--"], [("solved", "open"), None], id="blank-second-sheet"),
    pytest.param(["yy" "yy", "ny" "yy"], [None, None], id="split"),
])
def test_whose_answer_was_left_open(people, expected):
    rows = Sheet(2).rows(*people)
    assert [row["left_open"] and tuple(row["left_open"][arm] for arm in "ab") for row in rows] == expected
    assert all(row["left_open"] is None or not row["people"] for row in rows)
    assert all(row["left_open"] for row in rows if row["reason"] == "undecided")


def test_no_result_is_said_that_the_open_answers_could_change():
    """Fill the open answers in every way and decide again. A result that was said has to stay."""
    rng = random.Random(20261223)
    said = held_back = 0
    decided: dict[tuple, tuple] = {}
    for _ in range(24):
        lean = rng.random() < 0.7
        sheet = Sheet(20)
        solved = "".join("y" if rng.random() < (0.9 if arm == "a" else 0.3) else "n" for _ in range(20) for arm in "ab")
        wrong = [i for i, mark in enumerate(solved) if i % 2 and mark == "n"] if lean else list(range(40))
        gaps = set(rng.sample(wrong, min(3, len(wrong))))
        person = "".join(rng.choice("?-") if i in gaps else mark for i, mark in enumerate(solved))

        def outcome(marks, sheet=sheet):
            rows = sheet.rows(marks)
            left_out = not_asked({"results": rows})
            outcomes = {arm: {} for arm in "ab"}
            for row in rows:
                if row["record_id"] not in left_out:
                    for arm in "ab":
                        result = _result(row, arm)
                        outcomes[arm][row["record_id"]] = result[METRIC].score if result else None
            # Only how often each pair of results comes up matters, so each such table is decided once.
            table = tuple(sorted(Counter((outcomes["a"][t], outcomes["b"][t]) for t in outcomes["a"]).items(), key=str))
            if table not in decided:
                payload = verdict_on(outcomes, gap=0.3, resamples=50)
                decided[table] = payload["outcome"], [m["arm_id"] for m in payload["models"] if m["candidate"]]
            return decided[table]

        verdict = outcome(person)
        # The last answers of the sheet can count as not reached, so only the others are filled.
        gaps = sorted(i for i in gaps if any(mark != "-" for mark in person[i:]))
        rest = ["".join(dict(zip(gaps, fill, strict=True)).get(i, mark) for i, mark in enumerate(person))
                for fill in product("yn", repeat=len(gaps))]
        if verdict[0] in ("better", "tied"):
            said += 1
            assert all(outcome(marks) == verdict for marks in rest)
        else:
            held_back += 1
    assert said >= 5 and held_back >= 5


# --- tasks that a model has no answer to ------------------------------------------------------


class Failing(ex.Invented):
    """Its requests fail for the tasks in ``down``, given as numbers."""

    down: frozenset[int] = frozenset()

    def generate_one(self, record):
        if int(record.id[-3:]) in self.down:
            raise RuntimeError("the model is down")
        return super().generate_one(record)


def runs_with_failures(folder: Path, count: int, answers: dict[str, dict[int, str]], down: dict[str, set[int]], **options):
    """Runs named ``run_a1``, ``run_b1`` and so on. ``answers`` says what each model gets wrong."""
    manager = ExperimentManager(folder / "exp")
    tasks = ex.write_tasks(folder / "tasks.jsonl", count)
    models = {}
    for letter, wrong in answers.items():
        texts = {**ex.replies(count, set()), **{f"support_{i:03d}": text for i, text in wrong.items()}}
        models[letter] = Failing(f"model-{letter}", texts)
        models[letter].down = frozenset(down.get(letter, ()))
        ex.store_run(manager, tasks, f"run_{letter}1", models[letter], **{"metrics": ("exact_match",), **options})
    return manager, models


def test_failed_requests_cant_hide_the_better_model(tmp_path, capsys):
    """model-b would have got 20 of 60 tasks wrong, but its requests for exactly these failed."""
    answers = {"a": dict.fromkeys(range(8), "action"), "b": dict.fromkeys(range(30, 50), "action, time")}
    manager, models = runs_with_failures(tmp_path, 60, answers, {"b": set(range(30, 50))})
    report = mark(manager, tmp_path, {"ana": one_person})
    printed = capsys.readouterr().err
    assert (
        "Warning: model-b has no answer to 20 of 60 tasks. Those tasks can't be marked, and that can keep a verdict from "
        "being settled.\nTo get the missing answers before anyone marks:\n  openbench runs resume run_b1"
    ) in printed
    payload = by_people(manager, report)
    # On the 40 tasks that both answered, model-b solved all and model-a 32.
    assert {m["label"]: (m["solved"], m["tasks"]) for m in payload["models"]} == {"model-b": (40, 40), "model-a": (32, 40)}
    assert payload["outcome"] == "not_settled" and payload["recommended"] is None
    assert payload["missing"]["could_change_result"] and payload["missing"]["result_without_them"] == "better"
    assert payload["missing"]["by_model"] == {"run_b1": {
        "answers": 60, "no_mark": 0, "request_failed": 20, "left_open": 0, "split": 0, "not_marked": 0, "tasks_open": 20,
    }}
    assert payload["sentences"][:3] == [
        "Not settled yet.",
        "model-b has no answer to 20 of 60 tasks, and that could change the result.",
        "What helps: get the missing answers, and then let people mark them in a new review.",
    ]
    assert "tasks_that_could_not_be_marked" not in warnings(payload)
    for style in ("markdown", "html"):
        page = render_verdict(payload, style)
        assert "openbench runs resume run_b1" in page and "40 of 40 (100%), 20 more without a result" in page
        assert "Then make a new review with " in page and "--missing-marks" not in page

    # The run is finished now, but people have seen none of the new answers.
    models["b"].down = frozenset()
    manager.resume_run("run_b1", provider=models["b"])
    payload = by_people(manager, report)
    assert payload["outcome"] == "not_settled"
    assert payload["sentences"][1:3] == [
        "People haven't marked model-b's answer to 20 of 60 tasks, and that could change the result.",
        "What helps: let people mark those answers in a new review.",
    ]
    assert "openbench runs resume" not in render_verdict(payload, "markdown")

    (tmp_path / "review").rename(tmp_path / "first")
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}, RUNS, "--sample", "60"))
    assert payload["outcome"] == "better" and payload["recommended"] == "run_a1" and payload["missing"] is None


def test_a_review_of_one_model_doesnt_talk_of_a_verdict(tmp_path, capsys):
    manager, _ = runs_with_failures(tmp_path, 5, {"a": {}}, {"a": {1}})
    mark(manager, tmp_path, {"ana": one_person}, ["run_a1"])
    printed = capsys.readouterr().err
    assert "Warning: model-a has no answer to 1 of 5 tasks. Those tasks can't be marked.\n" in printed
    assert "openbench runs resume run_a1" in printed


def test_a_few_missing_answers_that_cant_matter_are_a_note(tmp_path):
    answers = {"a": {1: "action"}, "b": dict.fromkeys(range(20), "action")}
    manager, _ = runs_with_failures(tmp_path, 40, answers, {"a": {30}, "b": {30, 31}})
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}))
    assert payload["outcome"] == "better" and payload["recommended"] == "run_a1" and payload["tasks_compared"] == 38
    assert ("model-a has no answer to 1 of 40 tasks and model-b to 2. That can't change the result."
            in payload["sentences"])
    assert "openbench runs resume" not in render_verdict(payload, "markdown")


def test_missing_answers_cant_make_a_tie(tmp_path):
    manager, _ = runs_with_failures(tmp_path, 60, {"a": {}, "b": {}}, {"b": set(range(12))})
    report = mark(manager, tmp_path, {"ana": one_person}, RUNS, "--sample", "60")
    payload = by_people(manager, report, gap=0.15)
    assert payload["outcome"] == "not_settled" and payload["missing"]["result_without_them"] == "tied"


def test_missing_and_open_answers_together(tmp_path):
    answers = {"a": dict.fromkeys(range(8), "action"), "b": dict.fromkeys(range(30, 40), "action, time")}
    manager, _ = runs_with_failures(tmp_path, 60, answers, {"b": set(range(40, 50))})
    person = {"ana": not_sure_about({"action, time"})}
    payload = by_people(manager, mark(manager, tmp_path, person, RUNS, "--sample", "60"))
    assert payload["sentences"][1:3] == [
        "People left model-b's answer open or unsure on 10 of 60 tasks and model-b has no answer to 10 of 60 tasks, "
        "and that could change the result.",
        "What helps: have another person look at the open ones. Also, get the missing answers, and then let people mark "
        "them in a new review.",
    ]
    page = render_verdict(payload, "markdown")
    assert page.index("To settle these tasks") < page.index("openbench runs resume run_b1")


def test_a_random_part_takes_the_same_share_of_the_unanswered_tasks(tmp_path):
    manager, _ = runs_with_failures(tmp_path, 60, {"a": {}, "b": {}}, {"b": set(range(10))})
    report = mark(manager, tmp_path, {"ana": one_person}, RUNS, "--sample", "25")
    payload = by_people(manager, report)
    assert payload["tasks_compared"] == 25
    assert payload["missing"]["by_model"]["run_b1"]["request_failed"] == 5  # 10 of 50, so 5 beside 25
    assert payload["missing"]["tasks_asked"] == 30
    assert (
        "The 25 tasks were drawn at random from 50. 10 more couldn't be marked, because not every model has an answer. "
        "The same share of those counts as open here: 5."
    ) in render_verdict(payload, "markdown")


def test_three_models_of_which_two_lack_answers(tmp_path):
    manager, _ = runs_with_failures(tmp_path, 30, {"a": {}, "b": {}, "c": {}}, {"b": {1, 2}, "c": {2, 3, 4}})
    runs = ["run_a1", "run_b1", "run_c1"]
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}, runs), runs)
    # Task 2 has an answer of model-a alone, so there is nothing to compare it with.
    assert payload["tasks_compared"] == 29 and [p["tasks"] for p in payload["pairs"]] == [28, 27, 26]
    assert "model-b has no answer to 2 of 30 tasks and model-c to 3." in payload["sentences"]
    assert "So were 3 more that not every model answered." in render_verdict(payload, "markdown")


THREE = ["run_a1", "run_b1", "run_c1"]


def third_failed(folder: Path, count: int = 60, down: int = 20, **options):
    """model-a solves all but 5 tasks and model-b all but 28. The first requests of model-c failed, and it solved the rest."""
    answers = {"a": dict.fromkeys(range(5), "action"), "b": dict.fromkeys(range(28), "action"), "c": {}}
    return runs_with_failures(folder, count, answers, {"c": set(range(down))}, **options)[0]


def test_failed_requests_of_a_third_model_dont_stop_the_other_two(tmp_path, capsys):
    manager = third_failed(tmp_path)
    report = mark(manager, tmp_path, {"ana": one_person}, THREE)
    printed = capsys.readouterr()
    assert "Drew 40 of 40 tasks at random: 160 answers to mark.\n20 more tasks are among them that not every" in printed.out
    assert "model-c has no answer to 20 of 60 tasks. Nobody can mark what is missing, and that can keep" in printed.err
    payload = by_people(manager, report, THREE)
    assert [(p["a"], p["b"], p["tasks"], p["result"]) for p in payload["pairs"]] == [
        ("run_a1", "run_b1", 60, "better"), ("run_a1", "run_c1", 40, "not_settled"), ("run_b1", "run_c1", 40, "better"),
    ]
    # model-c solved all that it answered. The rest may be what it got wrong, so it isn't ahead, and isn't out either.
    assert payload["outcome"] == "not_settled" and payload["recommended"] is None
    assert {m["label"] for m in payload["models"] if m["candidate"]} == {"model-a", "model-c"}
    assert "model-c has no answer to 20 of 60 tasks, and that could change the result." in payload["sentences"]
    assert payload["people"]["tasks_partly_answered"] == 20 and payload["people"]["not_marked"] == 0
    page = render_verdict(payload, "markdown")
    assert "| model-c | 40 of 40 (100%), 20 more without a result |" in page and "model-b is out" in page
    assert (
        "All tasks that every model answered were included. So were 20 more that not every model answered. People marked the "
        "answers that are there, and the missing ones count as open."
    ) in page
    review = (tmp_path / "review" / "report.md").read_text(encoding="utf-8")
    assert "The table leaves out 20 more tasks to mark that not every model answered." in review


def test_failed_requests_of_a_third_model_give_what_a_judge_with_the_same_marks_gives(tmp_path):
    manager = third_failed(tmp_path)
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}, THREE), THREE)
    (tmp_path / "judged").mkdir()
    judge = third_failed(tmp_path / "judged", metrics=("checklist_solved", "checklist"))
    judged = verdict_report(ex.load(judge, THREE), judge, **FAST)
    for name in ("outcome", "pairs", "tasks_compared", "recommended"):
        assert payload[name] == judged[name], name
    solved = ("arm_id", "solved", "tasks", "candidate")
    assert [[m[x] for x in solved] for m in payload["models"]] == [[m[x] for x in solved] for m in judged["models"]]


def test_what_people_leave_open_beside_a_missing_answer_stays_open(tmp_path):
    """model-c failed 10 tasks. Of these, one answer of model-b is unsure, and two people are split on another one."""
    answers = {"a": {3: "tone"}, "b": {1: "UNSURE", 2: "action, tone"}, "c": {}}
    manager, _ = runs_with_failures(tmp_path, 30, answers, {"c": set(range(10))})

    def ana(_prompt, answer, point):
        return "unsure" if answer == "UNSURE" else honest(answer, point)

    def ben(_prompt, answer, point):
        return "unsure" if answer == "UNSURE" else honest("" if answer == "action, tone" else answer, point)

    payload = by_people(manager, mark(manager, tmp_path, {"ana": ana, "ben": ben}, THREE), THREE)
    people = payload["people"]
    count = payload["missing"]["by_model"]
    assert (count["run_b1"]["left_open"], count["run_b1"]["split"], count["run_c1"]["request_failed"]) == (1, 1, 10)
    assert "run_a1" not in count and [p["tasks"] for p in payload["pairs"]] == [28, 20, 20]
    # One split is no pattern. It only counts as open because model-c's gap stands beside it.
    assert people["split_counts_as_open"] is False and people["tasks_split_evenly"] == 0
    assert "Left out" not in render_verdict(payload, "markdown")
    asked = {e["task_id"]: n for n, e in enumerate(json.loads(
        (tmp_path / "review" / "tasks.key.json").read_text(encoding="utf-8"))["tasks"], start=1)}
    key = json.loads((tmp_path / "review" / "tasks.key.json").read_text(encoding="utf-8"))["tasks"]
    assert people["open_answers_to_settle"] == sorted(
        asked[e["task_id"]] for e in key if e["record_id"] in ("support_001", "support_002")
    )


def test_partly_answered_tasks_that_nobody_got_to_are_left_out(tmp_path):
    manager = third_failed(tmp_path, 60, 30)
    seen = []

    def stops(_prompt, answer, point):
        seen.append(answer)
        return honest(answer, point) if len(seen) <= 3 * 60 else ""

    payload = by_people(manager, mark(manager, tmp_path, {"ana": stops}, THREE), THREE)
    people = payload["people"]
    assert 0 < payload["missing"]["by_model"]["run_c1"]["request_failed"] < 30
    assert people["not_marked"] == 60 - payload["missing"]["tasks_asked"] > 0
    assert f"Left out: {people['not_marked']} of the 60 tasks to mark" in render_verdict(payload, "markdown")


def test_a_random_part_takes_partly_answered_tasks_along(tmp_path):
    manager = third_failed(tmp_path)
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}, THREE, "--sample", "10"), THREE)
    assert [p["tasks"] for p in payload["pairs"]] == [15, 10, 10]  # 20 beside 40, so 5 beside 10
    assert (
        "The 10 tasks were drawn at random from 40. 20 more don't have an answer from every model. The same share of those "
        "counts here: 5. People marked the answers that are there, and the missing ones count as open."
    ) in render_verdict(payload, "markdown")


def test_an_empty_answer_beside_a_missing_one_isnt_solved(tmp_path):
    answers = {"a": {}, "b": {0: "", 1: ""}, "c": {}}
    manager, _ = runs_with_failures(tmp_path, 10, answers, {"c": {0, 1}})
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}, THREE), THREE)
    assert {m["label"]: (m["solved"], m["tasks"]) for m in payload["models"]} == {
        "model-a": (10, 10), "model-b": (8, 10), "model-c": (8, 8)
    }


def test_a_judged_run_gets_no_more_to_mark(tmp_path, capsys):
    """There, people check the judge on a plain random part of the tasks."""
    manager = third_failed(tmp_path, metrics=("checklist_solved", "checklist"))
    report = json.loads(mark(manager, tmp_path, {"ana": one_person}, THREE).read_text(encoding="utf-8"))
    assert report["answers_to_mark"] == 120 and report["partly_answered"] == []
    assert "Those tasks can't be marked" in capsys.readouterr().err


def test_a_model_without_any_answer_is_named_to_leave_out(tmp_path, capsys):
    manager = third_failed(tmp_path, 10, 10)
    command = ["review", "create", "--experiments-dir", str(manager.root), "--output", str(tmp_path / "review"), "--runs"]
    assert main([*command, *THREE]) != 0
    assert "model-c has no answer to 10 of 10 tasks. To compare the other models, leave out model-c." in capsys.readouterr().err
    assert main([*command, *RUNS]) == 0


def test_damaged_marks_of_partly_answered_tasks_are_refused(tmp_path):
    manager = third_failed(tmp_path, 10, 1)
    report = mark(manager, tmp_path, {"ana": one_person}, THREE)
    [row] = json.loads(report.read_text(encoding="utf-8"))["partly_answered"]
    assert row["solved"] == {"run_a1": 0, "run_b1": 0}
    for bad in (
        [row, row], [{**row, "record_id": "support_004"}], [{**row, "solved": {**row["solved"], "run_c1": 1}}],
        [{**row, "solved": {"run_a1": 0}}], [{**row, "people": 0}], [{**row, "answers": ["1"]}],
    ):
        damaged = changed(report, lambda data, bad=bad: data.update(partly_answered=bad))
        with pytest.raises(ConfigurationError, match="damaged review report"):
            by_people(manager, damaged, THREE)
    # A report from before has no such list. Those tasks then stay open for all three.
    before = by_people(manager, changed(report, lambda data: data.pop("partly_answered")), THREE)
    assert before["tasks_compared"] == 9 and before["pairs"][0]["open_tasks"] == 1


def test_an_answer_left_open_for_one_of_three_models_doesnt_stop_the_other_two(tmp_path):
    fails = {"a": {}, "b": dict.fromkeys(range(22), "action"), "c": dict.fromkeys(range(40), "UNSURE")}
    manager, _ = runs_with_failures(tmp_path, 40, fails, {})
    runs = ["run_a1", "run_b1", "run_c1"]
    report = mark(
        manager, tmp_path, {"ana": lambda _p, answer, point: "unsure" if answer == "UNSURE" else honest(answer, point)}, runs
    )
    payload = by_people(manager, report, runs)
    assert payload["outcome"] == "not_settled" and [p["tasks"] for p in payload["pairs"]] == [40, 0, 0]
    assert "model-b is out: it solved 18 of 40 tasks, against 40 for model-a, which is more than luck would explain." in (
        payload["sentences"]
    )
    assert "People left model-c's answer open or unsure on 40 of 40 tasks, and that could change the result." in payload["sentences"]
    # Those tasks count for the other two, so the page doesn't call them left out.
    assert payload["people"]["tasks_counted"] == 40 and payload["people"]["counted_for_some_pairs"] == {"undecided": 40}
    assert "tasks_not_settled_by_people" not in warnings(payload)
    assert "Left out" not in render_verdict(payload, "markdown")


def test_repetitions_without_an_answer(tmp_path):
    """With one answer of three, the other two could still turn the task around."""
    groups = ["grp_" + "a" * 12, "grp_" + "b" * 12]
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 10)
    calls: Counter[str] = Counter()

    class Tired(ex.Invented):
        def generate_one(self, record):
            calls[record.id] += 1
            if record.id == "support_004" or (record.id == "support_005" and calls[record.id] > 1):
                raise RuntimeError("the model is down")
            return super().generate_one(record)

    for group, provider in zip(groups, (ex.Invented, Tired), strict=True):
        model = provider(f"model-{group[4]}", ex.replies(10, set()))
        ex.store_run(manager, tasks, group, model, metrics=("exact_match",), repetitions=3)
    payload = by_people(manager, mark(manager, tmp_path, {"ana": one_person}, groups), groups)
    assert payload["missing"]["by_model"] == {groups[1]: {
        "answers": 10, "no_mark": 0, "request_failed": 2, "left_open": 0, "split": 0, "not_marked": 0, "tasks_open": 2,
    }}
    assert "model-b has no answer, or too few, to 2 of 10 tasks." in payload["sentences"]
    assert payload["tasks_compared"] == payload["people"]["tasks_counted"] == 8


def test_a_review_from_before_names_no_model_and_still_works(tmp_path):
    manager, _ = runs_with_failures(tmp_path, 40, {"a": {}, "b": dict.fromkeys(range(20), "action")}, {"b": {30, 31}})
    mark(manager, tmp_path, {"ana": one_person})
    folder = tmp_path / "review"
    key = json.loads((folder / "tasks.key.json").read_text(encoding="utf-8"))
    key["left_out"] = {"no_answer_from_every_model": 2}
    (folder / "tasks.key.json").write_text(json.dumps(key), encoding="utf-8")
    assert main(["review", "report", str(folder), "--resamples", "200", "--overwrite"]) == 0
    payload = by_people(manager, folder / "report.json")
    assert payload["outcome"] == "better" and payload["tasks_compared"] == 38 and payload["missing"] is None
    assert "2 not answered by every model" in warnings(payload)["tasks_that_could_not_be_marked"]


def test_damaged_names_of_unanswered_tasks_are_refused(tmp_path):
    manager, _ = runs_with_failures(tmp_path, 10, {"a": {}, "b": {}}, {"b": {3}})
    report = mark(manager, tmp_path, {"ana": one_person})
    found = json.loads(report.read_text(encoding="utf-8"))["left_out"]["no_answer_from_every_model"]
    assert found == {"tasks": 1, "by_model": {"run_b1": 1}, "drawn": [{"record_id": "support_003", "no_answer_from": ["run_b1"]}]}
    row = found["drawn"][0]
    for bad in (
        {"drawn": []}, {"drawn": [row, row]}, {"tasks": 0}, {"drawn": [{**row, "no_answer_from": []}]},
        {"drawn": [{**row, "no_answer_from": ["run_c1"]}]}, {"drawn": [{**row, "record_id": "support_004"}]},
    ):
        damaged = changed(report, lambda data, bad=bad: data["left_out"].update(no_answer_from_every_model={**found, **bad}))
        with pytest.raises(ConfigurationError, match="damaged review report"):
            by_people(manager, damaged)


# --- several people ---------------------------------------------------------------------------


def test_two_people_who_disagree(tmp_path):
    manager = two_runs(tmp_path, 30, set(), {1, 2})

    def strict(prompt, answer, point):
        return "no" if "1007" in prompt and point == "action" else honest(answer, point)

    report = mark(manager, tmp_path, {"ana": one_person, "ben": strict})
    payload = by_people(manager, report)
    # People are split evenly on task 7, so it is left out for both models. It says nothing about them.
    assert {m["label"]: m["solved"] for m in payload["models"]} == {"model-a": 29, "model-b": 27}
    assert payload["tasks_compared"] == 29
    assert (payload["people"]["tasks_disagreed"], payload["people"]["tasks_split_evenly"]) == (1, 1)
    assert "Left out: 1 of the 30 tasks to mark, because people were split evenly on them." in (
        warnings(payload)["tasks_not_settled_by_people"])
    page = render_verdict(payload, "markdown")
    assert "Marked by 2 people" in page
    assert "30 of the 30 tasks with a result were marked by more than one person. On 1 of them, people disagreed" in page
    assert "People were split evenly on 1 answer of model-a and 1 of model-b. To settle these tasks, let a third" in page
    rates = {r["arm_id"]: r["solved_rate"] for r in json.loads(report.read_text(encoding="utf-8"))["people_rates"]}
    assert rates["run_a1"] == pytest.approx(29.5 / 30)  # the review report keeps the average


def split_report(report: Path, splits: dict[str, set[int]]) -> Path:
    """Let one of two people miss a point in these right answers, straight in the report."""
    wanted = {arm: {f"support_{number:03d}" for number in numbers} for arm, numbers in splits.items()}

    def change(data):
        for row in data["people_results"]:
            for arm, records in wanted.items():
                if row["record_id"] in records:
                    assert row["people"] == 2
                    row["solved"][arm], row["reason"] = 1, "split"

    return changed(report, change)


def test_a_split_on_one_model_leaves_the_task_out_for_all(tmp_path):
    manager = two_runs(tmp_path, 40, set(range(30, 40)), set(range(20, 40)))
    report = mark(manager, tmp_path, {"ana": one_person, "ben": one_person})
    payload = by_people(manager, split_report(report, {"run_a1": {0, 1, 2, 3}, "run_b1": {6}}))
    # Counted as not solved, the four splits would speak against model-a only: 26 of 40 instead of 25 of 35.
    assert {m["label"]: (m["solved"], m["tasks"]) for m in payload["models"]} == {"model-a": (25, 35), "model-b": (15, 35)}
    assert payload["people"]["split_answers"] == {"run_a1": 4, "run_b1": 1}
    assert payload["missing"] is None and payload["outcome"] == "better"
    message = warnings(payload)["people_split_evenly"]
    assert "much more often" not in message and "let a third person mark just answer" in message


def test_uneven_splits_count_as_open(tmp_path):
    manager = two_runs(tmp_path, 40, set(range(30, 40)), set(range(20, 40)))
    report = mark(manager, tmp_path, {"ana": one_person, "ben": one_person})
    payload = by_people(manager, split_report(report, {"run_a1": {0, 1, 2, 3, 4, 5}, "run_b1": {6}}))
    assert {m["label"]: (m["solved"], m["tasks"]) for m in payload["models"]} == {"model-a": (23, 33), "model-b": (13, 33)}
    assert payload["people"]["split_answers"] == {"run_a1": 6, "run_b1": 1}
    pair = payload["pairs"][0]
    assert pair["open_tasks"] == 7 and (pair["only_a"], pair["only_b"]) == (10, 0)
    assert payload["missing"]["by_model"]["run_a1"]["split"] == 6 and payload["missing"]["result_without_them"] == "better"
    assert payload["outcome"] == "not_settled"
    assert payload["sentences"][1:3] == [
        "People were split evenly on model-a's answer to 6 of 40 tasks and model-b's answer to 1 of 40 tasks, and that "
        "could change the result.",
        "What helps: have another person look at those answers.",
    ]
    message = warnings(payload)["people_split_evenly"]
    assert "People were split evenly on 6 answers of run_a1 and 1 of run_b1." in message
    assert "People disagreed much more often about run_a1 than about run_b1. That can count against run_a1 or for it" in message
    assert "tasks split" not in message  # 7 of 40 are fewer than one in five
    page = render_verdict(payload, "markdown")
    assert "much more often about model-a than about model-b" in page
    answers = payload["people"]["open_answers_to_settle"]
    assert len(answers) == 14 and page.count("let a third person mark just answer") == 1


def test_a_person_who_takes_wrong_answers_for_right_cant_crown_the_weaker_model(tmp_path):
    """model-b got 20 of 60 tasks wrong and model-a 8. One of two people takes all 20 for right."""
    answers = {"a": dict.fromkeys(range(8), "action"), "b": dict.fromkeys(range(30, 50), "action, time")}
    manager, _ = runs_with_failures(tmp_path, 60, answers, {})
    fooled = {"ana": one_person, "ben": lambda _prompt, answer, point: honest(
        ex.SOLVED if answer == "action, time" else answer, point)}
    payload = by_people(manager, mark(manager, tmp_path, fooled, RUNS, "--sample", "60"))
    assert payload["people"]["split_answers"] == {"run_a1": 0, "run_b1": 20}
    assert payload["outcome"] == "not_settled" and payload["recommended"] is None
    assert payload["missing"]["result_without_them"] == "better"


LEAN = (
    "This result rests on leaving out 20 tasks on which people were split, and more of those splits are about model-b, which is "
    "ahead, than about model-a. If they were settled against model-b, the result wouldn't hold. Let a third person settle "
    "them before you rely on it."
)


def test_a_winner_that_rests_on_the_splits_is_said_right_under_the_verdict(tmp_path):
    """13 splits on the winner and 7 on the other model are below the limit from which splits count as open."""
    manager = two_runs(tmp_path, 100, set(range(58, 80)), set(range(74, 80)))
    report = mark(manager, tmp_path, {"ana": one_person, "ben": one_person}, RUNS, "--sample", "100")
    payload = by_people(manager, split_report(report, {"run_b1": set(range(80, 93)), "run_a1": set(range(93, 100))}))
    assert payload["outcome"] == "better" and payload["recommended"] == "run_b1"
    assert payload["people"]["rests_on_splits"] is True and payload["people"]["split_counts_as_open"] is False
    assert payload["people"]["splits_lean_to"] == "run_b1"
    assert payload["sentences"][0] == "model-b solved more of these tasks: 74 of 80, against 58 for model-a."
    for style in ("markdown", "html"):
        page = render_verdict(payload, style).replace("&#x27;", "'")
        assert page.index("That is more than luck would explain") < page.index(LEAN) < page.index("80 tasks compared")
    # In the terminal it comes before the result, like every other notice.
    assert payload["notices"] == [LEAN] and result_in_short(payload).startswith(f"{LEAN}\nmodel-b solved more")


@pytest.mark.parametrize(("fails_a", "splits"), [
    pytest.param(22, {"run_b1": set(range(80, 84)), "run_a1": {93}}, id="fewer-than-five"),
    pytest.param(22, {"run_b1": set(range(80, 90)), "run_a1": set(range(90, 97))}, id="nearly-even"),
    pytest.param(22, {"run_b1": set(range(80, 87)), "run_a1": set(range(87, 100))}, id="mostly-the-other-model"),
    pytest.param(50, {"run_b1": set(range(80, 93)), "run_a1": set(range(93, 100))}, id="holds-anyway"),
])
def test_a_winner_that_does_not_rest_on_its_splits_gets_no_such_sentence(tmp_path, fails_a, splits):
    manager = two_runs(tmp_path, 100, set(range(80 - fails_a, 80)), set(range(74, 80)))
    report = mark(manager, tmp_path, {"ana": one_person, "ben": one_person}, RUNS, "--sample", "100")
    payload = by_people(manager, split_report(report, splits))
    assert payload["outcome"] == "better" and payload["recommended"] == "run_b1"
    assert payload["people"]["rests_on_splits"] is False
    assert "This result rests on leaving out" not in render_verdict(payload, "markdown")


TIED_LEAN = (
    "This result rests on leaving out 20 tasks on which people were split, and more of those splits are about model-b than about "
    "model-a. If they were settled against model-b, the result wouldn't hold. Let a third person settle them before you "
    "rely on it."
)


@pytest.mark.parametrize(("fails_b", "splits", "rests"), [
    pytest.param(16, {"run_b1": set(range(80, 93)), "run_a1": set(range(93, 100))}, True, id="mostly-on-one-model"),
    pytest.param(16, {"run_b1": set(range(80, 91)), "run_a1": set(range(91, 100))}, False, id="nearly-even"),
    pytest.param(16, {"run_b1": set(range(80, 84)), "run_a1": {93}}, False, id="fewer-than-five"),
    pytest.param(4, {"run_b1": set(range(80, 93)), "run_a1": set(range(93, 100))}, False, id="holds-anyway"),
])
def test_a_tie_that_rests_on_the_splits_is_said_right_under_the_verdict(tmp_path, fails_b, splits, rests):
    """model-a fails 12 of the 80 settled tasks. The limits are those for a winner."""
    manager = two_runs(tmp_path, 100, set(range(12)), set(range(20, 20 + fails_b)))
    report = mark(manager, tmp_path, {"ana": one_person, "ben": one_person}, RUNS, "--sample", "100")
    payload = by_people(manager, split_report(report, splits), gap=0.2)
    assert payload["outcome"] == "tied" and payload["people"]["split_counts_as_open"] is False
    assert payload["people"]["rests_on_splits"] is rests
    assert payload["people"]["splits_lean_to"] == ("run_b1" if rests else None)
    for style in ("markdown", "html"):
        page = render_verdict(payload, style).replace("&#x27;", "'")
        assert (TIED_LEAN in page) is rests and "which is ahead" not in page
        if rests:
            assert page.index(payload["sentences"][0]) < page.index(TIED_LEAN) < page.index("80 tasks compared")


@pytest.mark.parametrize(("fails_a", "outcome", "ahead"), [
    pytest.param(12, "tied", "", id="tie"), pytest.param(34, "better", ", which is ahead,", id="winner"),
])
def test_with_three_models_the_sentence_compares_with_the_fewest_splits(tmp_path, fails_a, outcome, ahead):
    """model-c is out and has the most splits, so "more of those splits are about model-b" alone would be wrong."""
    wrong = {"a": set(range(fails_a)), "b": set(range(40, 54)), "c": set(range(50))}
    manager, _ = runs_with_failures(tmp_path, 130, {k: dict.fromkeys(v, "action") for k, v in wrong.items()}, {})
    runs = ["run_a1", "run_b1", "run_c1"]
    report = mark(manager, tmp_path, {"ana": one_person, "ben": one_person}, runs, "--sample", "130")
    splits = {"run_a1": set(range(60, 69)), "run_b1": set(range(70, 84)), "run_c1": set(range(85, 102))}
    payload = by_people(manager, split_report(report, splits), runs, gap=0.2)
    assert payload["outcome"] == outcome and payload["people"]["split_answers"] == {"run_a1": 9, "run_b1": 14, "run_c1": 17}
    assert payload["people"]["splits_lean_to"] == "run_b1"
    assert (
        f"This result rests on leaving out 40 tasks on which people were split, and more of those splits are about model-b{ahead} than "
        "about model-a. If they were settled against model-b, the result wouldn't hold."
    ) in render_verdict(payload, "markdown")


def test_of_two_equally_split_models_the_one_that_breaks_the_tie_is_named():
    splits = {"a": 18, "b": 18, "c": 10}
    people = {"split_counts_as_open": False, "split_answers": splits}
    assert leans_to(people, ["b", "a", "c"]) == ["b", "a"]
    assert leans_to(people, ["c"]) == [] and leans_to({**people, "split_counts_as_open": True}, ["a", "b"]) == []


@pytest.mark.parametrize(("splits", "named"), [
    pytest.param({"a": 13, "b": 9, "c": 8}, [], id="three-models-as-chance-does-it"),
    pytest.param({"a": 16, "b": 9, "c": 9}, ["a"], id="three-models-and-rarely-by-chance"),
    pytest.param({"a": 12, "b": 9, "c": 8, "d": 11}, [], id="four-models-as-chance-does-it"),
    pytest.param({"a": 13, "b": 8}, ["a"], id="two-models-keep-the-old-rule"),
    pytest.param({"a": 8, "b": 5, "c": 5}, [], id="few-splits-say-little"),
    pytest.param({"a": 0, "b": 0, "c": 0}, [], id="no-splits"),
])
def test_with_three_models_the_splits_must_be_more_uneven_than_chance_makes_them(splits, named):
    assert leans_to({"split_counts_as_open": False, "split_answers": splits}, ["a", "b"]) == named


@pytest.mark.parametrize(("counts", "chance"), [
    # From scipy.stats.chisquare(counts).pvalue
    ([13, 8], 0.2752335), ([13, 9, 8], 0.4965853), ([16, 9, 9], 0.2366492), ([12, 9, 8, 11], 0.8012520),
    ([40, 22, 31, 25, 19], 0.0385057), ([7, 7, 7], 1.0),
])
def test_how_often_chance_makes_splits_this_uneven(counts, chance):
    assert _chance_of_uneven(counts) == pytest.approx(chance, abs=1e-6)


def test_settling_the_splits_against_one_model_leaves_other_gaps_open():
    outcomes = {"a": {"t1": None, "t2": 1.0, "t3": None}, "b": {"t1": None, "t2": None, "t3": 0.0}}
    why = {"a": {"t1": SPLIT, "t3": LEFT_OPEN}, "b": {"t1": SPLIT, "t2": SPLIT}}
    assert settled_against(outcomes, why, "b") == {
        "a": {"t1": 1.0, "t2": 1.0, "t3": None}, "b": {"t1": 0.0, "t2": 0.0, "t3": 0.0}
    }


def test_a_split_beside_a_known_answer_uses_the_known_one(tmp_path):
    """model-b failed 20 tasks. People are split on model-a's answers to five of them, which can only help model-a."""
    manager = two_runs(tmp_path, 40, set(), set(range(20)))
    report = mark(manager, tmp_path, {"ana": one_person, "ben": one_person})
    payload = by_people(manager, split_report(report, {"run_a1": set(range(5))}))
    assert payload["outcome"] == "better" and payload["recommended"] == "run_a1"
    assert ("People were split evenly on model-a's answer to 5 of 40 tasks. That can't change the result."
            in payload["sentences"])
    assert "To settle these tasks" not in render_verdict(payload, "markdown")


def test_many_splits_are_named_and_even_ones_blame_no_model(tmp_path):
    manager = two_runs(tmp_path, 60, set(), set(range(50, 60)))
    report = mark(manager, tmp_path, {"ana": one_person, "ben": one_person}, RUNS, "--sample", "60")
    splits = {"run_a1": set(range(0, 12)), "run_b1": set(range(12, 24))}
    payload = by_people(manager, split_report(report, splits))
    message = warnings(payload)["people_split_evenly"]
    assert "With 24 of 60 tasks split, the result rests on the tasks that are easier to mark." in message
    assert "much more often" not in message
    # 48 answers are too many for a sentence.
    assert "just the 48 answers under 'answers_to_settle' in the JSON" in message
    assert len(payload["people"]["answers_to_settle"]) == 48


def test_a_split_on_every_task_settles_nothing(tmp_path):
    manager = two_runs(tmp_path, 8, set(), set())
    report = mark(manager, tmp_path, {"ana": one_person, "ben": lambda *_: "no"})
    payload = by_people(manager, report)
    assert payload["tasks_compared"] == 0 and payload["outcome"] == "no_comparison"
    page = render_verdict(payload, "markdown")
    assert "Left out: 8 of the 8 tasks to mark, because people were split evenly on them.\n" in page
    assert "None of them could be compared." in page and "the result rests on" not in page


def test_marks_from_an_earlier_review_that_left_one_models_answer(tmp_path, capsys):
    """Whoever marks the answer that is left can guess whose it is, so the verdict says so."""
    manager = two_runs(tmp_path, 12, set(), {1})
    first = mark(manager, tmp_path, {"ana": one_person}).parent
    texts = [json.loads(line)["answer"] for line in (first / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    lines = (first / "marks-ana.jsonl").read_text(encoding="utf-8").splitlines()
    left = next(i for i, text in enumerate(texts) if texts.count(text) == 1)
    row = json.loads(lines[left])
    lines[left] = json.dumps({**row, "points": dict.fromkeys(row["points"], "")})
    (first / "marks-ana.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = mark(manager, tmp_path / "again", {"ana": one_person}, RUNS, "--marks-from", str(first))
    assert "ana: 23 of 24 answers are the same" in capsys.readouterr().out
    payload = by_people(manager, report)
    assert "weren't fully blind" in warnings(payload)["uneven_marks_carried_over"]
    assert "weren't fully blind" in render_verdict(payload, "markdown")


def test_a_third_person_settles_just_the_split_tasks(tmp_path, capsys, monkeypatch):
    """The command that ``review report`` prints, with a name filled in."""
    manager = two_runs(tmp_path, 30, set(), {1, 2})

    def strict(prompt, answer, point):
        return "no" if "1007" in prompt and point == "action" else honest(answer, point)

    report = mark(manager, tmp_path, {"ana": one_person, "ben": strict})
    printed = capsys.readouterr().out
    named = by_people(manager, report)["people"]["answers_to_settle"]
    assert len(named) == 2 and "let a third person mark just the answers to them" in printed
    command = next(line.split() for line in printed.splitlines() if "--only" in line)
    assert command[-2:] == [str(number) for number in named] and "model-" not in " ".join(command)

    folder = report.parent
    typed = iter(["y", *["y", "y", "y", "n"] * 2])  # yes, cem is new here
    monkeypatch.setattr("builtins.input", lambda *_: next(typed))
    assert main([*command[1:-4], "cem", *command[-3:]]) == 0
    printed = capsys.readouterr().out
    assert f"Answer {named[0]} of 60" in printed and printed.count(" of 60\n") == 2
    assert "These answers are marked" in printed
    assert main(["review", "report", str(folder), "--resamples", "200"]) == 0
    payload = by_people(manager, report)
    assert payload["tasks_compared"] == 30 and "people_split_evenly" not in warnings(payload)
    assert {m["label"]: m["solved"] for m in payload["models"]} == {"model-a": 30, "model-b": 28}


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


def simulated(sims: int, count: int, slips: list[dict[str, float]], seed: int) -> tuple[int, int]:
    """Tests with two equal models. Return the wrong "better" results, and those without a warning.

    ``slips`` says for each person how often they miss that a model's right answer is right. They
    accept wrong answers half as often. The marks go through the real rule and the real test.
    """
    rng = random.Random(seed)
    point = {"id": "p", "text": "Does it", "marks": 1, "must_pass": False, "avoid": False, "quote": False}

    class Mark:
        def __init__(self, found):
            self.points = {"p": found}

    wrong = silent = 0
    for _ in range(sims):
        records = [str(i) for i in range(count)]
        key = {"models": [{"arm_id": "a"}, {"arm_id": "b"}], "not_shown": [], "tasks": [], "sampling": {"record_ids": records}}
        marks = {}
        for record in records:
            easy = rng.random()
            for arm in "ab":
                task = f"{record}{arm}"
                key["tasks"].append({"task_id": task, "record_id": record, "arm_id": arm, "repetition_index": 0, "checklist": [point]})
                truth = rng.random() < easy
                for person, slip in enumerate(slips):
                    found = truth != (rng.random() < (slip[arm] if truth else slip[arm] / 2))
                    if rng.random() < 0.95:
                        marks[task, str(person)] = Mark(None if rng.random() < 0.05 else found)
        rows = _people_results(key, marks, [str(i) for i in range(len(slips))], 0.7)
        pairs = [tuple(_result(row, arm)[METRIC].passed for arm in "ab") for row in rows if not row["reason"]]
        if mcnemar_exact(pairs.count((True, False)), pairs.count((False, True))).p_value <= 0.05:
            split = [sum(row["reason"] == "split" and 2 * row["solved"][arm] == row["people"] for row in rows) for arm in "ab"]
            wrong += 1
            silent += not _uneven(dict(zip("ab", split, strict=True)))
    return wrong, silent


def test_equal_models_are_rarely_called_different():
    """At 5%, more than 7.5% would come up by chance less than once in 200 such simulations."""
    wrong, _ = simulated(600, 50, [{"a": 0.1, "b": 0.1}, {"a": 0.25, "b": 0.25}], seed=20261223)
    assert wrong / 600 <= 0.075


def test_a_model_whose_answers_are_harder_to_mark():
    """The rule can't remove this lean completely, but the warning is there when it misleads.

    With these seeds, counting a split as not solved gives a wrong "better" in 84 of 300 tests.
    """
    wrong, silent = simulated(300, 100, [{"a": 0.2, "b": 0.05}] * 2, seed=20261224)
    assert wrong / 300 <= 0.15
    assert silent / 300 <= 0.075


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
    refused(lambda data: data["people_results"][0].pop("left_open"), "whose answers people left open. Make it again")
    refused(lambda data: data["people_results"][0].update(left_open={"run_a1": "open", "run_b1": "solved"}), "damaged")
    nobody = {"people": 0, "reason": "undecided", "solved": None, "failed_points": {}, "points": {}}
    for found in (None, {"run_a1": "open"}, {"run_a1": "solved", "run_b1": "solved"}, {"run_a1": "open", "run_b1": "?"}):
        refused(lambda data, found=found: data["people_results"][0].update(nobody, left_open=found), "damaged")
    refused(lambda data: data.update(analysis="verdict"), "isn't a report.json")
    refused(lambda data: data["people_results"].append(data["people_results"][0]), "damaged")
    refused(lambda data: data["people_results"][0].update(people=0), "damaged")
    refused(lambda data: data["people_results"][0]["solved"].update(run_a1=5), "damaged")
    refused(lambda data: data["people_results"][0].update(record_id="other"), "names tasks that run_a1 doesn't have")
    with pytest.raises(ConfigurationError, match="Use either"):
        by_people(manager, report, review=report)
    refused(lambda data: data["sampling"].update(method="picked_by_hand"), "drawn in an unknown way")
    refused(lambda data: data["people_results"][0].update(reason="split"), "damaged")
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="isn't a JSON file"):
        by_people(manager, broken)


def test_review_report_offers_the_verdict_only_without_a_judge(tmp_path, capsys):
    manager = two_runs(tmp_path, 10, set(), {1}, judge=True)
    mark(manager, tmp_path, {"ana": one_person})
    assert "--people" not in capsys.readouterr().out


# --- one task, and marking that isn't finished ------------------------------------------------


def test_one_task_shows_each_point_as_the_person_marked_it(tmp_path):
    manager = two_runs(tmp_path, 1, {0}, set())
    page = render_verdict(by_people(manager, mark(manager, tmp_path, {"ana": one_person})), "markdown")
    assert "**model-b solved this task, and model-a didn't.** One task can't show which model is better." in page
    assert "| Point of the checklist | model-b | model-a |" in page
    assert "| Says what the shop will do next | kept | kept |" in page
    assert "| Gives the time as 5 to 7 working days | kept | missed |" in page
    assert "| Task solved | yes | no |" in page and "can't be compared" not in page


def test_a_few_tasks_with_an_empty_reply_and_a_point_left_open(tmp_path):
    manager = ExperimentManager(tmp_path / "exp")
    tasks = ex.write_tasks(tmp_path / "tasks.jsonl", 2)
    for run, answers in (("run_a1", {"support_000": "  ", "support_001": ex.SOLVED}), ("run_b1", ex.replies(2, ()))):
        ex.store_run(manager, tasks, run, ex.Invented(run, answers), metrics=("exact_match",))

    def unsure_about_tone(_prompt, answer, point):
        return "unsure" if point == "polite" else honest(answer, point)

    page = render_verdict(by_people(manager, mark(manager, tmp_path, {"ana": unsure_about_tone})), "markdown")
    assert "| Says what the shop will do next | kept | no usable reply |" in page
    assert "| Polite and easy to read | not marked | not marked |" in page


def test_marking_that_is_not_finished_is_said_first(tmp_path):
    manager = two_runs(tmp_path, 15, {1}, {2})
    seen = 0

    def person(_prompt, answer, point):
        """Fills in the first 20 answers of the sheet, with 4 points each."""
        nonlocal seen
        seen += 1
        return honest(answer, point) if seen <= 20 * 4 else ""

    payload = by_people(manager, mark(manager, tmp_path, {"ana": person}))
    page = render_verdict(payload, "markdown")
    compared = payload["tasks_compared"]
    said = f"Marking isn't finished: 20 of 30 answers are marked. This result is about {compared} of the 15 tasks. Finish " \
        "before you decide. Stopping as soon as a result shows finds a better model by luck too often."
    assert payload["notices"] == [said] and result_in_short(payload) == f"{said}\n{' '.join(payload['sentences'])}"
    assert 0 < compared < 15 and page.index(said) < page.index("Not settled yet")
    assert "without a result" not in page
    # The sheet is in random order, so the end that nobody got to says nothing about a model.
    assert payload["missing"] is None and payload["people"]["tasks_left_open"] == 0


def test_two_people_who_have_not_finished(tmp_path):
    manager = two_runs(tmp_path, 10, {1}, {2})
    first = "When do I get the second payment back?"

    def person(prompt, answer, point):
        return "" if first in prompt else honest(answer, point)

    page = render_verdict(by_people(manager, mark(manager, tmp_path, {"ana": person, "bo": person})), "markdown")
    assert "Marking isn't finished: on 3 of the 10 tasks, nobody has marked every model's answer. This result is about the others " \
        "only. Finish before you decide." in page


def test_no_folder_is_shown_and_the_marks_are_never_replaced(tmp_path, capsys):
    home = tmp_path / "jane-doe"
    home.mkdir()
    manager = two_runs(home, 10, {1}, {2})
    report = mark(manager, home, {"ana": one_person})
    options = ["verdict", "--runs", *RUNS, "--experiments-dir", str(manager.root), "--gap", "0.1", "--resamples", "200",
               "--people", str(report)]
    for name in ("page.md", "page.html", "page.json"):
        assert main([*options, "--output", str(tmp_path / name)]) == 0
        assert "jane-doe" not in (tmp_path / name).read_text(encoding="utf-8")
    before = report.read_bytes()
    assert main([*options, "--output", str(report), "--overwrite"]) == 2
    assert "never replaced" in capsys.readouterr().err and report.read_bytes() == before
