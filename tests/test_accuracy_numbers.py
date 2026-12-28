"""``accuracy`` and numbers: 12 isn't in "12.5", in no command, and results from before that are never mixed in."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.cli import main
from openbench.dataset import DatasetRecord
from openbench.evaluator import ResponseItem
from openbench.experiments import ExperimentManager
from openbench.metrics import AccuracyMetric
from openbench.metrics.normalization import NormalizationConfig

MINUS, EN_DASH, RUPEE, EURO = "\u2212", "\u2013", "\u20b9", "\u20ac"


def record(expected: str, **metadata) -> DatasetRecord:
    return DatasetRecord("a", "math", "How many?", expected, metadata=metadata)


def solved(expected: str, reply: str, metric: AccuracyMetric | None = None, **metadata) -> bool:
    return (metric or AccuracyMetric()).compute_item(record(expected, **metadata), reply).passed


# --- one reply --------------------------------------------------------------------------------

RIGHT = [
    ("12", "12"), ("12", "The answer is 12."), ("12", "**12**"), ("12", "x=12"), ("12", "$12"), ("12", "$12$"),
    ("12", "\\boxed{12}"), ("12", f"{RUPEE}12"), ("12", "12%"), ("12", "(12)"), ("12", "12, not 12.5"),
    ("12", "Not 12.5 but 12"), ("12", "12.5 - 0.5 = 12"), ("12", "12..."),
    # The same number with nothing but zeros behind the point.
    ("12", "12.0"), ("12", "$12.00"), ("12", "It is 12.0."),
    # Lists, ranges and dates.
    ("12", "1,2,12"), ("12", "10,11,12"), ("12", "12,13,14"), ("2", "1,2,3"), ("12", "1, 2, 12"), ("12", "3-12"),
    ("12", f"3{EN_DASH}12"), ("12", "3 - 12"), ("12", "- 12 apples"), ("4", "x-4"), ("2024", "In 2024, 300 people"),
    ("2024", "2024-05-01"), ("5", "2/5/2024"), ("05", "01/05/2024"), ("2024", "01/05/2024"), ("12", "12/05/2024"),
    # Thousands with and without commas, in both ways of grouping.
    ("1250", "1,250"), ("1,250", "1250"), ("1250", "$1,250.00"), ("100000", f"{RUPEE}1,00,000"), ("1,00,000", "100,000"),
    ("1234567", "12,34,567"), ("5,000 km", "5000 km"),
    # A minus sign and a hyphen are the same.
    ("-5", "-5"), ("-5", f"{MINUS}5"), (f"{MINUS}5", "-5"), ("-5", "x=-5"), ("-1,250", f"{MINUS}1250"),
    # Answers with more than a number.
    ("3/4", "It is 3/4."), ("0.5", "0.5"), ("50%", "50%"), ("$5", "It costs $5."), ("5 apples", "5 apples"),
    ("GPT-4", "It is GPT-4."), ("covid-19", "COVID\u201119"), ("3-5", f"3{EN_DASH}5"), ("1.2.3", "v 1.2.3"),
    ("1,2,3", "1,2,3"), ("(3,4)", "(3,4)"), ("H2O", "H2O2 is not H2O."),
    # More of the same, one of each kind of text around a number.
    ("12", "12."), ("12", "12.00."), ("-10", "-10"), ("-10", "is -10."), ("12", "10-12"), ("10", "10-12"),
    ("12", "10\u201312"), ("12", "12, 13"), ("12", "12,13"), ("12", "so it is 12.\nnext"), ("12", "12.5 no, 12"),
    ("24", "24.12.2024"), ("12", "24.12.2024"), ("2024", "24.12.2024"), ("2024", "2024-12-24"), ("24", "2024-12-24"),
    ("5,000", "5,000"), ("1,50,000", "1,50,000"), ("5,000", "$5,000."), ("0.5", "is 0.5."), ("3.1", "python 3.1.2"),
    ("5", "1.2.5"), ("5", "version 5.0"), ("10", "x-10"), ("12", "10%-12%"), ("12", "well--12"), ("12", "(3,12)"),
    ("co2", "it's co2."), ("42", "...42"), ("42", "answer:42"), ("42", "42!"), ("42", "42/42"), ("1.5", "1.5, 2"),
    ("9:30", "at 9:30."), ("100", "100, 200"), ("5", "a) 5, b) 6"), ("10", "- 10"), ("12", "12:30"), ("12", "= 12"),
    ("3", "1. 2\n2. 3"), ("3", "2.3.1"), ("1234", "1234,567"), ("500", "1,2,500"), ("1", "1,2,500"), ("1.0", "1.0"),
    ("12", "ans=12."), ("7", "4+3=7"), ("400", "20*20=400.0"), ("1.2", "1.2.3"), ("1/2", "1/2"), ("1/2", "1. 1/2"),
    ("5", "5/5"), ("12", "12.0,13"),
    # Sample answers with a full stop.
    ("5.", "The answer is 5."), ("$5.", "$5. That is all."), ("5.", "5.0"), ("5.", "It is 5.00."), ("It costs 5.", "It costs 5."),
]
WRONG = [
    ("12", "The answer is 12.5"), ("12", "12.05"), ("12", "1.12"), ("12", ".12"), ("12", "12.000.000"), ("12", "112"),
    ("5", "0.5"), ("5", "4.5"), ("3", "3.14159"), ("3.14", "3.14159"), ("3.14", "13.14"),
    ("5", "5,000"), ("50", "1,50,000"), ("1", "1,00,000"), ("234", "1,234"), ("000", "1,000"), ("34", "12,34,567"),
    ("1,000", "1,000,000"), ("1,000", "21,000"), ("1000", "1,000.5"),
    ("10", "-10"), ("10", "The answer is -10"), ("10", "x=-10"), ("10", "(-10)"), ("10", f"{MINUS}10"), ("10", f"{EN_DASH}10"),
    ("10", "-$10"), ("10", f"-{EURO}10"), ("0.5", "-0.5"), ("-5", "5"), ("-5", "10-5"), ("-5", "-5.5"), ("-5", "-5,000"),
    ("3", "3/4"), ("4", "3/4"), ("90", "90/100"), ("3/4", "13/4"), ("3/4", "3/40"),
    ("50%", "150%"), ("50%", "0.50%"), ("50%", "-50%"), ("$5", "$5.50"), ("$5", "$5,000"), ("$5", "-$5"),
    ("5 apples", "2.5 apples"), ("5 apples", "-5 apples"), ("5 apples", "15 apples"), ("12 km", "1,012 km"),
    ("GPT-4", "GPT-4.5"), ("Room 12", "Room 12.5"), ("24", "24.12"), ("5", "3/5 km"), ("5 km", "3/5 km"),
    ("12", "10/12"), ("7", "5%, -7%"),
    # Digits of another script.
    ("\u0967\u0968", "\u0967\u0968.\u096b"), ("\u0967\u0968", "-\u0967\u0968"),
    # More of the same.
    ("10", "the answer is -10."), ("10", "**-10**"), ("10", "x = -10"), ("10", "\"-10\""), ("12", "12.50"),
    ("12", "$12.75"), ("000", "5,000"), ("500", "1,500"), ("500", "it is 12,500."), ("5,000", "5,000,000"),
    ("50,000", "1,50,000"), ("5", ".5"), ("5", "is .5"), ("3 apples", "1.3 apples"), ("12", "12,345"),
    ("12", "12,34,567"), ("-10", "-10.5"), ("7", "7.25%"), ("x = 5", "x = 5.5"), ("10", "a \u201310 b"),
    ("999", "1,999,000"), ("999", "999,999"), ("5", "15.5 and 5.5"), ("1/2", "3 1/2"), ("3/4", "1 3/4"),
    ("1", "1.234,56"), ("12", "12.000,50"),
    # Sample answers with a full stop.
    ("5.", "5.5"), ("$5.", "$5.75"), ("It costs 5.", "It costs 5.50"), ("5.", "15."), ("5.", "-5."), ("5.", "5.000.000"), ("5.", "5.05"), ("5.", "5.000,50"),
]


@pytest.mark.parametrize("rule", ["exact_or_substring", "word_boundary"])
@pytest.mark.parametrize(("expected", "reply"), RIGHT, ids=range(len(RIGHT)))
def test_a_reply_that_gives_the_number_is_right(expected, reply, rule):
    assert solved(expected, reply, AccuracyMetric(rule=rule))


@pytest.mark.parametrize("rule", ["exact_or_substring", "word_boundary"])
@pytest.mark.parametrize(("expected", "reply"), WRONG, ids=range(len(WRONG)))
def test_a_number_inside_another_one_is_wrong(expected, reply, rule):
    assert not solved(expected, reply, AccuracyMetric(rule=rule))


@pytest.mark.parametrize(("expected", "reply"), [
    ("Paris", "It is not Paris"), ("cat", "The cat."), ("carbon dioxide", "Carbon dioxide, CO2"), ("yes", "yes, 12.5"),
    ("12", "12,5"), ("12", "12 000"), ("12", "12:30"), ("12", "Step 12"),
])
def test_what_is_found_as_before(expected, reply):
    """Words, and the known limits in the docs: no rule can tell what these numbers mean."""
    assert solved(expected, reply)


def test_the_text_is_compared_after_the_clean_up_that_was_chosen():
    lines = AccuracyMetric(normalization=NormalizationConfig(collapse_whitespace=False))
    assert solved("5", "It was 3.\n5\n", lines) and solved("5", "-\n5", lines)
    bare = AccuracyMetric(normalization=NormalizationConfig(strip_punctuation=True))
    assert solved("(12)", "It is 12", bare)


def test_accepted_answers_follow_the_same_rule():
    assert solved("a dozen", "It is 12.", accepted_answers=["12"])
    assert not solved("a dozen", "It is 12.5.", accepted_answers=["12"])


@pytest.mark.parametrize("reply", ["1," * 100_000, "1,234," * 30_000, "-" * 200_000, "12.5 " * 40_000, "1/" * 100_000, "9" * 200_000],
                         ids=["list", "thousands", "minus", "decimals", "slashes", "digits"])
def test_a_long_reply_takes_no_time(reply):
    started = time.perf_counter()
    solved("12", reply)
    solved("1,234", reply)
    assert time.perf_counter() - started < 5


# --- the version -----------------------------------------------------------------------------


@pytest.mark.parametrize(("version", "expected", "metadata"), [
    ("0.1.0", "Paris", {}), ("0.1.0", "H2O", {}), ("0.2.0", "Paris", {"accepted_answers": ["Lutetia"]}),
    ("0.3.0", "12", {}), ("0.3.0", "5 km", {}), ("0.3.0", "GPT-4", {}), ("0.3.0", "$5", {}), ("0.3.0", f"{MINUS}5", {}),
    ("0.3.0", "It costs 5.", {}),
    ("0.3.0", "a dozen", {"accepted_answers": ["12"]}),
    ("0.1.0", "12", {"disallow_substring": True}),  # only a full match counts there, as before
])
def test_only_tasks_that_are_scored_differently_get_the_new_version(version, expected, metadata):
    metric = AccuracyMetric()
    metric.check_records([record("Rome"), record(expected, **metadata)])
    assert metric.version == version
    metric.check_records([record("Rome")])
    assert metric.version == "0.1.0"


def test_the_version_follows_the_rule_and_the_text_that_is_compared():
    exact = AccuracyMetric(rule="exact_only")
    exact.check_records([record("12")])
    assert exact.version == "0.1.0"
    bare = AccuracyMetric(normalization=NormalizationConfig(strip_punctuation=True))
    bare.check_records([record("(ab 12)")])
    assert bare.version == "0.3.0"


# --- the commands ----------------------------------------------------------------------------

TASKS = 40
REPLIES = {"right": "The answer is {}.", "plain": "**{}**", "decimals": "The answer is {}.5", "minus": "It is -{}.", "thousands": "{},000"}
asked: list[str] = []


class Numbers(BaseModelAdapter):
    """Each model gives the right number in its own way, or one that only contains it."""

    provider_name = "numbers"

    def generate_one(self, record) -> ResponseItem:
        asked.append(self.model_name)
        return ResponseItem(record.id, REPLIES[self.model_name].format(record.expected_answer), 1.0)


@pytest.fixture
def tasks(monkeypatch, tmp_path) -> str:
    monkeypatch.setitem(PROVIDER_REGISTRY, "numbers", Numbers)
    monkeypatch.chdir(tmp_path)
    asked.clear()
    rows = [{"id": f"t{i:02d}", "category": "math", "prompt": f"What is {i} plus 100?", "expected_answer": str(i + 100)}
            for i in range(TASKS)]
    Path("tasks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return "tasks.jsonl"


def pick(tasks: str, *models: str) -> int:
    return main(["pick", "--tasks", tasks, "--provider", "numbers", "--models", *models, "--gap", "0.2"])


def as_before(monkeypatch) -> None:
    """Score as v0.5.2 did: a plain word boundary, and version 0.1.0."""
    import re

    monkeypatch.setattr(AccuracyMetric, "_bounded_contains", staticmethod(
        lambda expected, response: re.search(rf"\b{re.escape(expected)}\b", response) is not None))
    monkeypatch.setattr(AccuracyMetric, "check_records", lambda self, records: None)


@pytest.mark.parametrize("wrong", ["decimals", "minus", "thousands"])
def test_pick_names_the_model_that_is_right(tasks, capsys, wrong):
    assert pick(tasks, "right", wrong) == 0
    assert f"right solved more of these tasks: {TASKS} of {TASKS}, against 0 for {wrong}." in capsys.readouterr().out


def test_pick_calls_two_right_models_tied(tasks, capsys):
    assert pick(tasks, "right", "plain") == 0
    assert "are tied on these tasks" in capsys.readouterr().out


def test_a_suite_fails_a_candidate_whose_numbers_are_wrong(tasks, capsys):
    models = [{"id": name, "provider": "numbers", "model": name} for name in ("right", "plain", "thousands")]
    Path("suite.json").write_text(json.dumps({
        "suite_version": 1, "name": "sums", "tasks": tasks, "gap": 0.2, "baseline": "right", "models": models,
    }), encoding="utf-8")
    assert main(["suite", "run", "suite.json"]) == 0
    capsys.readouterr()
    assert main(["suite", "report", "suite.json", "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert {m["label"].split()[0]: m["solved"] for m in report["models"]} == {"right": TASKS, "plain": TASKS, "thousands": 0}
    assert main(["suite", "check", "suite.json", "--format", "json"]) == 1
    rows = json.loads(capsys.readouterr().out)["candidates"]
    assert {row["model"]: row["result"] for row in rows} == {"plain": "no_worse", "thousands": "worse"}


def test_imported_answers_are_scored_in_the_same_way(tasks, capsys):
    rows = [{"id": f"t{i:02d}", "model": name, "answer": REPLIES[name].format(i + 100)}
            for i in range(TASKS) for name in ("right", "decimals")]
    Path("answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert main(["import-answers", "answers.jsonl", "--format", "jsonl", "--tasks", tasks]) == 0
    runs = {run.model_name: run for run in ExperimentManager().list_runs()}
    assert {name: run.aggregate_scores["accuracy"] for name, run in runs.items()} == {"right": 1.0, "decimals": 0.0}
    capsys.readouterr()
    assert main(["verdict", "--runs", *(run.run_id for run in runs.values()), "--metric", "accuracy", "--gap", "0.2"]) == 0
    assert "right solved more of these tasks" in capsys.readouterr().out


# --- results from before ---------------------------------------------------------------------


def test_pick_scores_older_answers_again_without_asking_for_them(tasks, capsys, monkeypatch):
    with monkeypatch.context() as patch:
        as_before(patch)
        assert pick(tasks, "right", "decimals") == 0
        assert "are tied on these tasks" in capsys.readouterr().out
    asked.clear()
    assert pick(tasks, "right", "decimals") == 0
    assert "right solved more of these tasks" in capsys.readouterr().out
    assert not asked


def test_older_results_are_never_compared_without_a_word(tasks, capsys, monkeypatch):
    def run(model: str) -> str:
        assert main(["run", "--dataset", tasks, "--provider", "numbers", "--model", model, "--metrics", "accuracy"]) == 0
        capsys.readouterr()
        (stored,) = [r for r in ExperimentManager().list_runs() if r.model_name == model]
        return stored.run_id

    with monkeypatch.context() as patch:
        as_before(patch)
        older = run("decimals")
    newer = run("right")
    for command in (["verdict", "--metric", "accuracy", "--gap", "0.2"], ["analyze"], ["rank", "--metric", "accuracy"]):
        assert main([*command, "--runs", older, newer]) == 1
        assert "0.1.0" in (said := capsys.readouterr().err) and "0.3.0" in said
    files = [str(Path("experiments", run_id, "evaluation.json")) for run_id in (older, newer)]
    assert main(["runs", "compare", older, newer]) == 0
    assert "marked by different versions of the metric" in capsys.readouterr().out
    assert main(["compare", "--results", *files, "--output", "side.md"]) == 0
    assert "marked by different versions of the metric" in Path("side.md").read_text(encoding="utf-8")


# --- the note in the plan --------------------------------------------------------------------


def test_the_plan_names_number_match_only_when_every_answer_is_a_number(tasks, capsys):
    def plan(*words: str) -> str:
        assert main(["pick", "--tasks", tasks, "--provider", "numbers", "--models", "right", "plain", "--dry-run", *words]) == 0
        return " ".join(capsys.readouterr().out.split())

    note = "Note: Every sample answer is a number. The metric number_match compares numbers by value"
    assert note in plan()
    assert note not in plan("--metric", "number_match")
    with open(tasks, "a", encoding="utf-8") as file:
        file.write(json.dumps({"id": "word", "category": "math", "prompt": "Capital?", "expected_answer": "Paris"}) + "\n")
    assert note not in plan()
