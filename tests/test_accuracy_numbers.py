"""``accuracy`` and numbers: 12 isn't in "12.5", in no command, and results from before that are never mixed in."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.cli import main
from openbench.dataset import DatasetRecord
from openbench.evaluator import ItemEvaluationResult, ResponseItem, number_notes
from openbench.experiments import ExperimentManager
from openbench.metrics import AccuracyMetric, KeywordCoverageMetric
from openbench.metrics._numbers import Reading, contains, read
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
    ("12", "10\u201312"), ("12", "12, 13"), ("12", "(12,13)"), ("12", "so it is 12.\nnext"), ("12", "12.5 no, 12"),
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
    ("12", "(12,5)"), ("12", "12 500"), ("12", "12:30"), ("12", "Step 12"),
])
def test_what_is_found_as_before(expected, reply):
    """Words, and numbers with two meanings, which are named."""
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


# --- numbers that are written in an unclear way --------------------------------------------------

THIN, NO_BREAK = "\u202f", "\u00a0"
#: What the sample answer is, what the reply says, whether that is right, and how the number was read.
GUESSED = [
    # The same digits as in the sample answer: a list of just these two numbers would be no answer to it.
    ("12.5", "12,5", True, {"12,5": "12.5"}), ("12.5", "Die Antwort ist 12,5.", True, {"12,5": "12.5"}),
    ("0.5", "x = 0,5", True, {"0,5": "0.5"}), ("-12.5", f"{MINUS}12,5", True, {"12,5": "12.5"}),
    ("12,5", "12.5", True, {"12,5": "12.5"}), ("12500", "12 500", True, {"12 500": "12500"}),
    ("12 500", "12500", True, {"12 500": "12500"}), ("5 000", "5,000", True, {"5 000": "5000"}),
    # A percent sign, a currency or a unit belongs to one number.
    ("12.5", "12,5 %", True, {"12,5": "12.5"}), ("12", "12,5 %", False, {"12,5": "12.5"}), ("12", f"{EURO}12,5", False, {"12,5": "12.5"}),
    ("1", "It took 1,5 h.", False, {"1,5": "1.5"}),
    # Nobody writes the number 05 or 000 in a list.
    ("12", "12,05", False, {"12,05": "12.05"}), ("12", "12 000", False, {"12 000": "12000"}), ("12000", "12 000", True, {"12 000": "12000"}),
    # A reply that writes one number with a decimal comma writes them all that way.
    ("12", "7,05 + 5,45 = 12,5", False, {"12,5": "12.5"}),
    # 12,5 alone is a decimal, and so are several of them. A real list without a space counts as wrong too.
    ("12", "12,5", False, {"12,5": "12.5"}), ("5", "x = 0,5", False, {"0,5": "0.5"}), ("12", "12,13", False, {"12,13": "12.13"}),
    ("2", "Sections 1,2", False, {"1,2": "1.2"}), ("12", "12,5 or 12,7", False, {"12,5": "12.5", "12,7": "12.7"}),
    ("x = 12", "x = 12,5", False, {"12,5": "12.5"}), ("-12", "-12,5", False, {"12,5": "12.5"}),
    # Thousands and decimals in one number, or thousands twice.
    ("1250.5", "1.250,5", True, {"1.250,5": "1250.5"}), ("1250000", "1.250.000", True, {"1.250.000": "1250000"}),
    # No-break and narrow spaces stand inside a number.
    ("12500", f"12{THIN}500", True, {"12 500": "12500"}), ("12", f"12{NO_BREAK}500", False, {"12 500": "12500"}),
]
#: Two meanings, of which one is right. The reply is scored as it is written.
UNCLEAR = [
    ("12", "(12,5)", True, "12,5"), ("12", "[12,5]", True, "12,5"), ("12.5", "(12,5)", False, "12,5"), ("12", "12,5000", True, "12,5000"),
    ("5", "May 5,2024", True, "5,2024"),
    ("12", "12 500", True, "12 500"), ("424", "424 399", True, "424 399"), ("12000", "12.000", False, "12.000"),
    ("12", "12.000", True, "12.000"), ("12.500", "12,500", False, "12,500"), ("120", "120,130", False, "120,130"),
    ("12", "At 12:30.", True, "12:30"), ("12", "See Step 12.", True, "step 12"),
]
#: One meaning as it is written, or none that would change anything.
PLAIN = [
    ("12", "12.", True), ("1250", "1,250", True), ("1250", "$1,250.00", True), ("100000", "1,00,000", True), ("12", "12,0", True),
    ("12", "Not 12,5 but 12", True), ("12", "12, 5", True), ("12", "12,5,7", True), ("12,5", "12,5", True), ("5,7", "3; 5,7", True), ("12,5 %", "12,5 %", True), ("12 000", "12 000", True), ("12:30", "12:30", True),
    ("Step 12", "Step 12", True), ("7", "12,5", False), ("12", "Step 1: 12", True), ("2", "1,2,3", True), ("Paris", "Paris, 12,5", True),
    ("12", "12", True), ("2024", "24.12.2024", True), ("(3,4)", "(3,4)", True), ("13", "12,5", False),
    ("5", "12,5km", False),
]


def details(expected: str, reply: str, metric: AccuracyMetric | None = None, **metadata):
    result = (metric or AccuracyMetric()).compute_item(record(expected, **metadata), reply)
    return result.passed, result.details.get("numbers_guessed"), result.details.get("numbers_unclear")


@pytest.mark.parametrize("rule", ["exact_or_substring", "word_boundary"])
@pytest.mark.parametrize(("expected", "reply", "right", "read_as"), GUESSED, ids=range(len(GUESSED)))
def test_a_number_with_one_meaning_is_read_and_the_result_says_so(expected, reply, right, read_as, rule):
    assert details(expected, reply, AccuracyMetric(rule=rule)) == (right, read_as, None)


@pytest.mark.parametrize(("expected", "reply", "right", "named"), UNCLEAR, ids=range(len(UNCLEAR)))
def test_a_number_with_two_meanings_is_named_and_not_guessed(expected, reply, right, named):
    assert details(expected, reply) == (right, None, [named])


@pytest.mark.parametrize(("expected", "reply", "right"), PLAIN, ids=range(len(PLAIN)))
def test_nothing_is_said_where_nothing_is_unclear(expected, reply, right):
    assert details(expected, reply) == (right, None, None)


def test_the_note_says_how_many_answers_a_guess_made_wrong():
    def note(*pairs: tuple[str, str]) -> str:
        items = [
            ItemEvaluationResult(f"t{i}", "c", "easy", "Q", expected, reply, "evaluated",
                                 metrics={"accuracy": AccuracyMetric().compute_item(record(expected), reply)})
            for i, (expected, reply) in enumerate(pairs)
        ]
        return " ".join(number_notes(items))

    both = note(("12.5", "12,5"), ("12", "12,13"), ("12", "12"))
    assert 'in 2 answers, such as "12,13", read as 12.13 (task t1). 1 of them counts as wrong because of that.' in both
    assert 'in 1 answer, such as "12,5", read as 12.5 (task t0). That answer counts as wrong because of that.' in note(("12", "12,5"))
    assert "as wrong" not in note(("12.5", "12,5"))


def test_only_the_rules_that_look_inside_a_reply_guess():
    assert details("12.5", "12,5", AccuracyMetric(rule="exact_only")) == (False, None, None)
    assert details("12.5", "12,5", disallow_substring=True) == (False, None, None)
    assert details("a dozen and a half", "12,5", accepted_answers=["12.5"]) == (True, {"12,5": "12.5"}, None)


def test_a_guess_rarely_helps_a_wrong_answer_and_takes_more_away():
    """Each number beside each other one, in each way of writing: a wrong reply counts as right less often than without."""
    values = [*range(1, 30), 120, 130, 250, 300, 500, 1200, 1250, 12000, 12500, 120000, *(n / 10 for n in range(5, 300, 7)), 0.05, 1.25, 12.05]

    def written(value: float) -> list[str]:
        whole, _, rest = f"{value:g}".partition(".")
        if "e" in whole:
            return []
        groups = f"{int(whole):,}"
        return list(dict.fromkeys(
            [whole + (f".{rest}" if rest else ""), groups + (f".{rest}" if rest else ""), groups.replace(",", ".") + (f",{rest}" if rest else ""),
             groups.replace(",", " ") + (f",{rest}" if rest else "")]))

    before = after = helped = 0
    for value in values:
        expected = written(value)[:1]
        for other in values:
            for reply in written(other) if other != value else ():
                for answer in expected:
                    was, now = contains(answer, reply, whole_words=True), read(answer, reply).found
                    before, after, helped = before + was, after + now, helped + (now and not was)
    assert (helped, after < before) == (0, True)
    assert all(read(written(v)[0], text).found or read(written(v)[0], text).unclear for v in values for text in written(v))


@pytest.mark.parametrize("reply", ["12,5 " * 40_000, "12,5 % " * 30_000, "12 000, " * 25_000, "12 500 " * 30_000, "12:30 " * 30_000,
                                   "123 " * 50_000, "1.234." * 30_000, "step 12 " * 25_000, f"12{THIN}500 " * 30_000],
                         ids=["commas", "units", "zeros", "spaces", "times", "triples", "points", "steps", "thin"])
def test_a_long_reply_of_unclear_numbers_takes_no_time(reply):
    started = time.perf_counter()
    for expected in ("12", "12.5", "12500"):
        solved(expected, reply)
    assert time.perf_counter() - started < 5


# --- keywords --------------------------------------------------------------------------------


@pytest.mark.parametrize(("keyword", "reply", "found"), [
    ("12", "It is 12.", True), ("12", "It is 120.", False), ("12", "112", False), ("5", "5,000", False), ("5", "5.5", False), ("5", "-5", False),
    ("5000", "5,000", True), ("12", "12kg", True), ("12", "v12", True), ("5 km", "5 kms", True), ("5 km", "15 km", False), ("2", "1/2", True),
    ("GPT-4", "GPT-40", False), ("GPT-4", "GPT-4o", True), ("encrypt", "encryption", True), ("o(1)", "O(1)", True), ("12", "120 or 12", True),
])
def test_a_keyword_that_is_a_number_has_to_be_a_whole_one(keyword, reply, found):
    result = KeywordCoverageMetric().compute_item(record("x", keywords=[keyword]), reply)
    assert (result.score, result.details["matched_keywords"]) == ((1.0, [keyword]) if found else (0.0, []))
    inside = not found and keyword in reply
    assert result.details.get("numbers_inside_others") == ([keyword] if inside else None)


def test_keywords_without_a_number_keep_the_version():
    metric = KeywordCoverageMetric()
    metric.check_records([record("Paris"), record("x", keywords=["H2O", "salt"])])
    assert metric.version == "0.1.0"
    metric.check_records([record("Paris"), record("x", keywords=["12"])])
    assert metric.version == "0.2.0"
    metric.check_records([record("Paris")])
    assert metric.version == "0.1.0"


# --- the version -----------------------------------------------------------------------------


@pytest.mark.parametrize(("version", "expected", "metadata"), [
    ("0.1.0", "Paris", {}), ("0.1.0", "H2O", {}), ("0.2.0", "Paris", {"accepted_answers": ["Lutetia"]}),
    ("0.4.0", "12", {}), ("0.4.0", "5 km", {}), ("0.4.0", "GPT-4", {}), ("0.4.0", "$5", {}), ("0.4.0", f"{MINUS}5", {}),
    ("0.4.0", "It costs 5.", {}),
    ("0.4.0", "a dozen", {"accepted_answers": ["12"]}),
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
    assert bare.version == "0.4.0"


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

    monkeypatch.setattr("openbench.metrics.accuracy.read", lambda expected, response: Reading(
        re.search(rf"\b{re.escape(expected)}\b", response) is not None))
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
        assert "0.1.0" in (said := capsys.readouterr().err) and "0.4.0" in said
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
