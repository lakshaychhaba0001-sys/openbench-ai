"""``openbench suite check``: fail when a candidate is worse than the baseline (#425).

The models are fake ones from the provider registry. Nothing uses the network.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
import random
import re
import shlex
import shutil
from collections import Counter
from pathlib import Path

import pytest

from openbench import gate
from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.cli import build_parser, main
from openbench.evaluator import ResponseItem
from openbench.exceptions import ConfigurationError
from openbench.experiments import ExperimentManager
from openbench.gate import (
    BETTER,
    NO_WORSE,
    NOT_SETTLED,
    WORSE,
    ask_both_ways,
    compare_with_baseline,
    describe_row,
    what_it_rests_on,
)
from openbench.stats import binary_exact_p_lower
from openbench.suite import open_suite, suite_check
from openbench.timed_match import PatternTimeoutError
from openbench.verdict import decide

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "github_actions"
WORKFLOW = EXAMPLE / "openbench-eval.yml"

# --- the two tests ----------------------------------------------------------------------------


def counts(n: int, lost: int, won: int = 0, *, unmarked: int = 0) -> dict[str, dict[int, float | None]]:
    """A baseline that alone solved ``lost`` tasks and a candidate that alone solved ``won``. Both
    solved the rest. The candidate has no result for ``unmarked`` more tasks, which the baseline solved."""
    base = {t: float(not lost <= t < lost + won) for t in range(n)}
    new: dict[int, float | None] = {t: float(t >= lost) for t in range(n)}
    base.update({n + i: 1.0 for i in range(unmarked)})
    new.update({n + i: None for i in range(unmarked)})
    return {"base": base, "new": new}


def row(*args, gap: float = 0.1, **kwargs) -> dict:
    return compare_with_baseline(counts(*args, **kwargs), baseline="base", gap=gap)[0]


@pytest.mark.parametrize(("n", "lost", "won", "result"), [
    (60, 19, 4, WORSE), (60, 4, 19, BETTER), (30, 0, 0, NO_WORSE), (28, 0, 0, NOT_SETTLED), (30, 1, 0, NOT_SETTLED),
    (200, 17, 14, NO_WORSE), (20, 4, 1, NOT_SETTLED),
])
def test_known_cases(n, lost, won, result):
    assert row(n, lost, won)["result"] == result


@pytest.mark.parametrize(("lost", "won"), [(5, 0), (4, 1), (19, 4), (3, 3), (0, 6), (0, 0), (12, 20)])
def test_the_p_value_of_worse_is_the_upper_binomial_tail(lost, won):
    m = lost + won
    tail = sum(math.comb(m, k) for k in range(lost, m + 1)) / 2**m
    assert row(60, lost, won)["p_worse"] == pytest.approx(tail, rel=1e-12)


def test_the_p_value_of_no_worse_is_one_side_of_the_tie_test():
    found = row(60, 2, 3, gap=0.2)
    assert found["p_no_worse"] == pytest.approx(binary_exact_p_lower(3, 2, 60, -0.2).p_value, abs=1e-3)
    # With nothing lost and nothing won, it is the chance to see no loss in n tasks at a loss of the gap.
    assert row(30, 0, 0)["p_no_worse"] == pytest.approx(0.9**30, abs=1e-3)


def test_a_loss_smaller_than_the_gap_that_isnt_ruled_out_is_worse_and_says_so():
    found = row(100, 8, 1)
    assert found["result"] == WORSE
    text = describe_row(found, name="new", baseline="base", gap=0.1, alpha=0.05)
    assert "The loss seen here is smaller than 10 percentage points" in text


def test_the_check_never_contradicts_the_verdict():
    """Two models, every split of small tests: a tie or a win passes, and a lost comparison never does."""
    for n in (12, 30):
        for lost in range(0, 13, 3):
            for won in range(0, 13 - lost, 3):
                verdict = decide(counts(n, lost, won), gap=0.2, resamples=1)
                result = row(n, lost, won, gap=0.2)["result"]
                if verdict["outcome"] == "tied" or verdict["recommended"] == "new":
                    assert result in gate.PASSING, (n, lost, won)
                if verdict["recommended"] == "base" and verdict["outcome"] == "better":
                    assert result == WORSE, (n, lost, won)


def test_both_questions_are_adjusted_for_the_number_of_candidates():
    one = counts(60, 12, 3)
    alone = compare_with_baseline(one, baseline="base", gap=0.1)[0]
    three = compare_with_baseline(
        {**one, "same": one["base"], "also": one["base"]}, baseline="base", gap=0.1)
    assert alone["p_worse"] == pytest.approx(0.0176, abs=1e-4)
    assert three[0]["p_worse"] == pytest.approx(3 * alone["p_worse"])
    assert alone["result"] == WORSE and three[0]["result"] == NOT_SETTLED
    assert three[1]["p_no_worse"] == pytest.approx(3 * row(60, 0, 0)["p_no_worse"])
    assert [r["model"] for r in three] == ["new", "same", "also"]


def test_a_small_loss_that_is_more_than_luck_is_told():
    found = row(300, 16, 3)
    assert found["result"] == NO_WORSE and found["p_worse"] < 0.01
    text = told(counts(300, 16, 3))["new"]
    assert text.startswith("new isn't worse than base by 10 percentage points or more.")
    assert text.endswith("It is behind by a smaller amount. That is more than luck would explain.")


@pytest.mark.parametrize("candidates", [1, 2, 5])
def test_the_short_way_to_a_p_value_gives_the_same_decision(candidates):
    """The first, rough p-value is kept only where the exact one is on the same side of every level."""
    levels = [0.05 / k for k in range(1, candidates + 1)]
    kept = 0
    for lost, won in itertools.product(range(0, 9, 2), range(0, 5, 2)):
        exact = binary_exact_p_lower(won, lost, 40, -0.1).p_value
        found = gate._p_no_worse(lost, won, 40, 0.1, 0.05, candidates)
        assert exact - 1e-9 <= found <= exact + 1e-3 + 1e-9
        assert [found <= level for level in levels] == [exact <= level for level in levels]
        kept += found != exact
    assert kept > 5


def test_a_candidate_without_answers_still_counts_in_the_adjustment():
    rows = compare_with_baseline({**counts(60, 12, 3), "gone": {}}, baseline="base", gap=0.1)
    assert rows[0]["p_worse"] == pytest.approx(2 * row(60, 12, 3)["p_worse"])
    assert rows[1]["result"] == NOT_SETTLED and rows[1]["tasks"] == 0
    assert "no task has a result for both" in describe_row(rows[1], name="gone", baseline="base", gap=0.1, alpha=0.05)


def test_a_task_without_a_mark_cant_help_to_pass():
    assert row(40, 0, 0)["result"] == NO_WORSE
    found = row(37, 0, 0, unmarked=3)
    assert found["result"] == NOT_SETTLED and found["without_result"] == 3
    assert found["p_no_worse"] == pytest.approx(row(40, 3, 0)["p_no_worse"])
    assert found["p_worse"] == 1.0  # and it isn't held against the candidate as a loss either
    assert row(20, 0, 6, unmarked=6)["result"] != BETTER and row(20, 0, 6)["result"] == BETTER


def test_a_gap_that_cant_be_a_loss_isnt_counted_as_one():
    """The candidate is known to have solved, or the baseline to have missed, the task that is open."""
    solved = {t: 1.0 for t in range(40)}
    found, = compare_with_baseline(
        {"base": {**solved, 0: None, 1: 0.0}, "new": {**solved, 1: None}}, baseline="base", gap=0.1
    )
    assert (found["only_baseline"], found["only_baseline_most"]) == (0, 0)
    assert (found["only_candidate"], found["only_candidate_most"]) == (0, 2)
    assert found["result"] == NO_WORSE and found["without_result"] == 2


@pytest.mark.parametrize("gap", [0.1, 0.3])
def test_no_way_to_fill_the_gaps_changes_a_result(monkeypatch, gap):
    """Invented tests with up to 4 open results: every way to fill them agrees with what was said."""
    monkeypatch.setattr(gate, "_p_no_worse", functools.cache(gate._p_no_worse))
    rng, said = random.Random(425), Counter()
    for _ in range(80):
        n = rng.choice([12, 25, 40])
        solved = {m: rng.choice([0.3, 0.6, 0.9, 1.0]) for m in ("base", "new", "other")}
        full = {m: {t: float(rng.random() < p) for t in range(n)} for m, p in solved.items()}
        open_ = [(rng.choice(["base", "new"]), rng.randrange(n)) for _ in range(rng.randint(1, 4))]
        for model, task in open_:
            full[model][task] = None
        open_ = [(m, t) for m, row in full.items() for t, value in row.items() if value is None]
        before = [r["result"] for r in compare_with_baseline(full, baseline="base", gap=gap)]
        said.update(before)
        for values in itertools.product((0.0, 1.0), repeat=len(open_)):
            for (model, task), value in zip(open_, values, strict=True):
                full[model][task] = value
            for was, now in zip(before, compare_with_baseline(full, baseline="base", gap=gap), strict=True):
                allowed = {BETTER: {BETTER}, NO_WORSE: {BETTER, NO_WORSE}, WORSE: {WORSE}}
                assert was == NOT_SETTLED or now["result"] in allowed[was]
    assert min(said[BETTER], said[WORSE], said[NOT_SETTLED]) > 5


def test_above_500_tasks_only_a_better_candidate_passes():
    assert row(600, 0, 0)["result"] == NOT_SETTLED and row(600, 0, 0)["p_no_worse"] is None
    assert row(600, 10, 40)["result"] == BETTER
    assert row(600, 40, 10)["result"] == WORSE
    text = describe_row(row(600, 0, 0), name="new", baseline="base", gap=0.1, alpha=0.05)
    assert "With more than 500 tasks" in text


def test_the_advice_on_more_tasks_lets_an_equal_model_pass_most_of_the_time():
    found = row(30, 3, 3)
    n = 30 + found["more_tasks"]
    share = 7 / 32
    # Normal approximation of the power, without this module's own formula.
    z = 0.1 * math.sqrt(n / share)
    power = 0.5 * math.erfc((1.6449 - z) / math.sqrt(2))
    assert 0.79 <= power <= 0.85


# --- what the full report says about the same results ------------------------------------------

LUCK = "That is more than luck would explain."
ONE_QUESTION = "On this one question, whether new is {}, that is more than luck would explain."
TAKES_MORE = "The full report asks which of the two is better, which takes more, so it can still say '{}'."


def told(outcomes, *, gap: float = 0.1) -> dict[str, str]:
    """The text about each candidate, after the verdict on the same results was looked at."""
    rows = compare_with_baseline(outcomes, baseline="base", gap=gap)
    ask_both_ways(rows, decide(outcomes, gap=gap, resamples=1)["pairs"], baseline="base", alpha=0.05)
    return {r["model"]: describe_row(r, name=r["model"], baseline="base", gap=gap, alpha=0.05) for r in rows}


@pytest.mark.parametrize(("n", "lost", "won", "gap", "kind", "says"), [
    (60, 12, 4, 0.1, "worse", "not settled yet"), (60, 4, 12, 0.1, "better", "not settled yet"),
    (60, 5, 0, 0.1, "worse", "not settled yet"), (60, 0, 5, 0.2, "better", "tied"),
    (100, 5, 0, 0.15, "worse", "tied"),
])
def test_a_difference_that_doesnt_hold_both_ways_says_so(n, lost, won, gap, kind, says):
    text = told(counts(n, lost, won), gap=gap)["new"]
    assert f"{ONE_QUESTION.format(kind)} {TAKES_MORE.format(says)}" in text and LUCK not in text


@pytest.mark.parametrize(("lost", "won"), [(19, 4), (4, 19), (6, 0)])
def test_a_difference_that_holds_both_ways_is_said_plainly(lost, won):
    assert LUCK in (text := told(counts(60, lost, won))["new"]) and "one question" not in text


def test_without_the_verdict_the_text_doesnt_claim_more():
    text = describe_row(row(60, 19, 4), name="new", baseline="base", gap=0.1, alpha=0.05)
    assert ONE_QUESTION.format("worse") in text and TAKES_MORE.format("not settled yet") in text


def the_verdict_finds(payload, model: str) -> bool:
    """Whether the verdict calls the difference between ``model`` and the baseline more than luck."""
    pair = next(p for p in payload["pairs"] if {p["a"], p["b"]} == {"base", model})
    return pair["result"] == "better" or (pair["result"] == "tied" and pair["p_difference_worst"] <= 0.05)


@pytest.mark.parametrize("models", [2, 3])
def test_the_check_and_the_report_never_differ_about_luck(models):
    """Random tests, some with missing results: only what both find is said without a condition."""
    draw = random.Random(models)
    plain = limited = 0
    for _ in range(20):
        n, missing = draw.choice([12, 20, 30]), draw.choice([0.0, 0.0, 0.05])
        names = ["base", "new", "other"][:models]
        skill = {name: draw.uniform(0.5, 1.0) for name in names}
        outcomes = {
            name: {t: None if draw.random() < missing else float(draw.random() < skill[name]) for t in range(n)}
            for name in names
        }
        verdict = decide(outcomes, gap=0.2, resamples=1)
        for name, text in told(outcomes, gap=0.2).items():
            if LUCK in text:
                assert the_verdict_finds(verdict, name), (outcomes, text)
                plain += 1
            elif "On this one question" in text:
                assert not the_verdict_finds(verdict, name), (outcomes, text)
                limited += 1
    assert plain and limited


@pytest.mark.parametrize(("outcomes", "options", "message"), [
    ({"a": {1: 1.0}}, {"baseline": "b"}, "has no results"),
    ({"a": {1: 1.0}}, {"baseline": "a"}, "no candidate"),
    ({"a": {1: 1.0}, "b": {1: 0.5}}, {"baseline": "a"}, "must be 1"),
    ({"a": {1: 1.0}, "b": {1: 1.0}}, {"baseline": "a", "gap": 1}, "gap must be"),
    ({"a": {1: 1.0}, "b": {1: 1.0}}, {"baseline": "a", "alpha": 0.7}, "alpha must be"),
])
def test_wrong_input_is_refused(outcomes, options, message):
    with pytest.raises(ConfigurationError, match=message):
        compare_with_baseline(outcomes, **{"gap": 0.1, **options})


# --- the command ------------------------------------------------------------------------------


@pytest.fixture
def down(monkeypatch, tmp_path) -> set[str]:
    """Provider ``shop``: the model ``bad-N`` gets the first N tasks wrong, and ``bad-N-M`` those from N to M.
    Models in this set don't answer."""
    names: set[str] = set()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("openbench.execution.time.sleep", lambda seconds: None)  # the pause before a retry

    class Model(BaseModelAdapter):
        provider_name = "shop"

        def generate_one(self, record) -> ResponseItem:
            number = int(record.id[1:])
            if self.model_name in names or f"{self.model_name}:{number}" in names:
                raise RuntimeError("the shop is closed")
            _, *ends = self.model_name.split("-")
            first, last = [0, 0, *map(int, ends)][-2:]
            wrong = first <= number < last
            return ResponseItem(record.id, "no idea" if wrong else record.expected_answer, 1.0)

    monkeypatch.setitem(PROVIDER_REGISTRY, "shop", Model)
    return names


def suite_file(folder: Path, *models: str, tasks: int = 40, run: bool = True, **changes) -> str:
    (folder / "tasks.jsonl").write_text("".join(
        json.dumps({"id": f"t{i:02d}", "category": "math", "prompt": f"What is {i} plus 100?",
                    "expected_answer": str(i + 100)}) + "\n" for i in range(tasks)), encoding="utf-8")
    data = {
        "suite_version": 1, "name": "shop", "tasks": "tasks.jsonl", "gap": 0.1, "baseline": "now",
        "models": [{"id": "now" if i == 0 else f"new{i}", "provider": "shop", "model": m} for i, m in enumerate(models)],
        **changes,
    }
    path = folder / "suite.json"
    path.write_text(json.dumps({k: v for k, v in data.items() if v is not None}), encoding="utf-8")
    if run:
        main(["suite", "run", str(path)])
    return str(path)


def check(path: str, *options: str) -> int:
    return main(["suite", "check", path, *options])


@pytest.mark.parametrize(("models", "codes"), [
    (("good", "same"), {None: 0, "ok": 0, "fail": 0}),
    (("bad-10", "good"), {None: 0, "ok": 0, "fail": 0}),
    (("good", "bad-20"), {None: 1, "ok": 1, "fail": 1}),
    (("good", "bad-2"), {None: 3, "ok": 0, "fail": 1}),
])
def test_exit_codes(down, tmp_path, models, codes):
    suite = suite_file(tmp_path, *models)
    assert {k: check(suite, *(["--not-settled", k] if k else [])) for k in codes} == codes


def test_one_worse_candidate_is_enough_to_fail(down, tmp_path, capsys):
    suite = suite_file(tmp_path, "good", "same", "bad-20")
    capsys.readouterr()
    assert check(suite, "--not-settled", "ok") == 1
    out = capsys.readouterr().out
    assert "new2 is worse than now. It solved 20 of 40 tasks and now 40." in out
    assert "Result: failed, a model is worse (exit code 1)." in out


@pytest.mark.parametrize(("now", "new", "kind", "code"), [
    ("bad-12-16", "bad-12", "worse", 1), ("bad-12", "bad-12-16", "better", 0),
])
def test_the_command_says_that_the_report_can_be_less_sure(down, tmp_path, capsys, now, new, kind, code):
    suite = suite_file(tmp_path, now, new, tasks=60)
    capsys.readouterr()
    assert check(suite) == code
    out = capsys.readouterr().out
    assert f"new1 is {kind} than now." in out and TAKES_MORE.format("not settled yet") in out
    assert f"On this one question, whether new1 is {kind}, that is more than luck would explain." in out and LUCK not in out
    main(["suite", "report", suite])
    assert "Not settled yet." in (report := capsys.readouterr().out) and "which could still be luck" in report
    assert check(suite, "--format", "json") == code
    row = json.loads(capsys.readouterr().out)["candidates"][0]
    assert row["holds_both_ways"] is False and row["verdict_result"] == "not_settled"


def test_three_models_are_compared_in_three_pairs_by_the_report(down, tmp_path, capsys):
    """6 lost tasks are more than luck between two models. With a third one, the report asks for more."""
    alone = suite_file(tmp_path, "good", "bad-6")
    capsys.readouterr()
    assert check(alone) == 1 and LUCK in capsys.readouterr().out
    three = suite_file(tmp_path, "good", "bad-6", "bad-5-10")
    capsys.readouterr()
    assert check(three) == 1
    first = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("new1 is worse"))
    assert LUCK not in first and TAKES_MORE.format("not settled yet") in first


def test_the_output_says_what_worse_rests_on(down, tmp_path, capsys):
    suite = suite_file(tmp_path, "good", "bad-20")
    capsys.readouterr()
    check(suite)
    out = capsys.readouterr().out
    for line in what_it_rests_on([{}], gap=0.1, alpha=0.05):
        assert line in out
    assert '"Worse" means' in out and "one-sided exact paired test" in out
    assert "called worse at most 5% of the time, and better at most 5% of the time." in " ".join(out.split())
    assert "Isn't worse by 10 percentage points or more" in out
    assert "Holm" not in out  # one candidate
    assert "(Holm)" in what_it_rests_on([{}, {}], gap=0.1, alpha=0.05)[1]


def test_the_json_output_has_the_numbers_and_the_exit_code(down, tmp_path, capsys):
    suite = suite_file(tmp_path, "good", "bad-2")
    capsys.readouterr()
    assert check(suite, "--format", "json") == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["outcome"] == "not_settled" and payload["exit_code"] == 3 and payload["baseline"] == "now"
    assert payload["candidates"][0]["only_baseline"] == 2 and set(payload["runs"]) == {"now", "new1"}


# A run that is incomplete or failed must never exit 0.
ANSWERS_MISSING = {
    "candidate down": {"same"}, "baseline down": {"good"}, "both down": {"good", "same"},
    "one answer of the candidate": {"same:7"}, "one answer of the baseline": {"good:7"},
}


@pytest.mark.parametrize("missing", ANSWERS_MISSING.values(), ids=ANSWERS_MISSING)
def test_missing_answers_never_pass(down, tmp_path, capsys, missing):
    down |= missing
    suite = suite_file(tmp_path, "good", "same", tasks=45)
    capsys.readouterr()
    for option in ([], ["--not-settled", "ok"], ["--not-settled", "fail"]):
        assert check(suite, *option) == 2
        assert "Incomplete: " in capsys.readouterr().out


def test_a_worse_candidate_fails_also_when_another_has_no_answers(down, tmp_path, capsys):
    down.add("same")
    suite = suite_file(tmp_path, "good", "bad-20", "same")
    capsys.readouterr()
    assert check(suite, "--not-settled", "ok") == 1
    assert "Incomplete: new2 has no answers: every request failed." in capsys.readouterr().out


def test_a_missing_run_or_repetition_never_passes(down, tmp_path):
    suite = suite_file(tmp_path, "good", "same", repetitions=2)
    assert check(suite) == 0
    ExperimentManager().delete_run(ExperimentManager().list_runs(model="same")[0].run_id)
    assert check(suite, "--not-settled", "ok") == 2
    ExperimentManager().delete_run(ExperimentManager().list_runs(model="same")[0].run_id)
    assert check(suite, "--not-settled", "ok") == 2


def test_an_answer_that_failed_in_one_repetition_never_passes(down, tmp_path):
    suite = suite_file(tmp_path, "good", "same", repetitions=3, tasks=60)
    assert check(suite) == 0
    test = open_suite(suite)
    run = ExperimentManager().list_runs(model="same")[0]
    config = Path(run.run_dir) / "config.json"
    stored = json.loads(config.read_text(encoding="utf-8"))
    config.write_text(json.dumps({**stored, "status": "partial", "failed_items": 1}), encoding="utf-8")
    payload = suite_check(test, ExperimentManager())
    assert payload["outcome"] == "incomplete" and payload["problems"] == [
        "new1 is missing 1 answer, because the request failed"]


# A check with missing marks must never exit 0 either.


@pytest.fixture
def judge(monkeypatch, down) -> dict:
    """Provider ``shop_judge``: ``judge["fails"](number, wrong)`` says which answers it can't mark."""
    rules: dict = {"fails": lambda number, wrong: False}

    class Judge(BaseModelAdapter):
        provider_name = "shop_judge"

        def generate_one(self, record) -> ResponseItem:
            wrong, number = "no idea" in record.prompt, int(re.search(r"task (\d+)", record.prompt)[1])
            if rules["fails"](number, wrong):
                raise RuntimeError("the judge is away")
            return ResponseItem(record.id, "1 | NO |" if wrong else "1 | YES | right", 1.0)

    class Flaky(PROVIDER_REGISTRY["shop"]):
        """``flaky`` solves the first 20 tasks in one repetition only."""

        seen: dict = {}

        def generate_one(self, record) -> ResponseItem:
            number = int(record.id[1:])
            self.seen[number] = self.seen.get(number, 0) + 1
            wrong = number < int(self.model_name.partition("-")[2] or 0)
            if self.model_name == "flaky":
                wrong = number < 20 and self.seen[number] % 3 != 1
            return ResponseItem(record.id, f"{'no idea' if wrong else 'right'} {self.seen[number]}", 1.0)

    Flaky.seen = {}
    monkeypatch.setitem(PROVIDER_REGISTRY, "shop", Flaky)
    monkeypatch.setitem(PROVIDER_REGISTRY, "shop_judge", Judge)
    return rules


def judged_suite(folder: Path, *models: str, tasks: int = 60, **changes) -> str:
    path = suite_file(folder, *models, tasks=tasks, run=False, judge={"provider": "shop_judge", "model": "j"}, **changes)
    (folder / "tasks.jsonl").write_text("".join(
        json.dumps({"id": f"t{i:02d}", "category": "math", "prompt": f"This is task {i}",
                    "metadata": {"checklist": [{"id": "p1", "text": "It is right", "marks": 1}]}}) + "\n"
        for i in range(tasks)), encoding="utf-8")
    main(["suite", "run", path])
    return path


@pytest.mark.parametrize(("models", "fails"), [
    (("good", "bad-20"), lambda number, wrong: wrong),
    (("good", "same"), lambda number, wrong: number % 2 == 0),
    (("good", "bad-2"), lambda number, wrong: number == 3),
], ids=["only the wrong answers", "half of the tasks", "one task that decides"])
def test_missing_marks_never_pass(judge, tmp_path, capsys, models, fails):
    judge["fails"] = fails
    suite = judged_suite(tmp_path, *models)
    capsys.readouterr()
    for option in ([], ["--not-settled", "ok"], ["--not-settled", "fail"]):
        assert check(suite, *option) == 2
        assert "with answers that checklist_solved couldn't mark" in capsys.readouterr().out


@pytest.mark.parametrize("name, gone", [("same", 1), ("same", 2), ("bad-1", 1)])
def test_a_missing_mark_that_cant_change_the_result_gives_a_note(judge, tmp_path, capsys, name, gone):
    """100 equal answers, one or two unmarked: the candidate would pass however they are marked."""
    judge["fails"] = lambda number, wrong: 50 <= number < 50 + gone
    suite = judged_suite(tmp_path, "good", name, tasks=100)
    capsys.readouterr()
    assert check(suite) == 0
    out = capsys.readouterr().out
    has = "has" if gone == 1 else "have"
    assert f"Note: {gone} of now's 100 answers {has} no mark, and {gone} of new1's 100 answers {has} no mark. " in out
    assert "That can't change the result: every candidate would pass however they are marked." in out
    assert "Incomplete" not in out


def test_missing_marks_for_one_candidate_and_another_that_isnt_settled(judge, tmp_path, capsys):
    judge["fails"] = lambda number, wrong: number == 50
    suite = judged_suite(tmp_path, "good", "same", "bad-7", tasks=100)
    capsys.readouterr()
    assert check(suite, "--not-settled", "ok") == 2
    assert "Incomplete: new2 has 1 task with answers that checklist_solved couldn't mark." in capsys.readouterr().out


def test_the_check_names_the_command_that_gets_the_missing_marks(judge, tmp_path, capsys):
    judge["fails"] = lambda number, wrong: number % 2 == 0
    suite = judged_suite(tmp_path, "good", "same")
    capsys.readouterr()
    assert check(suite) == 2
    commands = re.findall(r"only for the missing marks: openbench (runs resume .*)$", capsys.readouterr().out, re.M)
    assert len(commands) == 2
    judge["fails"] = lambda number, wrong: False
    for command in commands:
        assert main(shlex.split(command)) == 0
    assert check(suite) == 0


def test_a_missing_result_without_a_judge_names_no_judge(down, tmp_path, capsys, monkeypatch):
    """A pattern that takes too long (v0.6.1)."""
    def slow_if_wrong(compiled, text, **_options):
        if text == "no idea":
            raise PatternTimeoutError
        return (0, 1)

    monkeypatch.setattr("openbench.metrics.regex_match.match_span", slow_if_wrong)
    suite = suite_file(tmp_path, "good", "bad-2", run=False, metrics=["regex_match"])
    tasks = [json.loads(line) for line in (tmp_path / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    (tmp_path / "tasks.jsonl").write_text(
        "".join(json.dumps({**task, "metadata": {"answer_pattern": "1"}}) + "\n" for task in tasks), encoding="utf-8")
    assert main(["suite", "run", suite]) == 0
    ran = capsys.readouterr()
    assert check(suite) == 2
    out = capsys.readouterr().out
    assert "new1 has 2 tasks with answers that regex_match couldn't mark" in out
    assert out.count("to get a result for them, write the answer_pattern of these tasks in a simpler way") == 1
    assert "judge" not in out + ran.out


def test_missing_marks_in_some_repetitions_cant_hide_wrong_answers(judge, tmp_path, capsys):
    suite = judged_suite(tmp_path, "good", "flaky", repetitions=3)
    assert check(suite) == 1
    judge["fails"] = lambda number, wrong: wrong
    suite = judged_suite(tmp_path, "good", "flaky", repetitions=3)
    capsys.readouterr()
    assert check(suite, "--not-settled", "ok") == 2
    assert "new1 has 20 tasks with answers that checklist_solved couldn't mark" in capsys.readouterr().out


def test_a_missing_mark_that_cant_change_the_majority_is_accepted(judge, tmp_path, capsys):
    calls = []

    def third_time(number, wrong):  # the third mark of one task is missing for good
        calls.append(number)
        return number == 5 and calls.count(5) >= 3

    judge["fails"] = third_time
    suite = judged_suite(tmp_path, "good", "same", repetitions=3)
    capsys.readouterr()
    code = check(suite)
    out = capsys.readouterr().out
    # The first model has two marks of three for task 5, which is a majority. The second has none, and
    # with 60 tasks the others are enough to pass without it.
    assert code == 0
    assert "Note: 1 of now's 180 answers has no mark, and 3 of new1's 180 answers have no mark." in out
    assert "1 task has no result for one of the two." in out


def test_an_older_run_never_stands_in_for_one_that_stopped(judge, tmp_path, capsys):
    suite = judged_suite(tmp_path, "good", "same")
    assert check(suite) == 0
    judge["fails"] = lambda number, wrong: True  # the judge is away, so no answer has a mark
    assert main(["suite", "run", suite]) == 1
    capsys.readouterr()
    assert check(suite, "--not-settled", "ok") == 2
    out = capsys.readouterr().out
    assert "now has a run that didn't finish" in out and "the last run was stopped. Finish it with" in out
    judge["fails"] = lambda number, wrong: False
    assert main(["suite", "run", suite]) == 0 and check(suite) == 0


def test_a_broken_note_of_a_start_is_ignored(down, tmp_path):
    suite = suite_file(tmp_path, "good", "same")
    for name, text in (("a.json", "{"), ("b.json", "[]"), ("c.json", '{"experiment_id": 3}')):
        (tmp_path / "experiments" / "suite_starts" / name).write_text(text, encoding="utf-8")
    assert check(suite) == 0


def test_a_baseline_that_solves_nothing_cant_be_checked(down, tmp_path, capsys):
    suite = suite_file(tmp_path, "bad-40", "bad-41")
    capsys.readouterr()
    assert check(suite, "--not-settled", "ok") == 2
    assert "the baseline now solved no task, so nothing could be worse" in capsys.readouterr().out
    assert check(suite_file(tmp_path, "bad-40", "good")) == 0  # better is still better


def test_errors_are_2_and_never_1(down, tmp_path, capsys):
    """1 means "worse", so a job must be able to tell the two apart."""
    assert check("no.json") == 2
    never_run = suite_file(tmp_path, "good", "same", run=False)
    assert check(never_run) == 2
    assert "No stored run" in capsys.readouterr().err
    no_baseline = suite_file(tmp_path, "good", "same", baseline=None)
    capsys.readouterr()
    assert check(no_baseline) == 2
    assert 'Add "baseline": "now"' in capsys.readouterr().err


def test_runs_from_before_a_change_are_not_checked(down, tmp_path):
    suite = suite_file(tmp_path, "good", "same")
    assert check(suite) == 0
    suite_file(tmp_path, "good", "same", tasks=41, run=False)
    assert check(suite) == 2


# --- mock models with wrong answers -----------------------------------------------------------


def test_a_mock_model_can_get_answers_wrong(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    models = [{"id": "now", "provider": "mock", "model": "a"}, {"id": "new1", "provider": "mock", "model": "b"}]
    right = open_suite(suite_file(tmp_path, models=models, run=False)).fingerprint
    models[1]["mock_error_rate"] = 1
    suite = suite_file(tmp_path, models=models)
    assert open_suite(suite).fingerprint != right
    capsys.readouterr()
    assert check(suite) == 1
    assert "It solved 0 of 40 tasks" in capsys.readouterr().out


@pytest.mark.parametrize(("provider", "rate", "message"), [
    ("shop", 0.5, "only for the provider mock"), ("mock", 1.5, "from 0 to 1"), ("mock", "half", "must be a number"),
])
def test_a_wrong_error_rate_is_refused(down, tmp_path, capsys, provider, rate, message):
    model = {"id": "new1", "provider": provider, "model": "b", "mock_error_rate": rate}
    suite = suite_file(tmp_path, models=[{"id": "now", "provider": "mock", "model": "a"}, model], run=False)
    assert check(suite) == 2 and message in capsys.readouterr().err


# --- the example for GitHub Actions -----------------------------------------------------------


@pytest.fixture
def workflow() -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def steps(workflow: dict) -> list[dict]:
    (job,) = workflow["jobs"].values()
    return job["steps"]


def commands(workflow: dict) -> list[list[str]]:
    """The words after ``openbench`` of every such line in the example."""
    lines = [line for step in steps(workflow) for line in step.get("run", "").splitlines()]
    return [shlex.split(line)[1:] for line in lines if line.strip().startswith("openbench ")]


def test_the_example_names_a_version_for_every_action_and_only_reads(workflow):
    used = [step["uses"] for step in steps(workflow) if "uses" in step]
    assert used and all(re.fullmatch(r"[\w-]+/[\w-]+@v\d+", action) for action in used)
    ours = (EXAMPLE.parents[1] / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert all(action in ours for action in used)
    assert workflow["permissions"] == {"contents": "read"}
    assert "pull_request_target" not in workflow.get("on", workflow.get(True))


def test_every_command_of_the_example_exists(workflow):
    parser = build_parser()
    found = commands(workflow)
    assert [words[:2] for words in found] == [["suite", "run"], ["suite", "report"], ["suite", "check"]]
    for words in found:
        parser.parse_args(words)


@pytest.mark.parametrize(("error_rate", "code"), [(None, 0), (0.05, 0), (0.5, 1)])
def test_the_example_job_fails_only_for_a_clearly_worse_candidate(
    workflow, tmp_path, monkeypatch, capsys, error_rate, code
):
    """These are the three rows of the table in the example's README."""
    monkeypatch.chdir(tmp_path)
    shutil.copytree(EXAMPLE / "evals", "evals")
    suite = Path("evals/suite.json")
    data = json.loads(suite.read_text(encoding="utf-8"))
    if error_rate is not None:
        data["models"][1]["mock_error_rate"] = error_rate
        suite.write_text(json.dumps(data), encoding="utf-8")
    run, report, final = commands(workflow)
    assert main(run) == 0 and main(report) == 0
    assert Path("reports/report.html").is_file()
    capsys.readouterr()
    assert main(final) == code
    out = capsys.readouterr().out
    assert ("isn't settled" in out) is (error_rate == 0.05)
