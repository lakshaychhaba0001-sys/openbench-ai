"""The big-task trial: scripts/estimate_trial.py and examples/estimate_trial (experiment)."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

from openbench.adapters.base import BaseModelAdapter, GenerationConfig
from openbench.checklist import parse_checklist
from openbench.estimate import FinishedJob, Measured, choose_parts
from openbench.evaluator import ResponseItem
from openbench.performance import PricingConfig

ROOT = Path(__file__).resolve().parents[1]
PRICES = PricingConfig(prompt_cost_per_1k_tokens=0.002, completion_cost_per_1k_tokens=0.01)


def _module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


trial = _module("estimate_trial_script", "scripts/estimate_trial.py")
reference = _module("estimate_trial_reference", "tests/reference/test_estimate_trial_lines.py")
JOBS = trial.load_jobs(trial.BRIEFS)


# --- the briefs -----------------------------------------------------------------------------


def test_there_are_twelve_reports_of_ten_sections_with_both_kinds():
    assert len(JOBS) == 12
    for job in JOBS:
        assert len(job.parts) == len(job.records) == 10
        assert 3 <= sum(part.kind == "hard" for part in job.parts) <= 4
        assert [part.kind for part in choose_parts(job.parts, trial.SHARE).parts].count("hard") == 1
        for record in job.records:
            points = parse_checklist(record.metadata["checklist"])
            assert 3 <= len(points) <= 7
            assert len({point.text for point in points}) == len(points)


def test_a_model_gets_the_facts_and_the_task_but_never_the_checklist():
    brief = json.loads(sorted(trial.BRIEFS.glob("*.json"))[0].read_text(encoding="utf-8"))
    record = JOBS[0].records[5]
    section = brief["sections"][5]
    assert all(fact in record.prompt for fact in brief["facts"])
    assert section["task"] in record.prompt and f"about {section['words']} words" in record.prompt
    for job in JOBS:
        for each in job.records:
            assert not [p for p in each.checklist if p.text in each.prompt]


def test_the_facts_are_plain_text_that_every_computer_shows():
    for path in trial.BRIEFS.glob("*.json"):
        assert path.read_bytes().isascii(), path.name


def _copy_briefs(folder: Path, count: int) -> Path:
    folder.mkdir()
    texts = [path.read_text(encoding="utf-8") for path in sorted(trial.BRIEFS.glob("*.json"))]
    for i in range(count):
        brief = json.loads(texts[i % len(texts)])
        brief["id"] = f"job{i}"
        (folder / f"{i:02d}.json").write_text(json.dumps(brief), encoding="utf-8")
    return folder


def test_fewer_than_twelve_briefs_are_refused_and_more_are_read(tmp_path, capsys):
    few = _copy_briefs(tmp_path / "few", 11)
    assert trial.main(["--dry-run", "--briefs", str(few)]) == 2
    assert "11 brief(s)" in capsys.readouterr().err
    many = _copy_briefs(tmp_path / "many", 16)
    out = tmp_path / "out"
    assert trial.main(["--invented", "pass", "--briefs", str(many), "--output", str(out)]) == 0
    test = json.loads((out / "results.json").read_text(encoding="utf-8"))["test"]
    assert test["jobs"] == 16 and test["check_of_the_code"]["expected"] == 13
    assert "at least 8 of its 16 ranges" in test["lines"]["Cost: the range is narrow enough to use"]["needed"]
    assert "(14 of 16)" in test["lines"]["Cost: which model is dearer"]["needed"]


@pytest.mark.parametrize(("change", "message"), [
    (lambda b: b["sections"].pop(), "exactly 10 sections"),
    (lambda b: b["sections"][0].update(words=0), "above 0"),
    (lambda b: b["sections"][0].update(kind="easy"), "section 1"),
    (lambda b: b["sections"][0].update(checklist=[]), "at least one point"),
    (lambda b: b["sections"][0].update(id="s02"), "same 'id'"),
    (lambda b: [s.update(kind="typical") for s in b["sections"]], "no hard section"),
    (lambda b: b.update(id="a.b"), "'id' may hold"),
    (lambda b: b.pop("reader"), "'reader' must be a text"),
])
def test_a_faulty_brief_is_named(tmp_path, change, message):
    path = tmp_path / "one.json"
    brief = json.loads(sorted(trial.BRIEFS.glob("*.json"))[0].read_text(encoding="utf-8"))
    change(brief)
    path.write_text(json.dumps(brief), encoding="utf-8")
    with pytest.raises(trial.TrialError, match="one.json") as error:
        trial.load_job(path)
    assert message in str(error.value)


# --- the test it applies ----------------------------------------------------------------------


def test_the_lines_are_the_ones_on_the_page():
    page = (ROOT / "docs/estimating_a_big_task.md").read_text(encoding="utf-8")
    table = page.split("| Line | Pass |\n| --- | --- |\n", 1)[1].split("\n\n", 1)[0]
    rows = [tuple(cell.strip() for cell in line.strip("|").split("|")) for line in table.splitlines()]
    assert rows == list(trial.LINES.items())
    for line in ("Cost failed, so the feature is dropped.",):
        assert trial.conclusion({"cost": "fail", "time": "pass", "marks": "pass"}) == line
    assert "If cost fails, the feature is dropped." in page


def _random_trial(rng: random.Random, noise: float) -> dict[str, dict[str, list[Measured]]]:
    measured = {}
    for factor in (1.0, rng.choice([1.0, 1.1, 1.5])):
        by_job = {}
        for job in JOBS:
            level = rng.uniform(0.3, 1.0)
            by_job[job.id] = [
                Measured(part.id, 400, part.size * factor * rng.uniform(1 - noise, 1 + noise),
                         part.size / 40 * rng.uniform(1 - noise, 1 + noise),
                         min(1.0, max(0.0, level + rng.uniform(-noise, noise))))
                for part in job.parts
            ]
        measured[f"m{len(measured)}"] = by_job
    return measured


@pytest.mark.parametrize("noise", [0.1, 0.35, 0.9])
def test_it_reads_the_lines_like_the_reference(noise):
    """tests/reference/test_estimate_trial_lines.py is a second, separate reading of the page."""
    rng = random.Random(f"trial|{noise}")
    for _ in range(12):
        measured = _random_trial(rng, noise)
        replays = {name: trial.replay_model(JOBS, rows, PRICES) for name, rows in measured.items()}
        outcome = trial.read_lines(replays)
        theirs = reference.read_lines([
            [(r.job, r.guess["cost"], r.guess["seconds"]) for r in pair]
            for pair in zip(*replays.values(), strict=True)
        ])
        ours = [row["result"] for row in outcome["lines"].values()]
        assert ours == [
            theirs[name] for name in (
                "cost: narrow enough", "cost: better than guessing", "cost: which model is dearer",
                "time: narrow enough", "time: better than guessing", "marks: who did better",
            )
        ]
        assert outcome["check_of_the_code"]["expected"] == 10
        for counts in outcome["check_of_the_code"]["inside_their_range"].values():
            assert set(counts.values()) == {10}


def _flat(costs, marks=None):
    """Replays whose estimates are exact, with the given true costs and marks."""
    ends = {"low": 1.0, "high": 1.5}
    return [
        trial.Replay(
            FinishedJob(f"j{i}", cost, cost, 1, 1, mark, mark),
            {"cost": {"range": ends}, "seconds": {"range": ends}},
            {"cost": 2 * cost, "seconds": 2}, ("a", "b"),
        )
        for i, (cost, mark) in enumerate(zip(costs, marks or [0.5] * len(costs), strict=True))
    ]


def test_close_costs_and_unknown_marks_are_left_out():
    a = _flat([1.0] * 12, [0.5] * 12)
    b = _flat([1.1] * 7 + [1.2] * 5, [0.6] * 5 + [0.59] * 5 + [None] * 2)
    lines = trial.read_lines({"a": a, "b": b})["lines"]
    dearer, marks = lines["Cost: which model is dearer"], lines["Marks: who did better"]
    assert dearer["found"].startswith("right in 5 of 5") and dearer["result"] == "can't tell"
    assert marks["found"].startswith("right in 5 of 5") and "2 left out" in marks["found"]
    assert marks["result"] == "can't tell"
    b = _flat([1.1] * 6 + [1.2] * 6, [0.6] * 6 + [0.59] * 6)
    result = trial.read_lines({"a": a, "b": b})
    assert result["summary"] == {"cost": "pass", "time": "pass", "marks": "pass"}


def test_one_poor_model_fails_the_line_for_both():
    good, poor = _flat([1.0] * 12), _flat([2.0] * 12)
    for replay in poor[:7]:
        replay.estimate["cost"]["range"] = {"low": 1.0, "high": 1.61}
    result = trial.read_lines({"a": good, "b": poor})
    assert result["lines"]["Cost: the range is narrow enough to use"]["result"] == "fail"
    assert result["conclusion"] == "Cost failed, so the feature is dropped."


def test_the_spread_compares_sections_of_one_kind_in_one_report():
    def row(job, kind, tokens, words=100):
        return {"job": job, "kind": kind, "output_tokens": tokens, "words_asked": words}

    # Each group is steady: other reports, other kinds and longer sections don't count as spread.
    steady = [row("a", "typical", 100), row("a", "typical", 200, 200), row("a", "hard", 300), row("b", "typical", 900)]
    assert trial.spread(steady, "output_tokens") == 0
    # Two sections, 1 and e tokens a word: 0.5 above and below the middle, one degree of freedom.
    two = [row("a", "hard", 100), row("a", "hard", 100 * math.e)]
    assert trial.spread(two, "output_tokens") == pytest.approx(math.sqrt(0.5))
    assert trial.spread([row("a", "hard", 100)], "output_tokens") is None


@pytest.mark.parametrize("sd", [0.1, 0.2])
def test_the_spread_finds_the_variation_that_was_put_in(sd):
    rng = random.Random(f"spread|{sd}")
    rows = [
        {"job": job.id, "kind": part.kind, "words_asked": part.size,
         "seconds": part.size * (i + 1) * (2 if part.kind == "hard" else 1) * rng.lognormvariate(0, sd)}
        for i, job in enumerate(JOBS * 3) for part in job.parts
    ]
    for i, row in enumerate(rows):
        row["job"] += str(i // 120)
    assert trial.spread(rows, "seconds") == pytest.approx(sd, rel=0.15)


def test_it_says_when_one_model_is_always_dearer():
    a = _flat([1.0] * 12)
    assert trial.read_lines({"a": a, "b": _flat([2.0] * 12)})["always_dearer"] == "b"
    assert trial.read_lines({"a": a, "b": _flat([2.0] * 11 + [0.5])})["always_dearer"] is None
    assert trial.read_lines({"a": a, "b": _flat([1.0] * 12)})["always_dearer"] is None


def test_cannot_tell_is_never_called_a_pass():
    text = trial.conclusion({"cost": "pass", "time": "fail", "marks": "can't tell"})
    assert text == ("Cost passed. Time failed: it can't be predicted this way. "
                    "Marks: can't tell. That is not a pass, and the line stays open.")


# --- the whole script -------------------------------------------------------------------------


@pytest.mark.parametrize(("world", "result"), [("pass", "pass"), ("fail", "fail")])
def test_end_to_end_on_invented_answers(tmp_path, world, result):
    out = tmp_path / "out"
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts/estimate_trial.py"), "--invented", world, "--output", str(out)],
        capture_output=True, encoding="utf-8", cwd=tmp_path, timeout=120, check=False,
    )
    assert done.returncode == 0, done.stderr
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert {row["result"] for row in results["test"]["lines"].values()} == {result}
    assert results["invented_answers"] is True and results["warnings"] == []
    assert len(results["sections"]) == 240 and len(results["reports"]) == 24
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "**Invented answers.** No model was asked." in report
    assert report.count(f"| **{result}** |") == 6
    spreads = [by["output_tokens"] for by in results["varies_per_word"].values()]
    assert all(0.03 < value < 0.06 if world == "pass" else value > 0.4 for value in spreads)
    assert "- mock/invented-a: output tokens by about" in report
    assert ("mock/invented-b was dearer in every report" in report) == (world == "pass")
    assert done.stdout.strip() == report.strip()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out"]


def test_the_same_run_gives_the_same_files(tmp_path):
    for name in ("one", "two"):
        assert trial.main(["--invented", "pass", "--output", str(tmp_path / name)]) == 0
    for file in ("report.md", "results.json", "answers.jsonl", "settings.json"):
        assert (tmp_path / "one" / file).read_bytes() == (tmp_path / "two" / file).read_bytes()


class Fake(BaseModelAdapter):
    """Stands in for a paid provider. Counts its requests and can fail."""

    provider_name = "paid"
    asked: list[tuple[str, str]] = []
    broken: set[str] = set()
    no_tokens = False
    judge_skips: set[str] = set()
    #: Output tokens of every answer, if not those of the invented one.
    tokens_out: int | None = None
    #: How many times each section comes after the timeout, although it is billed.
    late = 0
    #: Sections that fail once for each model.
    flaky: set[str] = set()
    #: What the two models billed, in thousandths.
    bill: list[float] = []

    def generate_one(self, record):
        Fake.asked.append((self.model_name, record.id))
        if self.model_name == "judge":
            answer = trial.InventedJudge().generate_one(record)
            if record.id in Fake.judge_skips:
                return ResponseItem(record.id, answer.response.split("\n")[0], 1.0, answer.token_usage)
            return answer
        if record.id in Fake.broken:
            raise ValueError("no such model")
        answer = trial.InventedModel("pass", self.model_name == "m2").generate_one(record)
        usage = dict(answer.token_usage)
        limit = self.generation_config.max_tokens
        usage["completion_tokens"] = Fake.tokens_out or min(limit, usage["completion_tokens"])
        tries = Fake.asked.count((self.model_name, record.id))
        if tries == 1 and record.id in Fake.flaky:
            raise RuntimeError("broken line")
        Fake.bill.append(usage["prompt_tokens"] * 0.002 + usage["completion_tokens"] * 0.01)
        if tries <= Fake.late:
            raise TimeoutError("timed out")
        return ResponseItem(record.id, answer.response, answer.latency_ms, None if Fake.no_tokens else usage)


@pytest.fixture
def paid(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "create_provider", lambda provider, **options: Fake(**options))
    for name, value in (("asked", []), ("broken", set()), ("no_tokens", False), ("judge_skips", set()),
                        ("tokens_out", None), ("late", 0), ("flaky", set()), ("bill", [])):
        monkeypatch.setattr(Fake, name, value)
    prices = tmp_path / "prices.json"
    rate = {"prompt_cost_per_1k_tokens": 0.002, "completion_cost_per_1k_tokens": 0.01}
    prices.write_text(json.dumps({"m1": rate, "m2": rate, "judge": rate}), encoding="utf-8")
    return ["--model-a", "paid=m1", "--model-b", "paid=m2", "--judge", "paid=judge",
            "--pricing-file", str(prices), "--output", str(tmp_path / "out")]


def test_a_paid_provider_needs_a_limit_and_a_limit_stops_the_run_before_any_request(paid, tmp_path, capsys):
    assert trial.main(paid) == 2
    assert "--max-cost is needed" in capsys.readouterr().err
    assert trial.main([*paid, "--max-cost", "1"]) == 2
    assert "No request was made" in capsys.readouterr().err
    assert Fake.asked == [] and not (tmp_path / "out").exists()


def test_a_dry_run_shows_requests_and_cost_and_asks_nothing(paid, tmp_path, capsys):
    assert trial.main([*paid, "--dry-run"]) == 0
    shown = capsys.readouterr().out
    assert "Each of the 2 models: 120 requests" in shown and "The judge: 240 requests" in shown
    # Worked by hand from the token counts in the same output.
    model, judge = trial.needs(JOBS, 4096, 1024)
    assert model.most_output == 120 * 4096 and judge.most_output == 120 * 1024
    least = 2 * (0.002 * (model.input_tokens + judge.input_tokens)
                 + 0.01 * (model.expected_output + judge.expected_output)) / 1000
    most = 2 * (0.002 * (model.most_input + judge.most_input) + 0.01 * 120 * (4096 + 1024)) / 1000
    assert f"Cost: about {least:.2f} USD, at most {most:.2f}" in shown
    assert "twice as much" not in shown
    rate = {"prompt_cost_per_1k_tokens": 0.002, "completion_cost_per_1k_tokens": 0.01}
    dear = {name: 3 * value for name, value in rate.items()}
    (tmp_path / "prices.json").write_text(json.dumps({"m1": rate, "m2": dear, "judge": rate}), encoding="utf-8")
    assert trial.main([*paid, "--dry-run"]) == 0
    assert "closer prices make a better test" in capsys.readouterr().out
    assert Fake.asked == [] and not (tmp_path / "out").exists()


def test_a_run_that_stops_carries_on_without_paying_twice(paid, tmp_path, capsys):
    command = [*paid, "--max-cost", "50"]
    out = tmp_path / "out"
    Fake.broken = {record.id for record in JOBS[3].records}
    assert trial.main(command) == 1
    error = capsys.readouterr().err
    assert "no such model" in error and "Run the same command again" in error
    assert not (out / "report.md").exists()
    first = list(Fake.asked)
    # Five sections failed, then it stopped. The second model and the judge weren't asked.
    assert len(first) == 35 and {name for name, _ in first} == {"m1"}

    with (out / "answers.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"role": "a", "id": "cut off here')
    Fake.broken = set()
    Fake.asked.clear()
    assert trial.main(command) == 0
    answered = first[:30]
    assert not set(answered) & set(Fake.asked)
    assert len([1 for name, _ in Fake.asked if name == "m1"]) == 90
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert results["invented_answers"] is False
    # The time of a saved answer is the measured one, not 0.
    assert min(row["seconds"] for row in results["sections"]) > 1

    Fake.asked.clear()
    assert trial.main(command) == 0  # all done: only reads
    assert Fake.asked == []


def test_saved_answers_count_towards_the_limit(paid, tmp_path):
    assert trial.main([*paid, "--max-cost", "50"]) == 0
    models = [trial.Model(role, Fake(name, generation_config=GenerationConfig(max_tokens=4096)), PRICES)
              for role, name in (("a", "m1"), ("b", "m2"), ("judge", "judge"))]
    judge_need = trial.needs(JOBS, 4096, 1024)[1]
    nothing = trial.most_left(JOBS, models, judge_need, trial.Saved({}, []))
    everything = trial.most_left(JOBS, models, judge_need, trial.read_answers(tmp_path / "out/answers.jsonl"))
    rows = json.loads((tmp_path / "out/results.json").read_text(encoding="utf-8"))["sections"]
    out = sum(row["output_tokens"] for row in rows)
    spent = (sum(row["input_tokens"] for row in rows) * 0.002 + out * 0.01) / 1000
    prompts = 2 * (judge_need.most_input - 120 * 4096)
    judging = ((prompts + out) * 0.002 + 240 * 1024 * 0.01) / 1000
    assert everything == pytest.approx(spent + judging)
    assert everything < nothing

    # A failed request counts at the most it can cost.
    failed = [("a", JOBS[0].records[0].id)] * 3
    more = trial.most_left(JOBS, models, judge_need, trial.Saved({}, failed))
    prompt = trial.estimate_local_tokens(JOBS[0].records[0].prompt)
    assert more - nothing == pytest.approx(3 * (prompt * 0.002 + 4096 * 0.01) / 1000)


def _billed() -> float:
    return sum(Fake.bill) / 1000


def test_a_provider_that_ignores_max_tokens_is_stopped_after_one_answer(paid, capsys):
    """It doesn't count thinking: 12,000 tokens for each answer would cost twice the limit."""
    Fake.tokens_out = 12_000
    for _ in range(2):  # the second run sees the saved answer and asks nothing
        assert trial.main([*paid, "--max-cost", "15"]) == 1
        assert "doesn't keep to the limit" in capsys.readouterr().err
        assert len(Fake.asked) == 1
    assert _billed() < 0.13


def test_answers_that_come_too_late_never_add_up_to_more_than_the_limit(paid, tmp_path, capsys):
    """Each section is written and billed twice after the timeout, before it arrives in time."""
    Fake.tokens_out = 4096
    Fake.late = 2
    codes = []
    while not codes or codes[-1] == 1:
        before = len(Fake.asked)
        codes.append(trial.main([*paid, "--max-cost", "17"]))
        asked = Fake.asked[before:]
        assert len(set(asked)) == len(asked)  # one attempt after a timeout, not three
        assert len(codes) < 100
    assert codes[0] == 1 and codes[-1] == 2
    assert "could cost up to" in capsys.readouterr().err
    assert _billed() <= 17
    saved = trial.read_answers(tmp_path / "out/answers.jsonl")
    assert len(saved.failed) + sum(map(len, saved.answers.values())) == len(Fake.asked)


def test_the_limit_is_checked_again_before_the_judge(paid, capsys):
    model, judge = trial.needs(JOBS, 4096, 1024)
    rates = [trial.Model("x", Fake("x"), PRICES)] * 3
    Fake.tokens_out = 4096  # as long as allowed, so nothing is saved up for the failures
    Fake.flaky = {JOBS[0].records[0].id}
    limit = trial.trial_cost(model, judge, rates, most=True) + 0.01
    assert trial.main([*paid, "--max-cost", str(limit)]) == 1
    error = capsys.readouterr().err
    assert "1 failed request(s) are in it" in error and "higher --max-cost" in error
    assert {name for name, _ in Fake.asked} == {"m1"}
    assert trial.main([*paid, "--max-cost", str(limit + 0.05)]) == 1  # m2 fails once as well
    assert "2 failed request(s) are in it" in capsys.readouterr().err
    assert "judge" not in {name for name, _ in Fake.asked}


def test_paid_answers_are_kept_when_several_requests_run_and_one_stops_the_rest(paid, tmp_path):
    Fake.broken = {record.id for job in JOBS[1:] for record in job.records}
    assert trial.main([*paid, "--max-cost", "50", "--concurrency", "4"]) == 1
    saved = trial.read_answers(tmp_path / "out/answers.jsonl")
    assert len(saved.answers["a"]) + len(saved.failed) == len(Fake.asked)


def test_a_provider_without_token_counts_is_stopped_after_one_request(paid, capsys):
    Fake.no_tokens = True
    assert trial.main([*paid, "--max-cost", "50"]) == 1
    assert "how many tokens" in capsys.readouterr().err
    assert len(Fake.asked) == 1


def test_a_provider_that_fails_is_also_stopped_with_several_requests_at_a_time(paid, capsys):
    Fake.broken = {record.id for job in JOBS for record in job.records}
    assert trial.main([*paid, "--max-cost", "50", "--concurrency", "4"]) == 1
    assert "no such model" in capsys.readouterr().err
    assert len(Fake.asked) < 20


def test_an_output_folder_never_mixes_two_trials(paid, tmp_path, capsys):
    assert trial.main([*paid, "--max-cost", "50"]) == 0
    assert trial.main([*paid, "--max-cost", "50", "--max-tokens", "2000"]) == 2
    assert "other settings (a, b)" in capsys.readouterr().err
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine/notes.txt").write_text("keep", encoding="utf-8")
    assert trial.main(["--invented", "pass", "--output", str(tmp_path / "mine")]) == 2
    assert [path.name for path in (tmp_path / "mine").iterdir()] == ["notes.txt"]


def test_unmarked_points_and_cut_off_answers_are_reported(paid, tmp_path):
    Fake.judge_skips = {JOBS[0].records[0].id}
    assert trial.main([*paid, "--max-cost", "50", "--max-tokens", "1500"]) == 0
    results = json.loads((tmp_path / "out/results.json").read_text(encoding="utf-8"))
    shares = [row["marks_share"] for row in results["sections"] if row["job"] == JOBS[0].id]
    assert shares.count(None) == 2  # one section for each model
    assert "1 left out" in results["test"]["lines"]["Marks: who did better"]["found"]
    long = sum(row["output_tokens"] >= 1500 for row in results["sections"])
    assert long == sum(results["answers_cut_off"].values()) > 0
    warnings = " ".join(results["warnings"])
    assert "no_line" in warnings and "may be cut off" in warnings
    report = (tmp_path / "out/report.md").read_text(encoding="utf-8")
    assert "## Warnings" in report and "not known" in report


@pytest.mark.parametrize(("change", "message"), [
    (["--model-b", "paid=m1"], "the same model"),
    (["--model-a", "m1"], "PROVIDER=NAME"),
    (["--model-a", "paid=other"], "no entry for model 'other'"),
    (["--api-key-env", "OPENBENCH_NO_SUCH_KEY"], "isn't set"),
    (["--invented", "pass"], "--invented uses no model"),
])
def test_wrong_options_are_refused_before_any_request(paid, tmp_path, capsys, change, message):
    assert trial.main([*paid, "--max-cost", "50", *change]) != 0
    assert message in capsys.readouterr().err
    assert Fake.asked == [] and not (tmp_path / "out").exists()


def test_prices_of_zero_and_mixed_currencies_are_refused(paid, tmp_path, capsys):
    rate = {"prompt_cost_per_1k_tokens": 0.002, "completion_cost_per_1k_tokens": 0.01}
    free = {"prompt_cost_per_1k_tokens": 0, "completion_cost_per_1k_tokens": 0}
    for prices, message in (
        ({"m1": free, "m2": rate, "judge": rate}, "prices of 0"),
        ({"m1": rate, "m2": rate, "judge": {**rate, "currency": "EUR"}}, "one currency"),
    ):
        (tmp_path / "prices.json").write_text(json.dumps(prices), encoding="utf-8")
        assert trial.main([*paid, "--max-cost", "50"]) == 2
        assert message in capsys.readouterr().err


def test_no_model_and_no_output_say_what_to_do(capsys):
    assert trial.main([]) == 2
    assert "--invented pass" in capsys.readouterr().err
    assert trial.main(["--invented", "pass"]) == 2
    assert "--output is needed" in capsys.readouterr().err
    assert trial.main(["--dry-run"]) == 0
    assert "240 requests" in capsys.readouterr().out
