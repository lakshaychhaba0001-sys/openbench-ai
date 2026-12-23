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
    tries: dict[tuple[str, str, str], int] = {}
    broken: set[str] = set()
    no_tokens = False
    judge_skips: set[str] = set()
    #: Output tokens of every answer, if not those of the invented one.
    tokens_out: int | None = None
    #: Thinking tokens that are billed, and only shown in the total.
    hidden = 0
    #: How many times each section, or each call of the judge, comes after the timeout.
    late = judge_late = 0
    #: Output tokens of the judge, if not the most allowed.
    judge_writes: int | None = None
    #: The section at which someone presses Ctrl+C.
    interrupt: str | None = None
    #: What was billed, in thousandths, in all and for the two models.
    bill: list[float] = []
    bill_of_models: list[float] = []

    def generate_one(self, record):
        Fake.asked.append((self.model_name, record.id))
        judge = self.model_name == "judge"
        if record.id in Fake.broken:
            raise ValueError("no such model")
        if record.id == Fake.interrupt:
            raise KeyboardInterrupt
        # The judge asks about the same section once for each model, with another prompt.
        tries = Fake.tries[key] = Fake.tries.get(key := (self.model_name, record.id, record.prompt), 0) + 1
        inner = trial.InventedJudge() if judge else trial.InventedModel("pass", self.model_name == "m2")
        answer = inner.generate_one(record)
        limit = self.generation_config.max_tokens
        usage = dict(answer.token_usage)
        if judge:
            usage = {"prompt_tokens": trial.estimate_local_tokens(record.prompt), "completion_tokens": Fake.judge_writes or limit}
        else:
            usage["completion_tokens"] = Fake.tokens_out or min(limit, usage["completion_tokens"])
        thinking = 0 if judge else Fake.hidden
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"] + thinking
        cost = usage["prompt_tokens"] * 0.002 + (usage["completion_tokens"] + thinking) * 0.01
        Fake.bill.append(cost)
        if not judge:
            Fake.bill_of_models.append(cost)
        if tries <= (Fake.judge_late if judge else Fake.late):
            raise TimeoutError("timed out")
        text = answer.response
        if judge and record.id in Fake.judge_skips:
            text = text.split("\n")[0]
        return ResponseItem(record.id, text, answer.latency_ms, None if Fake.no_tokens else usage)


@pytest.fixture
def paid(tmp_path, monkeypatch):
    monkeypatch.setattr("openbench.execution.time.sleep", lambda seconds: None)  # no waiting between attempts
    monkeypatch.setattr(trial, "create_provider", lambda provider, **options: Fake(**options))
    for name, value in (("asked", []), ("broken", set()), ("no_tokens", False), ("judge_skips", set()),
                        ("tokens_out", None), ("hidden", 0), ("late", 0), ("judge_late", 0), ("judge_writes", None), ("interrupt", None),
                        ("bill", []), ("bill_of_models", []), ("tries", {})):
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
    # Worked by hand from the token counts.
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


def _ceiling() -> float:
    model, judge = trial.needs(JOBS, 4096, 1024)
    return trial.trial_cost(model, judge, [trial.Model("x", Fake("x"), PRICES)] * 3, most=True)


def _billed() -> float:
    return sum(Fake.bill) / 1000


def _wallet(tmp_path) -> dict:
    return json.loads((tmp_path / "out/spent.json").read_text(encoding="utf-8"))


def test_what_was_used_is_counted_for_both_models_and_the_judge(paid, tmp_path, capsys):
    assert trial.main([*paid, "--max-cost", "50"]) == 0
    assert "of 50.0 USD used" in capsys.readouterr().err
    wallet = _wallet(tmp_path)
    assert wallet["spent"] == pytest.approx(_billed()) and wallet["assumed"] == wallet["on_the_way"] == 0
    requests = len(Fake.bill)
    assert requests == len(Fake.asked) > 400
    # All is done, so a limit below what was used only stops new requests.
    assert trial.main([*paid, "--max-cost", "1"]) == 0
    assert len(Fake.bill) == requests


def test_a_provider_that_ignores_max_tokens_is_stopped_after_one_answer(paid, capsys):
    """It doesn't count thinking: 12,000 tokens for each answer would cost twice the limit."""
    Fake.tokens_out = 12_000
    for _ in range(2):  # the second run sees the saved answer and asks nothing
        assert trial.main([*paid, "--max-cost", "20"]) == 1
        assert "doesn't keep to the limit" in capsys.readouterr().err
        assert len(Fake.asked) == 1
    assert _billed() < 0.13


def test_thinking_that_is_only_in_the_total_is_part_of_the_cost(paid, tmp_path):
    Fake.hidden = 300
    assert trial.main([*paid, "--max-cost", "50"]) == 0
    results = json.loads((tmp_path / "out/results.json").read_text(encoding="utf-8"))
    true = sum(report["cost"]["actual"] for report in results["reports"])
    assert true == pytest.approx(sum(Fake.bill_of_models) / 1000)


@pytest.mark.parametrize("at_a_time", ["1", "4"])
def test_answers_that_come_too_late_never_add_up_to_more_than_the_limit(paid, tmp_path, capsys, at_a_time):
    """Each section is written and billed twice after the timeout, before it arrives in time."""
    Fake.tokens_out = 4096
    Fake.late = 2
    limit = _ceiling() + 1
    codes = []
    while not codes or codes[-1] == 1:
        before = len(Fake.asked)
        codes.append(trial.main([*paid, "--max-cost", str(limit), "--concurrency", at_a_time]))
        asked = Fake.asked[before:]
        assert len(set(asked)) == len(asked)  # one attempt after a timeout, not three
        assert len(codes) < 100
    assert codes[0] == 1 and codes[-1] == 2
    assert "was already used" in capsys.readouterr().err
    assert _billed() <= _wallet(tmp_path)["spent"] + 1e-9 <= limit + 1e-6


def test_a_judge_that_repeats_its_calls_stays_under_the_limit_and_carries_on(paid, tmp_path, capsys):
    """Every call of the judge is billed twice after the timeout, before the third one arrives."""
    Fake.tokens_out = 4096
    Fake.judge_late = 2
    limit = _ceiling() + 0.01
    command = [*paid, "--max-cost"]
    assert trial.main([*command, str(limit)]) == 1
    error = capsys.readouterr().err
    assert "no longer fits" in error and "higher --max-cost" in error
    assert not (tmp_path / "out/report.md").exists()
    assert _billed() <= limit
    calls = [name for name, _ in Fake.asked]
    assert calls.count("m1") == calls.count("m2") == 120 and 0 < calls.count("judge") < 600

    assert trial.main([*command, str(limit)]) == 1  # the same limit: nothing more is sent
    assert [name for name, _ in Fake.asked] == calls

    assert trial.main([*command, str(3 * limit)]) == 0
    calls = [name for name, _ in Fake.asked]
    # Three for each question to the judge, which answers the same question about two models once.
    questions = len({prompt for name, _, prompt in Fake.tries if name == "judge"})
    assert calls.count("m1") == 120 and calls.count("judge") == 3 * questions > 600
    assert _billed() <= _wallet(tmp_path)["spent"] + 1e-9 <= 3 * limit


def test_a_run_that_is_killed_doesnt_forget_its_last_request(paid, tmp_path):
    Fake.interrupt = JOBS[0].records[3].id
    with pytest.raises(KeyboardInterrupt):
        trial.main([*paid, "--max-cost", "50"])
    wallet = _wallet(tmp_path)
    assert wallet["on_the_way"] > 0.04 and wallet["spent"] == pytest.approx(_billed())
    Fake.interrupt = None
    assert trial.main([*paid, "--max-cost", "50"]) == 0
    assert _wallet(tmp_path)["spent"] == pytest.approx(_billed() + wallet["on_the_way"])

    # The file is written before each request, so a run that is killed at once shows it too.
    seen = []
    model = trial.Model("a", Fake("m1", generation_config=GenerationConfig(max_tokens=4096)), PRICES)
    purse = trial.Wallet(tmp_path / "other.json", 1.0, "USD")
    watched = purse.watch(model, lambda *_: seen.append(json.loads((tmp_path / "other.json").read_text("utf-8"))))
    watched.generate_one(JOBS[0].records[0])
    assert seen[0]["on_the_way"] == pytest.approx(
        (trial.ceiling_tokens(JOBS[0].records[0].prompt) * 0.002 + 4096 * 0.01) / 1000)


def test_two_runs_never_work_in_one_folder_and_a_killed_run_leaves_it_free(paid, tmp_path, capsys):
    out = tmp_path / "out"
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; sys.path[:0] = sys.argv[1:3]\n"
         "from pathlib import Path\nimport estimate_trial\n"
         "with estimate_trial.only_run(Path(sys.argv[3])):\n"
         "    print('held', flush=True); sys.stdin.read()",
         str(ROOT / "scripts"), str(ROOT / "src"), str(out)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        assert trial.main([*paid, "--max-cost", "50"]) == 1
        error = capsys.readouterr().err
        assert "Another run is working in" in error and "No request was made now" in error
        assert Fake.asked == [] and [path.name for path in out.iterdir()] == ["trial.lock"]
    finally:
        holder.kill()
        holder.communicate()
    assert (out / "trial.lock").exists()  # the file is still there, but nobody holds it
    assert trial.main([*paid, "--max-cost", "50"]) == 0


def test_a_judge_that_ignores_max_tokens_isnt_helped_by_more_money(paid, capsys):
    Fake.judge_writes = 5000
    assert trial.main([*paid, "--max-cost", "50"]) == 1
    error = capsys.readouterr().err
    assert "Choose another model or provider" in error and "higher --max-cost" not in error
    assert [name for name, _ in Fake.asked].count("judge") == 1


def test_a_count_of_zero_is_no_count():
    def item(**usage):
        return ResponseItem("a", "text", 1.0, usage)

    assert trial.usable_tokens(item(prompt_tokens=5, completion_tokens=5))
    assert not trial.usable_tokens(item(prompt_tokens=0, completion_tokens=5))
    assert not trial.usable_tokens(item(prompt_tokens=5, completion_tokens=0))
    assert trial.output_tokens(item(prompt_tokens=5, completion_tokens=5, reasoning_tokens=70)) == 70


def test_money_that_cant_be_counted_on_is_refused(paid, tmp_path, capsys):
    assert trial.main([*paid, "--max-cost", "50"]) == 0
    spent = tmp_path / "out/spent.json"
    kept = spent.read_text(encoding="utf-8")
    for text, message in (("{}", "isn't known what this trial already cost"),
                          (kept.replace("USD", "EUR"), "prices in EUR"), (None, "no spent.json")):
        spent.unlink() if text is None else spent.write_text(text, encoding="utf-8")
        assert trial.main([*paid, "--max-cost", "50"]) == 2
        assert message in capsys.readouterr().err


def test_paid_answers_are_kept_when_several_requests_run_and_one_stops_the_rest(paid, tmp_path):
    Fake.broken = {record.id for job in JOBS[1:] for record in job.records}
    assert trial.main([*paid, "--max-cost", "50", "--concurrency", "4"]) == 1
    saved = trial.read_answers(tmp_path / "out/answers.jsonl")
    assert len(saved["a"]) == len(Fake.bill) > 0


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
