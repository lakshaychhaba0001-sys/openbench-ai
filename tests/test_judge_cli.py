"""A judge from the command line, its cost under --max-cost, and resuming a judged run (#423, #455).

Every judge here is a fake one, made through the provider registry. Nothing uses the network.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.checklist import parse_checklist
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.evaluator import EvaluationConfig, Evaluator, ResponseItem
from openbench.exceptions import ConfigurationError
from openbench.experiments import ExperimentManager
from openbench.judging import (
    CostCeiling,
    JudgeOptionError,
    comparable_options,
    judge_plans,
    parse_judge_model,
    with_judge,
)
from openbench.metrics.base import JudgeCallPlan
from openbench.performance import (
    PricingConfig,
    ceiling_tokens,
    estimate_local_tokens,
    is_counted_high,
    stored_price_source,
)

PLAIN = [
    {"id": "q1", "category": "math", "prompt": "one two three four five six seven eight nine ten", "expected_answer": "10"},
    {"id": "q2", "category": "math", "prompt": "alpha beta gamma delta", "expected_answer": "4"},
]
POINTS = [{"id": "refund", "text": "Says the money comes back"}, {"id": "polite", "text": "Polite", "quote": False}]
CHECKED = [
    {"id": "s1", "category": "support", "prompt": "I was charged twice.", "metadata": {"checklist": POINTS}},
    {"id": "s2", "category": "support", "prompt": "Where is my parcel?", "metadata": {"checklist": POINTS}},
]
PRICES = {
    "m": {"prompt_cost_per_1k_tokens": 2.5, "completion_cost_per_1k_tokens": 1.0},
    "judge-x": {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 2.0},
}


class Calls:
    """What reached the fake providers, in order: ``("model" or "judge", record ID)``."""

    def __init__(self) -> None:
        self.log: list[tuple[str, str]] = []
        self.judges: list[BaseModelAdapter] = []
        self.broken: set[str] = set()  # record IDs that the model fails on
        self.lock = threading.Lock()

    def of(self, kind: str) -> list[str]:
        return [record_id for who, record_id in self.log if who == kind]


@pytest.fixture
def calls(monkeypatch, tmp_path) -> Calls:
    seen = Calls()
    monkeypatch.chdir(tmp_path)  # the judge's cache folder is made in the current one

    class Model(BaseModelAdapter):
        provider_name = "fake_model"

        def generate_one(self, record) -> ResponseItem:
            with seen.lock:
                seen.log.append(("model", record.id))
            if record.id in seen.broken:
                raise RuntimeError("model is down")
            return ResponseItem(id=record.id, response="the money comes back", latency_ms=1.0)

    class Judge(BaseModelAdapter):
        provider_name = "fake_judge"

        def __init__(self, model_name, model_version="latest", generation_config=None, timeout_seconds=30.0,
                     endpoint=None, api_key_env=None) -> None:
            super().__init__(
                model_name=model_name, model_version=model_version,
                generation_config=generation_config, timeout_seconds=timeout_seconds,
            )
            self.endpoint, self.api_key_env = endpoint, api_key_env
            seen.judges.append(self)

        def generate_one(self, record) -> ResponseItem:
            with seen.lock:
                seen.log.append(("judge", record.id))
            if self.api_key_env is not None and not os.environ.get(self.api_key_env):
                raise RuntimeError("401 no API key")
            reply = "1 | YES | the money comes back\n2 | YES |" if "Points:" in record.prompt else "5"
            return ResponseItem(id=record.id, response=reply, latency_ms=1.0)

    monkeypatch.setitem(PROVIDER_REGISTRY, "fake_model", Model)
    monkeypatch.setitem(PROVIDER_REGISTRY, "fake_judge", Judge)
    return seen


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def _json(path: Path, payload: object) -> str:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _run(tmp_path: Path, rows: list[dict], *extra: str, model: str = "m") -> list[str]:
    return ["run", "--dataset", _write(tmp_path / "data.jsonl", rows), "--provider", "fake_model", "--model", model,
            "--experiments-dir", str(tmp_path / "runs"), "--cache-dir", str(tmp_path / "cache"), *extra]


def _profile(tmp_path: Path, **payload: object) -> str:
    return _json(tmp_path / "profile.json", {"name": "p", **payload})


def _priced(options: dict) -> dict:
    return {"provider": "fake_judge", "model": "judge-x", "prompt_cost_per_1k_tokens": 1.0,
            "completion_cost_per_1k_tokens": 2.0, **options}


def _stored(tmp_path: Path) -> list:
    return ExperimentManager(tmp_path / "runs").list_runs()


MODEL_PRICES = ("--prompt-cost-per-1k", "2.5", "--completion-cost-per-1k", "1.0")
HAND = ("--repetitions", "2", "--max-tokens", "100", *MODEL_PRICES)

# -- the hand-worked ceilings of #455 ---------------------------------------------------------
#
# Model, as in test_run_max_cost.py: 0.60 USD.
# Judge, with the rubric "Score it.". Line by line, the template counts 22 for its first line, 4
# for the rubric, 5 for "[Question]", 5 for "[Response]", 28 for its last line and 9 line breaks:
# 73 tokens, and 8 for every prompt. With q1 (16) that is 97, with q2 (8) it is 89. Each answer
# counts as 100 tokens, the run's max_tokens. Two repetitions:
#   prompt (97 + 100 + 89 + 100) * 2 = 772 tokens -> 0.772 USD at 1.0 per 1,000
#   replies 4 * 16 = 64 tokens                    -> 0.128 USD at 2.0 per 1,000
# Judge 0.90 USD, together 1.50 USD.


def test_dry_run_shows_model_judge_and_total(tmp_path, capsys, calls) -> None:
    config = _profile(tmp_path, metrics=["llm_judge"], metric_options={"llm_judge": _priced({"rubric": "Score it.", "max_tokens": 16})})
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--dry-run", "--max-cost", "1.5")) == 0
    out = capsys.readouterr().out
    assert "Judge calls (llm_judge): up to 4 (fake_judge/judge-x)\n" in out
    assert "Estimated model cost ceiling: 0.6 USD\n" in out
    assert "Estimated judge cost ceiling: 0.9 USD (llm_judge: up to 4 call(s) with fake_judge/judge-x)\n" in out
    assert ("Estimated cost ceiling: 1.5 USD (model and judge; prompt tokens estimated locally; "
            "completions counted at max_tokens)\n") in out
    assert "Max cost check: 1.5 USD vs --max-cost 1.5 USD: within limit (would pass)" in out
    assert calls.log == [] and not (tmp_path / "runs").exists() and not (tmp_path / ".openbench_judge_cache").exists()


def test_the_reference_answer_counts_when_the_judge_sees_it(tmp_path, capsys, calls) -> None:
    # "[Reference answer]" is 7 tokens, with 3 line breaks more, and the answers are " 10" and "4".
    # Those are 2 digits and 1: 109 and 100 tokens for the prompts.
    # (109 + 100 + 100 + 100) * 2 = 818 tokens -> 0.818 + 0.128 = 0.946 USD.
    options = _priced({"rubric": "Score it.", "show_reference": True, "max_tokens": 16})
    config = _profile(tmp_path, metrics=["llm_judge"], metric_options={"llm_judge": options})
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "Estimated judge cost ceiling: 0.946 USD" in out and "Estimated cost ceiling: 1.546 USD" in out


def test_a_judge_that_breaks_the_limit_stops_the_run_before_any_request(tmp_path, capsys, calls) -> None:
    config = _profile(tmp_path, metrics=["llm_judge"], metric_options={"llm_judge": _priced({"rubric": "Score it.", "max_tokens": 16})})
    # The model alone (0.6) is under this limit. With its judge (1.5) it isn't.
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--max-cost", "1.4")) == 2
    err = capsys.readouterr().err
    assert "Error: estimated cost ceiling 1.5 USD exceeds --max-cost 1.4 USD (model and judge;" in err
    assert calls.log == [] and not (tmp_path / "runs").exists()

    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--max-cost", "1.5")) == 0
    assert len(calls.of("model")) == 4


def test_a_judge_without_prices_leaves_the_dry_run_as_it_was(tmp_path, capsys, calls) -> None:
    config = _profile(tmp_path, metrics=["llm_judge"],
                      metric_options={"llm_judge": {"provider": "fake_judge", "model": "judge-x"}})
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--dry-run", "--max-cost", "0.7")) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines()[6:] == [
        "Total requests: 4",
        "Judge calls (llm_judge): up to 4 (fake_judge/judge-x)",
        "Estimated cost ceiling: 0.6 USD (prompt tokens estimated locally, judge calls not included; "
        "completions counted at max_tokens)",
        "Max cost check: 0.6 USD vs --max-cost 0.7 USD: within limit (would pass)",
        "What is sent:",
        f"  the tasks in {tmp_path / 'data.jsonl'}",
        "Who gets your tasks:",
        "  fake_model/m: the tasks, at a place its plugin decides",
        "  fake_judge/judge-x (judge): the tasks and every answer, at a place its plugin decides",
        "No model requests were made. Cached answers are not looked up, so the real number can be lower.",
    ]
    assert "Note: --max-cost does not limit the judge of llm_judge (up to 4 call(s)" in captured.err
    assert calls.judges == []

    # It could always run under a limit, so it still can, and now it says what the limit leaves out.
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--max-cost", "0.7")) == 0
    assert "because it has no prices" in capsys.readouterr().err


@pytest.mark.parametrize("rows", [PLAIN, CHECKED])
def test_a_judge_named_with_a_flag_needs_prices_under_a_limit(tmp_path, capsys, calls, rows) -> None:
    extra = ("--metrics", "llm_judge") if rows is PLAIN else ()
    for dry in ((), ("--dry-run",)):
        code = main(_run(tmp_path, rows, *MODEL_PRICES, "--judge-model", "fake_judge=judge-x", "--max-cost", "9", *extra, *dry))
        assert code == 2
        err = capsys.readouterr().err
        assert "--max-cost requires token prices for the judge too, in USD" in err
        assert "can't limit fake_judge/judge-x, because it has no prices" in err
    assert calls.log == []


@pytest.mark.parametrize("extra", [(), ("--dry-run",)])
def test_a_limit_refuses_a_named_judge_with_prices_in_another_currency(tmp_path, capsys, calls, extra) -> None:
    prices = _json(tmp_path / "prices.json", {"m": PRICES["m"], "judge-x": {**PRICES["judge-x"], "currency": "EUR"}})
    command = _run(tmp_path, CHECKED, "--judge-model", "fake_judge=judge-x", "--pricing-file", prices, *extra)
    assert main([*command, "--max-cost", "1000"]) == 2
    assert "because its prices are in EUR" in capsys.readouterr().err and calls.log == []
    # So is a checklist judge from a profile. Without a limit the run goes on.
    config = _profile(tmp_path, metrics=["checklist"], metric_options={"checklist": _priced({"currency": "EUR"})})
    assert main(_run(tmp_path, CHECKED, "--config", config, *MODEL_PRICES, "--max-cost", "1000", *extra)) == 2
    assert calls.log == [] and main(command) == 0


def test_other_currencies_are_shown_and_never_added(tmp_path, capsys, calls) -> None:
    config = _profile(tmp_path, metrics=["llm_judge"],
                      metric_options={"llm_judge": _priced({"rubric": "Score it.", "currency": "EUR", "max_tokens": 16})})
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--dry-run", "--max-cost", "0.7")) == 0
    captured = capsys.readouterr()
    assert "Estimated judge cost ceiling: 0.9 EUR (" in captured.out and "not added to the USD total" in captured.out
    assert "Estimated cost ceiling: 0.6 USD (prompt tokens estimated locally, judge calls not included;" in captured.out
    assert "because its prices are in EUR" in captured.err


def test_a_price_that_is_not_a_number_is_never_within_the_limit() -> None:
    plan = JudgeCallPlan("llm_judge", "p/j", 4, 100, 100, PricingConfig(float("nan"), 1.0))
    ceiling = CostCeiling(PricingConfig(1.0, 1.0).estimate_cost(10, 10), judges=[plan])
    assert not ceiling.within(1_000_000.0)
    assert not CostCeiling(None, judges=[plan]).within(1_000_000.0)


# -- text that tokenizers split finely --------------------------------------------------------

# The most tokens that seven real tokenizers needed for each text, measured on 23 December 2026:
# p50k_base, cl100k_base, o200k_base, DeepSeek, Mistral v1, Tekken and one older one.
MEASURED = [
    ("人人生而自由，在尊严和权利上一律平等。他们赋有理性和良心，并应以兄弟关系的精神相对待。", 86),
    ("すべての人間は、生まれながらにして自由であり、かつ、尊厳と権利とについて平等である。", 57),
    ("सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता और समानता प्राप्त है।", 139),
    ("மனிதப் பிறிவியினர் சகலரும் சுதந்திரமாகவே பிறக்கின்றனர்;", 155),
    ("ప్రతిపత్తిస్వత్వముల విషయమున మానవులెల్లరును జన్మతః స్వతంత్రులును సమానులును నగుదురు.", 232),
    ("يولد جميع الناس أحرارا متساوين في الكرامة والحقوق.", 48),
    ("Все люди рождаются свободными и равными в своем достоинстве и правах.", 73),
    ("😀🎉🚀❤️👍🏽👩\u200d👩\u200d👧\u200d👦🇮🇳🧿🫠🪷", 65),
    ("https://shop.example.com/orders/48213/items?ref=mail_2026-12&utm_source=newsletter&session=a8Fk29xQpL0", 51),
    ("9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08", 60),
]


ENGLISH = [
    ("All human beings are born free and equal in dignity and rights. They are endowed with reason and conscience "
     "and should act towards one another in a spirit of brotherhood.", 34),
    ("Hi, I was charged twice for order #48213 on 12/03/2026 (USD 1,249.50). Can you refund it? I've tried 3 times, "
     "and it's still \"pending\"...", 61),
    ("3.14159 2.71828 1.41421 1234567 89 0.001 48213 7777 1,249.50 2026-12-23", 72),
    ('{"id":"q1","items":[{"sku":"A-19","qty":3,"price":12.50},{"sku":"B-7","qty":1,"price":8.75}],"total":46.25}', 60),
    ("def add(a, b):\n    if a is None or b is None:\n        raise ValueError('missing')\n    return a + b\n\n"
     "print(add(2, 3) == 5)", 46),
]


@pytest.mark.parametrize(("text", "most"), MEASURED + ENGLISH)
def test_the_ceiling_is_never_below_real_tokenizers(text, most) -> None:
    assert ceiling_tokens(text) >= most


def test_how_a_ceiling_counts() -> None:
    counts = {
        "": 0, "a": 1, "cat": 1, "cats": 2, "two words": 1 + 2, "parseReply": 2 + 2, "2026": 4, "at 5": 1 + 1 + 1,
        "a, b": 3, "a\n    b": 1 + 1 + 1 + 1, "q17b": 4, "नमस्ते": 6 * 3, "please नमस्ते": 2 + 1 + 6 * 3, "été": 2 + 1 + 2,
        "\ud800": 3,  # half a character, which JSON lets through, is no error
    }
    assert {text: ceiling_tokens(text) - 8 for text in counts} == counts


def test_the_usual_estimate_has_not_changed() -> None:
    assert [estimate_local_tokens(text) for text in ("", "one two three", "人人生而自由，在尊严", "a, b = 1")] == [1, 4, 1, 5]


HINDI = "सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता प्राप्त है।"


def test_a_stopped_hindi_run_says_that_its_language_is_counted_high(tmp_path, capsys, calls) -> None:
    flags = ("--metrics", "accuracy", "--max-tokens", "1", "--prompt-cost-per-1k", "1000", "--completion-cost-per-1k", "0")
    note = "counted on the high side for this language"
    rows = [{"id": "h", "category": "qa", "prompt": HINDI, "expected_answer": "1"}]
    assert main(_run(tmp_path, rows, *flags, "--max-cost", str(estimate_local_tokens(HINDI)))) == 2
    captured = capsys.readouterr()
    assert note in captured.err and "you can raise the limit" in captured.err and calls.log == []
    assert main(_run(tmp_path, rows, *flags, "--max-cost", "1", "--dry-run")) == 0
    assert note in capsys.readouterr().out

    # Not when the run fits, and not for English.
    assert main(_run(tmp_path, rows, *flags, "--max-cost", "1000")) == 0
    assert main(_run(tmp_path, PLAIN, *flags, "--max-cost", "1")) == 2
    captured = capsys.readouterr()
    assert note not in captured.err + captured.out


def test_which_text_is_counted_high() -> None:
    assert is_counted_high([HINDI, "Answer in one word."]) and is_counted_high(["一年有几个月份？"])
    for text in ("Tous les êtres humains naissent libres", "\u201cYes\u201d \u2013 \u2026", "", f"{'word ' * 40}{HINDI}"):
        assert not is_counted_high([text])


# -- the line before a real run (#423) --------------------------------------------------------


def test_a_run_with_prices_shows_the_dry_runs_ceiling_first_on_standard_error(tmp_path, capsys, calls) -> None:
    command = _run(tmp_path, PLAIN, "--metrics", "accuracy", *HAND)
    assert main([*command, "--dry-run"]) == 0
    line = next(row for row in capsys.readouterr().out.splitlines() if row.startswith("Estimated cost ceiling"))
    assert main(command) == 0
    captured = capsys.readouterr()
    first, *_, last = captured.err.splitlines()
    assert first == line and last.startswith("This run cost about ")
    assert "Estimated" not in captured.out and captured.out.startswith("Run 'run_")


def test_the_ceiling_is_printed_before_the_first_request(tmp_path, calls, monkeypatch) -> None:
    import openbench.cli as cli

    printed_after: list[int] = []

    def watched(*args, **kwargs):
        if args and "Estimated cost ceiling" in str(args[0]):
            printed_after.append(len(calls.log))
        print(*args, **kwargs)

    monkeypatch.setattr(cli, "print", watched, raising=False)
    assert main(_run(tmp_path, PLAIN, "--metrics", "accuracy", *HAND)) == 0
    assert printed_after == [0] and calls.log


def test_a_run_without_prices_prints_no_ceiling(tmp_path, capsys, calls) -> None:
    assert main(_run(tmp_path, PLAIN, "--metrics", "accuracy")) == 0
    assert "cost" not in capsys.readouterr().err


# -- naming a judge without a profile ---------------------------------------------------------


def test_run_marks_checklists_with_a_judge_from_the_command_line(tmp_path, capsys, calls) -> None:
    prices = _json(tmp_path / "prices.json", PRICES)
    command = _run(tmp_path, CHECKED, "--judge-model", "fake_judge=judge-x", "--judge-endpoint", "https://judge.example.com/v1",
                   "--judge-api-key-env", "JUDGE_KEY", "--pass-mark", "0.5", "--pricing-file", prices)
    os.environ.pop("JUDGE_KEY", None)
    assert main([*command, "--dry-run"]) == 0
    out = capsys.readouterr().out
    # Both metrics share one judge, so its calls count once.
    assert out.count("Judge calls (") == 1 and "Judge calls (checklist_solved): up to 2 (fake_judge/judge-x)" in out
    assert calls.log == []

    os.environ["JUDGE_KEY"] = "k"
    try:
        assert main(command) == 0
    finally:
        del os.environ["JUDGE_KEY"]
    assert sorted(calls.of("judge")) == ["s1", "s2"]
    judge = calls.judges[-1]
    assert (judge.endpoint, judge.api_key_env) == ("https://judge.example.com/v1", "JUDGE_KEY")
    (record,) = _stored(tmp_path)
    assert record.aggregate_scores == {"checklist_solved": 1.0, "checklist": 1.0}
    stored = record.metric_configuration["metric_options"]
    assert stored["checklist"] == stored["checklist_solved"]
    assert stored["checklist"]["pass_mark"] == 0.5 and stored["checklist"]["api_key_env"] == "[REDACTED]"


def test_the_checklist_ceiling_matches_the_metrics_own_plan(tmp_path, capsys, calls) -> None:
    prices = _json(tmp_path / "prices.json", PRICES)
    assert main(_run(tmp_path, CHECKED, "--judge-model", "fake_judge=judge-x", "--pricing-file", prices,
                     "--max-tokens", "50", "--repetitions", "3", "--dry-run")) == 0
    out = capsys.readouterr().out
    records = DatasetLoader.load(tmp_path / "data.jsonl").records
    config = with_judge(EvaluationConfig(metric_names=["checklist"]), model="fake_judge=judge-x")
    judge = Evaluator(config=config).metrics[0].checklist_judge
    prompt = 3 * sum(ceiling_tokens(judge.build_prompt(r, parse_checklist(POINTS), "")) + 50 for r in records)
    judge_cost = round(prompt / 1000 * 1.0, 6) + round(3 * 2 * 4096 / 1000 * 2.0, 6)
    model_cost = 3 * sum(ceiling_tokens(r.prompt) for r in records) / 1000 * 2.5 + 3 * 2 * 50 / 1000 * 1.0
    assert f"Estimated judge cost ceiling: {round(judge_cost, 6)} USD (checklist_solved: up to 6 call(s)" in out
    assert f"Estimated cost ceiling: {round(judge_cost + model_cost, 6)} USD (model and judge;" in out


def test_limit_counts_only_the_limited_items(tmp_path, capsys, calls) -> None:
    command = _run(tmp_path, CHECKED, "--judge-model", "fake_judge=judge-x", "--limit", "1", "--repetitions", "2")
    assert main([*command, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Total requests: 2\n" in out and "Judge calls (checklist_solved): up to 2 (" in out
    assert main(command) == 0
    assert set(calls.of("model")) == set(calls.of("judge")) == {"s1"}


def test_evaluate_takes_the_same_judge_options(tmp_path, capsys, calls) -> None:
    responses = _json(tmp_path / "answers.json", {
        "model_name": "m", "model_version": "1",
        "responses": [{"id": "s1", "response": "the money comes back"}, {"id": "s2", "response": "no idea"}],
    })
    command = ["evaluate", "--dataset", _write(tmp_path / "data.jsonl", CHECKED), "--responses", responses,
               "--output", str(tmp_path / "report.json")]
    assert main(command) == 2
    assert "--judge-model" in capsys.readouterr().err and calls.log == []

    prices = _json(tmp_path / "prices.json", PRICES)
    assert main([*command, "--judge-model", "fake_judge=judge-x", "--pricing-file", prices, "--max-cost", "50"]) == 0
    assert "checklist judge: 2 call(s) planned with fake_judge/judge-x; estimated cost ceiling" in capsys.readouterr().err
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["aggregate_results"]["checklist_solved"]["evaluated_items"] == 1  # a made-up quote is unscored
    assert calls.of("model") == []

    assert main([*command, "--metrics", "keyword_coverage", "--pricing-file", prices]) == 2
    assert "no selected metric uses a judge" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [(), ("--dry-run",)])
def test_checklist_tasks_without_a_judge_exit_2_and_name_the_option(tmp_path, capsys, calls, extra) -> None:
    assert main(_run(tmp_path, CHECKED, *extra)) == 2
    assert "every task here has a checklist" in capsys.readouterr().err
    assert main(_run(tmp_path, CHECKED, "--metrics", "checklist", *extra)) == 2
    assert "checklist needs a judge model. Name it with --judge-model" in capsys.readouterr().err
    assert calls.log == [] and not (tmp_path / "runs").exists()


def test_metrics_that_are_named_are_kept(tmp_path, capsys, calls) -> None:
    both = [{**row, "expected_answer": "the money comes back"} for row in CHECKED]
    assert main(_run(tmp_path, both, "--metrics", "exact_match")) == 0
    config = _profile(tmp_path, metrics=["exact_match"])
    assert main(_run(tmp_path, both, "--config", config)) == 0
    assert [set(record.aggregate_scores) for record in _stored(tmp_path)] == [{"exact_match"}] * 2
    # A profile that names none is like no profile, and only the tasks it keeps count.
    config = _profile(tmp_path, dataset={"path": "x", "categories": ["support"]})
    assert main(_run(tmp_path, [*both, PLAIN[0]], "--config", config, "--judge-model", "fake_judge=j", "--dry-run")) == 0
    assert "Judge calls (checklist_solved): up to 2 (fake_judge/j)" in capsys.readouterr().out


def test_a_dry_run_is_refused_where_the_run_would_be(tmp_path, capsys, calls) -> None:
    mixed = [CHECKED[0], PLAIN[0]]
    for extra in ((), ("--metrics", "checklist", "--judge-model", "fake_judge=j")):
        codes, errors = [], []
        for dry in ((), ("--dry-run",)):
            codes.append(main(_run(tmp_path, mixed, *extra, *dry)))
            errors.append(capsys.readouterr().err.splitlines()[-1])
        assert codes == [1, 1] and errors[0] == errors[1] and "1 of 2 task(s) have none" in errors[0]
    # With the limit only the first task counts, and that one has a checklist.
    assert main(_run(tmp_path, mixed, *extra, "--limit", "1", "--dry-run")) == 0


@pytest.mark.parametrize(("flags", "message"), [
    (("--judge-model", "j"), "need a metric that uses a judge model"),
    (("--pass-mark", "0.5"), "need a metric that uses a judge model"),
    (("--metrics", "checklist_solved,checklist", "--judge-model", "j"),
     "No metric is called 'checklist_solved,checklist'. Write a space between two names, not a comma."),
    (("--metrics", "llm_judge", "--judge-model", "=j"), "NAME or PROVIDER=NAME"),
    (("--metrics", "llm_judge", "--judge-model", "fake_judge="), "NAME or PROVIDER=NAME"),
    (("--metrics", "llm_judge", "--judge-model", "j", "--pass-mark", "0.5"), "pass_threshold"),
    (("--metrics", "llm_judge", "--judge-model", "j", "--judge-endpoint", " "), "must not be empty"),
])
def test_wrong_judge_options_exit_2(tmp_path, capsys, calls, flags, message) -> None:
    assert main(_run(tmp_path, PLAIN, *flags)) == 2
    assert message in capsys.readouterr().err and calls.log == []


@pytest.mark.parametrize("mark", ["1.5", "-0.1", "nan"])
def test_the_pass_mark_is_a_share(tmp_path, capsys, calls, mark) -> None:
    assert main(_run(tmp_path, CHECKED, "--judge-model", "fake_judge=j", f"--pass-mark={mark}")) == 2
    assert "from 0 to 1" in capsys.readouterr().err


def test_a_judge_that_the_pricing_file_does_not_have(tmp_path, capsys, calls) -> None:
    prices = _json(tmp_path / "prices.json", {"m": PRICES["m"]})
    assert main(_run(tmp_path, CHECKED, "--judge-model", "fake_judge=judge-x", "--pricing-file", prices)) == 2
    assert "no entry for the judge model 'judge-x'" in capsys.readouterr().err
    # A profile's own judge ran without an entry before, so it still does.
    config = _profile(tmp_path, metrics=["llm_judge"],
                      metric_options={"llm_judge": {"provider": "fake_judge", "model": "judge-x"}})
    assert main(_run(tmp_path, PLAIN, "--config", config, "--pricing-file", prices, "--dry-run")) == 0
    assert "judge calls not included" in capsys.readouterr().out


# -- which setting wins -----------------------------------------------------------------------


def test_judge_model_is_split_at_the_first_equals_sign() -> None:
    assert parse_judge_model("qwen2.5:7b") == (None, "qwen2.5:7b")
    assert parse_judge_model("ollama=org/model=v2") == ("ollama", "org/model=v2")


def test_flags_win_and_another_judge_does_not_inherit_prices_or_keys(tmp_path) -> None:
    own = _priced({"endpoint": "https://a.example.com/v1", "api_key_env": "A_KEY", "model_version": "3", "max_tokens": 64})
    config = EvaluationConfig(metric_names=["checklist_solved", "checklist"], metric_options={"checklist": own})

    def options(**flags):
        result = with_judge(config, **flags).metric_options
        assert result["checklist"] == result["checklist_solved"]
        return result["checklist"]

    assert with_judge(config) is config
    assert options(model="judge-x") == own
    same_provider = options(model="judge-y")
    assert same_provider == {"provider": "fake_judge", "model": "judge-y", "endpoint": "https://a.example.com/v1",
                             "api_key_env": "A_KEY", "max_tokens": 64}
    assert options(model="ollama=judge-x") == {"provider": "ollama", "model": "judge-x", "max_tokens": 64}
    moved = options(endpoint="https://b.example.com/v1", api_key_env="B_KEY", pass_mark=0.9)
    assert moved == {**own, "endpoint": "https://b.example.com/v1", "api_key_env": "B_KEY", "pass_mark": 0.9}

    prices = _json(tmp_path / "prices.json", {"judge-x": {**PRICES["judge-x"], "prompt_cost_per_1k_tokens": 7, "currency": "EUR"}})
    assert options(pricing_file=prices) == {
        **own, "prompt_cost_per_1k_tokens": 7.0, "currency": "EUR",
        "price_source": "pricing_file", "price_source_file": "prices.json",
    }
    assert config.metric_options == {"checklist": own}  # the caller's configuration is not changed


def test_options_of_checklist_solved_alone_are_taken_over(tmp_path) -> None:
    config = EvaluationConfig(metric_names=["checklist_solved"], metric_options={"checklist": _priced({}), "accuracy": {}})
    assert with_judge(config, pass_mark=0.4).metric_options == {
        "checklist_solved": {**_priced({}), "pass_mark": 0.4}, "accuracy": {},
    }


def test_two_judges_are_added_and_a_missing_price_is_named() -> None:
    price = PricingConfig(1.0, 1.0)
    first = JudgeCallPlan("checklist", "p/a", 2, 1000, 1000, price)
    second = JudgeCallPlan("llm_judge", "p/b", 2, 500, 500, PricingConfig(1.0, 1.0, "usd"))
    third = JudgeCallPlan("custom", "p/c", 2, 0, 0, None)
    ceiling = CostCeiling(price.estimate_cost(1000, 0), judges=[first, second, third])
    assert ceiling.total == 4.0 and ceiling.not_counted == [third]
    assert "custom judge calls not included" in ceiling.basis()
    assert len(ceiling.lines()) == 4


def test_judge_prices_without_model_prices(tmp_path, capsys, calls) -> None:
    config = _profile(tmp_path, metrics=["llm_judge"], metric_options={"llm_judge": _priced({})})
    assert main(_run(tmp_path, PLAIN, "--config", config, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "Estimated judge cost ceiling: " in out and "The model has no prices" in out and "Estimated cost ceiling" not in out


def test_a_new_judge_price_does_not_make_runs_incomparable(tmp_path, capsys, calls) -> None:
    for model, price in (("a", 1.0), ("b", 2.0)):
        entry = {"prompt_cost_per_1k_tokens": price, "completion_cost_per_1k_tokens": price}
        prices = _json(tmp_path / "prices.json", {model: entry, "judge-x": entry})
        assert main(_run(tmp_path, CHECKED, "--judge-model", "fake_judge=judge-x", "--pricing-file", prices, model=model)) == 0
    runs = [record.run_id for record in _stored(tmp_path)]
    capsys.readouterr()
    command = ["analyze", "--runs", *runs, "--metric", "checklist_solved", "--experiments-dir", str(tmp_path / "runs")]
    assert main(command) == 0, capsys.readouterr().err
    assert comparable_options({"model": "j", "currency": "USD"}) == {"model": "j"}
    assert comparable_options(None) is None


# -- where the judge's prices came from (#422) -------------------------------------------------


def _judge_source(evaluation, metric: str) -> tuple[str | None, str | None]:
    return stored_price_source(evaluation.aggregate_results[metric].details["judge_estimated_cost"])


def test_a_judges_prices_record_where_they_came_from(tmp_path, capsys, calls) -> None:
    manager = ExperimentManager(tmp_path / "runs")
    (tmp_path / "folder").mkdir()
    prices = _json(tmp_path / "folder" / "prices.json", PRICES)
    # A source written in the profile itself is not believed.
    options = _priced({"price_source": "cli_flags", "price_source_file": "invented.json"})
    done: set[str] = set()
    for metric, rows in (("llm_judge", PLAIN), ("checklist", CHECKED)):
        profile = _profile(tmp_path, metrics=[metric], metric_options={metric: options})
        seen = set()
        # The cost flags are the model's own: they don't change where the judge's prices are from.
        for extra, expected in (
            ((), ("profile", None)),
            (MODEL_PRICES, ("profile", None)),
            (("--pricing-file", prices), ("pricing_file", "prices.json")),
            ((*MODEL_PRICES, "--pricing-file", prices), ("pricing_file", "prices.json")),
        ):
            assert main(_run(tmp_path, rows, "--config", profile, *extra)) == 0
            (run_id,) = {record.run_id for record in _stored(tmp_path)} - seen - done
            seen.add(run_id)
            assert _judge_source(manager.load_evaluation(run_id), metric) == expected
        done |= seen
    stored = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "runs").rglob("*") if p.is_file())
    assert "invented.json" not in stored
    assert str(tmp_path / "folder") not in stored


@pytest.mark.parametrize("from_file", [False, True])
def test_a_limit_still_refuses_a_judge_priced_in_another_currency(tmp_path, capsys, calls, from_file) -> None:
    options = _priced({"currency": "USD" if from_file else "EUR"})
    profile = _profile(tmp_path, metrics=["checklist_solved"], metric_options={"checklist_solved": options})
    command = _run(tmp_path, CHECKED, "--config", profile, *MODEL_PRICES, "--max-cost", "1000")
    if from_file:
        # The file wins over the profile, so its currency counts, not the profile's.
        entry = {**PRICES["judge-x"], "currency": "EUR"}
        command += ["--pricing-file", _json(tmp_path / "prices.json", {"judge-x": entry})]
    capsys.readouterr()
    assert main(command) == 2
    assert "its prices are in EUR" in capsys.readouterr().err
    assert calls.log == [] and _stored(tmp_path) == []


def test_a_price_source_alone_is_not_a_price(tmp_path, capsys, calls) -> None:
    options = {"provider": "fake_judge", "model": "judge-x", "price_source": "pricing_file"}
    profile = _profile(tmp_path, metrics=["checklist_solved"], metric_options={"checklist_solved": options})
    command = _run(tmp_path, CHECKED, "--config", profile, *MODEL_PRICES)
    assert main([*command, "--max-cost", "1000"]) == 2
    assert "it has no prices" in capsys.readouterr().err and calls.log == []

    assert main(command) == 0
    (record,) = _stored(tmp_path)
    evaluation = ExperimentManager(tmp_path / "runs").load_evaluation(record.run_id)
    assert "judge_estimated_cost" not in evaluation.aggregate_results["checklist_solved"].details


def test_the_price_source_does_not_make_runs_incomparable(tmp_path, capsys, calls) -> None:
    profile = _profile(tmp_path, metrics=["checklist_solved"], metric_options={"checklist_solved": _priced({})})
    prices = _json(tmp_path / "prices.json", PRICES)
    assert main(_run(tmp_path, CHECKED, "--config", profile, model="a")) == 0
    assert main(_run(tmp_path, CHECKED, "--config", profile, "--pricing-file", prices)) == 0
    runs = [record.run_id for record in _stored(tmp_path)]
    command = ["analyze", "--runs", *runs, "--metric", "checklist_solved", "--experiments-dir", str(tmp_path / "runs")]
    assert main(command) == 0, capsys.readouterr().err


def test_a_resumed_run_keeps_the_source_of_the_judges_prices(tmp_path, capsys, calls, monkeypatch) -> None:
    prices = _json(tmp_path / "prices.json", PRICES)
    run_id = _partial_run(tmp_path, calls, monkeypatch, "--pricing-file", prices)
    assert main(["runs", "resume", run_id, "--experiments-dir", str(tmp_path / "runs"),
                 "--cache-dir", str(tmp_path / "cache"), "--judge-api-key-env", "JUDGE_KEY"]) == 0
    evaluation = ExperimentManager(tmp_path / "runs").load_evaluation(run_id)
    assert _judge_source(evaluation, "checklist_solved") == ("pricing_file", "prices.json")


def test_plan_of_llm_judge_is_never_below_what_the_run_does(tmp_path, capsys, calls) -> None:
    options = _priced({"max_tokens": 9})
    evaluator = Evaluator(config=EvaluationConfig(metric_names=["accuracy", "llm_judge"], metric_options={"llm_judge": options}))
    records = DatasetLoader.load(_write(tmp_path / "d.jsonl", PLAIN)).records
    (plan,) = judge_plans(evaluator.metrics, records, max_response_tokens=20, repetitions=3)
    assert (plan.metric, plan.judge, plan.calls, plan.completion_tokens) == ("llm_judge", "fake_judge/judge-x", 6, 54)
    metric = evaluator.metrics[1]
    answer = " ".join(["word"] * 15)  # 15 words are 20 tokens
    real = 3 * sum(estimate_local_tokens(metric.build_prompt(record, answer)) for record in records)
    assert real <= plan.prompt_tokens


# -- resuming a run whose judge needs a key ---------------------------------------------------


def _partial_run(tmp_path, calls, monkeypatch, *extra: str) -> str:
    """A run where the model failed on one item, with a judge whose key is in JUDGE_KEY."""
    monkeypatch.setenv("JUDGE_KEY", "k")
    calls.broken = {"s2"}
    command = _run(tmp_path, CHECKED, "--judge-model", "fake_judge=judge-x", "--judge-api-key-env", "JUDGE_KEY",
                   "--max-attempts", "1", *extra)
    assert main(command) == 1
    calls.broken = set()
    calls.log.clear()
    return _stored(tmp_path)[0].run_id


def test_resume_needs_the_judges_key_variable_and_says_so_before_any_request(tmp_path, capsys, calls, monkeypatch) -> None:
    run_id = _partial_run(tmp_path, calls, monkeypatch)
    resume = ["runs", "resume", run_id, "--experiments-dir", str(tmp_path / "runs"), "--cache-dir", str(tmp_path / "cache")]
    capsys.readouterr()
    assert main(resume) == 2
    err = capsys.readouterr().err
    assert "--judge-api-key-env NAME" in err and "fake_judge" in err
    assert calls.log == []

    assert main([*resume, "--judge-api-key-env", "JUDGE_KEY"]) == 0
    assert calls.of("model") == ["s2"] and "s2" in calls.of("judge")
    (record,) = _stored(tmp_path)
    assert record.status == "completed" and record.aggregate_scores["checklist_solved"] == 1.0
    assert record.metric_configuration["metric_options"]["checklist"]["api_key_env"] == "[REDACTED]"
    assert "JUDGE_KEY" not in "".join(
        path.read_text(encoding="utf-8") for path in (tmp_path / "runs").rglob("*") if path.is_file()
    )


def test_a_repeat_group_resumes_with_the_judges_key_variable(tmp_path, capsys, calls, monkeypatch) -> None:
    _partial_run(tmp_path, calls, monkeypatch, "--repetitions", "2")
    group = _stored(tmp_path)[0].repeat_group_id
    assert group
    resume = ["runs", "resume", group, "--experiments-dir", str(tmp_path / "runs"), "--cache-dir", str(tmp_path / "cache")]
    assert main(resume) == 2 and calls.log == []
    assert main([*resume, "--judge-api-key-env", "JUDGE_KEY"]) == 0
    assert calls.of("model") == ["s2", "s2"]
    assert ExperimentManager(tmp_path / "runs").verify_group(group)["valid"]


def _record_with(tmp_path, calls, monkeypatch, options: dict, names: list[str]):
    record = _stored(tmp_path)[0]
    record.metric_configuration = {"metric_names": names, "metric_options": options}
    return record


def test_which_stored_judges_need_a_name(tmp_path, calls, monkeypatch) -> None:
    from openbench.experiments import JudgeKeyVariableError, evaluation_config_from_record

    _partial_run(tmp_path, calls, monkeypatch)
    hidden = {"model": "j", "api_key_env": "[REDACTED]"}

    def config(options: dict, names: list[str], name: str | None = None):
        rebuilt = evaluation_config_from_record(
            _record_with(tmp_path, calls, monkeypatch, options, names), judge_api_key_env=name
        ).metric_options
        return {metric: {k: v for k, v in own.items() if k != "stored_max_tokens"} for metric, own in rebuilt.items()}

    # A judge on this machine may need no key, and one that isn't selected isn't called.
    for fine in ({"llm_judge": hidden}, {"llm_judge": {**hidden, "endpoint": "http://127.0.0.1:9/v1"}},
                 {"checklist": {**hidden, "provider": "anthropic"}, "llm_judge": {"model": "j"}}):
        assert config(fine, ["llm_judge"]) == fine
    for remote in ({**hidden, "provider": "anthropic"}, {**hidden, "endpoint": "https://a.example.com/v1"}):
        with pytest.raises(JudgeKeyVariableError, match="llm_judge"):
            config({"llm_judge": remote}, ["llm_judge"])
        assert config({"llm_judge": remote}, ["llm_judge"], " K ") == {"llm_judge": {**remote, "api_key_env": "K"}}
        assert config({"checklist": remote}, ["checklist_solved"], "K") == {"checklist": {**remote, "api_key_env": "K"}}
    # One key must not go to two different places.
    two = {"llm_judge": {**hidden, "provider": "anthropic"}, "checklist": {**hidden, "endpoint": "https://a.example.com/v1"}}
    with pytest.raises(JudgeKeyVariableError, match="different providers"):
        config(two, ["llm_judge", "checklist"], "K")
    with pytest.raises(JudgeKeyVariableError, match="none to name"):
        config({"llm_judge": {"model": "j"}}, ["llm_judge"], "K")


def test_the_errors_are_configuration_errors() -> None:
    assert issubclass(JudgeOptionError, ConfigurationError)
