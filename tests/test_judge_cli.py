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
from openbench.performance import PricingConfig, ceiling_tokens, estimate_local_tokens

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
# Model, as in test_run_max_cost.py: 0.49 USD.
# Judge, with the rubric "Score it.": the template has 12 + 1 + 1 + 14 = 28 words of its own, and
# 2 of the rubric. With q1 that is 40 words -> 52 tokens, with q2 34 words -> 44 tokens. Each
# answer counts as 100 tokens, the run's max_tokens. Two repetitions:
#   prompt (52 + 100 + 44 + 100) * 2 = 592 tokens -> 0.592 USD at 1.0 per 1,000
#   replies 4 * 16 = 64 tokens                    -> 0.128 USD at 2.0 per 1,000
# Judge 0.72 USD, together 1.21 USD.


def test_dry_run_shows_model_judge_and_total(tmp_path, capsys, calls) -> None:
    config = _profile(tmp_path, metrics=["llm_judge"], metric_options={"llm_judge": _priced({"rubric": "Score it."})})
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--dry-run", "--max-cost", "1.21")) == 0
    out = capsys.readouterr().out
    assert "Judge calls (llm_judge): up to 4 (fake_judge/judge-x)\n" in out
    assert "Estimated model cost ceiling: 0.49 USD\n" in out
    assert "Estimated judge cost ceiling: 0.72 USD (llm_judge: up to 4 call(s) with fake_judge/judge-x)\n" in out
    assert ("Estimated cost ceiling: 1.21 USD (model and judge; prompt tokens estimated locally; "
            "completions counted at max_tokens)\n") in out
    assert "Max cost check: 1.21 USD vs --max-cost 1.21 USD: within limit (would pass)" in out
    assert calls.log == [] and not (tmp_path / "runs").exists() and not (tmp_path / ".openbench_judge_cache").exists()


def test_the_reference_answer_counts_when_the_judge_sees_it(tmp_path, capsys, calls) -> None:
    # "[Reference answer]" and one word more for each item: 43 words -> 56 tokens, 37 -> 48.
    # (56 + 100 + 48 + 100) * 2 = 608 tokens -> 0.608 + 0.128 = 0.736 USD.
    options = _priced({"rubric": "Score it.", "show_reference": True})
    config = _profile(tmp_path, metrics=["llm_judge"], metric_options={"llm_judge": options})
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "Estimated judge cost ceiling: 0.736 USD" in out and "Estimated cost ceiling: 1.226 USD" in out


def test_a_judge_that_breaks_the_limit_stops_the_run_before_any_request(tmp_path, capsys, calls) -> None:
    config = _profile(tmp_path, metrics=["llm_judge"], metric_options={"llm_judge": _priced({"rubric": "Score it."})})
    # The model alone (0.49) is under this limit. With its judge (1.21) it isn't.
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--max-cost", "1.2")) == 2
    err = capsys.readouterr().err
    assert "Error: estimated cost ceiling 1.21 USD exceeds --max-cost 1.2 USD (model and judge;" in err
    assert calls.log == [] and not (tmp_path / "runs").exists()

    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--max-cost", "1.21")) == 0
    assert len(calls.of("model")) == 4


def test_a_judge_without_prices_leaves_the_dry_run_as_it_was(tmp_path, capsys, calls) -> None:
    config = _profile(tmp_path, metrics=["llm_judge"],
                      metric_options={"llm_judge": {"provider": "fake_judge", "model": "judge-x"}})
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--dry-run", "--max-cost", "0.5")) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines()[6:] == [
        "Total requests: 4",
        "Judge calls (llm_judge): up to 4 (fake_judge/judge-x)",
        "Estimated cost ceiling: 0.49 USD (prompt tokens estimated locally, judge calls not included; "
        "completions counted at max_tokens)",
        "Max cost check: 0.49 USD vs --max-cost 0.5 USD: within limit (would pass)",
        "No model requests were made. Cached answers are not looked up, so the real number can be lower.",
    ]
    assert "Note: --max-cost does not limit the judge of llm_judge (up to 4 call(s)" in captured.err
    assert calls.judges == []

    # It could always run under a limit, so it still can, and now it says what the limit leaves out.
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--max-cost", "0.5")) == 0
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
                      metric_options={"llm_judge": _priced({"rubric": "Score it.", "currency": "EUR"})})
    assert main(_run(tmp_path, PLAIN, "--config", config, *HAND, "--dry-run", "--max-cost", "0.5")) == 0
    captured = capsys.readouterr()
    assert "Estimated judge cost ceiling: 0.72 EUR (" in captured.out and "not added to the USD total" in captured.out
    assert "Estimated cost ceiling: 0.49 USD (prompt tokens estimated locally, judge calls not included;" in captured.out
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


@pytest.mark.parametrize(("text", "most"), MEASURED)
def test_the_ceiling_is_never_below_real_tokenizers(text, most) -> None:
    assert ceiling_tokens(text) >= most
    # One token for each byte is the most a byte-level tokenizer can need.
    assert ceiling_tokens(text) >= len(text.encode("utf-8"))


@pytest.mark.parametrize("text", [
    "", "one two three four five six seven eight nine ten", "I was charged twice. Where's my refund?",
    "\u201cIt\u2019s late\u201d \u2013 she said \u2014 and\u2026 left. \u2022 Item", "counterrevolutionaries"[:20],
])
def test_plain_english_counts_as_before(text) -> None:
    assert ceiling_tokens(text) == estimate_local_tokens(text)


def test_words_and_other_pieces_are_added() -> None:
    # Two words are 3 tokens. "नमस्ते" is 6 characters of 3 bytes, and 1 for its space.
    assert ceiling_tokens("please say नमस्ते") == 3 + 6 * 3 + 1
    assert ceiling_tokens("a" * 20) == 1 and ceiling_tokens("a" * 21) == 22
    assert ceiling_tokens("\ud800") == 4  # half a character, which JSON lets through, is no error


def test_a_hindi_run_is_stopped_by_a_limit_that_counting_words_would_pass(tmp_path, capsys, calls) -> None:
    rows = [{"id": "h", "category": "qa", "prompt": "सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता प्राप्त है।",
             "expected_answer": "1"}]
    words = estimate_local_tokens(rows[0]["prompt"])
    flags = ("--metrics", "accuracy", "--max-tokens", "1", "--prompt-cost-per-1k", "1000", "--completion-cost-per-1k", "0")
    assert main(_run(tmp_path, rows, *flags, "--max-cost", str(words))) == 2
    assert calls.log == []


# -- the line before a real run (#423) --------------------------------------------------------


def test_a_run_with_prices_shows_the_dry_runs_ceiling_first_on_standard_error(tmp_path, capsys, calls) -> None:
    command = _run(tmp_path, PLAIN, "--metrics", "accuracy", *HAND)
    assert main([*command, "--dry-run"]) == 0
    line = next(row for row in capsys.readouterr().out.splitlines() if row.startswith("Estimated cost ceiling"))
    assert main(command) == 0
    captured = capsys.readouterr()
    assert captured.err.splitlines() == [line]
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
    assert capsys.readouterr().err == ""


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
    judge_cost = round(prompt / 1000 * 1.0, 6) + round(3 * 2 * 1024 / 1000 * 2.0, 6)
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
    assert main([*command, "--judge-model", "fake_judge=judge-x", "--pricing-file", prices]) == 0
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
            errors.append(capsys.readouterr().err)
        assert codes == [1, 1] and errors[0] == errors[1] and "1 of 2 task(s) have none" in errors[0]
    # With the limit only the first task counts, and that one has a checklist.
    assert main(_run(tmp_path, mixed, *extra, "--limit", "1", "--dry-run")) == 0


@pytest.mark.parametrize(("flags", "message"), [
    (("--judge-model", "j"), "need a metric that uses a judge model"),
    (("--pass-mark", "0.5"), "need a metric that uses a judge model"),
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
    assert options(pricing_file=prices) == {**own, "prompt_cost_per_1k_tokens": 7.0, "currency": "EUR"}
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


def test_plan_of_llm_judge_is_never_below_what_the_run_does(tmp_path, capsys, calls) -> None:
    options = _priced({"max_tokens": 9})
    evaluator = Evaluator(config=EvaluationConfig(metric_names=["accuracy", "llm_judge"], metric_options={"llm_judge": options}))
    records = DatasetLoader.load(_write(tmp_path / "d.jsonl", PLAIN)).records
    (plan,) = judge_plans(evaluator.metrics, records, max_response_tokens=20, repetitions=3)
    assert (plan.metric, plan.judge, plan.calls, plan.completion_tokens) == ("llm_judge", "fake_judge/judge-x", 6, 54)
    metric = evaluator.metrics[1]
    answer = " ".join(["word"] * 15)  # 15 words are 20 tokens
    real = 3 * sum(ceiling_tokens(metric.build_prompt(record, answer)) for record in records)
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
        return evaluation_config_from_record(
            _record_with(tmp_path, calls, monkeypatch, options, names), judge_api_key_env=name
        ).metric_options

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
