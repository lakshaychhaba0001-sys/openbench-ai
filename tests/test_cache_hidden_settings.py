"""Settings that look the same once a possible secret is blanked are never treated as the same."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from _v040_helpers import correct_answers, evaluate, write_dataset
from openbench import (
    DatasetLoader,
    EvaluationConfig,
    ExecutionConfig,
    ExecutionEngine,
    ExperimentManager,
    MockModelProvider,
    ResponseCache,
    ResponseItem,
)
from openbench.adapters.base import GenerationConfig
from openbench.experiments import ResumeSettingsError
from openbench.metrics.llm_judge import LLMJudgeMetric
from openbench.paired import (
    ComparisonArm,
    ComparisonPolicy,
    PairedComparisonEngine,
    settings_differences,
)
from openbench.reporting_v040 import settings_lines
from openbench.security import redact_sensitive_data

BLUE = "The password: blue42 opens it."
RED = "The password: red17 opens it."
PLAIN = "Never repeat a password."
CONFIG = EvaluationConfig(metric_names=["exact_match"])


class Echo(MockModelProvider):
    """Answers with its own settings, so a mixed-up answer shows."""

    def __init__(self, system_prompt=None, options=None, stop=(), **settings) -> None:
        super().__init__("m", generation_config=GenerationConfig(extra_options=options or {}, stop_sequences=list(stop)))
        self.asked = 0
        self.said = repr((system_prompt, options, stop, settings))
        if system_prompt:
            settings["system_prompt"] = system_prompt
        # As BaseModelAdapter does with the settings that an adapter hands to it.
        self.inference_config.update(redact_sensitive_data(settings))

    def generate_one(self, record):
        self.asked += 1
        return ResponseItem(record.id, self.said, 1.0)


@pytest.fixture
def data(tmp_path):
    return DatasetLoader.load(str(write_dataset(tmp_path / "items.jsonl", 3)))


@pytest.fixture
def manager(tmp_path):
    return ExperimentManager(tmp_path / "exp")


def _answers(tmp_path, data, provider, folder="cache"):
    cache = ResponseCache(cache_dir=str(tmp_path / folder))
    outcome = ExecutionEngine(provider, ExecutionConfig(), cache).execute_dataset(data)
    return {item.response for item in outcome.response_set.responses}


def _cache_text(tmp_path):
    path = tmp_path / "cache" / "cache_entries.jsonl"
    return path.read_text(encoding="utf-8") if path.exists() else ""


HIDDEN = [
    pytest.param({"system_prompt": BLUE}, {"system_prompt": RED}, "system_prompt", id="system-prompt"),
    pytest.param({"options": {"stop_token": 1}}, {"options": {"stop_token": 2}}, "extra_options.stop_token", id="option-name"),
    pytest.param({"options": {"stopToken": 1}}, {"options": {"stopToken": 2}}, "extra_options.stopToken", id="one-word-option"),
    pytest.param({"options": {"a": [{"b": BLUE}]}}, {"options": {"a": [{"b": RED}]}}, "extra_options.a[0].b", id="nested-option"),
    pytest.param({"stop": ["secret=a"]}, {"stop": ["secret=b"]}, "stop_sequences[0]", id="stop-sequence"),
    pytest.param({"endpoint": "https://a.example/?key=1"}, {"endpoint": "https://a.example/?key=2"}, "endpoint", id="endpoint"),
    pytest.param({"note": "sk-aaaaaaaaaa"}, {"note": "sk-bbbbbbbbbb"}, "note", id="known-token"),
]


@pytest.mark.parametrize(("one", "other", "named"), HIDDEN)
def test_one_setting_never_gets_the_answers_of_the_other(tmp_path, data, capsys, one, other, named):
    first, second, again = Echo(**one), Echo(**other), Echo(**one)
    for provider in (first, second, again):
        assert _answers(tmp_path, data, provider) == {provider.said}
        assert provider.asked == 3
        err = capsys.readouterr().err
        assert err.count("\n") == 1 and named in err and "cache isn't used for mock/m" in err
        for secret in ("blue42", "red17", "secret=", "key=", "sk-"):
            assert secret not in err
    assert _cache_text(tmp_path) == ""


def test_other_settings_are_cached_as_before(tmp_path, data, capsys):
    settings = {"system_prompt": PLAIN, "options": {"top_k": 40, "max_tokens": 9}, "stop": ["END"]}
    first, again = Echo(**settings), Echo(**settings)
    assert _answers(tmp_path, data, first) == _answers(tmp_path, data, again) == {first.said}
    assert (first.asked, again.asked) == (3, 0)
    assert capsys.readouterr().err == ""


def test_the_key_of_plain_settings_has_not_changed():
    """Computed with v0.5.1, so that existing caches stay valid."""
    key = ResponseCache.compute_cache_key(
        "openai_compatible", "m", "latest", "d", "1", "r1", "Hello",
        {"temperature": 0.0, "max_tokens": 256, "top_p": 1.0, "stream": False, "system_prompt": "Be brief."},
    )[0]
    assert key == "3e2d1abe72c10fc55bac4708ab7c33d264d9a39c317079d64d2b328c32a48450"


def test_an_entry_from_an_earlier_version_is_not_used(tmp_path, data, monkeypatch):
    with monkeypatch.context() as earlier:
        earlier.setattr(ResponseCache, "uncacheable_settings", staticmethod(lambda _config: []))
        _answers(tmp_path, data, Echo(system_prompt=BLUE))
    assert _cache_text(tmp_path)
    red = Echo(system_prompt=RED)
    assert _answers(tmp_path, data, red) == {red.said}


def test_direct_use_of_the_cache_is_refused_too(tmp_path):
    cache = ResponseCache(cache_dir=str(tmp_path / "cache"))
    request = ("mock", "m", "1", "d", "1", "r1", "Hello")
    config = {"system_prompt": BLUE}
    record = cache.put(*request, ResponseItem("r1", "answer"), config)
    assert record.response == "answer"
    assert cache.get(*request, config) is None
    assert (cache.hits, cache.misses, _cache_text(tmp_path)) == (0, 1, "")


def test_nothing_is_said_when_the_cache_is_off_or_nothing_is_asked(tmp_path, data, capsys):
    ExecutionEngine(Echo(system_prompt=BLUE), ExecutionConfig(use_cache=False)).execute_dataset(data)
    done = {record.id: ResponseItem(record.id, "x") for record in data.records}
    cache = ResponseCache(cache_dir=str(tmp_path / "cache"))
    ExecutionEngine(Echo(system_prompt=BLUE), ExecutionConfig(), cache).execute_dataset(data, existing_responses=done)
    assert capsys.readouterr().err == ""


def test_a_repeat_group_says_it_once(tmp_path, data, manager, capsys):
    cache = ResponseCache(cache_dir=str(tmp_path / "cache"))
    manager.execute_repeated(data, Echo(system_prompt=BLUE), 3, evaluation_config=CONFIG, cache=cache)
    assert capsys.readouterr().err.count("cache isn't used") == 1


def test_the_judges_cache_is_kept_apart_too(tmp_path, data, manager, capsys):
    asked = []
    for prompt, mark in ((BLUE, "5"), (RED, "1")):
        judge = Echo(system_prompt=prompt)
        judge.said = mark
        metric = LLMJudgeMetric(judge=judge, cache_dir=str(tmp_path / "cache"))
        metric.prepare_items([(record, "answer") for record in data.records])
        scores = {metric.compute_item(record, "answer").details["judge_score"] for record in data.records}
        assert scores == {int(mark)}
        asked.append(judge.asked)
    assert asked == [3, 3]
    assert capsys.readouterr().err.count("cache isn't used") == 2
    assert _cache_text(tmp_path) == ""


# -- resume ------------------------------------------------------------------------------------


def _with_options(manager, record, options):
    path = Path(record.run_dir) / "config.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["metric_configuration"]["metric_options"] = options
    path.write_text(json.dumps(stored), encoding="utf-8")


def _partial(manager, data):
    provider = MockModelProvider("m", fail_on_ids=["item_002"])
    record, _, _ = manager.execute_and_record(data, provider, CONFIG, ExecutionConfig(use_cache=False))
    return record


def test_a_blanked_metric_option_stops_the_resume(data, manager):
    record = _partial(manager, data)
    _with_options(manager, record, {"exact_match": {"note": "password: [REDACTED]"}})
    provider = MockModelProvider("m")
    with pytest.raises(ResumeSettingsError, match=r"metric_options\.exact_match\.note"):
        manager.resume_run(record.run_id, provider)
    assert sum(provider.call_counts.values()) == 0


def test_a_blanked_key_variable_alone_does_not_stop_the_resume(data, manager):
    record = _partial(manager, data)
    _with_options(manager, record, {"llm_judge": {"model": "j", "api_key_env": "[REDACTED]"}})
    resumed, _, _ = manager.resume_run(record.run_id, MockModelProvider("m"))
    assert resumed.status == "completed"


# -- reports -----------------------------------------------------------------------------------


def _codes(tmp_path, options_a, options_b, generation=None):
    dataset = write_dataset(tmp_path / "d.jsonl", 4)
    paths = []
    for name, options in (("a", options_a), ("b", options_b)):
        path = evaluate(dataset, correct_answers(4), name, tmp_path / f"{name}.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["configuration"]["metric_options"] = {"exact_match": options}
        payload["model"]["inference_config"] = generation or {}
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths.append(path)
    arms = [ComparisonArm.from_evaluation_file(path) for path in paths]
    result = PairedComparisonEngine().compare(arms, ["exact_match"], ComparisonPolicy(resamples=100))
    return {w["code"]: w["message"] for w in result.to_dict()["pairs"][0]["compatibility"]["warnings"]}


def test_a_comparison_says_what_it_can_not_see(tmp_path):
    options = {"rubric": "password: [REDACTED]", "api_key_env": "[REDACTED]"}
    codes = _codes(tmp_path, options, options, {"extra_options": {"user_token": "[REDACTED]"}})
    assert "cut from rubric," in codes["metric_options_hidden"]
    assert "cut from extra_options.user_token," in codes["generation_configuration_hidden"]


def test_a_comparison_of_plain_settings_has_no_such_warning(tmp_path):
    options = {"rubric": "Be fair.", "api_key_env": "[REDACTED]"}
    assert not {c for c in _codes(tmp_path, options, options, {"top_p": 1.0}) if c.endswith("_hidden")}


@pytest.mark.parametrize(
    ("one", "other", "differences", "hidden"),
    [(BLUE, RED, [], ["system_prompt"]), (BLUE, PLAIN, [{"setting": "system_prompt"}], None), (PLAIN, PLAIN, None, None)],
)
def test_two_prompts_are_not_called_the_same(tmp_path, data, manager, one, other, differences, hidden):
    arms = []
    for prompt in (one, other):
        record, _, _ = manager.execute_and_record(
            data, Echo(system_prompt=prompt), CONFIG, ExecutionConfig(use_cache=False)
        )
        arms.append(ComparisonArm.from_experiments(manager, record.run_id))
    entries = settings_differences(arms)
    if differences is None:
        assert entries == []
        return
    (entry,) = entries
    assert entry["differences"] == differences
    assert "system_prompt" not in entry["same"]
    assert entry.get("hidden") == hidden
    (line,) = settings_lines({"arms": [arm.summary() for arm in arms], "settings_differences": entries})
    assert ("possible secret was cut" in line) == bool(hidden)
    assert "blue42" not in line and "red17" not in line
