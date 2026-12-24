"""Suite files: the same test, run again the same way, and a report on its last run.

The models and the judge are fake ones from the provider registry. Nothing uses the network.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.cli import main
from openbench.evaluator import ResponseItem
from openbench.exceptions import ConfigurationError
from openbench.experiments import ExperimentManager
from openbench.lineage import validate_experiment_id
from openbench.suite import (
    SuiteError,
    load_suite,
    new_experiment_id,
    open_suite,
    parse_suite,
    plan_suite,
    run_suite,
    suite_report,
    suite_runs,
    suite_slug,
)

TASKS = 30
POINTS = "- [2] Says the money comes back\n- [must not] Promises a gift\n"
PRICE = {"prompt_cost_per_1k_tokens": 1.0, "completion_cost_per_1k_tokens": 2.0}


class Shop:
    """The requests that reached the fake providers, and which models are down."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []
        self.judged = 0
        self.down: set[str] = set()


@pytest.fixture
def shop(monkeypatch, tmp_path) -> Shop:
    """Provider ``shop``: the model ``bad-N`` gets N tasks wrong, every other one gets all right."""
    seen = Shop()
    monkeypatch.chdir(tmp_path)

    class Model(BaseModelAdapter):
        provider_name = "shop"

        def __init__(self, model_name, model_version="1.0", generation_config=None, timeout_seconds=30.0, **_) -> None:
            super().__init__(model_name, model_version, generation_config=generation_config, timeout_seconds=timeout_seconds)

        def generate_one(self, record) -> ResponseItem:
            seen.asked.append((self.model_name, record.id))
            if self.model_name in seen.down:
                raise RuntimeError("the shop is closed")
            wrong = int(self.model_name.partition("-")[2] or 0)
            answer = "no idea" if int(record.id[1:]) < wrong else (record.expected_answer or "the money comes back")
            return ResponseItem(record.id, answer, 5.0, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})

    class Judge(BaseModelAdapter):
        provider_name = "shop_judge"

        def __init__(self, model_name, model_version="latest", generation_config=None, timeout_seconds=30.0) -> None:
            super().__init__(model_name, model_version, generation_config=generation_config, timeout_seconds=timeout_seconds)

        def generate_one(self, record) -> ResponseItem:
            seen.judged += 1
            good = "no idea" not in record.prompt
            return ResponseItem(record.id, ("1 | YES | the money comes back" if good else "1 | NO |") + "\n2 | NO |", 1.0)

    monkeypatch.setitem(PROVIDER_REGISTRY, "shop", Model)
    monkeypatch.setitem(PROVIDER_REGISTRY, "corner_shop", Model)  # an alias
    monkeypatch.setitem(PROVIDER_REGISTRY, "shop_judge", Judge)
    return seen


def write_tasks(folder: Path, count: int = TASKS, *, checklist: bool = False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (folder / f"t{i:02d}.md").write_text(f"What is {i} plus 100?", encoding="utf-8")
        name, text = ("checklist", POINTS) if checklist else ("answer", str(i + 100))
        (folder / f"t{i:02d}.{name}.md").write_text(text, encoding="utf-8")
    return folder


def content(*models: str, **changes) -> dict:
    data = {
        "suite_version": 1, "name": "support bot", "tasks": "my_tasks/", "gap": 0.2,
        "models": [{"id": f"m{i}", "provider": "shop", "model": m} for i, m in enumerate(models or ("good", "bad-12"))],
    }
    data.update(changes)
    return {key: value for key, value in data.items() if value is not None}


def write_suite(folder: Path, *models: str, count: int = TASKS, checklist: bool = False, **changes) -> Path:
    write_tasks(folder / "my_tasks", count, checklist=checklist)
    path = folder / "suite.json"
    path.write_text(json.dumps(content(*models, **changes)), encoding="utf-8")
    return path


def change(path: Path, **changes) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **changes}), encoding="utf-8")


def stored(**filters):
    return ExperimentManager().list_runs(**filters)


def report_json(path: Path, capsys) -> dict:
    capsys.readouterr()
    assert main(["suite", "report", str(path), "--format", "json"]) == 0
    return json.loads(capsys.readouterr().out)


# --- the whole way ----------------------------------------------------------------------------


def test_a_suite_runs_twice_and_the_report_compares_the_models_of_the_last_run(shop, tmp_path, capsys):
    suite = write_suite(tmp_path)
    assert main(["suite", "run", str(suite)]) == 0
    first = {r.run_id for r in stored()}
    out = capsys.readouterr()
    assert "m0 (good) solved more of these tasks: 30 of 30, against 18" in out.out
    assert "Plan: 2 models on 30 tasks" in out.err  # shown before the first request, apart from the result
    assert main(["suite", "run", str(suite)]) == 0
    assert len(shop.asked) == 4 * TASKS  # asked again, not read from the cache

    payload = report_json(suite, capsys)
    used = {m["id"]: m["arm_id"] for m in payload["suite"]["models"]}
    assert set(used.values()) == {r.run_id for r in stored()} - first
    assert payload["outcome"] == "better" and payload["recommended"] == used["m0"]
    assert payload["gap"] == 0.2 and payload["metric"] == "accuracy"
    assert len(payload["suite"]["earlier_runs"]) == 1 and payload["suite"]["not_matching"] == []
    assert len(shop.asked) == 4 * TASKS  # a report asks nobody


def test_all_runs_of_one_suite_run_carry_its_name_and_fingerprint(shop, tmp_path):
    suite = write_suite(tmp_path)
    assert main(["suite", "run", str(suite)]) == 0
    test = open_suite(suite)
    ids = {r.lineage["experiment_id"] for r in stored()}
    assert len(stored()) == 2 and len(ids) == 1
    assert ids.pop().startswith(f"suite:support-bot:{test.fingerprint}:")


def test_the_dry_run_shows_the_plan_and_sends_and_writes_nothing(shop, tmp_path, capsys):
    (tmp_path / "prices.json").write_text(json.dumps({"good": PRICE, "bad-12": PRICE}), encoding="utf-8")
    suite = write_suite(tmp_path, pricing_file="prices.json", max_cost=0.01)
    assert main(["suite", "run", str(suite), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Plan: 2 models on 30 tasks" in out and "shop/bad-12" in out
    assert "A real run would stop: this could cost up to" in out
    assert shop.asked == [] and not (tmp_path / "experiments").exists()


def test_the_plan_is_the_one_of_pick(shop, tmp_path):
    (tmp_path / "prices.json").write_text(json.dumps({"good": PRICE, "bad-12": PRICE}), encoding="utf-8")
    plan = plan_suite(open_suite(write_suite(tmp_path, repetitions=3, max_tokens=50, pricing_file="prices.json")))
    assert plan.to_dict()["kind"] == "pick_plan"
    assert plan.requests == 2 * TASKS * 3
    # At most 50 reply tokens for each of the 180 requests, at 2.0 for 1,000.
    assert 180 * 50 / 1000 * 2.0 < plan.total < 180 * 50 / 1000 * 2.0 + 180 * 30 / 1000


@pytest.mark.parametrize("limits", [{"max_cost": 0.01, "pricing_file": "prices.json"}, {"max_cost": 5}])
def test_a_limit_that_is_too_low_or_cant_be_checked_stops_before_any_request(shop, tmp_path, capsys, limits):
    (tmp_path / "prices.json").write_text(json.dumps({"good": PRICE, "bad-12": PRICE}), encoding="utf-8")
    suite = write_suite(tmp_path, **limits)
    assert main(["suite", "run", str(suite)]) == 2
    assert "Error: " in capsys.readouterr().err
    assert shop.asked == [] and stored() == []
    test = open_suite(suite)
    with pytest.raises(ConfigurationError):
        run_suite(test, plan_suite(test), ExperimentManager())
    assert shop.asked == []


def test_a_folder_that_cant_hold_the_runs_stops_before_any_request(shop, tmp_path, capsys):
    (tmp_path / "taken").write_text("", encoding="utf-8")
    assert main(["suite", "run", str(write_suite(tmp_path)), "--experiments-dir", "taken"]) == 2
    assert "--experiments-dir taken is a file" in capsys.readouterr().err and shop.asked == []


def test_repetitions_make_one_group_for_each_model(shop, tmp_path, capsys):
    suite = write_suite(tmp_path, repetitions=3, seed=7)
    assert main(["suite", "run", str(suite)]) == 0
    payload = report_json(suite, capsys)
    assert all(run["arm_id"].startswith("grp_") and run["repetitions"] == 3 for run in payload["runs"])
    assert sorted({r.lineage["repetition_seed"] for r in stored()}) == [7, 8, 9]


def test_a_judged_suite_uses_its_judge_options_and_its_price(shop, tmp_path, capsys):
    (tmp_path / "prices.json").write_text(
        json.dumps({"good": PRICE, "bad-12": PRICE, "j": PRICE}), encoding="utf-8")
    suite = write_suite(
        tmp_path, checklist=True, pricing_file="prices.json", max_cost=1000,
        judge={"provider": "shop_judge", "model": "j", "pass_mark": 0.9, "cache_dir": "judge_cache"})
    test = open_suite(suite)
    assert test.metrics == ("checklist_solved", "checklist")  # chosen, because every task has a checklist
    plan = plan_suite(test)
    assert plan.judge_calls == 2 * TASKS and plan.unpriced == []
    assert main(["suite", "run", str(suite)]) == 0
    options = stored()[0].metric_configuration["metric_options"]
    assert options["checklist"]["pass_mark"] == options["checklist_solved"]["pass_mark"] == 0.9
    assert (tmp_path / "judge_cache").is_dir()  # read from the suite file's folder, like every path
    payload = report_json(suite, capsys)
    assert payload["outcome"] == "better" and payload["judges"] == ["shop_judge/j"]


# --- models that fail -------------------------------------------------------------------------


def test_a_model_that_is_down_doesnt_stop_the_others(shop, tmp_path, capsys):
    suite = write_suite(tmp_path, "down", "good", "bad-12")
    shop.down = {"down"}
    assert main(["suite", "run", str(suite)]) == 1
    out = capsys.readouterr()
    assert "Not complete: m0 (0 of 30 answered)" in out.err and "the shop is closed" in out.err
    assert "m1 (good) solved more" in out.out
    payload = report_json(suite, capsys)
    assert payload["suite"]["models"][0] == {
        "id": "m0", "provider": "shop", "model": "down", "model_version": "1.0", "arm_id": None,
        "missing_because": "every request failed"}
    assert any(w["code"] == "model_not_compared" and "m0" in w["message"] for w in payload["warnings"])


def test_no_report_with_answers_from_one_model_only(shop, tmp_path, capsys):
    suite = write_suite(tmp_path, "down", "good")
    shop.down = {"down"}
    assert main(["suite", "run", str(suite)]) == 1
    capsys.readouterr()
    assert main(["suite", "report", str(suite)]) == 1
    err = capsys.readouterr().err
    assert "answers from 1 of 2 models" in err and "m0: every request failed" in err


def test_a_resumed_run_still_belongs_to_the_suite(shop, tmp_path, capsys):
    suite = write_suite(tmp_path, "down", "good")
    shop.down = {"down"}
    main(["suite", "run", str(suite)])
    failed = stored(model="down")[0]
    shop.down = set()
    test = open_suite(suite)
    provider = plan_suite(test).models[0].model.provider
    ExperimentManager().resume_run(failed.run_id, provider)
    assert set(suite_runs(test, ExperimentManager()).arms) == {"m0", "m1"}


def test_a_run_that_was_resumed_on_changed_tasks_is_left_out(shop, tmp_path):
    suite = write_suite(tmp_path, "down", "good", "bad-12")
    shop.down = {"down"}
    main(["suite", "run", str(suite)])
    before = (tmp_path / "my_tasks" / "t03.md").read_text(encoding="utf-8")
    (tmp_path / "my_tasks" / "t03.md").write_text("What is 3 plus 200?", encoding="utf-8")
    shop.down = set()
    provider = plan_suite(open_suite(suite)).models[0].model.provider
    failed = stored(model="down")[0]
    ExperimentManager().resume_run(failed.run_id, provider)
    (tmp_path / "my_tasks" / "t03.md").write_text(before, encoding="utf-8")
    payload = suite_report(open_suite(suite), ExperimentManager())
    assert payload["suite"]["not_matching"] == [
        {"run_id": failed.run_id, "reason": "the tasks had changed when they were finished"}]
    assert payload["suite"]["models"][0]["missing_because"] == "it has no matching run"


def test_a_repetition_that_is_gone_is_told(shop, tmp_path):
    suite = write_suite(tmp_path, repetitions=2)
    main(["suite", "run", str(suite)])
    ExperimentManager().delete_run(stored(model="good")[0].run_id)
    payload = suite_report(open_suite(suite), ExperimentManager())
    assert any("m0 has 1 of 2 repetitions" in w["message"] for w in payload["warnings"])


# --- which runs match -------------------------------------------------------------------------


def test_runs_from_before_a_change_are_named_and_not_compared(shop, tmp_path, capsys):
    suite = write_suite(tmp_path)
    main(["suite", "run", str(suite)])
    old = sorted(r.run_id for r in stored())
    (tmp_path / "my_tasks" / "t00.md").write_text("What is nothing plus 100?", encoding="utf-8")
    capsys.readouterr()
    assert main(["suite", "report", str(suite)]) == 1
    err = capsys.readouterr().err
    assert "matches the test 'support bot' as it is now" in err and "2 stored runs were left out" in err

    main(["suite", "run", str(suite)])
    capsys.readouterr()
    assert main(["suite", "report", str(suite)]) == 0
    text = capsys.readouterr().out.replace("\\", "")
    assert f"2 stored runs were left out ({old[0]}, {old[1]}): the test file or its tasks have changed since." in text
    assert "Test: support bot, last run on 20" in text
    payload = report_json(suite, capsys)
    assert [r["run_id"] for r in payload["suite"]["not_matching"]] == old


def test_other_runs_in_the_folder_are_never_mentioned(shop, tmp_path, capsys):
    suite = write_suite(tmp_path)
    main(["run", "--dataset", "my_tasks", "--provider", "shop", "--model", "good", "--metrics", "accuracy"])
    main(["suite", "run", str(suite)])
    other = tmp_path / "other"
    main(["suite", "run", str(write_suite(other, name="another suite"))])
    payload = report_json(suite, capsys)
    assert payload["suite"]["not_matching"] == [] and payload["suite"]["earlier_runs"] == []


CHANGES_THE_TEST = [
    {"repetitions": 2}, {"temperature": 0.5}, {"max_tokens": 100}, {"seed": 1}, {"metrics": ["exact_match"]},
    {"system_prompt_file": "prompt.txt"},
    {"models": [{"id": "m0", "provider": "shop", "model": "good"}, {"id": "m1", "provider": "shop", "model": "new"}]},
    {"models": [{"id": "m0", "provider": "shop", "model": "good"},
                {"id": "m1", "provider": "shop", "model": "bad-12", "model_version": "2"}]},
    {"models": [{"id": "m0", "provider": "shop", "model": "good"},
                {"id": "m1", "provider": "shop", "model": "bad-12", "endpoint": "https://example.com"}]},
]
CHANGES_NOTHING = [
    {"gap": 0.1}, {"baseline": "m0"}, {"max_cost": 3}, {"name": "renamed"}, {"repetitions": 1}, {"metrics": ["accuracy"]},
    {"temperature": 0}, {"pricing_file": "prices.json"},
    {"models": [{"id": "x", "provider": "corner_shop", "model": "bad-12", "api_key_env": "MY_KEY"},
                {"id": "y", "provider": "shop", "model": "good"}]},
]


@pytest.mark.parametrize("changes", CHANGES_THE_TEST, ids=str)
def test_the_fingerprint_changes_with_the_test(shop, tmp_path, changes):
    (tmp_path / "prompt.txt").write_text("Be brief.", encoding="utf-8")
    suite = write_suite(tmp_path)
    before = open_suite(suite).fingerprint
    change(suite, **changes)
    assert open_suite(suite).fingerprint != before


@pytest.mark.parametrize("changes", CHANGES_NOTHING, ids=str)
def test_the_fingerprint_stays_when_the_test_stays(shop, tmp_path, changes):
    suite = write_suite(tmp_path)
    before = open_suite(suite).fingerprint
    change(suite, **changes)
    suite.write_text(json.dumps(json.loads(suite.read_text(encoding="utf-8")), indent=4), encoding="utf-8")
    assert open_suite(suite).fingerprint == before


def test_the_fingerprint_follows_the_judge_but_not_its_price(shop, tmp_path):
    judge = {"provider": "shop_judge", "model": "j"}
    suite = write_suite(tmp_path, checklist=True, judge=judge)
    before = open_suite(suite).fingerprint
    for option, same in (("pass_mark", 0.5), False), (("per_point", True), False), (("model", "k"), False), (
        ("concurrency", 4), True), (("timeout_seconds", 90), True), (("prompt_cost_per_1k_tokens", 2.0), True):
        change(suite, judge={**judge, option[0]: option[1]})
        assert (open_suite(suite).fingerprint == before) is same, option


def test_the_same_tasks_as_jsonl_have_the_same_fingerprint(shop, tmp_path):
    suite = write_suite(tmp_path)
    test = open_suite(suite)
    lines = [json.dumps(r.to_dict()) for r in reversed(test.dataset.records)]
    (tmp_path / "tasks.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    change(suite, tasks="tasks.jsonl")
    assert open_suite(suite).fingerprint == test.fingerprint


def test_the_fingerprint_is_the_same_on_every_system(shop, tmp_path):
    """If this fails, stored runs of every suite stop matching. Change it only on purpose."""
    suite = write_suite(tmp_path, count=2, name="Prüfung")
    assert open_suite(suite).fingerprint == "45de98dfd5ada5e5"


def test_the_order_of_metrics_decides_and_so_counts(shop, tmp_path):
    suite = write_suite(tmp_path, metrics=["f1", "accuracy", "exact_match"])
    test = open_suite(suite)
    assert test.metric == "accuracy"  # the first one that says solved or not solved
    change(suite, metrics=["accuracy", "exact_match", "f1"])
    assert open_suite(suite).fingerprint == test.fingerprint
    change(suite, metrics=["exact_match", "accuracy", "f1"])
    assert open_suite(suite).fingerprint != test.fingerprint


# --- the file ---------------------------------------------------------------------------------

MODEL = {"id": "a", "provider": "shop", "model": "good"}
OTHER = {"id": "b", "provider": "shop", "model": "other"}


@pytest.mark.parametrize(("changes", "message"), [
    ({"gaps": 1}, "unknown field gaps"),
    ({"api_key": "x"}, "unknown field api_key. A key never goes in the file"),
    ({"gap": None}, "missing gap. It is the smallest difference"),
    ({"suite_version": 2}, "suite_version must be 1"),
    ({"suite_version": True}, "suite_version must be 1"),
    ({"name": " "}, "name must be text"),
    ({"name": "two\nlines"}, "name must be one line"),
    ({"gap": 10}, "gap must be a number, above 0 and below 1, for example 0.1 for 10 percentage points"),
    ({"gap": "0.1"}, "gap must be a number"),
    ({"gap": float("nan")}, "gap must be a number"),
    ({"gap": 10**400}, "gap must be a number"),
    ({"max_cost": 10**400}, "max_cost must be a number"),
    ({"max_cost": float("inf")}, "max_cost must be a number, 0 or more"),
    ({"max_cost": True}, "max_cost must be a number"),
    ({"repetitions": 0}, "repetitions must be a whole number, 1 or more"),
    ({"repetitions": 1.5}, "repetitions must be a whole number"),
    ({"max_tokens": 0}, "max_tokens must be a whole number, 1 or more"),
    ({"models": [MODEL]}, "at least two models"),
    ({"models": {"a": MODEL}}, "at least two models"),
    ({"models": [MODEL, "good"]}, "model 2: expected an object"),
    ({"models": [MODEL, {"id": "b", "provider": "shop"}]}, "model 2: missing model"),
    ({"models": [MODEL, {**OTHER, "temprature": 1}]}, "model 2: unknown field temprature"),
    ({"models": [MODEL, {**OTHER, "id": "a"}]}, "has the id 'a' twice"),
    ({"models": [MODEL, {**OTHER, "id": "a b"}]}, "id must be 1 to 64 letters"),
    ({"models": [MODEL, {**MODEL, "id": "b", "provider": "corner_shop"}]}, "same model twice, as 'a' and 'b'"),
    ({"models": [MODEL, {**OTHER, "provider": "nowhere"}]}, "model 2: unknown provider 'nowhere'"),
    ({"baseline": "current"}, "baseline must be the id of a model in this file (m0, m1)"),
    ({"metrics": []}, "metrics must be a list"),
    ({"metrics": ["accuracy", "Accuracy"]}, "names a metric twice"),
    ({"judge": {"provider": "shop_judge"}}, "judge: missing model"),
    ({"judge": {"model": "j", "passmark": 1}}, "judge: unknown field passmark"),
])
def test_a_wrong_file_is_refused_and_names_the_field(shop, tmp_path, changes, message):
    data = {**content(), **changes}
    with pytest.raises(SuiteError) as error:
        parse_suite(data, tmp_path / "suite.json")
    assert "suite.json" in str(error.value) and message in str(error.value)


@pytest.mark.parametrize("where", ["model", "judge"])
def test_a_key_written_where_its_variable_belongs_isnt_repeated(shop, tmp_path, where):
    secret = "abc-123-very-secret"
    bad = {"judge": {"model": "j", "api_key_env": secret}} if where == "judge" else {
        "models": [MODEL, {**OTHER, "api_key_env": secret}]}
    with pytest.raises(SuiteError, match="the name of an environment variable") as error:
        parse_suite({**content(), **bad}, tmp_path / "suite.json")
    assert secret not in str(error.value)


@pytest.mark.parametrize(("text", "message"), [
    ("{", "is not valid JSON"), ("[]", "expected an object"), ('{"name": "a", "name": "b"}', "'name' is there twice"),
])
def test_a_file_that_cant_be_read_exits_with_2(shop, tmp_path, capsys, text, message):
    path = tmp_path / "suite.json"
    path.write_text(text, encoding="utf-8")
    assert main(["suite", "run", str(path)]) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(("changes", "message"), [
    ({"tasks": "elsewhere"}, "Paths are read from the test file's folder"),
    ({"system_prompt_file": "no.txt"}, "cannot read the system prompt file"),
    ({"pricing_file": "no.json"}, "pricing file not found"),
    ({"metrics": ["f1"]}, "doesn't say solved or not solved"),
    ({"metrics": ["nonsense"]}, "Unknown metric"),
    ({"metrics": ["checklist_solved"]}, "needs a judge model"),
    ({"judge": {"model": "j"}}, "none of the metrics uses one"),
    ({"metrics": ["llm_judge", "accuracy"], "judge": {"model": "j", "concurrency": "ten"}}, "judge: "),
    ({"models": [MODEL, {**OTHER, "endpoint": "https://example.com"}]}, "has no use for endpoint"),
    ({"models": [MODEL, {**OTHER, "api_key_env": "MY_KEY"}]}, "has no use for api_key_env"),
])
def test_what_would_fail_later_stops_the_run_first(shop, tmp_path, capsys, changes, message):
    suite = write_suite(tmp_path, **changes)
    assert main(["suite", "run", str(suite)]) == 2
    assert message in capsys.readouterr().err
    assert shop.asked == [] and stored() == []


def test_a_system_prompt_must_reach_every_model(shop, tmp_path, capsys):
    (tmp_path / "prompt.txt").write_text("Be brief.\n", encoding="utf-8")
    hosted = {"id": "h", "provider": "openai_compatible", "model": "x", "endpoint": "http://localhost:9"}
    suite = write_suite(tmp_path, system_prompt_file="prompt.txt", models=[hosted, {**hosted, "id": "i", "model": "y"}])
    assert plan_suite(open_suite(suite)).models[0].model.provider.system_prompt == "Be brief."
    change(suite, models=[hosted, MODEL])
    assert main(["suite", "run", str(suite)]) == 2
    assert "model a: the provider shop has no use for system_prompt_file" in capsys.readouterr().err


def test_a_missing_file_exits_with_2(tmp_path, capsys):
    assert main(["suite", "report", str(tmp_path / "no.json")]) == 2
    assert "test file not found" in capsys.readouterr().err


def test_yaml_and_a_byte_order_mark_read_the_same(shop, tmp_path):
    yaml = pytest.importorskip("yaml")
    suite = write_suite(tmp_path)
    test = open_suite(suite)
    as_yaml = tmp_path / "suite.yaml"
    as_yaml.write_text(yaml.safe_dump(content()), encoding="utf-8")
    assert open_suite(as_yaml).fingerprint == test.fingerprint
    suite.write_text(suite.read_text(encoding="utf-8"), encoding="utf-8-sig")
    assert open_suite(suite).fingerprint == test.fingerprint
    as_yaml.write_text("models: [", encoding="utf-8")
    with pytest.raises(SuiteError, match="is not valid YAML"):
        load_suite(as_yaml)


# --- the link ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["support bot", "Kundendienst: Prüfung!", "ग्राहक सेवा", "x" * 100, "a.b_c-d", "---"])
def test_every_name_gives_a_valid_link(shop, tmp_path, name):
    test = open_suite(write_suite(tmp_path, count=2, name=name))
    assert validate_experiment_id(new_experiment_id(test))


def test_a_later_run_sorts_after_an_earlier_one_in_the_same_second(shop, tmp_path):
    test = open_suite(write_suite(tmp_path, count=2))
    ids = []
    for _ in range(20):
        ids.append(new_experiment_id(test))
        time.sleep(0.02)  # longer than one tick of a slow clock
    assert ids == sorted(ids)


def test_names_that_lose_letters_stay_apart():
    assert suite_slug("support bot") == "support-bot"
    assert len({suite_slug(n) for n in ("ग्राहक", "सेवा", "a: b", "a b", "x" * 50, "x" * 51)}) == 6


# --- the same test, run before ---------------------------------------------------------------------


def test_a_report_says_how_often_the_test_was_run_before(shop, tmp_path, capsys):
    path = write_suite(tmp_path)
    before = "before. This report is about the last run only."
    for times in (None, "once", "2 times"):
        main(["suite", "run", str(path)])
        ran = capsys.readouterr().out
        main(["suite", "report", str(path)])
        report = capsys.readouterr().out
        payload = suite_report(open_suite(path), ExperimentManager())
        found = [w["message"] for w in payload["warnings"] if w["code"] == "run_before"]
        if times is None:
            assert before not in ran + report and found == []
        else:
            line = f"This test was run {times} {before}"
            assert line in ran.splitlines() and line in report and found == [line]
    # A changed test is another test. Its earlier runs are named as ones that don't match.
    change(path, temperature=0.5)
    main(["suite", "run", str(path)])
    assert before not in capsys.readouterr().out
