"""`openbench run --variant` names a run's settings, and comparisons show the name (#419)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from openbench.adapters.mock import MockModelProvider
from openbench.adapters.openai_compatible import OpenAICompatibleAdapter
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.evaluator import EvaluationConfig
from openbench.exceptions import ConfigurationError
from openbench.execution import ExecutionConfig, RetryPolicy
from openbench.experiments import ExperimentManager
from openbench.lineage import RunLineage, validate_variant
from openbench.paired import ComparisonArm, settings_differences

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "datasets" / "reasoning" / "sample.jsonl"
SECRET_PROMPT = "You are the quiet internal assistant of Example Ltd."


def _run(experiments: Path, *extra: str) -> str:
    before = set(experiments.glob("run_*"))
    command = ["run", "--dataset", str(SAMPLE), "--provider", "mock", "--model", "mock-model", "--limit", "4"]
    assert main([*command, "--no-cache", "--experiments-dir", str(experiments), *extra]) == 0
    return sorted(set(experiments.glob("run_*")) - before)[0].name


def _prompted_run(manager: ExperimentManager, variant: str | None, system_prompt: str | None) -> str:
    """A run of a model that takes a system prompt, without any network."""
    provider = OpenAICompatibleAdapter(
        "hosted-model", system_prompt=system_prompt,
        transport_fn=lambda *_: (200, {}, json.dumps({"choices": [{"message": {"content": "4"}}]})),
    )
    group = manager.execute_repeated(
        DatasetLoader.load(str(SAMPLE)).head(4), provider, 1, variant=variant,
        evaluation_config=EvaluationConfig(metric_names=["accuracy"]),
        execution_config=ExecutionConfig(use_cache=False),
    )
    assert group.records[0].status == "completed"
    return group.records[0].run_id


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, str, str]:
    experiments = tmp_path / "experiments"
    return experiments, _run(experiments, "--variant", "a"), _run(experiments, "--variant", "b", "--temperature", "0.7")


def _output(capsys: pytest.CaptureFixture[str], *command: str) -> str:
    capsys.readouterr()
    assert main(list(command)) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("name", ["", "a b", "x" * 41, "é", "a/b", "a\n", "[a]"])
def test_a_bad_name_stops_before_any_request(name, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(MockModelProvider, "generate_one", lambda *_: pytest.fail("a request was made"))
    command = ["run", "--dataset", str(SAMPLE), "--provider", "mock", "--model", "m", "--variant", name]
    assert main([*command, "--experiments-dir", str(tmp_path / "e")]) == 2
    assert "1 to 40 letters" in capsys.readouterr().err
    assert not (tmp_path / "e").exists()
    with pytest.raises(ConfigurationError):
        validate_variant(name)


@pytest.mark.parametrize("name", ["a", "temp-0.7", "terse_prompt", "x" * 40])
def test_good_names(name):
    assert validate_variant(name) == name


def test_dry_run_shows_the_name(tmp_path, capsys):
    command = ["run", "--dataset", str(SAMPLE), "--provider", "mock", "--model", "m", "--dry-run"]
    assert "Variant: terse" in _output(capsys, *command, "--variant", "terse")
    assert "Variant" not in _output(capsys, *command)


def test_analyze_labels_the_arms_and_lists_the_settings(pair, capsys):
    experiments, a, b = pair
    command = ["analyze", "--runs", a, b, "--metrics", "exact_match", "--experiments-dir", str(experiments)]
    payload = json.loads(_output(capsys, *command, "--format", "json"))
    assert [arm["label"] for arm in payload["arms"]] == ["mock-model [a]", "mock-model [b]"]
    assert [arm["model_name"] for arm in payload["arms"]] == ["mock-model", "mock-model"]
    assert payload["settings_differences"] == [
        {
            "model_name": "mock-model", "arms": [a, b],
            "differences": [{"setting": "temperature", "values": [0.0, 0.7]}],
            "same": ["max_tokens", "top_p"], "not_stored": [],
        }
    ]
    line = (
        "mock-model [a] and mock-model [b] use the same model (mock-model). "
        "Settings that differ: temperature (0.0 for mock-model [a], 0.7 for mock-model [b])."
    )
    first, second = sorted([a, b])
    names = {a: "mock-model [a]", b: "mock-model [b]"}
    markdown = _output(capsys, *command, "--format", "markdown")
    assert line in markdown.split("## Arms")[0]
    assert f"### exact_match: {names[first]} -> {names[second]}" in markdown
    html = _output(capsys, *command, "--format", "html")
    assert line in html.split("<h2>Arms</h2>")[0]
    assert f"{names[first]} → {names[second]}" in html
    (row,) = csv.DictReader(io.StringIO(_output(capsys, *command, "--format", "csv")))
    assert (row["baseline"], row["baseline_label"]) == (first, names[first])
    assert (row["challenger"], row["challenger_label"]) == (second, names[second])


def test_rank_labels_the_arms_and_takes_a_label_as_baseline(pair, capsys):
    experiments, a, b = pair
    command = ["rank", "--runs", a, b, "--metric", "exact_match", "--experiments-dir", str(experiments)]
    markdown = _output(capsys, *command, "--baseline", "mock-model [a]")
    assert "Settings that differ: temperature" in markdown.split("| Rank |")[0]
    assert f"| mock-model [a] ({a}) |" in markdown
    assert "## Comparisons against baseline `mock-model [a]`" in markdown
    assert "| mock-model [a] | mock-model [b] |" in markdown
    payload = json.loads(_output(capsys, *command, "--format", "json"))
    assert payload["settings_differences"][0]["arms"] == [a, b]
    html = _output(capsys, *command, "--format", "html")
    assert f"mock-model [a] ({a})" in html and "Settings that differ: temperature" in html
    rows = list(csv.DictReader(io.StringIO(_output(capsys, *command, "--format", "csv"))))
    assert {row["Model"]: row["Label"] for row in rows} == {a: "mock-model [a]", b: "mock-model [b]"}


def test_runs_show_list_and_compare(pair, capsys):
    experiments, a, b = pair
    where = ["--experiments-dir", str(experiments)]
    plain = _run(experiments)
    assert "  Variant       : a\n" in _output(capsys, "runs", "show", a, *where)
    assert "Variant" not in _output(capsys, "runs", "show", plain, *where)
    assert main(["runs", "verify", a, *where]) == 0

    lines = {line.split()[1]: line for line in _output(capsys, "runs", "list", "--wide", *where).splitlines()[1:]}
    assert lines[a].endswith("| variant=a") and lines[b].endswith("| variant=b")
    assert "variant" not in lines[plain]
    rows = list(csv.DictReader(io.StringIO(_output(capsys, "runs", "list", "--wide", "--format", "csv", *where))))
    assert {row["RUN ID"]: row["VARIANT"] for row in rows} == {a: "a", b: "b", plain: "-"}
    only_plain = ["runs", "list", "--wide", "--format", "csv", "--experiments-dir"]
    _run(experiments.parent / "other")
    assert "VARIANT" not in _output(capsys, *only_plain, str(experiments.parent / "other"))

    text = _output(capsys, "runs", "compare", a, b, *where)
    assert "| `mock-model [a]` |" in text and f"- `{b}` (mock-model [b]): Tokens" in text
    payload = json.loads(_output(capsys, "runs", "compare", a, plain, "--format", "json", *where))
    assert [m["model_name"] for m in payload["models"]] == ["mock-model [a]", "mock-model"]
    assert payload["models"][0]["variant"] == "a" and "variant" not in payload["models"][1]
    assert "mock-model [a]" in _output(capsys, "runs", "compare", a, b, "--format", "html", *where)

    # The comparison only needs the evaluations, so a run without a readable record still has its row.
    (experiments / a / "config.json").unlink()
    text = _output(capsys, "runs", "compare", a, b, *where)
    assert "| `mock-model` |" in text and "| `mock-model [b]` |" in text


def test_a_system_prompt_is_said_to_differ_and_never_printed(tmp_path, capsys):
    manager = ExperimentManager(tmp_path / "experiments")
    a = _prompted_run(manager, "long-prompt", SECRET_PROMPT)
    b = _prompted_run(manager, "no-prompt", None)
    for command in (["analyze", "--metrics", "accuracy"], ["rank", "--metric", "accuracy"]):
        for output_format in ("json", "markdown", "csv", "html"):
            text = _output(
                capsys, *command, "--runs", a, b, "--format", output_format, "--experiments-dir", str(manager.root)
            )
            assert SECRET_PROMPT not in text and "quiet internal" not in text
            if output_format in ("markdown", "html"):
                assert "Settings that differ: system prompt." in text
            if output_format == "json":
                assert json.loads(text)["settings_differences"][0]["differences"] == [{"setting": "system_prompt"}]


def test_named_runs_with_equal_settings_are_told_apart_and_said_to_be_equal(tmp_path, capsys):
    experiments = tmp_path / "experiments"
    a, b = _run(experiments, "--variant", "same"), _run(experiments, "--variant", "same")
    command = ["analyze", "--runs", a, b, "--metrics", "exact_match", "--experiments-dir", str(experiments)]
    text = _output(capsys, *command, "--format", "markdown")
    assert f"mock-model [same] ({a}) and mock-model [same] ({b}) use the same model (mock-model)." in text
    assert "Their temperature, max tokens and top-p are the same." in text


def test_runs_without_a_name_keep_their_labels(tmp_path, capsys):
    experiments = tmp_path / "experiments"
    a, b, warm = _run(experiments), _run(experiments), _run(experiments, "--temperature", "0.7")
    config = json.loads((experiments / a / "config.json").read_text(encoding="utf-8"))
    assert "variant" not in config["lineage"]
    # A run stored before this change has no such key, and one stored before v0.4.0 has no lineage.
    del config["lineage"]
    (experiments / a / "config.json").write_text(json.dumps(config), encoding="utf-8")
    manager = ExperimentManager(experiments)
    arms = [ComparisonArm.from_experiments(manager, run) for run in (a, b, warm)]
    assert [arm.label for arm in arms] == ["mock-model"] * 3
    assert "variant" not in arms[0].summary()
    assert settings_differences(arms[:2]) == []
    command = ["--experiments-dir", str(experiments), "--metrics", "exact_match", "--format", "markdown"]
    assert "use the same model" not in _output(capsys, "analyze", "--runs", b, a, *command)
    text = _output(capsys, "analyze", "--runs", b, warm, *command)
    assert f"{b} and {warm} use the same model (mock-model). Settings that differ: temperature" in text
    assert "| exact_match | " + " -> ".join(sorted([b, warm])) in text


def test_a_setting_that_a_run_does_not_store_is_not_called_different(tmp_path):
    def arm(arm_id: str, origin: str, generation: dict) -> ComparisonArm:
        found = ComparisonArm.from_experiments(manager, run)
        found.arm_id = arm_id
        found.run_records = [{"execution_origin": origin, "generation_configuration": generation}]
        return found

    manager = ExperimentManager(tmp_path / "experiments")
    run = _prompted_run(manager, None, None)
    ours = arm("ours", "provider_executed", {"temperature": 0.0, "max_tokens": 9, "system_prompt": "Hi"})
    imported = arm("imported", "manually_imported", {"max_tokens": 10})
    (entry,) = settings_differences([ours, imported])
    assert entry["differences"] == [{"setting": "max_tokens", "values": [9, 10]}]
    assert entry["not_stored"] == ["system_prompt", "temperature", "top_p"]


def test_repetitions_share_the_name_and_resume_keeps_it(tmp_path, capsys):
    manager = ExperimentManager(tmp_path / "experiments")
    dataset = DatasetLoader.load(str(SAMPLE))
    group = manager.execute_repeated(
        dataset, MockModelProvider(fail_on_ids=[dataset.records[0].id]), 2, variant="b",
        execution_config=ExecutionConfig(use_cache=False, retry_policy=RetryPolicy(max_attempts=1)),
    )
    assert [r.variant for r in group.records] == ["b", "b"]
    assert {r.status for r in group.records} == {"partial"}
    # One repetition was never made; it gets the name of the others.
    manager.delete_run(group.records[1].run_id)
    resumed = manager.resume_group(group.repeat_group_id, MockModelProvider())
    assert [(r.variant, r.status) for r in resumed.records] == [("b", "completed")] * 2
    arm = ComparisonArm.from_experiments(manager, group.repeat_group_id)
    assert (arm.label, arm.variant) == (f"{group.records[0].model_name} [b]", "b")
    shown = _output(capsys, "runs", "show", group.repeat_group_id, "--experiments-dir", str(manager.root))
    assert "  Variant       : b\n" in shown


def test_the_name_changes_no_request_and_shares_cached_answers(tmp_path):
    experiments, cache = tmp_path / "experiments", tmp_path / "cache"
    command = ["run", "--dataset", str(SAMPLE), "--provider", "mock", "--model", "m", "--limit", "3"]
    command += ["--experiments-dir", str(experiments), "--cache-dir", str(cache)]
    assert main(command) == 0
    assert main([*command, "--variant", "named"]) == 0
    manager = ExperimentManager(experiments)
    (named,) = [r for r in manager.list_runs() if r.variant]
    assert manager.load_performance(named.run_id)["cached_requests"] == 3


def test_an_edited_name_is_noticed_and_not_shown(pair, capsys):
    experiments, a, b = pair
    path = experiments / a / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["lineage"]["variant"] = "<script>alert(1)</script>"
    path.write_text(json.dumps(config), encoding="utf-8")
    manager = ExperimentManager(experiments)
    assert manager.load_run_record(a).variant is None
    assert ComparisonArm.from_experiments(manager, a).label == "mock-model"
    problems = manager.verify_run(a).inconsistent_metadata
    assert "Lineage field 'variant' differs between config.json and reproducibility.json" in problems
    with pytest.raises(ConfigurationError):
        RunLineage.from_dict(config["lineage"])
