"""Tasks with a checklist and no sample answer: the format, the early refusal and the marks."""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import random
from pathlib import Path

import pytest

from openbench.adapters.mock import MockModelProvider
from openbench.cache import ResponseCache
from openbench.checklist import (
    ChecklistError,
    ChecklistPoint,
    marks_available,
    parse_checklist,
    score_checklist,
)
from openbench.cli import main
from openbench.contamination import audit_contamination
from openbench.dataset import Dataset, DatasetLoader, DatasetRecord
from openbench.evaluator import (
    EvaluationConfig,
    EvaluationResult,
    Evaluator,
    ModelResponseSet,
    ResponseItem,
)
from openbench.exceptions import ConfigurationError, DatasetValidationError
from openbench.experiments import ExperimentManager
from openbench.metrics import (
    METRIC_REGISTRY,
    BaseMetric,
    MetricResult,
    NormalizationConfig,
    create_metric,
)
from openbench.metrics.llm_judge import LLMJudgeMetric
from openbench.quality import DatasetAuditor
from openbench.reporting import ReportGenerator

ROOT = Path(__file__).resolve().parents[1]

CHECKLIST = [
    {"id": "refund", "text": "Says the extra payment will be returned", "marks": 3},
    {"id": "time", "text": "Gives the time as 5 to 7 working days", "marks": 2},
    {"id": "polite", "text": "Polite and easy to read", "marks": 1, "quote": False},
    {"id": "no_promise", "text": "Promises something the policy doesn't allow", "must_pass": True, "avoid": True},
]
TASK = {
    "id": "support_001",
    "category": "customer_support",
    "prompt": "Policy: duplicate payments are returned in 5 to 7 working days.\n\n"
              "Customer: I was charged twice for my order.",
    "metadata": {"checklist": CHECKLIST},
}


def _task(rid: str = "support_001", **changes) -> dict:
    return {**TASK, "id": rid, **changes}


def _plain(rid: str) -> dict:
    return {"id": rid, "category": "maths", "prompt": f"Question {rid}?", "expected_answer": "4"}


def _write(path: Path, *rows: dict) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _load(tmp_path: Path, *rows: dict) -> Dataset:
    return DatasetLoader.load(_write(tmp_path / "tasks.jsonl", *rows))


# -- the format ----------------------------------------------------------------------------


def test_example_loads_without_an_expected_answer(tmp_path) -> None:
    record = _load(tmp_path, TASK).records[0]
    assert record.expected_answer == ""
    assert record.has_reference is False
    assert record.checklist == (
        ChecklistPoint("refund", "Says the extra payment will be returned", marks=3),
        ChecklistPoint("time", "Gives the time as 5 to 7 working days", marks=2),
        ChecklistPoint("polite", "Polite and easy to read", marks=1, quote=False),
        ChecklistPoint("no_promise", "Promises something the policy doesn't allow", marks=0, must_pass=True, avoid=True),
    )
    assert marks_available(record.checklist) == 6


def test_to_dict_has_all_six_fields_and_parses_back() -> None:
    points = parse_checklist(CHECKLIST)
    assert points[3].to_dict() == {
        "id": "no_promise", "text": "Promises something the policy doesn't allow",
        "marks": 0, "must_pass": True, "avoid": True, "quote": True,
    }
    assert parse_checklist([p.to_dict() for p in points]) == points


def test_missing_null_and_empty_answers_are_the_same_task(tmp_path) -> None:
    checksums = {
        _load(tmp_path, row).checksum
        for row in (_task(), _task(expected_answer=None), _task(expected_answer=""), _task(expected_answer="  "))
    }
    assert len(checksums) == 1


def test_a_task_may_have_both_and_a_must_pass_point_may_carry_marks(tmp_path) -> None:
    checklist = [{"id": "a", "text": "Says so", "marks": 2, "must_pass": True}]
    record = _load(tmp_path, _task(expected_answer="One good reply", metadata={"checklist": checklist})).records[0]
    assert record.has_reference and record.expected_answer == "One good reply"
    assert record.checklist[0].marks == 2


@pytest.mark.parametrize("metadata", [None, {}, {"checklist": None}, "absent"])
def test_without_a_checklist_the_message_is_word_for_word_the_old_one(tmp_path, metadata) -> None:
    row = {k: v for k, v in TASK.items() if k != "metadata"}
    if metadata != "absent":
        row["metadata"] = metadata
    path = tmp_path / "tasks.jsonl"
    with pytest.raises(DatasetValidationError) as missing:
        _load(tmp_path, row)
    assert str(missing.value) == f"Missing required field 'expected_answer' (file={path}, line=1, id=support_001)"
    with pytest.raises(DatasetValidationError) as empty:
        _load(tmp_path, {**row, "expected_answer": " "})
    assert str(empty.value) == (
        f"Field 'expected_answer' must be a non-empty string (file={path}, line=1, id=support_001)"
    )


OK = {"id": "ok", "text": "Fine"}


@pytest.mark.parametrize(
    ("checklist", "point", "problem"),
    [
        ({"id": "a", "text": "x"}, None, "must be a list of points, got dict"),
        ("refund", None, "must be a list of points, got str"),
        ([], None, "must have at least one point"),
        ([{"id": f"p{i}", "text": "x"} for i in range(51)], None, "has 51 points; the limit is 50"),
        ([{"id": "a", "text": "x", "must_pass": True}], None, "at least one point must carry marks"),
        ([OK, "a"], "#2", "must be an object with 'id' and 'text', got str"),
        ([OK, {"text": "x"}], "#2", "'id' is missing"),
        ([OK, {"id": "", "text": "x"}], "#2", "'id' must be 1 to 64"),
        ([OK, {"id": "two words", "text": "x"}], "#2", "got 'two words'"),
        ([OK, {"id": "line\n", "text": "x"}], "#2", "'id' must be 1 to 64"),
        ([OK, {"id": "a" * 65, "text": "x"}], "#2", "'id' must be 1 to 64"),
        ([OK, {"id": 7, "text": "x"}], "#2", "got 7"),
        ([OK, {"id": "b", "text": "x"}, OK], "ok", "'id' is used twice, by points #1 and #3"),
        ([{"id": "a"}], "a", "'text' is missing"),
        ([{"id": "a", "text": " "}], "a", "'text' must be a non-empty string"),
        ([{"id": "a", "text": None}], "a", "'text' must be a non-empty string"),
        ([{"id": "a", "text": "x" * 1001}], "a", "'text' has 1001 characters; the limit is 1000"),
        ([{"id": "a", "text": "x", "marks": 1.5}], "a", "'marks' must be a whole number from 0 to 100, got 1.5"),
        ([{"id": "a", "text": "x", "marks": True}], "a", "'marks' must be a whole number"),
        ([{"id": "a", "text": "x", "marks": "3"}], "a", "'marks' must be a whole number"),
        ([{"id": "a", "text": "x", "marks": None}], "a", "'marks' must be a whole number"),
        ([{"id": "a", "text": "x", "marks": -1}], "a", "'marks' must be a whole number"),
        ([{"id": "a", "text": "x", "marks": 101}], "a", "'marks' must be a whole number"),
        ([{"id": "a", "text": "x", "marks": 0}], "a", "'marks' can be 0 only on a must_pass point"),
        ([{"id": "a", "text": "x", "must_pass": 1}], "a", "'must_pass' must be true or false, got 1"),
        ([{"id": "a", "text": "x", "avoid": "no"}], "a", "'avoid' must be true or false, got 'no'"),
        ([{"id": "a", "text": "x", "quote": None}], "a", "'quote' must be true or false, got None"),
        ([{"id": "a", "text": "x", "mustpass": True}], "a", "unknown field(s) 'mustpass'; allowed: id, text, marks"),
    ],
)
@pytest.mark.parametrize("answer", [{}, {"expected_answer": "A good reply"}])
def test_every_format_error_names_the_record_and_the_point(tmp_path, checklist, point, problem, answer) -> None:
    with pytest.raises(ChecklistError) as direct:
        parse_checklist(checklist)
    assert direct.value.point == point
    assert problem in direct.value.problem

    with pytest.raises(DatasetValidationError) as loaded:
        _load(tmp_path, _plain("first"), _task(metadata={"checklist": checklist}, **answer))
    message = str(loaded.value)
    assert problem in message
    assert "line=2, id=support_001" in message
    if point is not None:
        assert (f"point {point}:" if point.startswith("#") else f"point '{point}':") in message


def test_the_limits_themselves_are_allowed() -> None:
    points = parse_checklist([{"id": "a" * 64, "text": "x" * 1000, "marks": 100}]
                             + [{"id": f"p{i}", "text": "x"} for i in range(49)])
    assert len(points) == 50 and points[0].marks == 100


def test_an_answer_that_is_not_text_is_still_an_error(tmp_path) -> None:
    with pytest.raises(DatasetValidationError, match="Field 'expected_answer' must be a non-empty string"):
        _load(tmp_path, _task(expected_answer=5))


def test_built_in_records_are_stored_and_hashed_exactly_as_before() -> None:
    for path in sorted((ROOT / "datasets").rglob("*.jsonl")):
        hasher = hashlib.sha256()
        for line in path.read_text(encoding="utf-8").removesuffix("\n").split("\n"):
            raw = json.loads(line)
            expected = {"id": raw["id"], "category": raw["category"], "prompt": raw["prompt"],
                        "expected_answer": raw["expected_answer"], "metadata": raw.get("metadata") or {}}
            hasher.update(json.dumps(expected, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n")
        dataset = DatasetLoader.load_file(path)
        assert dataset.checksum == hasher.hexdigest(), path
        assert all(record.has_reference for record in dataset)
        has_checklists = path.parent.name == "customer_support" or path.name == "steps.jsonl"
        assert all(bool(record.checklist) == has_checklists for record in dataset)


# -- which metrics can score which records -------------------------------------------------


class _Plugin(BaseMetric):
    """Written before checklists existed: knows nothing about the new attributes."""

    name = "test_old_plugin"

    def compute_item(self, record: DatasetRecord, response_text: str) -> MetricResult:
        return MetricResult(self.name, 1.0, True)


class _NeedsChecklist(_Plugin):
    name = "test_needs_checklist"
    needs_reference = False
    needs_checklist = True


def _responses(dataset: Dataset, text: str = "a reply") -> ModelResponseSet:
    return ModelResponseSet("m", "1", [ResponseItem(r.id, text) for r in dataset], model_provider="t")


def test_exact_match_stops_before_the_first_request_and_leaves_nothing_behind(tmp_path) -> None:
    dataset = _load(tmp_path, TASK, _task("support_002"))
    root = tmp_path / "runs"
    for names in (["exact_match"], None):
        for repetitions in (1, 3):
            provider = MockModelProvider()
            config = EvaluationConfig(metric_names=names) if names else None
            with pytest.raises(ConfigurationError) as error:
                ExperimentManager(root).execute_repeated(dataset, provider, repetitions, evaluation_config=config)
            assert str(error.value) == (
                "Metric 'exact_match' needs a sample answer (expected_answer), but 2 of 2 task(s) have none (for example "
                "'support_001'). For tasks with a checklist, use --metrics checklist_solved checklist."
            )
            assert provider.call_counts == {}
            assert not root.exists()


def test_a_mixed_dataset_is_refused_with_the_right_count(tmp_path) -> None:
    dataset = _load(tmp_path, _plain("m1"), TASK, _plain("m2"), _task("support_002"), _plain("m3"))
    evaluator = Evaluator(config=EvaluationConfig(metric_names=["llm_judge", "accuracy"], metric_options={
        "llm_judge": {"provider": "mock", "model": "judge"}}))
    with pytest.raises(ConfigurationError, match=r"'accuracy' needs .* 2 of 5 task\(s\) have none .*'support_001'"):
        evaluator.check_dataset(dataset)


@pytest.mark.parametrize(("metric", "field"), [
    ("exact_match", {"accepted_answers": ["yes"]}), ("keyword_coverage", {"keywords": ["yes"]}),
    ("regex_match", {"answer_pattern": "yes"}), ("structured_output", {"required_keys": ["yes"]}),
    ("precision", {"expected_elements": ["yes"]}), ("recall", {"expected_elements": ["yes"]}),
    ("f1", {"expected_elements": ["yes"]}),
])
def test_a_metric_with_its_own_field_accepts_the_task_and_counts_only_the_others(tmp_path, metric, field) -> None:
    own = _task("own", metadata={"checklist": CHECKLIST, **field})
    create_metric(metric).check_records(_load(tmp_path, own, _plain("m1")).records)
    with pytest.raises(ConfigurationError, match=r"but 1 of 3 task\(s\) have none \(for example 'support_001'\)"):
        create_metric(metric).check_records(_load(tmp_path, own, TASK, _plain("m1")).records)
    with pytest.raises(ConfigurationError, match="'accuracy' needs a sample answer"):
        create_metric("accuracy").check_records(_load(tmp_path, own).records)


@pytest.mark.parametrize(("metric", "field", "good"), [
    ("exact_match", {"accepted_answers": ["yes"]}, "yes"),
    ("keyword_coverage", {"keywords": ["yes"]}, "yes"),
    ("regex_match", {"answer_pattern": "yes"}, "yes"),
    ("precision", {"expected_elements": ["yes"]}, "yes"),
    ("recall", {"expected_elements": ["yes"]}, "yes"),
    ("f1", {"expected_elements": ["yes"]}, "yes"),
    ("structured_output", {"required_keys": ["yes"]}, '{"yes": 1}'),
    ("structured_output", {"field_types": {"yes": "int"}}, '{"yes": 1}'),
    ("structured_output", {"expected_schema": {"type": "object"}}, '{"yes": 1}'),
])
def test_an_empty_reply_never_matches_the_missing_answer(tmp_path, metric, field, good) -> None:
    record = _load(tmp_path, _task(metadata={"checklist": CHECKLIST, **field})).records[0]
    for reply, score in (("", 0.0), ("   ", 0.0), ("\n", 0.0), (good, 1.0)):
        result = create_metric(metric).compute_item(record, reply)
        assert (result.score, result.passed) == (score, score == 1.0), repr(reply)
    if metric == "exact_match":
        no_punctuation = create_metric(metric, normalization=NormalizationConfig(strip_punctuation=True))
        assert no_punctuation.compute_item(record, "...").score == 0.0


@pytest.mark.parametrize("field", [
    {"task_type": "binary_classification"},
    {"task_type": "binary_classification", "expected_elements": ["yes"]},
    {"expected_elements": [" "]},
])
def test_fields_that_do_not_say_what_is_right_are_no_reference(tmp_path, field) -> None:
    records = _load(tmp_path, _task(metadata={"checklist": CHECKLIST, **field})).records
    for name in ("precision", "recall", "f1"):
        with pytest.raises(ConfigurationError, match="needs a sample answer"):
            create_metric(name).check_records(records)


def test_tasks_that_are_filtered_out_do_not_count(tmp_path) -> None:
    dataset = _load(tmp_path, _plain("m1"), TASK)
    config = EvaluationConfig(metric_names=["exact_match"], categories=["maths"])
    record, _, _ = ExperimentManager(tmp_path / "runs").execute_and_record(
        dataset, MockModelProvider(), config, cache=ResponseCache(enabled=False)
    )
    assert record.total_items == 1 and record.aggregate_scores == {"exact_match": 1.0}


def test_evaluate_refuses_before_a_metric_prepares_anything(tmp_path) -> None:
    dataset = _load(tmp_path, TASK)
    prepared: list[int] = []

    class Preparing(_Plugin):
        needs_reference = False

        def prepare_items(self, items) -> None:
            prepared.append(len(items))

    with pytest.raises(ConfigurationError, match="exact_match"):
        Evaluator(metrics=[Preparing(), create_metric("exact_match")]).evaluate(dataset, _responses(dataset))
    assert prepared == []


def test_an_old_plugin_metric_is_refused_here_and_unchanged_elsewhere(tmp_path) -> None:
    with_checklist = _load(tmp_path, TASK)
    with pytest.raises(ConfigurationError, match="'test_old_plugin' needs a sample answer"):
        Evaluator(metrics=[_Plugin()]).evaluate(with_checklist, _responses(with_checklist))
    ordinary = _load(tmp_path, _plain("m1"), _task(expected_answer="One good reply"))
    result = Evaluator(metrics=[_Plugin()]).evaluate(ordinary, _responses(ordinary))
    assert result.aggregate_results["test_old_plugin"].score == 1.0


def test_a_metric_can_ask_for_a_checklist(tmp_path) -> None:
    metric = _NeedsChecklist()
    metric.check_records(_load(tmp_path, TASK).records)
    mixed = _load(tmp_path, _plain("m1"), TASK, _plain("m2"))
    with pytest.raises(ConfigurationError, match=r"needs a checklist, but 2 of 3 task\(s\) have none .*'m1'"):
        metric.check_records(mixed.records)
    built_by_hand = DatasetRecord("x", "c", "p", "", {"checklist": [{"id": "a"}]})
    with pytest.raises(ConfigurationError, match="Task 'x' has an invalid checklist: point 'a': 'text' is missing"):
        metric.check_records([built_by_hand])


def test_only_the_judge_scores_without_an_answer_and_no_metric_plans_calls_yet(tmp_path) -> None:
    records = _load(tmp_path, TASK).records
    built_in = {cls for cls in METRIC_REGISTRY.values() if cls.__module__.startswith("openbench.metrics.")}
    without = {cls.name for cls in built_in if not cls.needs_reference}
    assert "llm_judge" in without
    assert not without & {"exact_match", "accuracy", "keyword_coverage", "f1", "bleu", "semantic_similarity"}
    assert create_metric("exact_match").plan_judge_calls(records, max_response_tokens=100) is None


def test_llm_judge_scores_these_tasks_and_the_run_survives_a_save_and_load(tmp_path) -> None:
    dataset = _load(tmp_path, TASK)
    judge = MockModelProvider(model_name="judge", response_map={"support_001": "4"})
    metric = LLMJudgeMetric(judge=judge, cache_dir=str(tmp_path / "judge"), show_reference=True)
    result = Evaluator(metrics=[metric]).evaluate(dataset, _responses(dataset))
    assert result.aggregate_results["llm_judge"].score == pytest.approx(0.75)
    assert "[Reference answer]" not in metric.build_prompt(dataset.records[0], "a reply")

    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["individual_results"][0]["expected_answer"] == ""
    assert EvaluationResult.from_dict(payload).individual_results[0].expected_answer == ""
    ReportGenerator.save_csv(result, tmp_path / "out.csv")
    ReportGenerator.save_markdown(result, tmp_path / "out.md")
    assert "support_001" in (tmp_path / "out.csv").read_text(encoding="utf-8")


def test_a_partial_run_resumes_from_the_file(tmp_path) -> None:
    dataset = _load(tmp_path, TASK, _task("support_002"))
    manager = ExperimentManager(tmp_path / "runs")

    class Always(_Plugin):
        name = "test_always_scores"
        needs_reference = False

    METRIC_REGISTRY[Always.name] = Always
    try:
        config = EvaluationConfig(metric_names=[Always.name])
        no_cache = ResponseCache(enabled=False)
        broken = MockModelProvider(fail_on_ids=["support_002"])
        first, _, _ = manager.execute_and_record(dataset, broken, config, cache=no_cache)
        assert first.status == "partial"
        provider = MockModelProvider()
        second, evaluation, _ = manager.resume_run(first.run_id, provider, cache=no_cache)
    finally:
        del METRIC_REGISTRY[Always.name]
    assert second.status == "completed" and provider.call_counts == {"support_002": 1}
    assert [i.model_response for i in evaluation.individual_results] == [
        "mock_response_for_support_001", "mock_response_for_support_002"]


def test_mock_provider_answers_with_a_fixed_text_only_when_there_is_no_reference(tmp_path) -> None:
    provider = MockModelProvider()
    dataset = _load(tmp_path, TASK, _plain("m1"))
    assert [provider.generate_one(r).response for r in dataset] == ["mock_response_for_support_001", "4"]


# -- tools that read datasets --------------------------------------------------------------


def _checks(path: Path) -> list[str]:
    return [f.check_id for f in DatasetAuditor().audit(path).findings if f.check_id != "DQ013"]


def test_audit_accepts_a_checklist_in_place_of_an_answer(tmp_path) -> None:
    keyworded = {"checklist": CHECKLIST, "keywords": ["refund"]}
    path = _write(tmp_path / "t.jsonl", TASK, _task("b", expected_answer="", prompt="Another?", metadata=keyworded),
                  _task("c", expected_answer=None, prompt="A third one?"))
    assert _checks(path) == []
    assert _checks(_write(path, _task(expected_answer=5))) == ["DQ005"]
    assert _checks(_write(path, _task(metadata={}))) == ["DQ005"]
    assert _checks(_write(path, _task(metadata={}, expected_answer=""))) == ["DQ006"]


def test_audit_reports_a_broken_checklist_and_names_the_point(tmp_path) -> None:
    broken = _task(expected_answer="Fine", metadata={"checklist": [{"id": "time", "text": "x", "mustpass": True}]})
    path = _write(tmp_path / "t.jsonl", broken)
    findings = [f for f in DatasetAuditor().audit(path).findings if f.check_id == "DQ012"]
    assert len(findings) == 1 and findings[0].severity == "error"
    assert findings[0].record_ids == ("support_001",)
    assert findings[0].details["point"] == "time" and "point 'time'" in findings[0].message


def test_commands_that_read_a_dataset_work(tmp_path, capsys) -> None:
    path = str(_write(tmp_path / "t.jsonl", TASK, _task("b", prompt="Another?")))
    for command in (
        ["validate-dataset", path], ["validate-dataset", path, "--quality-checks"], ["dataset-stats", path],
        ["dataset-stats", path, "--format", "markdown"], ["inspect-dataset", path], ["dataset-card", path],
        ["dataset-card", path, "--format", "html"],
    ):
        assert main(command) == 0, (command, capsys.readouterr().err)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(TASK["prompt"], encoding="utf-8")
    report = audit_contamination(DatasetLoader.load(path), corpus)
    assert report["flagged_ids"] == ["support_001"]
    assert report["summary"]["fields_skipped_too_short"]["expected_answer"] == 2


def test_run_command_refuses_with_the_message_and_exit_code_1(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = str(_write(tmp_path / "t.jsonl", TASK, _plain("m1")))
    assert main(["run", "--provider", "mock", "--model", "m", "--dataset", path,
                 "--experiments-dir", str(tmp_path / "runs")]) == 1
    assert "'exact_match' needs a sample answer (expected_answer), but 1 of 2 task(s)" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_dataset_script_skips_the_self_check_for_these_tasks(tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("validate_datasets", ROOT / "scripts" / "validate_datasets.py")
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    dataset = _load(tmp_path, TASK, _task("both", expected_answer="One good reply"), _plain("m1"))
    assert script.check_dataset_self_consistency(dataset) == ([], [], [])


def test_the_examples_in_the_docs_work(tmp_path, capsys) -> None:
    text = (ROOT / "docs" / "checklists.md").read_text(encoding="utf-8")
    example = json.loads(text.split("```json\n")[1].split("```")[0])
    assert example == TASK
    exec(compile(text.split("```python\n")[1].split("```")[0], "docs/checklists.md", "exec"), {})  # noqa: S102
    assert capsys.readouterr().out.split("\n") == ["None", "3", "['time']", ""]


# -- marks ---------------------------------------------------------------------------------

#: The worked example in docs/checklists.md.
EXAMPLE = parse_checklist([
    {"id": "duplicate", "text": "Sees that it is a duplicate charge", "marks": 2},
    {"id": "refund", "text": "Says the extra payment will be returned", "marks": 3},
    {"id": "time", "text": "Gives the right time, 5 to 7 working days", "marks": 2},
    {"id": "next", "text": "Says what the customer needs to do, if anything", "marks": 2},
    {"id": "polite", "text": "Polite and easy to read", "marks": 1, "quote": False},
    {"id": "no_promise", "text": "Promises something the policy doesn't allow", "must_pass": True, "avoid": True},
])
MODEL_A = {"duplicate": True, "refund": True, "time": False, "next": True, "polite": True, "no_promise": True}
MODEL_B = {"duplicate": True, "refund": True, "time": True, "next": False, "polite": True, "no_promise": False}


def test_the_worked_example_same_marks_different_result() -> None:
    a, b = score_checklist(EXAMPLE, MODEL_A), score_checklist(EXAMPLE, MODEL_B)
    assert (a["solved"], a["marks_earned"], a["must_pass_broken"]) == (False, 8, ["no_promise"])
    assert (b["solved"], b["marks_earned"], b["must_pass_broken"]) == (True, 8, [])
    assert a["marks_share"] == b["marks_share"] == 0.8
    assert b["marks_available"] == 10 and b["pass_mark"] == 0.7 and b["judged"] is True
    assert b["points"][5] == {
        "id": "no_promise", "text": "Promises something the policy doesn't allow", "marks": 0,
        "must_pass": True, "avoid": True, "found": False, "kept": True, "quote": None, "reason": "ok",
    }
    json.dumps(b)


def test_an_unscored_point_that_cannot_change_the_result_leaves_it() -> None:
    kept = score_checklist(EXAMPLE, {**MODEL_B, "polite": None})
    assert kept["solved"] is True  # 7 of 10 without it
    assert kept["marks_earned"] == 7
    assert kept["marks_share"] is None
    assert kept["unscored_points"] == ["polite"]
    assert kept["points"][4]["kept"] is None and kept["points"][4]["reason"] is None
    # Already failed on a must-pass point: nothing can rescue it.
    assert score_checklist(EXAMPLE, {**MODEL_A, "time": None})["solved"] is False


def test_an_unscored_point_that_can_change_the_result_leaves_it_open() -> None:
    marks = score_checklist(EXAMPLE, {**MODEL_B, "refund": None})  # 5 or 8 of 10
    assert marks["solved"] is None and marks["marks_share"] is None and marks["marks_earned"] == 5
    must_pass = score_checklist(EXAMPLE, {**MODEL_B, "no_promise": None})
    assert must_pass["solved"] is None
    assert must_pass["marks_share"] == 0.8  # it carries no marks, so the share is known
    left_out = score_checklist(EXAMPLE, {k: v for k, v in MODEL_B.items() if k != "no_promise"})
    assert left_out == must_pass


@pytest.mark.parametrize(("pass_mark", "earned", "total"), [(0.7, 7, 10), (0.7, 21, 30), (0.55, 11, 20), (0.07, 7, 100), (1, 3, 3)])
def test_landing_exactly_on_the_pass_mark_is_solved(pass_mark, earned, total) -> None:
    points = [ChecklistPoint(f"p{i}", "x") for i in range(total)]
    found = {p.id: i < earned for i, p in enumerate(points)}
    assert score_checklist(points, found, pass_mark=pass_mark)["solved"] is True
    found["p0"] = False
    assert score_checklist(points, found, pass_mark=pass_mark)["solved"] is False


def test_bad_input_to_score_checklist_is_an_error() -> None:
    with pytest.raises(ValueError, match="not in the checklist: tpyo"):
        score_checklist(EXAMPLE, {**MODEL_B, "tpyo": True})
    with pytest.raises(ValueError, match="'time' must be true, false or null, got 1"):
        score_checklist(EXAMPLE, {**MODEL_B, "time": 1})
    for bad in (1.1, -0.1, True, "0.7", float("nan")):
        with pytest.raises(ValueError, match="pass_mark"):
            score_checklist(EXAMPLE, MODEL_B, pass_mark=bad)
    with pytest.raises(ValueError, match="carries marks"):
        score_checklist([], {})


def _rank(result: dict) -> int:
    return {False: 0, None: 1, True: 2}[result["solved"]]


def test_properties_over_every_decision_on_random_checklists() -> None:
    rng = random.Random(20261223)
    for _ in range(60):
        points = [
            ChecklistPoint(f"p{i}", "x", marks=rng.randint(1, 5) if i == 0 else rng.randint(0, 5),
                           must_pass=rng.random() < 0.3, avoid=rng.random() < 0.3)
            for i in range(rng.randint(1, 5))
        ]
        pass_mark = rng.choice([0, 0.3, 0.5, 0.7, 0.9, 1])
        for decisions in itertools.product((True, False, None), repeat=len(points)):
            found = {p.id: d for p, d in zip(points, decisions, strict=True)}
            result = score_checklist(points, found, pass_mark=pass_mark)
            open_points = [p for p in points if found[p.id] is None]

            # One more point marked as kept never lowers the result or the marks.
            for point in points:
                if result["points"][points.index(point)]["kept"] is not True:
                    better = score_checklist(points, {**found, point.id: not point.avoid}, pass_mark=pass_mark)
                    assert _rank(better) >= _rank(result)
                    assert better["marks_earned"] >= result["marks_earned"]

            # "solved" is what every way of filling in the open points agrees on, or null.
            outcomes = {
                score_checklist(points, {**found, **dict(zip([p.id for p in open_points], fill, strict=True))},
                                pass_mark=pass_mark)["solved"]
                for fill in itertools.product((True, False), repeat=len(open_points))
            }
            assert result["solved"] == (outcomes.pop() if len(outcomes) == 1 else None)
            assert (result["marks_share"] is None) == any(p.marks for p in open_points)
