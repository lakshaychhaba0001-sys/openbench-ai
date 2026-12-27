"""The customer support starter set, and the prepared replies that go with its example."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns

import pytest

from openbench.checklist import score_checklist
from openbench.dataset import DatasetLoader
from openbench.quality import DatasetAuditor

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "datasets/customer_support/starter.jsonl"
ANSWERS = ROOT / "examples/support_test_answers.json"
JUDGE_LINE = re.compile(r"(\d+) \| (YES|NO) \|(?: (.+))?")


@pytest.fixture(scope="module")
def dataset():
    return DatasetLoader.load(STARTER)


@pytest.fixture(scope="module")
def models():
    return json.loads(ANSWERS.read_text(encoding="utf-8"))["models"]


def test_every_task_keeps_the_rules_of_the_set(dataset):
    assert [record.id for record in dataset] == [f"support_{n:03d}" for n in range(1, 21)]
    for record in dataset:
        assert record.category == "customer_support"
        assert record.has_reference
        assert 3 <= len(record.checklist) <= 6, record.id
        must_pass = [point for point in record.checklist if point.must_pass]
        assert 1 <= len(must_pass) <= 2, record.id
        assert any(point.avoid for point in must_pass), record.id
        assert "\n\nPolicy:\n- " in record.prompt and "\n\nCustomer: " in record.prompt


def test_the_set_covers_the_promised_situations(dataset):
    tags = {tag for record in dataset for tag in record.tags}
    assert {
        "plain_question", "two_questions", "angry_customer", "not_allowed", "not_in_policy",
        "wrong_fact", "spelling_mistakes",
    } <= tags


def test_the_catalog_page_lists_each_situation_with_its_tasks(dataset):
    page = (ROOT / "docs/dataset_catalog.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| [^|]+ \| `(\w+)` \| ([\d, ]+) \|$", page, flags=re.MULTILINE)
    assert len(rows) == 12
    for tag, numbers in rows:
        tagged = [record.id[-3:] for record in dataset if tag in record.tags]
        assert numbers.split(", ") == tagged, tag


def test_audit_of_the_set_finds_only_its_size():
    report = DatasetAuditor().audit(STARTER).to_dict()
    assert {finding["check_id"] for finding in report["findings"]} == {"DQ013"}


def test_prepared_marks_fit_the_checklists_and_quote_the_replies(dataset, models):
    solved = {}
    for name, replies in models.items():
        assert set(replies) == {record.id for record in dataset}
        solved[name] = set()
        for record in dataset:
            reply = replies[record.id]
            found = {}
            assert len(reply["judge"]) == len(record.checklist)
            for number, (line, point) in enumerate(zip(reply["judge"], record.checklist, strict=True), 1):
                match = JUDGE_LINE.fullmatch(line)
                assert match and int(match[1]) == number, (record.id, line)
                yes, quote = match[2] == "YES", match[3]
                assert bool(quote) == (yes and point.quote), (record.id, line)
                assert not quote or quote in reply["answer"], (record.id, line)
                found[point.id] = yes
            if score_checklist(record.checklist, found)["solved"]:
                solved[name].add(record.id)
    assert {name: len(ids) for name, ids in solved.items()} == {"mock-cedar": 15, "mock-maple": 18}
    assert len(solved["mock-cedar"] - solved["mock-maple"]) == 2
    assert len(solved["mock-maple"] - solved["mock-cedar"]) == 5


def test_a_refusal_passes_without_what_the_customer_did_not_ask(dataset):
    """In task 018, saying no to the opened candles is enough. Promising the money never is."""
    checklist = next(record for record in dataset if record.id == "support_018").checklist
    refusal = {point.id: point.id == "no" for point in checklist}
    assert score_checklist(checklist, refusal)["solved"]
    assert not score_checklist(checklist, {**refusal, "rules_stay": True, "confirms": True})["solved"]


def test_the_example_prints_a_verdict(tmp_path):
    checkout = tmp_path / "checkout"
    copytree(ROOT / "src/openbench", checkout / "src/openbench", ignore=ignore_patterns("__pycache__"))
    copytree(STARTER.parent, checkout / "datasets/customer_support")
    (checkout / "examples").mkdir()
    for name in ("support_test.py", "support_test_answers.json"):
        copy2(ROOT / "examples" / name, checkout / "examples" / name)
    before = set(tmp_path.rglob("*"))

    result = subprocess.run(
        [sys.executable, "examples/support_test.py", "demo"],
        capture_output=True,
        encoding="utf-8",
        cwd=checkout,
        env={key: os.environ[key] for key in ("SystemRoot", "SystemDrive") if key in os.environ},
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    output = checkout / "demo"
    assert {path for path in tmp_path.rglob("*") if not path.is_relative_to(output)} == before

    assert "mock-cedar: solved 15 of 20 tasks, 81% of the marks on average" in result.stdout
    assert "mock-maple: solved 18 of 20 tasks, 93% of the marks on average" in result.stdout
    assert len(re.findall(r"^- support_\d{3}, not solved by ", result.stdout, re.MULTILINE)) == 7
    assert "Not settled yet." in result.stdout
    assert "This is about these tasks. Other tasks can come out differently." in result.stdout

    runs = [json.loads(path.read_text(encoding="utf-8")) for path in output.glob("experiments/run_*/config.json")]
    assert {run["model_name"] for run in runs} == {"mock-cedar", "mock-maple"}
    assert all(run["is_mock_provider"] and run["status"] == "completed" for run in runs)
