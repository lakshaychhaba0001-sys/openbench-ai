"""The customer support starter set, and the prepared replies that go with its example."""

from __future__ import annotations

import json
import re
from pathlib import Path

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
    assert {name: len(ids) for name, ids in solved.items()} == {"model-a": 15, "model-b": 18}
    assert len(solved["model-a"] - solved["model-b"]) == 2
    assert len(solved["model-b"] - solved["model-a"]) == 5
