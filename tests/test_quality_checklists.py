"""Quality audit of checklists: the same text twice (DQ016) and only one point (DQ017)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.quality import DatasetAuditor

ROOT = Path(__file__).resolve().parents[1]

CLEAN = [{"id": "refund", "text": "Says the money comes back"}, {"id": "time", "text": "Gives the time"}]
TWICE = [
    {"id": "refund", "text": "Says the money comes back", "marks": 3},
    {"id": "time", "text": "Gives the time"},
    {"id": "again", "text": " says  the MONEY comes back"},
]
ONE = [{"id": "refund", "text": "Says the money comes back"}]


def _write(path: Path, *checklists: object) -> Path:
    rows = [
        {"id": f"task_{n}", "category": "support", "prompt": f"Letter {n * 7919} about parcel {n * 31}",
         "metadata": {"checklist": checklist}}
        for n, checklist in enumerate(checklists, start=1)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _found(path: Path) -> list[dict]:
    report = DatasetAuditor().audit(path)
    assert report.exit_code == 0 or any(f.check_id == "DQ012" for f in report.findings)
    return [f.to_dict() for f in report.findings if f.check_id in ("DQ016", "DQ017")]


def test_the_same_text_twice_names_the_record_and_the_points(tmp_path) -> None:
    found = _found(_write(tmp_path / "t.jsonl", CLEAN, TWICE))
    assert len(found) == 1
    assert (found[0]["check_id"], found[0]["severity"]) == ("DQ016", "warning")
    assert found[0]["title"] == "Same text twice in one checklist"
    assert found[0]["record_ids"] == ["task_2"]
    assert found[0]["message"] == (
        "The checklist of record 'task_2' has the same text in points 'refund' and 'again'. "
        "The same thing counts more than once."
    )
    assert found[0]["details"] == {"points": ["refund", "again"], "text": "Says the money comes back"}
    assert found[0]["remediation"]


def test_every_repeated_text_gets_its_own_finding(tmp_path) -> None:
    checklist = [{"id": f"p{i}", "text": text} for i, text in enumerate(["A", "B", "a", "C", "b", "A "], start=1)]
    found = _found(_write(tmp_path / "t.jsonl", checklist))
    assert [f["details"]["points"] for f in found] == [["p1", "p3", "p6"], ["p2", "p5"]]
    assert "points 'p1', 'p3' and 'p6'" in found[0]["message"]


def test_a_point_and_its_opposite(tmp_path) -> None:
    opposed = [{"id": "sorry", "text": "Says sorry"}, {"id": "no_sorry", "text": "Says sorry", "avoid": True}]
    found = _found(_write(tmp_path / "t.jsonl", opposed))
    assert [f["check_id"] for f in found] == ["DQ016"]
    assert "no answer can keep them all" in found[0]["message"]


def test_one_point_is_only_info(tmp_path) -> None:
    found = _found(_write(tmp_path / "t.jsonl", CLEAN, ONE))
    assert [(f["check_id"], f["severity"], f["record_ids"]) for f in found] == [("DQ017", "info", ["task_2"])]
    assert found[0]["message"] == (
        "The checklist of record 'task_2' has only one point, 'refund', so it can't show partial marks."
    )
    assert found[0]["details"] == {"points": ["refund"]}


def test_the_same_checklist_in_many_records_is_one_finding(tmp_path) -> None:
    # Written out differently, but the same points.
    spelled_out = [{**ONE[0], "marks": 1, "must_pass": False, "avoid": False, "quote": True}]
    other = [{"id": "refund", "text": "Says the money comes back", "marks": 2}]
    found = _found(_write(tmp_path / "t.jsonl", TWICE, ONE, TWICE, spelled_out, TWICE, other))
    assert [(f["check_id"], f["record_ids"]) for f in found] == [
        ("DQ016", ["task_1", "task_3", "task_5"]), ("DQ017", ["task_2", "task_4"]), ("DQ017", ["task_6"]),
    ]
    assert "The checklist that 3 records share, such as 'task_1', has the same text" in found[0]["message"]


@pytest.mark.parametrize(("shared", "check"), [
    pytest.param("- Says sorry\n- [2] Gives the time\n- says sorry\n", "DQ016", id="same-text"),
    pytest.param("- Says sorry\n", "DQ017", id="one-point"),
])
def test_a_shared_checklist_in_a_task_folder_is_one_finding(tmp_path, shared, check) -> None:
    for n in range(12):
        (tmp_path / f"letter_{n:02d}.md").write_text(f"Letter {n * 7919} about parcel {n * 31}", encoding="utf-8")
    (tmp_path / "ALL.checklist.md").write_text(shared, encoding="utf-8")
    (tmp_path / "letter_00.checklist.md").write_text("- Is polite\n- Is short\n", encoding="utf-8")
    found = _found(tmp_path)
    assert [f["check_id"] for f in found] == [check]
    assert found[0]["record_ids"] == [f"letter_{n:02d}" for n in range(1, 12)]
    assert "ALL.checklist.md" in found[0]["remediation"]


def test_clean_missing_and_broken_checklists_give_neither(tmp_path) -> None:
    assert _found(_write(tmp_path / "clean.jsonl", CLEAN, CLEAN)) == []
    assert _found(_write(tmp_path / "broken.jsonl", None, [], [{"id": "a", "text": "x", "typo": 1}], "text")) == []
    # Punctuation and accents count, as for prompts.
    close = [{"id": "a", "text": "Says sorry"}, {"id": "b", "text": "Says sorry?"}, {"id": "c", "text": "Says sórry"}]
    assert _found(_write(tmp_path / "close.jsonl", close)) == []


def test_built_in_datasets_give_neither() -> None:
    assert _found(ROOT / "datasets") == []


def test_command_prints_the_finding_and_still_exits_0(tmp_path, capsys) -> None:
    path = _write(tmp_path / "t.jsonl", TWICE)
    assert main(["validate-dataset", str(path), "--quality-checks"]) == 0
    assert "DQ016" in capsys.readouterr().out
