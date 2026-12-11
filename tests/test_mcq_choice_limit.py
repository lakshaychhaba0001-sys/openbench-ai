import json

import pytest

from openbench.importers import import_benchmark


@pytest.mark.parametrize("answer", [26, "A"])
def test_oversized_question_does_not_abort_import(tmp_path, answer):
    path = tmp_path / "questions.json"
    choices = [f"item {i}" for i in range(27)]
    rows = [
        {"question": "Too many", "choices": choices, "answer": answer},
        {"question": "Last option", "choices": choices[:26], "answer": 25},
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")
    result = import_benchmark(path, "mcq-json", category="quiz")
    assert len(result.skipped) == 1
    assert result.skipped[0]["line"] == 1
    assert "26" in result.skipped[0]["reason"]
    assert [row["expected_answer"] for row in result.records] == ["Z"]
