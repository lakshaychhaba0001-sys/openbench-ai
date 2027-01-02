"""``openbench import-answers``: answers from other tools. Every judge here is fake; nothing uses the network."""

from __future__ import annotations

import csv
import json
import shlex
from pathlib import Path

import pytest

from openbench import answer_import, jsonread
from openbench.adapters.base import PROVIDER_REGISTRY, BaseModelAdapter
from openbench.answer_import import read_answers
from openbench.checklist import ChecklistPoint
from openbench.cli import main
from openbench.dataset import DatasetLoader
from openbench.evaluator import ResponseItem
from openbench.exceptions import ConfigurationError, ResponseValidationError
from openbench.experiments import ExperimentManager
from openbench.shell import command_line
from openbench.taskfolder import write_task

POINTS = [
    ChecklistPoint("p1", "Says the money comes back", 3),
    ChecklistPoint("p2", "Promises a date", 0, must_pass=True, avoid=True),
]
PROMPTS = {"refund": "I was charged twice.\n\nWhat now?", "parcel": "Where is my parcel?", "shoes": "Can I return shoes?"}
LONG = "id,model,answer\nrefund,a,yes\nparcel,a,no\nshoes,a,yes\n"


class ImportJudge(BaseModelAdapter):
    """Says YES to the first point when the answer has the word "refund", and NO to the second."""

    provider_name = "import_judge"
    prompts: list[str] = []
    broken = False

    def generate_one(self, record) -> ResponseItem:
        type(self).prompts.append(record.prompt)
        if self.broken:
            raise RuntimeError("judge is down")
        answer = record.prompt.split("=== ANSWER")[1].split("===\n", 1)[1].split("\n=== END")[0]
        first = "1 | YES | refund" if "refund" in answer else "1 | NO |"
        return ResponseItem(record.id, f"{first}\n2 | NO |", token_usage={"prompt_tokens": 100, "completion_tokens": 10})


@pytest.fixture()
def judge(monkeypatch):
    monkeypatch.setitem(PROVIDER_REGISTRY, "import_judge", ImportJudge)
    monkeypatch.setattr(ImportJudge, "prompts", [])
    monkeypatch.setattr(ImportJudge, "broken", False)
    return ImportJudge


@pytest.fixture()
def work(tmp_path, monkeypatch) -> Path:
    """An empty folder with three checklist tasks in ``tasks/``."""
    monkeypatch.chdir(tmp_path)
    for name, prompt in PROMPTS.items():
        write_task(tmp_path / "tasks", name, prompt, checklist=POINTS)
    return tmp_path


def _write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.write_bytes(text.encode(encoding))
    return path


def _read(work: Path, text: str, fmt: str = "csv", **options):
    return read_answers(_write(work / f"answers.{fmt}", text), fmt, DatasetLoader.load(work / "tasks"), **options)


def _answers(imported) -> dict[str, dict[str, str]]:
    return {answers.model_name: answers.response_map for answers in imported.response_sets}


def _problem(work: Path, text: str, fmt: str = "csv", **options) -> str:
    with pytest.raises(ResponseValidationError) as caught:
        _read(work, text, fmt, **options)
    return str(caught.value)


def _lines(*rows) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


def _runs(work: Path):
    return ExperimentManager(work / "experiments").list_runs()


# -- CSV and JSONL -------------------------------------------------------------------------


def test_csv_with_two_models_line_breaks_and_quotes(work) -> None:
    text = 'id,model,answer\nrefund,a,"Hello,\nyour ""refund"" is due"\nparcel,a,no\nshoes,a,yes\nrefund,b,ok\n'
    imported = _read(work, text)
    assert _answers(imported) == {
        "a": {"refund": 'Hello,\nyour "refund" is due', "parcel": "no", "shoes": "yes"},
        "b": {"refund": "ok"},
    }
    assert imported.notes == []


@pytest.mark.parametrize("mark", [",", ";", "\t"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_a_spreadsheet_export_reads_the_same(work, mark, newline) -> None:
    text = "\ufeff" + newline.join(mark.join(row) for row in [("Task ID", "Model", "Answer"), ("refund", "a", "yes")])
    assert _answers(_read(work, text)) == {"a": {"refund": "yes"}}


def test_old_mac_line_endings_and_a_very_long_header(work) -> None:
    imported = _read(work, 'id;model;answer\rrefund;a;"one\rtwo"\rparcel;a;no\r')
    assert _answers(imported) == {"a": {"refund": "one\rtwo", "parcel": "no"}}
    assert "answers.csv, line 3: has 2 cells" in _problem(work, "id,model,answer\rrefund,a,x\rparcel,a\r")

    assert _answers(_read(work, f"id,model,answer,{'x' * 200_000}\nrefund,a,yes,\n")) == {"a": {"refund": "yes"}}
    too_long = f"id,model,answer,{'x' * (answer_import.MAX_ANSWER_CHARS + 1)}\nrefund,a,yes,\n"
    assert "answers.csv, line 1: can't be read as CSV" in _problem(work, too_long)


def test_columns_can_be_named_and_one_model_can_be_given(work) -> None:
    text = "nr,id,first,second\nrefund,1,A,B\nparcel,2,C,D\n"
    imported = _read(work, text, id_field="nr", answer_fields=["second"], model_names=["model-b"])
    assert _answers(imported) == {"model-b": {"refund": "B", "parcel": "D"}}


def test_an_empty_cell_is_no_answer_and_an_empty_reply_in_json_is_one(work) -> None:
    imported = _read(work, "id,model,answer\nrefund,a,x\nparcel,a,\nshoes,a,  \n")
    assert _answers(imported) == {"a": {"refund": "x"}}
    assert "2 task(s) without an answer in the file: 'parcel', 'shoes'" in imported.notes[0]

    rows = _lines({"id": "refund", "model": "a", "answer": ""}, {"id": "parcel", "model": "a", "answer": None})
    imported = _read(work, rows, "jsonl")
    assert _answers(imported) == {"a": {"refund": ""}}
    assert "'parcel'" in imported.notes[0]


def test_answers_that_are_not_text_are_written_as_json(work) -> None:
    rows = _lines(
        {"task_id": "refund", "model": "a", "response": {"amount": 5, "to": "José"}},
        {"task_id": "parcel", "model": "a", "response": False},
        {"task_id": "shoes", "model": "a", "response": 0},
    )
    assert _answers(_read(work, rows, "jsonl")) == {
        "a": {"refund": '{"amount": 5, "to": "José"}', "parcel": "false", "shoes": "0"}
    }


def test_a_model_without_any_answer_gets_no_run_and_is_named(work) -> None:
    imported = _read(work, LONG + "refund,b,\nparcel,b,\n")
    assert list(_answers(imported)) == ["a"]
    assert any("'b'" in note and "no run is stored" in note for note in imported.notes)


def test_answers_to_other_tasks_are_left_out_and_named(work) -> None:
    imported = _read(work, LONG + "refnud,a,yes\n")
    assert len(_answers(imported)["a"]) == 3
    assert "1 row(s) belong to none of your tasks and were left out: 'refnud' (did you mean 'refund'?)" in imported.notes


def test_another_prompt_in_the_file_is_pointed_out(work) -> None:
    rows = [("refund", "I was charged twice. What now?"), ("parcel", PROMPTS["shoes"]), ("shoes", PROMPTS["shoes"])]
    imported = _read(work, _lines(*({"id": i, "model": "a", "answer": "x", "prompt": p} for i, p in rows)), "jsonl")
    assert len(imported.notes) == 1
    assert "1 answer(s) have another prompt in the file than the task has: 'parcel'" in imported.notes[0]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (LONG + "refund,a,again\n", "answers.csv, line 5: a second answer from 'a' to task 'refund' (the first is at line 2)"),
        ("id,model,answer\nrefund,a,x\n\nparcel,a\n", "answers.csv, line 4: has 2 cells, but the header has 3"),
        ('id,model,answer\nrefund,a,"x\ny"\nparcel,,z\n', "answers.csv, line 4: the model has no name"),
        ("id,model,answer\n,a,x\n", "answers.csv, line 2: 'id' is missing or empty"),
        ('id,model,answer\nrefund,a,x\nparcel,a,"open\n', "answers.csv, line 3: can't be read as CSV"),
        ("id,model\nrefund,a\n", "has no column called answer or response or output"),
        ("id,answer\nrefund,a\n", "or give the name with --model-name"),
        ("name,model,answer\nrefund,a,x\n", "no column with the task's ID (task_id or id) or its question"),
        ("id,model,answer,output\nrefund,a,x,y\n", "more than one column that could be the answer: 'answer', 'output'"),
        ("id,model,answer\n", "has no answers in it"),
        ("id,model,answer\nx1,a,yes\nx2,a,no\n", "None of the 2 rows in answers.csv belongs to one of your tasks"),
        ("id,model,answer\nrefund,a,\n", "has no answer to any of your tasks"),
        ("id,model,answer\nrefund,a\x1b[31m,x\n", "can't be used as the name of a model"),
        ("  \n", "is empty"),
    ],
)
def test_csv_problems_say_where_and_what(work, text, expected) -> None:
    assert expected in _problem(work, text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"id": "refund", "model": "a", "answer": "x"}\n{"id": \n', "answers.jsonl, line 2: not valid JSON"),
        ('{"id": "refund", "model": "a", "answer": "x"}\n[1]\n', "answers.jsonl, line 2: must be a JSON object"),
        ('{"id": true, "model": "a", "answer": "x"}\n', "line 1: 'id' is missing or empty"),
        ('{"id": "refund", "model": 5, "answer": "x"}\n', "line 1: the model has no name"),
        ('\n{"id": "refund", "model": "a", "answer": "\\ud800"}\n', "line 2: the answer has a broken character"),
        pytest.param("[" * 200_000 + "\n", "line 1: not valid JSON", id="nested-too-deeply"),
        pytest.param(
            '{"id": ' + "9" * 5_000 + ', "model": "a", "answer": "x"}\n', "line 1: not valid JSON", id="number-too-long"
        ),
    ],
)
def test_jsonl_problems_say_where_and_what(work, text, expected) -> None:
    assert expected in _problem(work, text, "jsonl")


def test_several_problems_are_listed_together(work) -> None:
    message = _problem(work, "id,model,answer\n" + ",a,x\n" * 14)
    assert "line 2:" in message and "line 11:" in message and "line 12:" not in message
    assert message.endswith("... and 4 more")


def test_text_that_is_not_utf8_names_the_line(work) -> None:
    path = _write(work / "old.csv", "id,model,answer\nrefund,a,ok\nparcel,a,café\n", "latin-1")
    with pytest.raises(ResponseValidationError, match="old.csv, line 3: not UTF-8 text"):
        read_answers(path, "csv", DatasetLoader.load(work / "tasks"))


def test_size_limits(work, monkeypatch) -> None:
    monkeypatch.setattr(answer_import, "MAX_ANSWER_CHARS", 20)
    limit = csv.field_size_limit()
    assert "line 2: can't be read as CSV" in _problem(work, f"id,model,answer\nrefund,a,{'x' * 30}\n")
    assert csv.field_size_limit() == limit, "the limit of the csv module is put back"
    rows = _lines({"id": "refund", "model": "a", "answer": "x" * 30})
    assert "line 1: the answer is longer than 20 characters" in _problem(work, rows, "jsonl")
    monkeypatch.setattr(answer_import, "MAX_MODELS", 1)
    assert "names 2 different models" in _problem(work, "id,model,answer\nrefund,a,x\nrefund,b,x\n")
    monkeypatch.setattr(jsonread, "MAX_IMPORT_BYTES", 1000)
    assert "is larger than" in _problem(work, LONG + "x" * 1000)


def test_a_folder_and_a_missing_file_are_refused(work) -> None:
    dataset = DatasetLoader.load(work / "tasks")
    with pytest.raises(ResponseValidationError, match="is not a file"):
        read_answers(work / "tasks", "csv", dataset)
    with pytest.raises(FileNotFoundError):
        read_answers(work / "none.csv", "csv", dataset)


# -- a table with one column for each model -------------------------------------------------

TABLE = (
    "No.;Question;Answer A;Answer B;Comment\n"
    '1;"I was charged twice. What now?";"Your refund\nis due";No.;\n'
    "2;where is my  parcel?;On its way;Lost;checked\n"
    "3;Can I return shoes?;Yes;;\n"
)


def test_a_table_with_a_column_for_each_model(work) -> None:
    """What a spreadsheet of a product manager looks like: no IDs, and the answers side by side."""
    imported = _read(work, TABLE, answer_fields=["Answer A", "answer b"])
    assert _answers(imported) == {
        "Answer A": {"refund": "Your refund\nis due", "parcel": "On its way", "shoes": "Yes"},
        "Answer B": {"refund": "No.", "parcel": "Lost"},
    }
    assert imported.matched_by == "the text in the column 'Question'"
    assert len(imported.notes) == 1 and "'Answer B': 1 task(s) without an answer in the file: 'shoes'" in imported.notes[0]

    imported = _read(work, TABLE, answer_fields=["Answer B", "Answer A"], model_names=["small", "large"])
    assert {name: found["parcel"] for name, found in _answers(imported).items()} == {"small": "Lost", "large": "On its way"}
    assert imported.response_sets[0].inference_config["import"]["column"] == "Answer B"
    assert list(_answers(_read(work, TABLE, answer_fields=["Answer A"]))) == ["Answer A"]


def test_the_message_for_a_table_shows_how_to_name_the_columns(work) -> None:
    message = _problem(work, TABLE)
    assert message.endswith('If each model has a column of its own, name them all, for example --answer-field "Answer A" "Answer B"')
    # A name that a shell would act on isn't put into a command to copy.
    assert _problem(work, "question,answer $(x),b\nq,1,2\n").endswith('--answer-field "FIRST" "SECOND"')


def test_a_row_number_is_not_mistaken_for_an_id(work) -> None:
    rows = [("1", PROMPTS["shoes"]), ("2", PROMPTS["parcel"]), ("refund", "another text")]
    text = _lines(*({"id": i, "question": q, "x": "a", "y": "b"} for i, q in rows))
    imported = _read(work, text, "jsonl", answer_fields=["x", "y"])
    assert _answers(imported)["x"] == {"refund": "a", "parcel": "a", "shoes": "a"}
    assert imported.matched_by == "the column 'id', or the text in the column 'question'"
    assert "2 answer(s) have another prompt in the file than the task has: 'refund'" in imported.notes[0]
    # An ID column that was named is the only one that counts, and so is a question column.
    imported = _read(work, text, "jsonl", id_field="id", answer_fields=["x", "y"])
    assert _answers(imported)["x"] == {"refund": "a"}
    imported = _read(work, text, "jsonl", question_field="question", answer_fields=["x", "y"])
    assert _answers(imported)["x"] == {"parcel": "a", "shoes": "a"}


def test_problems_in_a_table_name_the_row_once(work) -> None:
    options = {"answer_fields": ["Answer A", "Answer B"]}
    message = _problem(work, TABLE + "4;Can I return shoes?;Yes;No;\n", **options)
    assert message.count("a second answer") == 1 and "answers.csv, line 6:" in message
    assert "line 6: 'Question' is missing or empty" in _problem(work, TABLE + "4;;Yes;No;\n", **options)
    assert "has no column 'Answer C'" in _problem(work, TABLE, answer_fields=["Answer A", "Answer C"])
    with pytest.raises(ConfigurationError, match="names a column twice"):
        _read(work, TABLE, answer_fields=["Answer A", "answer a"])
    imported = _read(work, TABLE + "4;Do you sell hats?;Yes;No;\n", **options)
    assert "1 row(s) belong to none of your tasks and were left out: 'Do you sell hats?'" in imported.notes


def test_an_id_with_other_capitals_is_left_out_with_a_hint(work) -> None:
    imported = _read(work, "id,model,answer\nRefund,a,x\nparcel,a,y\n")
    assert _answers(imported) == {"a": {"parcel": "y"}}
    assert "1 row(s) belong to none of your tasks and were left out: 'Refund' (did you mean 'refund'?)" in imported.notes


@pytest.mark.parametrize("start", [b"PK\x03\x04", b"\xd0\xcf\x11\xe0"], ids=["xlsx", "xls"])
def test_an_excel_file_is_named_as_one(work, start) -> None:
    path = work / "book.xlsx"
    path.write_bytes(start + bytes(range(256)))
    with pytest.raises(ResponseValidationError, match='book.xlsx is an Excel.*save it as CSV .in Excel: "CSV UTF-8"'):
        read_answers(path, "csv", DatasetLoader.load(work / "tasks"))


# -- Promptfoo -----------------------------------------------------------------------------


PROMPT_IDS = ("0123456789abcdef" * 4, "fedcba9876543210" * 4)


def test_a_prompt_named_by_its_template_can_be_chosen(work) -> None:
    """Without a label of its own, a prompt's label is the whole template, line breaks included."""
    rows = [
        _result(test, f"{number} {test}", prompt=label, promptId=PROMPT_IDS[number])
        for test in range(3)
        for number, label in enumerate(("Be kind.\n{{question}}", "{{question}}"))
    ]
    text = _export(*rows)
    message = _problem(work, text, "promptfoo")
    assert "'Be kind. {{question}}' (ID 0123456789ab), '{{question}}' (ID fedcba987654)" in message
    assert message.count("a second answer") == 1, "one set-up mistake, one message"
    for choice in ("Be kind. {{question}}", "Be kind.\n{{question}}", PROMPT_IDS[0], PROMPT_IDS[0][:12]):
        imported = _read(work, text, "promptfoo", prompt_label=choice)
        assert _answers(imported)["openai:chat:model-a"]["refund"] == "0 0"
    assert "has no results for the prompt '0123'" in _problem(work, text, "promptfoo", prompt_label="0123")


def _result(test: int, output, *, provider="openai:chat:model-a", label="", prompt="kind", question=None, **extra) -> dict:
    question = list(PROMPTS.values())[test] if question is None else question
    sent = json.dumps([{"role": "system", "content": "Be kind."}, {"role": "user", "content": question}])
    return {
        "testIdx": test, "promptIdx": 0, "success": False, "score": 0, "failureReason": 1,
        "error": "Expected output to contain ...",  # Promptfoo's own grading failed; that isn't our business
        "provider": {"id": provider, "label": label}, "prompt": {"raw": sent, "label": prompt},
        "vars": {"question": question}, "testCase": {"vars": {"question": question}}, "gradingResult": None,
        "latencyMs": 800,
        "response": {"output": output, "tokenUsage": {"prompt": 20, "completion": 5, "total": 25}}, **extra,
    }


def _export(*rows, version=3) -> str:
    results = {"version": version, "timestamp": "2026-12-23T00:00:00Z", "results": list(rows), "prompts": [], "stats": {}}
    return json.dumps({"evalId": "eval-1", "results": results, "config": {}}, indent=2)


@pytest.mark.parametrize("jsonl", [False, True])
def test_promptfoo_answers_are_matched_by_the_prompt(work, jsonl) -> None:
    rows = [_result(i, f"answer {i}") for i in range(3)] + [
        _result(i, f"other {i}", provider="ollama:chat:llama3.2:3b", label="llama") for i in range(3)
    ]
    imported = _read(work, _lines(*rows) if jsonl else _export(*rows), "promptfoo")
    assert _answers(imported) == {
        "openai:chat:model-a": {"refund": "answer 0", "parcel": "answer 1", "shoes": "answer 2"},
        "llama": {"refund": "other 0", "parcel": "other 1", "shoes": "other 2"},
    }
    assert imported.notes == []
    item = imported.response_sets[0].responses[0]
    assert item.latency_ms == 800
    assert item.token_usage == {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
    assert imported.response_sets[1].inference_config["import"]["provider_id"] == "ollama:chat:llama3.2:3b"


@pytest.mark.parametrize("jsonl", [False, True])
def test_a_file_shaped_like_a_real_export(work, jsonl) -> None:
    """Invented content in the shape that Promptfoo 0.128.0 writes, with a failed check and a failed request."""
    text = (Path(__file__).parent / "data/promptfoo/results.json").read_text(encoding="utf-8")
    if jsonl:
        text = _lines(*json.loads(text)["results"]["results"])
    imported = _read(work, text, "promptfoo")
    assert _answers(imported) == {
        "own tool": {"refund": "Please contact your bank.", "shoes": '{"returns": true, "days": 30}'},
        "example:shop-model": {
            "refund": "Sorry! We will return the second payment.",
            "parcel": "It left our warehouse on Monday.",
            "shoes": "Yes, within 30 days.",
        },
    }
    assert len(imported.notes) == 1 and "'own tool': 1 task(s) without an answer in the file: 'parcel'" in imported.notes[0]
    item = imported.response_sets[1].response_item_map["refund"]
    assert (item.latency_ms, item.token_usage["prompt_tokens"], item.token_usage["completion_tokens"]) == (640, 24, 9)


def test_repeated_promptfoo_tests_are_refused_with_the_reason(work) -> None:
    text = _export(_result(0, "x", repeatIndex=0), _result(1, "y", repeatIndex=1, question=PROMPTS["refund"]))
    assert "run Promptfoo without --repeat" in _problem(work, text, "promptfoo")


def test_a_jsonl_export_with_one_row(work) -> None:
    assert _answers(_read(work, _lines(_result(0, "x")), "promptfoo")) == {"openai:chat:model-a": {"refund": "x"}}


def test_promptfoo_ids_win_over_prompts(work) -> None:
    by_variable = _result(0, "x", question="something else", vars={"question": "something else", "task_id": "shoes"})
    by_metadata = _result(0, "y", testCase={"metadata": {"task_id": "parcel"}})
    by_description = _result(1, "z", testCase={"description": "refund"})
    imported = _read(work, _export(by_variable, by_metadata, by_description), "promptfoo")
    assert _answers(imported) == {"openai:chat:model-a": {"refund": "z", "parcel": "y", "shoes": "x"}}
    assert "3 answer(s) have another prompt" in imported.notes[0]


def test_promptfoo_id_field_is_the_only_place_looked_at(work) -> None:
    named = _result(0, "x", vars={"case": "parcel", "question": PROMPTS["refund"]})
    imported = _read(work, _export(named, _result(1, "y")), "promptfoo", id_field="case")
    assert _answers(imported) == {"openai:chat:model-a": {"parcel": "x"}}
    assert any("belong to none of your tasks" in note for note in imported.notes)


def test_a_prompt_that_two_tasks_share_is_not_guessed(work) -> None:
    write_task(work / "tasks", "parcel_2", PROMPTS["parcel"], checklist=POINTS)
    imported = _read(work, _export(_result(0, "x"), _result(1, "y")), "promptfoo")
    assert _answers(imported) == {"openai:chat:model-a": {"refund": "x"}}
    assert any("left out: test 1" in note for note in imported.notes)


def test_failed_and_cached_promptfoo_rows(work) -> None:
    failed = _result(0, None, failureReason=2, response={"error": "429 Too Many Requests"})
    cached = _result(1, "x")
    cached["response"]["cached"] = True
    imported = _read(work, _export(failed, cached, _result(2, "")), "promptfoo")
    assert _answers(imported) == {"openai:chat:model-a": {"parcel": "x", "shoes": ""}}
    assert "'refund'" in imported.notes[0]
    item = imported.response_sets[0].response_item_map["parcel"]
    assert item.latency_ms is None and item.token_usage is None


def test_one_of_several_promptfoo_prompts(work) -> None:
    text = _export(_result(0, "x"), _result(0, "y", prompt="strict"))
    message = _problem(work, text, "promptfoo")
    assert "Choose one with --prompt, by its label or its ID: 'kind', 'strict'" in message
    assert _answers(_read(work, text, "promptfoo", prompt_label="strict")) == {"openai:chat:model-a": {"refund": "y"}}
    assert "It has: 'kind', 'strict'" in _problem(work, text, "promptfoo", prompt_label="none")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (_export(_result(0, "x"), _result(0, "y")), "result 2: a second answer from 'openai:chat:model-a' to task 'refund'"),
        (_export(_result(0, "x"), version=2), "has version 2 of Promptfoo's output. OpenBench reads version 3"),
        (_export(), "has no results in it"),
        (_export(_result(0, "x", provider=None)), "result 1: the model has no name"),
        (_export(_result(0, "x", response={"output": "aGk=", "isBase64": True})), "result 1: the answer is a picture"),
        (_export(_result(0, "x", question="unknown")), "Put the task's ID in a variable called task_id"),
        ("[]", "isn't a Promptfoo output file"),
        ('{"results": {"version": 3}}', "isn't a Promptfoo output file"),
        ('{\n "results": [\n', "line 3: not valid JSON"),
        (_lines(_result(0, "x")) + "{\n", "line 2: not valid JSON"),
        ("id,model\n", "line 1: not valid JSON"),
    ],
)
def test_promptfoo_problems(work, text, expected) -> None:
    assert expected in _problem(work, text, "promptfoo")


@pytest.mark.parametrize("junk", [None, 5, "text", [], {}])
@pytest.mark.parametrize("name", ["response", "prompt", "vars", "testCase", "latencyMs", "testIdx", "metadata", "description"])
def test_promptfoo_fields_of_another_type_never_crash(work, name, junk) -> None:
    row = _result(0, "x")
    row[name] = junk
    imported = _read(work, _export(row, _result(1, "y")), "promptfoo")
    assert imported.response_sets[0].response_map["parcel"] == "y"


def test_options_that_do_not_fit_the_format(work) -> None:
    for fmt, options in (
        ("xml", {}), ("promptfoo", {"answer_fields": ["x"]}), ("csv", {"prompt_label": "x"}),
        ("csv", {"model_field": "m", "model_names": ["n"]}), ("csv", {"model_names": [" "]}),
        ("promptfoo", {"question_field": "x"}), ("csv", {"model_field": "m", "answer_fields": ["a", "b"]}),
        ("csv", {"model_names": ["one"], "answer_fields": ["a", "b"]}),
        ("csv", {"model_names": ["one", "two"]}), ("csv", {"model_names": ["one", "one "], "answer_fields": ["a", "b"]}),
    ):
        with pytest.raises(ConfigurationError):
            _read(work, LONG, fmt, **options)


# -- the command ---------------------------------------------------------------------------


def _command(work: Path, *options: str, file: str = "answers.csv", fmt: str = "csv") -> int:
    return main(["import-answers", str(work / file), "--format", fmt, "--tasks", str(work / "tasks"), *options])


def test_answers_can_be_stored_without_a_judge_and_marked_by_people(work, capsys) -> None:
    _write(work / "answers.csv", LONG + "refund,b,x\n")
    assert _command(work) == 0
    first, second = sorted(_runs(work), key=lambda run: run.model_name)
    assert (first.model_name, first.status, second.status) == ("a", "completed", "partial")
    assert first.execution_origin == "manually_imported"
    assert (first.model_provider, first.model_version) == ("unspecified", "unspecified")
    assert first.aggregate_scores == {} and not first.is_mock_provider
    source = first.generation_configuration["import"]
    assert (source["method"], source["format"], source["file"], len(source["sha256"])) == ("file", "csv", "answers.csv", 64)
    manager = ExperimentManager(work / "experiments")
    assert manager.verify_run(first.run_id).valid
    # Nothing was measured, so nothing is shown as 0.
    rows = manager.load_performance(first.run_id)["per_request_telemetry"]
    assert all(row.get("latency_ms") is None and row.get("total_tokens") is None for row in rows)

    out = capsys.readouterr().out
    assert "Next, let people mark the answers:" in out
    assert main(["review", "create", "--runs", first.run_id, "--output", "review", "--sample", "3"]) == 0
    assert "Drew 3 of 3 tasks" in capsys.readouterr().out


def _printed_commands(out: str) -> list[list[str]]:
    return [shlex.split(line)[1:] for line in out.splitlines() if line.startswith("  openbench ")]


def test_a_table_goes_all_the_way_to_the_printed_commands(work, judge, capsys) -> None:
    _write(work / "answers.csv", TABLE)
    options = ["--answer-field", "Answer A", "Answer B", "--model-name", "large", "small", "--experiments-dir", "my runs"]
    assert _command(work, *options, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "Read from answers.csv. Rows were matched to your tasks by the text in the column 'Question'." in out
    assert "  small, from the column 'Answer B'\n    answers to 2 of 3 tasks, none to shoes\n" in out
    assert "the first, to parcel: 'On its way'" in out
    assert not (work / "my runs").exists()

    assert _command(work, *options) == 0
    out = capsys.readouterr().out
    assert out.index("Read from answers.csv") < out.index("Stored large as run_"), "shown before anything is stored"
    (review,) = _printed_commands(out)
    assert main(review) == 0
    capsys.readouterr()

    assert _command(work, *options, "--judge-model", "import_judge=judge-x") == 0
    verdict, review = _printed_commands(capsys.readouterr().out)
    assert (verdict[0], review[:2]) == ("verdict", ["review", "create"])
    assert main(verdict) == 0


@pytest.mark.parametrize(("windows", "shown"), [(True, '"my runs"'), (False, "'my runs'")], ids=["windows", "others"])
def test_a_folder_with_a_space_is_quoted_for_this_computer(work, capsys, monkeypatch, windows, shown) -> None:
    monkeypatch.setattr("openbench.shell.command_line", lambda words: command_line(words, windows=windows))
    _write(work / "answers.csv", LONG)
    assert _command(work, "--experiments-dir", "my runs") == 0
    assert f" --output review/ --experiments-dir {shown}\n" in capsys.readouterr().out


def test_what_is_shown_from_the_file_cannot_act_on_the_terminal(work, capsys) -> None:
    _write(work / "answers.csv", "id,model,answer\nrefund,a,\x1b[31mred " + "x" * 200 + "\nparcel,\u0430,y\n")
    assert _command(work, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "'\\x1b[31mred xxx" in out and "..." in out


def test_a_judge_is_checked_on_answers_that_openbench_did_not_make(work, judge, capsys) -> None:
    """The point of the command: import, judge, let people mark, compare the two, and get a verdict."""
    lines = ["id,model,answer"]
    for number in range(12):
        write_task(work / "tasks", f"t{number:02d}", f"Question {number}", checklist=POINTS)
        lines += [f"t{number:02d},good,Your refund is on its way", f"t{number:02d},bad,{'refund' if number < 2 else 'No.'}"]
    _write(work / "answers.csv", "\n".join(lines) + "\n")
    assert _command(work, "--judge-model", "import_judge=judge-x") == 0
    assert len(judge.prompts) == 24, "one call for each answer, and none for a task without one"
    out = capsys.readouterr().out
    runs = {run.model_name: run for run in _runs(work)}
    assert "openbench review create --runs" in out and "openbench verdict --runs" in out
    scores = {name: run.aggregate_scores["checklist_solved"] for name, run in runs.items()}
    assert scores == {"good": 0.8, "bad": 0.133333}

    ids = [runs["good"].run_id, runs["bad"].run_id]
    assert main(["review", "create", "--runs", *ids, "--output", "review", "--reviewers", "ana", "--sample", "12"]) == 0
    tasks = [json.loads(line) for line in (work / "review/tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    marks = [
        {"schema_version": "0.6.0", "task_id": task["task_id"], "reviewer_id": "ana",
         "points": {"p1": "yes" if "refund is" in task["answer"] else "no", "p2": "no"}}
        for task in tasks
    ]
    _write(work / "review/marks-ana.jsonl", _lines(*marks))
    assert main(["review", "report", "review"]) == 0
    report = json.loads((work / "review/report.json").read_text(encoding="utf-8"))
    assert report["judge_check"]["points"] == 48
    corrected = {model["arm_id"]: model for model in report["corrected_rates"]["models"]}
    # The judge said "refund" was enough. The person didn't, so the second model loses both tasks.
    assert corrected[ids[0]]["corrected_rate"] == 1.0
    assert corrected[ids[1]]["judge_rate"] == pytest.approx(2 / 12)
    assert corrected[ids[1]]["corrected_rate"] == pytest.approx(0.0)
    assert main(["verdict", "--runs", *ids, "--gap", "0.1", "--format", "json", "--output", "verdict.json"]) == 0
    verdict = json.loads((work / "verdict.json").read_text(encoding="utf-8"))
    assert (verdict["outcome"], verdict["tasks_compared"], verdict["recommended"]) == ("better", 12, ids[0])


def test_a_task_that_one_model_did_not_answer_is_left_out_of_the_verdict(work, judge) -> None:
    _write(work / "answers.csv", "id,model,answer\nrefund,a,refund\nparcel,a,refund\nshoes,a,refund\nrefund,b,x\nparcel,b,x\n")
    assert _command(work, "--judge-model", "import_judge=judge-x") == 0
    ids = [run.run_id for run in _runs(work)]
    assert main(["verdict", "--runs", *ids, "--gap", "0.1", "--format", "json", "--output", "v.json"]) == 0
    assert json.loads((work / "v.json").read_text(encoding="utf-8"))["tasks_compared"] == 2


def test_dry_run_and_max_cost_come_before_the_first_call(work, judge, capsys) -> None:
    _write(work / "answers.csv", LONG)
    judge_options = ["--judge-model", "import_judge=judge-x"]
    assert _command(work, *judge_options, "--dry-run") == 0
    shown = capsys.readouterr()
    assert "Judge calls (checklist_solved): 3 with import_judge/judge-x" in shown.err
    assert "The cost isn't known, because no prices were given (--pricing-file)" in shown.err
    assert "answers to 3 of 3 tasks" in shown.out and "nothing was stored" in shown.out

    assert _command(work, *judge_options, "--max-cost", "1") == 2
    assert "needs the judge's prices" in capsys.readouterr().err
    prices = {"judge-x": {"prompt_cost_per_1k_tokens": 0.0, "completion_cost_per_1k_tokens": 1.0}}
    _write(work / "prices.json", json.dumps(prices))
    # 3 calls of at most 4,096 tokens, at 1 per 1,000 tokens.
    priced = [*judge_options, "--pricing-file", "prices.json", "--max-cost"]
    assert _command(work, *priced, "12.28") == 2
    assert "could cost 12.288 USD, more than --max-cost" in capsys.readouterr().err
    assert judge.prompts == [] and not (work / "experiments").exists()
    assert _command(work, *priced, "12.29") == 0
    assert len(judge.prompts) == 3


def test_the_judges_address_is_shown_before_it_gets_anything(work, capsys) -> None:
    _write(work / "answers.csv", LONG)
    options = ["--judge-model", "judge-x", "--judge-endpoint", "https://judge.example.com/v1", "--dry-run"]
    assert _command(work, *options) == 0
    assert "3 with openai_compatible/judge-x, at https://judge.example.com/v1." in capsys.readouterr().err


def test_a_judge_that_fails_leaves_nothing_behind(work, judge, monkeypatch, capsys) -> None:
    monkeypatch.setattr(judge, "broken", True)
    _write(work / "answers.csv", LONG)
    assert _command(work, "--judge-model", "import_judge=judge-x") == 1
    assert "judge failed on all 3 call(s)" in capsys.readouterr().err
    assert _runs(work) == []


@pytest.mark.parametrize("reply, helps", [
    pytest.param(RuntimeError("the judge is slow"), True, id="failed-request"),
    pytest.param("1 | YES | words that are nowhere\n2 | NO |", False, id="quote-not-found"),
])
def test_missing_marks_are_counted_and_the_way_to_get_them_is_named(work, judge, monkeypatch, capsys, reply, helps) -> None:
    usual = judge.generate_one

    def generate_one(self, record) -> ResponseItem:
        if "Where is my parcel" not in record.prompt:
            return usual(self, record)
        if isinstance(reply, Exception):
            raise reply
        return ResponseItem(record.id, reply)

    monkeypatch.setattr(judge, "generate_one", generate_one)
    _write(work / "answers.csv", LONG.replace("yes", "refund") + "refund,b,refund\nshoes,b,refund\n")
    folder = ["--experiments-dir", "my runs"]
    assert _command(work, "--judge-model", "import_judge=judge-x", *folder) == 1
    captured = capsys.readouterr()
    a, b = (run.run_id for run in sorted(ExperimentManager("my runs").list_runs(), key=lambda run: run.model_name))
    # The score of 0 for the answer to a task that model b wasn't given stays, as before.
    assert f"Stored a as {a}: checklist_solved 1.000 (2 of 3 marked), checklist 1.000 (2 of 3 marked)" in captured.out
    assert f"Stored b as {b}: checklist_solved 0.667, checklist 0.667\n" in captured.out
    assert captured.err.count("answered but not scored") == 1
    why = ". First error: the judge is slow" if helps else ": the judge gave no clear result."
    assert f"  1 answered but not scored{why}" in captured.err
    again = command_line(["openbench", "runs", "resume", a, "--missing-marks", *folder])
    assert (again in captured.err) == helps
    another = "To let another judge mark all answers, use the same command with another --judge-model."
    people = command_line(["openbench", "review", "create", "--runs", a, b, "--output", "review", *folder])
    assert (another in captured.err and people in captured.err) != helps
    assert "openbench verdict --runs" in captured.out
    if helps:
        monkeypatch.setattr(judge, "generate_one", usual)
        assert main(shlex.split(again)[1:]) == 0


def test_no_mark_at_all_isnt_shown_as_a_score_of_zero(work, judge, monkeypatch, capsys) -> None:
    """The judge decides one point of each answer, so ``checklist`` has a result nowhere."""
    monkeypatch.setattr(judge, "generate_one", lambda self, record: ResponseItem(record.id, "1 | YES | nowhere\n2 | NO |"))
    _write(work / "answers.csv", LONG)
    assert _command(work, "--judge-model", "import_judge=judge-x") == 1
    captured = capsys.readouterr()
    assert ": checklist_solved no marks, checklist no marks" in captured.out and "0.000" not in captured.out
    assert "3 answered but not scored: the judge gave no clear result." in captured.err


def test_a_model_that_is_also_the_judge_is_pointed_out(work, judge, capsys) -> None:
    _write(work / "export.json", _export(_result(0, "x", provider="openai:chat:Judge-X", label="mine")))
    options = ["--judge-model", "import_judge=judge-x", "--dry-run"]
    assert _command(work, *options, file="export.json", fmt="promptfoo") == 0
    assert "'mine' is also the judge (judge-x)" in capsys.readouterr().err


def test_the_scores_say_how_they_count_a_missing_answer(work, capsys) -> None:
    write_task(work / "sums", "one", "1 + 1?", answer="2")
    write_task(work / "sums", "two", "2 + 2?", answer="4")
    _write(work / "answers.csv", "id,model,answer\none,a,2\none,b,2\ntwo,b,4\n")
    assert main(["import-answers", "answers.csv", "--format", "csv", "--tasks", "sums"]) == 0
    out = capsys.readouterr().out
    assert "exact_match 0.500" in out
    assert out.count("These scores count a missing answer as 0. A verdict leaves that task out for every model.\n") == 1
    (compare,) = _printed_commands(out)
    assert main([*compare, "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["tasks_compared"] == 1


def test_tasks_with_an_answer_use_the_usual_metrics(work, capsys) -> None:
    write_task(work / "sums", "one", "1 + 1?", answer="2")
    write_task(work / "sums", "two", "2 + 2?", answer="4")
    _write(work / "answers.csv", "id,model,answer\none,a,2\ntwo,a,5\n")
    command = ["import-answers", "answers.csv", "--format", "csv", "--tasks", "sums"]
    assert main(command) == 0
    assert _runs(work)[0].aggregate_scores["exact_match"] == 0.5
    out = capsys.readouterr().out
    assert "count a missing answer as 0" not in out  # none is missing
    (show,) = _printed_commands(out)
    assert show[:2] == ["runs", "show"] and main(show) == 0
    _write(work / "two.csv", "id,model,answer\none,a,2\ntwo,a,5\none,b,2\ntwo,b,4\n")
    for extra, metric in ((), "accuracy"), (("--metrics", "keyword_coverage"), "keyword_coverage"):
        capsys.readouterr()
        assert main(["import-answers", "two.csv", "--format", "csv", "--tasks", "sums", *extra]) == 0
        (compare,) = _printed_commands(capsys.readouterr().out)
        assert compare[-2:] == ["--metric", metric] or metric in compare
        assert main(compare) == 0, "the printed command works as it is"
    assert main([*command, "--judge-model", "import_judge=j"]) == 2
    assert "not every task has a checklist" in capsys.readouterr().err
    assert main([*command, "--max-cost", "1"]) == 2
    assert "none is used here" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (["--metrics", "checklist"], "needs a judge model"),
        (["--metrics", "exact_match"], "needs a sample answer"),
        (["--pass-mark", "0.5"], "need a metric that uses a judge model"),
        (["--max-cost", "nan"], "--max-cost must be a number"),
    ],
)
def test_choices_that_cannot_work_store_nothing(work, options, expected, capsys) -> None:
    _write(work / "answers.csv", LONG)
    assert _command(work, *options) != 0
    assert expected in capsys.readouterr().err
    assert not (work / "experiments").exists()


def test_a_problem_in_the_file_reaches_the_command_line(work, capsys) -> None:
    _write(work / "answers.csv", LONG + "parcel,a,twice\n")
    assert _command(work) == 1
    assert "answers.csv, line 5: a second answer" in capsys.readouterr().err
    assert not (work / "experiments").exists()
