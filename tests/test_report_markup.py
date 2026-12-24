"""Names, tasks and notes in a Markdown report are text: no link, no picture, no HTML."""

import html.parser
import json
import re

import pytest

from openbench.cli import main
from openbench.reporting import escape_markdown_cell, markdown_code
from openbench.review import _md

NASTY = "x<b onclick=y>![p](https://e.example/p.png)[l](https://e.example)<https://e.example/a>`|c`<!-- -->"


_CODE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.DOTALL)
_MARKUP = re.compile(r"(?<!\\)\]\((?!https://lakshaychhaba0001-sys\.github\.io/)|(?<!\\)<[A-Za-z/!?]")


def _foreign(text):
    """What a viewer would turn into a link, a picture or HTML. OpenBench's own links don't count."""
    return _MARKUP.findall("\n".join(_CODE.sub("", line) for line in text.split("\n")))


class _Page(html.parser.HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.foreign = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        if tag in ("img", "b") or "e.example" in str(attrs):
            self.foreign.append(tag)

    def handle_comment(self, data):
        self.foreign.append("comment")


def test_the_check_itself_finds_markup():
    assert len(_foreign(NASTY)) >= 4


@pytest.mark.parametrize("write", [escape_markdown_cell, markdown_code, _md])
def test_a_value_in_a_table_is_only_text(write):
    assert _foreign(f"| a | b |\n|---|---|\n| {write(NASTY)} | 2 |") == []
    assert "\n" not in write("a\r\nb\nc")


@pytest.mark.parametrize("write", [escape_markdown_cell, markdown_code, _md])
def test_a_markdown_reader_agrees(write):
    markdown = pytest.importorskip("markdown")
    page = markdown.markdown(f"| a | b |\n|---|---|\n| {write(NASTY)} | 2 |", extensions=["tables"])
    assert "<table>" in page and _Page(page).foreign == []
    assert len(_Page(markdown.markdown(NASTY)).foreign) >= 4


def test_ordinary_values_look_as_before():
    for value in ("gpt_4o-mini", "a * b", "x < 5 and y > 3", "[a]", "f(x)", "C:\\runs", None, 3):
        text = "" if value is None else str(value)
        assert escape_markdown_cell(value) == text
        assert markdown_code(value) == f"`{text}`"
    assert escape_markdown_cell("a|b") == r"a\|b" and markdown_code("a|b") == r"`a\|b`"
    assert markdown_code("a|b", in_table=False) == "`a|b`"
    assert markdown_code("a`b``c") == "``` a`b``c ```"


@pytest.fixture
def runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    record = {"id": NASTY, "category": NASTY, "prompt": NASTY, "expected_answer": NASTY, "metadata": {"difficulty": "easy"}}
    lines = [record, {**record, "id": "two"}]
    (tmp_path / "d.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    ids = []
    for name in ("one", "two"):
        assert main(["run", "--dataset", "d.jsonl", "--provider", "mock", "--model", name + NASTY]) == 0
        ids.append(re.search(r"run_[0-9a-f]+", capsys.readouterr().out)[0])
    return ids


@pytest.mark.parametrize("command", ["analyze", "rank", "verdict", "compare", "list", "export", "card", "stats"])
def test_every_markdown_report_shows_names_as_text(runs, capsys, command):
    words = {
        "analyze": ["analyze", "--runs", *runs, "--format", "markdown"],
        "rank": ["rank", "--runs", *runs, "--metric", "accuracy", "--format", "markdown"],
        "verdict": ["verdict", "--runs", *runs, "--metric", "accuracy", "--gap", "0.1"],
        "compare": ["runs", "compare", *runs, "--format", "markdown"],
        "list": ["runs", "list", "--format", "markdown"],
        "export": ["export", "--input", f"experiments/{runs[0]}/evaluation.json", "--format", "markdown", "--output", "e.md"],
        "card": ["dataset-card", "d.jsonl", "--format", "markdown"],
        "stats": ["dataset-stats", "d.jsonl", "--format", "markdown"],
    }[command]
    assert main(words) == 0
    text = capsys.readouterr().out
    if command == "export":
        with open("e.md", encoding="utf-8") as report:
            text = report.read()
    assert command == "rank" or "e.example" in text  # a ranking names runs by their ID
    assert _foreign(text) == []
