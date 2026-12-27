"""The checklist points of each task on a run's page in the dashboard (fake judge only)."""

from __future__ import annotations

import html
import json
import re
from string import Formatter

import pytest

from openbench.commands._run_item import item_text
from openbench.dashboard_messages import MESSAGES
from openbench.points import NOT_MARKED
from openbench.serve import Dashboard
from test_show_points import (
    ANSWERS,
    BROKEN,
    EMPTY,
    FEW,
    MADE_UP,
    MARKS,
    OPEN,
    SOLVED,
    _evaluated,
    _marks,
)

REASONS = [*NOT_MARKED, "something new"]


def _page(tmp_path, run_id: str, **query: str) -> str:
    page = Dashboard(tmp_path / "exp").run(run_id, **query)
    assert page is not None
    return page


def _blocks(page: str) -> dict[str, str]:
    """The points row under each task, by the task's ID."""
    found = re.findall(r'<tr><td>([^<]*)</td>(?:(?!<tr).)*</tr><tr class="points">(.*?)</tr>', page, re.DOTALL)
    assert len(found) == page.count('<tr class="points">')
    return dict(found)


def _text(markup: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", markup)).split())


def _squeezed(text: str) -> str:
    """Without spaces, because the terminal and the page set the same words apart differently."""
    return re.sub(r"\s", "", text)


@pytest.mark.parametrize("task", ["ok", "few", "bad", "open", "empty", "two", "reasons"])
def test_the_page_says_what_the_terminal_says(tmp_path, task) -> None:
    must = [{"id": f"m{n}", "text": f"Rule {n}", "must_pass": True, "marks": n} for n in range(3)]
    many = [{"id": f"r{n}", "text": f"Point {n}", "avoid": n == 1} for n in range(len(REASONS))]
    marks = {
        **MARKS,
        "empty": EMPTY,
        "two": _marks({"m0": False, "m1": False, "m2": True}, {"m2": "yes, really"}, points=must),
        "reasons": _marks(
            {row["id"]: None for row in many}, {row["id"]: "a b" for row in many},
            {row["id"]: reason for row, reason in zip(many, REASONS, strict=True)}, points=many,
        ),
    }
    run_id, result = _evaluated(tmp_path, {**ANSWERS, "empty": "", "two": "yes, really", "reasons": "a b"}, marks)
    item = next(item for item in result.individual_results if item.id == task)
    terminal = item_text(run_id, result, item).split("\nPoints (")[1]
    title, *lines = ("Points (" + terminal).splitlines()
    shown = _squeezed(_text(_blocks(_page(tmp_path, run_id))[task]))
    names = title.rstrip(":").replace("checklist_solved", "Checklist solved").replace("checklist,", "Checklist,")
    assert _squeezed(names) in shown
    for line in filter(None, map(_squeezed, lines)):
        assert line in shown


def test_a_point_without_a_decision_says_why_and_never_shows_a_made_up_quote(tmp_path) -> None:
    run_id, _ = _evaluated(tmp_path, ANSWERS, MARKS)
    page = _page(tmp_path, run_id)
    block = _text(_blocks(page)["open"])
    assert "not marked ? of 3 Says the extra payment will be returned" in block
    assert "Not marked: the judge's quote isn't in the answer" in block
    assert MADE_UP not in html.unescape(page)
    assert "No result: the points that couldn't be marked would decide it" in block


def test_a_run_without_a_checklist_looks_as_before(tmp_path) -> None:
    run_id, _ = _evaluated(tmp_path, ANSWERS)
    page = _page(tmp_path, run_id)
    body = page.split("</style>")[1]
    assert "points" not in body and "verdict" not in body
    assert body.split('class="items"')[1].count("<tr>") == 1 + len(ANSWERS)


def test_text_from_a_judge_or_a_task_is_only_text(tmp_path) -> None:
    attack = '"><script>alert(1)</script><img src=x onerror=alert(1)><a href="javascript:alert(1)">{marks} {0} %s & </bdi>'
    points = [
        {"id": "a", "text": f"kept {attack}"},
        {"id": "b", "text": f"never {attack}", "avoid": True, "must_pass": True},
        {"id": "c", "text": f"open {attack}"},
        {"id": "d", "text": f"odd {attack}"},
    ]
    marks = _marks(
        {"a": True, "b": True, "c": None, "d": None}, {"a": f"quote {attack}", "b": attack, "c": f"short {attack}"},
        {"c": "quote_too_short", "d": attack}, points=points,
    )
    run_id, _ = _evaluated(tmp_path, {"t1": "yes"}, {"t1": marks}, judge=f"judge {attack}")
    for lang in MESSAGES:
        page = _page(tmp_path, run_id, lang=lang)
        (block,) = _blocks(page).values()
        assert set(re.findall(r"</?([a-z]+)", block)) == {
            "td", "details", "summary", "svg", "path", "span", "small", "ul", "li", "div", "bdi",
        }
        # Outside its own markup the block has no attribute that a browser would load or run.
        assert not re.search(r"<[^>]*\s(on\w+|src|href|style)\s*=", block)
        assert "<script" not in page and "<img" not in page and "javascript:alert(1)\"" not in page
        shown = _text(block)
        for piece in ("kept ", "never ", "open ", "odd ", "quote ", "short ", "judge "):
            assert " ".join(f"{piece}{attack}".split()) in shown


def test_damaged_marks_do_not_take_the_page_away(tmp_path) -> None:
    run_id, _ = _evaluated(tmp_path, ANSWERS, MARKS)
    path = tmp_path / "exp" / run_id / "evaluation.json"
    evaluation = json.loads(path.read_text(encoding="utf-8"))
    for item in evaluation["individual_results"]:
        for name in ("checklist", "checklist_solved"):
            details = item["metrics"].get(name, {}).get("details")
            if item["id"] == "ok":
                del details["pass_mark"]
            elif item["id"] == "few":
                del details["points"][0]["marks"]
            elif item["id"] == "bad":
                details["points"] = "gone"
    path.write_text(json.dumps(evaluation), encoding="utf-8")
    page = _page(tmp_path, run_id)
    assert list(_blocks(page)) == ["open"]
    assert all(f"<td>{task}</td>" in page for task in ANSWERS)


def test_points_follow_the_search_and_the_filter(tmp_path) -> None:
    run_id, _ = _evaluated(tmp_path, ANSWERS, {"few": FEW, "ok": SOLVED})
    assert list(_blocks(_page(tmp_path, run_id))) == ["few", "ok"]
    assert list(_blocks(_page(tmp_path, run_id, q="Question ok"))) == ["ok"]
    assert _blocks(_page(tmp_path, run_id, q="Question bad")) == {}
    assert "(1)</h2>" in _page(tmp_path, run_id, q="Question ok")  # a points row isn't a task


def test_marks_that_differ_between_metrics_are_shown_apart(tmp_path) -> None:
    run_id, _ = _evaluated(tmp_path, {"t1": "yes"}, {"t1": SOLVED})
    path = tmp_path / "exp" / run_id / "evaluation.json"
    evaluation = json.loads(path.read_text(encoding="utf-8"))
    evaluation["individual_results"][0]["metrics"]["checklist"]["details"] = BROKEN
    path.write_text(json.dumps(evaluation), encoding="utf-8")
    block = _squeezed(_text(_blocks(_page(tmp_path, run_id))["t1"]))
    for line in (
        "Solved: 6 of 6 marks, 5 needed. Points (Checklist solved, marked by judge-x)",
        "Not solved: 1 must-pass point broken (6 of 6 marks, 5 needed). Points (Checklist, marked by judge-x)",
    ):
        assert _squeezed(line) in block


def test_every_language_has_the_labels_with_the_same_placeholders(tmp_path) -> None:
    def places(text: str) -> set[str]:
        return {name for _, name, _, _ in Formatter().parse(text) if name}

    keys = [key for key in MESSAGES["en"] if key.startswith(("point_", "points_"))]
    assert {f"point_{reason}" for reason in NOT_MARKED} <= set(keys)
    for key in keys:
        assert places(MESSAGES["zh"][key]) == places(MESSAGES["en"][key]), key

    run_id, _ = _evaluated(tmp_path, {"open": "ok"}, {"open": OPEN})
    block = _text(_blocks(_page(tmp_path, run_id, lang="zh"))["open"])
    assert "没有结果" in block and "未评分：回答中找不到评审引用的内容" in block
    assert not re.search(r"\b(marked|marks|needed|kept|missed|answer)\b", block)


def _with_answer(tmp_path, rid: str, answer: str) -> str:
    """The run's page in English, with the text of its first answer replaced by ``answer``."""
    path = tmp_path / "exp" / rid / "evaluation.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["individual_results"][0]["model_response"] = answer
    path.write_text(json.dumps(data), encoding="utf-8")
    return _page(tmp_path, rid)


def test_an_opened_long_answer_reads_as_it_was_written(tmp_path) -> None:
    rid, _ = _evaluated(tmp_path, ANSWERS, MARKS)
    words = " ".join(f"word{i}" for i in range(200))
    page = _with_answer(tmp_path, rid, words)
    first, rest = re.search(
        r'<summary>(word0 [^<]*)<span class="more"> …</span></summary>([^<]*)</details>', page
    ).groups()
    assert f"{first} {rest}" == words and 520 < len(first) <= 600
    assert "[open] > summary .more { display: none; }" in page
    unbroken = _with_answer(tmp_path, rid, "<" * 900)
    assert f'<summary>{"&lt;" * 600}<span class="more"> …</span></summary>{"&lt;" * 300}</details>' in unbroken


@pytest.mark.parametrize(
    ("lang", "words"),
    [
        ("en", ("completed", "no", "unavailable")),
        ("zh", ("已完成", "否", "不可用")),
        ("pt-BR", ("concluída", "não", "indisponível")),
    ],
)
def test_the_details_of_a_run_are_in_the_language_of_the_page(
    tmp_path, lang: str, words: tuple[str, ...]
) -> None:
    rid, _ = _evaluated(tmp_path, ANSWERS, MARKS)
    exp = tmp_path / "exp"
    (exp / rid / "performance.json").unlink(missing_ok=True)
    page = Dashboard(exp).run(rid, lang=lang)
    status, mock, missing = words
    assert f"<td>{status}</td>" in page and f"<td>{missing}</td>" in page
    assert f"<td>{mock}</td>" in page or f"<td>{MESSAGES[lang]['yes']}</td>" in page
    if lang != "en":
        assert "<td>completed</td>" not in page and "unavailable" not in page
    assert f">{status}</a>" in Dashboard(exp).index(lang=lang)  # the status filter
