"""Find the answers in one long text that has a line such as "Task 3" before each of them (v0.6.0).

Someone who gives a chat all tasks at once gets one text back. :func:`split_at_tasks` cuts it at these lines, and
:func:`tasks_by_number` says which task a number means. Neither picks one of two readings: the caller
gets an error or a note, and shows what was matched to what.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass

#: Marks of a Markdown heading, a quote or bold text around such a line.
_MARKS = " \t#*_>"
_NUMBER = re.compile(r"task\s+([0-9]{1,6})[*_]*(?:\s*[:.)\u2013\u2014-](?=[\s*_]|$))?", re.IGNORECASE)
#: The number or bullet of a list, before a line that then isn't read as a task line.
_LIST_MARK = re.compile(r"(?:[-+\u2022]|[0-9]{1,4}[.)])\s")


@dataclass(frozen=True)
class TaskPart:
    """One answer in the text, and the line before it."""

    line: int
    #: The number or the task's ID, as it stands in the line.
    name: str
    text: str

    @property
    def number(self) -> int | None:
        return int(self.name) if self.name.isdecimal() else None


@dataclass(frozen=True)
class SplitText:
    parts: list[TaskPart]
    #: What stands before the first task line. It belongs to no task.
    before: str
    #: Lines that look like a task line but were read as a part of an answer: their number and text.
    passed_over: list[tuple[int, str]]


def split_at_tasks(text: str, task_ids: Collection[str] = ()) -> SplitText:
    """Cut ``text`` at its task lines: "Task 3", "## Task 3" or "**Task 3:**", or with a task's ID in place of 3.

    If no line has only that, a line that goes on after the number counts too, such as "Task 3: Returns". The
    rest of it then stays with the answer, because it can be the answer.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    alone: list[tuple[int, str, str]] = []  # place, name, rest of the line
    longer: list[tuple[int, str, str]] = []
    unused: list[int] = []
    for place, line in enumerate(lines):
        plain = line.strip(_MARKS)
        if plain[:4].lower() != "task":
            if (mark := _LIST_MARK.match(plain)) and _names_a_number(plain[mark.end():].lstrip(_MARKS)):
                unused.append(place)
            continue
        number = _NUMBER.match(plain)
        # Plain string methods: a pattern for this takes minutes on one long line of stars.
        name = plain[4:].strip(_MARKS).removesuffix(":").rstrip(_MARKS) if plain[4:5].isspace() else ""
        if number is not None and not plain[number.end():].strip(_MARKS):
            alone.append((place, number[1], ""))
        elif name in task_ids:
            alone.append((place, name, ""))
        elif number is not None and (not number[0][-1].isdecimal() or line.lstrip().startswith("#")):
            longer.append((place, number[1], plain[number.end():].strip(_MARKS)))
        elif _names_a_number(plain) or (name and len(name.split(maxsplit=1)) == 1):
            unused.append(place)
    found = alone or longer
    passed_over = sorted([*unused, *(place for place, _, _ in longer if alone)])
    odd = [(place + 1, lines[place].strip()) for place in passed_over]
    if not found:
        return SplitText([], "", odd)
    ends = [place for place, _, _ in found[1:]] + [len(lines)]
    parts = [
        TaskPart(place + 1, name, "\n".join([rest, *lines[place + 1 : end]]).strip())
        for (place, name, rest), end in zip(found, ends, strict=True)
    ]
    before = "\n".join(lines[: found[0][0]]).strip()
    return SplitText(parts, before, odd)


def _names_a_number(line: str) -> bool:
    """Whether a line starts like "Task 3", "Task #3" or "Task3", whatever comes after it."""
    return line[:4].lower() == "task" and line[4:].lstrip(_MARKS)[:1].isdecimal()


def tasks_by_number(numbers: Collection[int], task_ids: Sequence[str]) -> list[tuple[str, dict[int, str]]]:
    """How these numbers can be read, each reading in words and with the task of each number.

    A number is the one in a task's ID (``support_003``), or the task's place in the list. Only a reading that has a
    task for every number is returned, and only one if both mean the same tasks. An ID that is the number itself
    always wins: then no other reading of that number is returned.
    """
    exact = {int(task_id): task_id for task_id in task_ids if task_id.isdecimal()}
    if numbers and all(number in exact for number in numbers):
        return [("the task's ID", {number: exact[number] for number in numbers})]
    digits = [re.findall("[0-9]+", task_id) for task_id in task_ids]
    in_ids: dict[int, str] = {}
    if all(len(found) == 1 for found in digits):
        in_ids = {int(found[0]): task_id for found, task_id in zip(digits, task_ids, strict=True)}
    if len(in_ids) < len(task_ids):  # an ID without a number, with several, or two with the same
        in_ids = {}
    readings = [("the number in the task's ID", in_ids), ("the task's place in the list", dict(enumerate(task_ids, start=1)))]
    fitting = [
        (words, {number: tasks[number] for number in numbers}) for words, tasks in readings
        if all(number in tasks and exact.get(number, tasks[number]) == tasks[number] for number in numbers)
    ]
    return fitting[:1] if len(fitting) == 2 and fitting[0][1] == fitting[1][1] else fitting
