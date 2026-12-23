"""Mark answers one at a time in the terminal, and take marks over into a new review (v0.6.0).

:class:`MarkSheet` is one person's ``marks-NAME.jsonl`` from ``openbench review create``. It is
saved after every mark, so stopping halfway loses nothing. :class:`MarkingSession` shows each answer
and asks its points. Both work from ``tasks.jsonl`` alone and never open the key, so nothing here can
say which model wrote an answer. :class:`SavedLines` and :class:`Session` are the parts that
:mod:`openbench.choosing` shares.

:func:`carry_over` finds the marks of an earlier review that are still about the same text.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openbench.exceptions import ConfigurationError
from openbench.review import (
    MAX_NOTE_CHARS,
    TASKS_FILE,
    ReviewSet,
    _marks_name,
    _quoted,
    _visible,
    blank_row,
    check_reviewers,
    find_marks,
    load_marks,
    load_tasks,
)

WORDS = {"y": "yes", "yes": "yes", "n": "no", "no": "no", "u": "unsure", "unsure": "unsure"}
BACK = ("b", "back", "/back")
STOP = ("s", "stop", "/stop", "q", "quit")
SHOW = ("a", "again", "/again")
HELP = ("?", "h", "help", "/help")
NOTE = "/note"

HELP_TEXT = """\
  y  yes, the answer does this         b  go back one point
  n  no, it doesn't                    s  stop, and go on another time
  u  unsure                            a  show the answer again
  /note TEXT  keep a remark about this answer"""

_RULE = "=" * 72


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------


class SavedLines:
    """A JSON Lines file that is written again after every answer, by one program at a time."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.on_disk = path.read_bytes() if path.exists() else None

    def rows(self) -> list[dict[str, Any]]:
        """Return the rows that were in the file. Check the file before: this doesn't."""
        lines = (self.on_disk or b"").decode("utf-8-sig").split("\n")
        return [json.loads(line) for line in lines if line.strip()]

    def save(self, rows: Sequence[Mapping[str, Any]]) -> None:
        """Write the file in one step, so that an interrupted save never leaves half a file."""
        current = self.path.read_bytes() if self.path.exists() else None
        if current != self.on_disk:
            raise ConfigurationError(
                f"{self.path} was changed by something else in the meantime, so your last answer wasn't "
                "saved. Run the same command again to go on from the file as it is now."
            )
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, self.path)
        self.on_disk = data


class MarkSheet:
    """The marks of one person: one row per answer, in the order of ``tasks.jsonl``."""

    def __init__(self, folder: str | Path, reviewer_id: str) -> None:
        """Read the person's file, or prepare a blank one. Raises if the file has mistakes in it."""
        check_reviewers([reviewer_id])
        self.path = Path(folder) / _marks_name(reviewer_id)
        self.reviewer_id = reviewer_id
        self.tasks = load_tasks(Path(folder) / TASKS_FILE)
        self.rows: list[dict[str, Any]] = [blank_row(task, reviewer_id) for task in self.tasks]
        self._file = SavedLines(self.path)
        if self._file.on_disk is None:
            return
        expected = {task["task_id"]: tuple(point["id"] for point in task["points"]) for task in self.tasks}
        checked = load_marks([self.path], expected)
        others = [w for w in checked.warnings if w["code"] == "other_reviewer"]
        if checked.errors or others:
            first = (checked.errors or others)[0]
            raise ConfigurationError(
                f"{self.path}, line {first['line']}: {first['message']}. Correct the file first. "
                f"'openbench review validate' lists everything."
            )
        given = {row["task_id"]: row for row in self._file.rows()}
        marks = {mark.task_id: mark for mark in checked.marks}
        for row in self.rows:
            old = given.get(row["task_id"], {})
            # Fields such as a note or a timestamp stay as they are.
            row.update({name: value for name, value in old.items() if name != "points"})
            if row["task_id"] in marks:
                row["points"].update(words(marks[row["task_id"]].points))

    def mark(self, answer: int, point: int) -> str:
        """Return ``yes``, ``no``, ``unsure``, or an empty text for a point without a mark."""
        return self.rows[answer]["points"][self.tasks[answer]["points"][point]["id"]]

    def set_mark(self, answer: int, point: int, word: str) -> None:
        self._change(answer, "points", {**self.rows[answer]["points"], self.tasks[answer]["points"][point]["id"]: word})

    def set_note(self, answer: int, note: str) -> None:
        self._change(answer, "note", note)

    def _change(self, answer: int, name: str, value: Any) -> None:
        before = self.rows[answer]
        self.rows[answer] = {**before, name: value}
        try:
            self._file.save(self.rows)
        except BaseException:
            self.rows[answer] = before
            raise

    def is_done(self, answer: int) -> bool:
        return all(self.rows[answer]["points"].values())

    @property
    def done(self) -> int:
        """How many answers have a mark for every point."""
        return sum(self.is_done(answer) for answer in range(len(self.tasks)))


def words(points: Mapping[str, bool | None]) -> dict[str, str]:
    """Write decisions the way a marks file has them."""
    return {name: "unsure" if value is None else "yes" if value else "no" for name, value in points.items()}


# ---------------------------------------------------------------------------
# The conversation
# ---------------------------------------------------------------------------


class Session:
    """Asks one question after the other, and lets people go back, look again and stop.

    A question is a number of a thing to show and a number of a point to ask about it. A subclass
    says how to show and to ask. ``read`` gets the text to show in front of the cursor, returns what
    was typed and raises ``EOFError`` when there is no more input. ``write`` shows a line.
    """

    #: What is said when there is nothing to go back to.
    first = "This is the first one."

    def __init__(
        self, places: Sequence[tuple[int, int]], *, read: Callable[[str], str], write: Callable[[str], None]
    ) -> None:
        self._places = places
        self._read = read
        self._write = write
        #: Places that were passed over without an answer.
        self.skipped: set[int] = set()

    def _is_open(self, answer: int, point: int) -> bool:
        raise NotImplementedError

    def _show(self, answer: int) -> None:
        raise NotImplementedError

    def _ask(self, answer: int, point: int) -> str:
        """Ask until there is something to do: next, back, again, skip or stop."""
        raise NotImplementedError

    def _saved(self) -> str:
        """What to say after the last question about a thing."""
        raise NotImplementedError

    def ask_all(self, redo: Collection[int] = (), only: Collection[int] | None = None) -> bool:
        """Ask every open question, and all questions about ``redo``. False if the user stops.

        ``only`` leaves out the open questions about all others.
        Things are counted from 0 here, and from 1 on the screen.
        """
        waiting = [
            place for place, (answer, point) in enumerate(self._places)
            if answer in redo or ((only is None or answer in only) and self._is_open(answer, point))
        ]
        shown = -1
        place = waiting[0] if waiting else None
        while place is not None:
            answer, point = self._places[place]
            if answer != shown:
                self._show(answer)
                shown = answer
            action = self._ask(answer, point)
            if action == "stop":
                return False
            if action == "again":
                shown = -1
            elif action == "back":
                if place == 0:
                    self._write(self.first)
                else:
                    place -= 1
            else:
                waiting = [other for other in waiting if other != place]
                following = next((other for other in waiting if other > place), waiting[0] if waiting else None)
                if action == "skip":
                    self.skipped.add(place)
                else:
                    self.skipped.discard(place)
                    if following is None or self._places[following][0] != answer:
                        self._write(self._saved())
                place = following
        return True


def command_in(word: str) -> str | None:
    """Return back, stop or again if this is one of the words for it."""
    return next((name for name, words_ in (("back", BACK), ("stop", STOP), ("again", SHOW)) if word in words_), None)


class MarkingSession(Session):
    """Shows answers and asks one point after the other. Every mark is saved at once."""

    first = "This is the first point."

    def __init__(self, sheet: MarkSheet, *, read: Callable[[str], str], write: Callable[[str], None]) -> None:
        places = [(a, p) for a, task in enumerate(sheet.tasks) for p in range(len(task["points"]))]
        super().__init__(places, read=read, write=write)
        self.sheet = sheet

    def _is_open(self, answer: int, point: int) -> bool:
        return not self.sheet.mark(answer, point)

    def _saved(self) -> str:
        return f"Saved. {self.sheet.done} of {len(self.sheet.tasks)} answers are marked."

    def _show(self, answer: int) -> None:
        task = self.sheet.tasks[answer]
        for line in (
            "", _RULE, f"Answer {answer + 1} of {len(self.sheet.tasks)}", _RULE,
            "The task:", _quoted(task["prompt"]), "",
            "The answer:", _quoted(task["answer"]), "-" * len(_RULE),
        ):
            self._write(line)
        if self.sheet.rows[answer].get("note"):
            self._write(f"Your note: {one_line(self.sheet.rows[answer]['note'])}")

    def _ask(self, answer: int, point: int) -> str:
        """Ask one point until there is a mark to keep or a command to follow."""
        points = self.sheet.tasks[answer]["points"]
        now = self.sheet.mark(answer, point)
        self._write(f"{point + 1} of {len(points)}. {one_line(points[point]['text'])}")
        prompt = f"   y, n or u (now {now}, Enter keeps it): " if now else "   y, n or u: "
        while True:
            typed = self._read(prompt).strip()
            word = typed.lower()
            if word in WORDS:
                self.sheet.set_mark(answer, point, WORDS[word])
                return "next"
            if not word and now:
                return "next"
            command = command_in(word)
            if command:
                return command
            if word.split(maxsplit=1)[:1] == [NOTE]:
                note = checked_note(typed, self._write)
                if note:
                    self.sheet.set_note(answer, note)
                    self._write("   Note saved.")
            elif word in HELP:
                self._write(HELP_TEXT)
            else:
                self._write("   Type y for yes, n for no or u for unsure. Type ? to see what else you can do.")


def checked_note(typed: str, write: Callable[[str], None]) -> str | None:
    """Return the remark behind ``/note``, or say what is wrong with it."""
    note = typed[len(NOTE):].strip()
    if not note:
        write(f"   Write the remark behind it: {NOTE} the date is missing")
        return None
    if len(note) > MAX_NOTE_CHARS:
        write(f"   That is {len(note)} characters. A note can have {MAX_NOTE_CHARS}.")
        return None
    # Half a character can arrive from a broken paste, and couldn't be saved.
    return note.encode("utf-8", "replace").decode("utf-8")


def one_line(text: str) -> str:
    return " ".join(_visible(text).split())


# ---------------------------------------------------------------------------
# Marks from an earlier review
# ---------------------------------------------------------------------------


@dataclass
class CarriedMarks:
    """Marks of an earlier review that fit a new one."""

    #: Reviewer to ``{task_id: fields of the row}``.
    rows: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    #: Tasks for which only some of the models' answers are left to mark. Whoever marks them could
    #: work out that the answers left come from the same model.
    uneven_tasks: int = 0
    #: People with marks in the earlier review who aren't part of the new one.
    left_behind: list[str] = field(default_factory=list)


def reviewers_of(folder: str | Path) -> list[str]:
    """Return the names of the people who have a marks file in a review folder."""
    start, end = _marks_name("*").split("*")
    return [path.name[len(start) : -len(end)] for path in find_marks(folder)]


def carry_over(folder: str | Path, review: ReviewSet, reviewers: Sequence[str]) -> CarriedMarks:
    """Take over the marks for which the task, the points and the answer are exactly the same.

    The comparison uses the text that people saw, so it needs no key and no model names. When a
    person marked the same text twice in different ways, neither is taken.
    """
    tasks = {task["task_id"]: _what_was_marked(task) for task in load_tasks(Path(folder) / TASKS_FILE)}
    points = {tid: tuple(point_id for point_id, _ in content[2]) for tid, content in tasks.items()}
    checked = load_marks(find_marks(folder), points)
    if checked.errors:
        first = checked.errors[0]
        raise ConfigurationError(
            f"{first['file']} in {folder}, line {first['line']}: {first['message']}. Correct the earlier marks "
            "first, so that none are lost."
        )
    known: dict[str, dict[Any, dict[str, Any] | None]] = {}
    for mark in checked.marks:
        row: dict[str, Any] = {"points": words(mark.points), "note": mark.note or ""}
        if mark.timestamp:
            row["timestamp"] = mark.timestamp
        mine = known.setdefault(mark.reviewer_id, {})
        content = tasks[mark.task_id]
        same = mine.get(content, row)
        mine[content] = same if same is not None and same["points"] == row["points"] else None

    carried = CarriedMarks(left_behind=[name for name in sorted(known) if name not in reviewers])
    where = {entry["task_id"]: (entry["record_id"], entry["arm_id"]) for entry in review.key["tasks"]}
    for reviewer in reviewers:
        rows: dict[str, dict[str, Any]] = {}
        left: dict[str, set[str]] = {}
        arms: dict[str, set[str]] = {}
        for task in review.tasks:
            old = known.get(reviewer, {}).get(_what_was_marked(task))
            record_id, arm_id = where[task["task_id"]]
            arms.setdefault(record_id, set()).add(arm_id)
            if old is not None:
                rows[task["task_id"]] = old
            if old is None or len(old["points"]) < len(task["points"]):
                left.setdefault(record_id, set()).add(arm_id)
        carried.rows[reviewer] = rows
        uneven = sum(models != arms[record_id] for record_id, models in left.items()) if rows else 0
        carried.uneven_tasks = max(carried.uneven_tasks, uneven)
    return carried


def _what_was_marked(task: Mapping[str, Any]) -> tuple[str, str, tuple[tuple[str, str], ...]]:
    return task["prompt"], task["answer"], tuple((point["id"], point["text"]) for point in task["points"])
