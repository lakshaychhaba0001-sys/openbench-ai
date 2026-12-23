"""Choose the better of two answers, one pair at a time in the terminal (v0.6.0).

:class:`ChoiceSheet` is one person's ``annotations-NAME.jsonl``, beside the ``tasks.jsonl`` from
``openbench preferences create``. It has the format that ``openbench preferences validate`` reads,
with one line for each pair that has a choice, and it is saved after every choice.
:class:`ChoosingSession` shows the pairs and asks. Both work from ``tasks.jsonl`` alone and never
open the key. So nothing here can say which model wrote an answer, or in which order a pair stands.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openbench.exceptions import ConfigurationError
from openbench.jsonread import read_json
from openbench.marking import HELP, NOTE, SavedLines, Session, checked_note, command_in, one_line
from openbench.preferences import (
    DEFAULT_INSTRUCTIONS,
    SCHEMA_VERSION,
    AnnotationImporter,
    annotation_files,
    annotations_name,
)
from openbench.review import _quoted, _read

TASKS_FILE = "tasks.jsonl"
#: What can be typed for each outcome of the format, and how it is said back.
CHOICES = {
    "response_1": ("1", "answer 1", "response_1", "l", "left"),
    "response_2": ("2", "answer 2", "response_2", "r", "right"),
    "tie": ("t", "tie"),
    "neither": ("n", "neither"),
}
SAID = {"response_1": "answer 1", "response_2": "answer 2", "tie": "tie", "neither": "neither"}
SKIP = ("k", "skip", "/skip")
HELP_TEXT = """\
  1  answer 1 is better                b  go back one pair
  2  answer 2 is better                k  skip this pair for now
  t  tie: both are equally good        s  stop, and go on another time
  n  neither is good enough            a  show the pair again
  /note TEXT  keep the reason for your choice"""

_WORDS = {word: outcome for outcome, words in CHOICES.items() for word in words}
_TASK_ID = re.compile(r"[A-Za-z0-9_.:-]{1,48}")
_RULE = "=" * 72


def load_pairs(path: str | Path) -> list[dict[str, Any]]:
    """Read ``tasks.jsonl``: the pairs as people see them, in their order."""
    target = Path(path)
    pairs: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(_read(target).split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = read_json(line)
            tid = row["task_id"]
            texts = [tid, row["prompt"], row["response_1"], row["response_2"], row.get("instructions") or ""]
            for one in row.get("rubric") or []:
                texts.append(one["name"])
                float(one["min"]), float(one["max"])
            if row["schema_version"] != SCHEMA_VERSION or not all(isinstance(text, str) for text in texts):
                raise ValueError("not a pair")
            if not _TASK_ID.fullmatch(tid) or tid in pairs:
                raise ValueError("bad or repeated task_id")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ConfigurationError(
                f"{target}, line {number}: not a pair of answers written by 'openbench preferences create'."
            ) from exc
        pairs[tid] = row
    if not pairs:
        raise ConfigurationError(f"{target} holds no pairs")
    return list(pairs.values())


class ChoiceSheet:
    """The choices of one person, in the order of ``tasks.jsonl``."""

    def __init__(self, folder: str | Path, annotator_id: str) -> None:
        """Read the person's file, if there is one. Raises if it has mistakes in it."""
        self.path = Path(folder) / annotations_name(annotator_id)
        self.annotator_id = annotator_id
        self.pairs = load_pairs(Path(folder) / TASKS_FILE)
        self._file = SavedLines(self.path)
        self._rows: dict[str, dict[str, Any]] = {}
        if self._file.on_disk is None:
            return
        _read(self.path)  # says so if the file is too large or not UTF-8
        rubric = {one["name"]: one for pair in self.pairs for one in pair.get("rubric") or []}
        checked = AnnotationImporter(
            {"tasks": self.pairs, "creation_parameters": {"rubric": list(rubric.values())}},
            annotator_roster=[annotator_id],
        ).load([self.path])
        if checked.errors:
            first = checked.errors[0]
            message = first["message"].rstrip(".")
            if first["code"] == "unknown_annotator":
                message = f"this choice isn't by {annotator_id!r}, whose file this is"
            line = f", line {first['line']}" if first["line"] else ""
            raise ConfigurationError(f"{self.path}{line}: {message}. Correct the file first, or move it away.")
        # A row that someone wrote by hand keeps its other fields, such as a confidence.
        self._rows = {row["task_id"]: row for row in self._file.rows()}

    def choice(self, pair: int) -> str:
        """Return the outcome of a pair, or an empty text if there is none yet."""
        return str(self._row(pair).get("outcome", ""))

    def note(self, pair: int) -> str:
        return str(self._row(pair).get("rationale") or "")

    def choose(self, pair: int, outcome: str, note: str | None = None) -> None:
        """Keep the choice for a pair, and the reason for it if there is one."""
        task_id = self.pairs[pair]["task_id"]
        row = self._row(pair) or {
            "schema_version": SCHEMA_VERSION,
            "annotation_id": self._new_id(task_id),
            "task_id": task_id,
            "annotator_id": self.annotator_id,
        }
        row = {**row, "outcome": outcome, **({"rationale": note} if note else {})}
        rows = {**self._rows, task_id: row}
        self._file.save([rows[one["task_id"]] for one in self.pairs if one["task_id"] in rows])
        self._rows = rows

    @property
    def done(self) -> int:
        """How many pairs have a choice."""
        return len(self._rows)

    def _row(self, pair: int) -> dict[str, Any]:
        return self._rows.get(self.pairs[pair]["task_id"], {})

    def _new_id(self, task_id: str) -> str:
        """An ID that no other person's file has, so that all files can be read together."""
        taken = {row["annotation_id"] for row in self._rows.values()}
        name = f"{self.annotator_id}:{task_id}"
        return next(one for one in (name, *(f"{name}:{n}" for n in range(2, len(taken) + 3))) if one not in taken)


def annotators_of(folder: str | Path) -> list[str]:
    """Return the names of the people who have a file with choices in a folder."""
    start, end = annotations_name("*").split("*")
    return [path.name[len(start) : -len(end)] for path in annotation_files(folder)]


class ChoosingSession(Session):
    """Shows one pair after the other and asks which answer is better. Every choice is saved at once."""

    first = "This is the first pair."

    def __init__(self, sheet: ChoiceSheet, *, read: Callable[[str], str], write: Callable[[str], None]) -> None:
        super().__init__([(pair, 0) for pair in range(len(sheet.pairs))], read=read, write=write)
        self.sheet = sheet
        self._notes: dict[int, str] = {}

    def _is_open(self, answer: int, point: int) -> bool:
        return not self.sheet.choice(answer)

    def _saved(self) -> str:
        return f"Saved. {self.sheet.done} of {len(self.sheet.pairs)} pairs have a choice."

    def introduction(self) -> list[str]:
        """What the person who made the pairs asks for, if it isn't the usual."""
        out = []
        for text in dict.fromkeys(pair.get("instructions") or "" for pair in self.sheet.pairs):
            if text not in ("", DEFAULT_INSTRUCTIONS):
                out += ["What to look for:", _quoted(text)]
        rubric = {one["name"]: one for pair in self.sheet.pairs for one in pair.get("rubric") or []}
        for one in rubric.values():
            about = one_line(str(one.get("description") or ""))
            out.append(f"  - {one_line(one['name'])}" + (f": {about}" if about else ""))
        return out

    def _show(self, answer: int) -> None:
        pair = self.sheet.pairs[answer]
        for line in (
            "", _RULE, f"Pair {answer + 1} of {len(self.sheet.pairs)}", _RULE,
            "The task:", _quoted(pair["prompt"]), "",
            *(("The sample answer:", _quoted(str(pair["reference"])), "") if pair.get("reference") else ()),
            "Answer 1:", _quoted(pair["response_1"]), "",
            "Answer 2:", _quoted(pair["response_2"]), "-" * len(_RULE),
        ):
            self._write(line)
        note = self._notes.get(answer) or self.sheet.note(answer)
        if note:
            self._write(f"Your note: {one_line(note)}")

    def _ask(self, answer: int, point: int) -> str:
        now = self.sheet.choice(answer)
        self._write("Which answer is better?")
        keep = f" (now {SAID[now]}, Enter keeps it)" if now else ""
        prompt = f"   1, 2, t for a tie or n for neither{keep}: "
        while True:
            typed = self._read(prompt).strip()
            word = typed.lower()
            if word in _WORDS or (not word and now):
                if word in _WORDS:
                    self.sheet.choose(answer, _WORDS[word], self._notes.pop(answer, None))
                return "next"
            command = "skip" if word in SKIP else command_in(word)
            if command:
                return command
            if word.split(maxsplit=1)[:1] == [NOTE]:
                self._keep_note(answer, now, typed)
            elif word in HELP:
                self._write(HELP_TEXT)
            else:
                self._write("   Type 1, 2, t or n. Type k to skip this pair, or ? to see what else you can do.")

    def _keep_note(self, pair: int, now: str, typed: str) -> None:
        note = checked_note(typed, self._write)
        if note and now:
            self.sheet.choose(pair, now, note)
            self._write("   Note saved.")
        elif note:
            # The format has no line for a pair without a choice.
            self._notes[pair] = note
            self._write("   The note is saved together with your choice.")
