"""Collect a model's answers by hand, one task after the other (v0.6.0).

For someone who uses a model in a chat window and has no API key. :class:`AnswerFile` keeps the
answers of one model and is saved after every answer, so stopping halfway loses nothing.
:class:`PasteSession` shows each task and reads its answer. ``openbench paste`` puts the two
together and stores the finished set as a run.

An answer file is also a normal response file, which ``openbench evaluate`` reads.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.answer_text import split_at_tasks
from openbench.evaluator import ModelResponseSet, ResponseItem, ResponseLoader
from openbench.exceptions import ConfigurationError, OpenBenchError
from openbench.filewrite import write_text
from openbench.jsonread import MAX_IMPORT_BYTES, TOO_LARGE, read_json
from openbench.security import validate_safe_output_path
from openbench.shell import command_line
from openbench.terminal import on_one_line
from openbench.terminal import without_controls as _visible

if TYPE_CHECKING:
    from openbench.dataset import Dataset, DatasetRecord

SCHEMA_VERSION = "0.6.0"
END_LINE = "/end"
SKIP, BACK, STOP, KEEP = "/skip", "/back", "/stop", "/keep"

#: Shorter texts are often the same by chance ("yes", "42"), so only longer ones raise a question.
_SAME_TEXT_CHARS = 40
_RULE = "=" * 72


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _plain(text: str) -> str:
    return " ".join(text.split())


def _short(text: str, limit: int = 50) -> str:
    text = _visible(_plain(text))
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _count(number: int, one: str) -> str:
    return f"{number:,} {one}{'' if number == 1 else 's'}"


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------


class AnswerFile:
    """The pasted answers of one model.

    Each answer is stored with a checksum of the prompt it was given for. If the prompt changes
    later, the answer no longer counts and the task is asked again. The file also knows which test
    it belongs to: two tests can be in folders of the same name (see :meth:`fit`).
    """

    def __init__(
        self, path: str | Path, model_name: str, model_version: str, tasks_name: str, started: str | None = None
    ) -> None:
        self.path = validate_safe_output_path(path)
        self.model_name = model_name
        self.model_version = model_version
        self.tasks_name = tasks_name
        #: The day of the first answer. The model behind a chat can change without notice.
        self.started = started
        #: Task ID to (answer, checksum of the prompt). The answer is ``None`` for a skipped task.
        self.entries: dict[str, tuple[str | None, str]] = {}
        #: What the user wrote about the whole set. ``None`` until they were asked.
        self.note: str | None = None
        #: The run made from this file last: ``run_id``, ``content`` (see :meth:`fingerprint`),
        #: ``tasks_checksum`` and ``scoring``. Two runs can be compared if the last two are the same.
        self.stored: dict[str, Any] | None = None
        #: The test: checksums of all its prompts, and where it is (see :func:`place_of`). ``None``
        #: in a file from before OpenBench kept them.
        self.tasks: dict[str, str] | None = None
        self.place: str | None = None
        self._on_disk: str | None = None

    @classmethod
    def load(cls, path: str | Path) -> AnswerFile:
        """Read an answer file. Raises for a file that ``openbench paste`` didn't write."""
        target = Path(path)
        if target.is_file() and target.stat().st_size > MAX_IMPORT_BYTES:
            raise ConfigurationError(f"{target} {TOO_LARGE}, too much for a file of pasted answers")
        answers = ResponseLoader.load_file(target)
        text = target.read_text(encoding="utf-8")
        payload = read_json(text)
        extra: Any = payload.get("paste") if isinstance(payload, dict) else None
        try:
            if extra["schema_version"] != SCHEMA_VERSION:
                raise ValueError(f"its format is {extra['schema_version']!r}")
            file = cls(target, answers.model_name, answers.model_version, str(extra["tasks_name"]), extra["started"])
            prompts = extra["prompt_sha256"]
            file.entries = {rid: (None, str(prompts[rid])) for rid in extra["skipped"]}
            file.entries |= {item.id: (item.response, str(prompts[item.id])) for item in answers.responses}
            file.note = None if extra["note"] is None else str(extra["note"])
            file.stored = dict(extra["stored"]) if extra["stored"] is not None else None
            if extra.get("test") is not None:
                file.tasks = {str(rid): str(prompt) for rid, prompt in extra["test"]["prompt_sha256"].items()}
                file.place = str(extra["test"]["place"])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"{target} isn't an answer file of 'openbench paste', or it is damaged. "
                "Name another file with --answers."
            ) from exc
        file._on_disk = text
        return file

    def save(self) -> None:
        """Write the file in one step, so that an interrupted save never leaves half a file."""
        current = self.path.read_text(encoding="utf-8") if self.path.exists() else None
        if current != self._on_disk:
            raise ConfigurationError(
                f"{self.path} was changed by something else while you were pasting, so the last step wasn't "
                "saved. Run the same command again to go on from the file as it is now."
            )
        given = {rid: answer for rid, (answer, _) in self.entries.items() if answer is not None}
        payload = {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "responses": [{"id": rid, "response": answer} for rid, answer in given.items()],
            "paste": {
                "schema_version": SCHEMA_VERSION,
                "tasks_name": self.tasks_name,
                "started": self.started,
                "skipped": [rid for rid in self.entries if rid not in given],
                "prompt_sha256": {rid: prompt for rid, (_, prompt) in self.entries.items()},
                "note": self.note,
                "stored": self.stored,
                "test": None if self.tasks is None else {"place": self.place, "prompt_sha256": self.tasks},
            },
        }
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_text(self.path, text)
        self._on_disk = text

    def fit(self, records: Sequence[DatasetRecord], place: str) -> str:
        """Say whether these tasks are the test that the file belongs to.

        ``same``: the same test, perhaps with a few tasks changed or added since. ``copy``: exactly
        the same tasks in another place, such as a copied or a moved folder. ``other``: another test.
        """
        now = {record.id: _digest(record.prompt) for record in records}
        # An older file knows only the tasks that were answered, and not where the test is.
        known = {rid: prompt for rid, (_, prompt) in self.entries.items()} if self.tasks is None else self.tasks
        in_common = any(now.get(rid) == prompt for rid, prompt in known.items())
        if self.place in (None, place):
            return "same" if in_common or not known else "other"
        return "copy" if known == now else "other"

    def belongs_to(self, records: Sequence[DatasetRecord], place: str) -> None:
        """Note the test as it is now. It is written with the next answer."""
        self.tasks, self.place = {record.id: _digest(record.prompt) for record in records}, place

    def take_over(self, other: AnswerFile) -> None:
        """Start with the answers of another file for the same tasks. That file stays as it is."""
        self.model_version, self.started = other.model_version, other.started
        self.entries, self.note, self.stored = dict(other.entries), other.note, other.stored

    def is_done(self, record: DatasetRecord) -> bool:
        """Whether this task was answered or skipped, with the prompt it has now."""
        return record.id in self.entries and self.entries[record.id][1] == _digest(record.prompt)

    def answer(self, record: DatasetRecord) -> str | None:
        return self.entries[record.id][0] if self.is_done(record) else None

    def set(self, record: DatasetRecord, answer: str | None) -> None:
        """Keep an answer, or ``None`` for a skipped task, and save the file."""
        before = dict(self.entries)
        self.entries[record.id] = (answer, _digest(record.prompt))
        try:
            self.save()
        except BaseException:
            self.entries = before
            raise

    def response_set(self, dataset: Dataset) -> ModelResponseSet:
        """The answers to the tasks as they are now, in the order of the tasks."""
        answers = [(record.id, self.answer(record)) for record in dataset.records]
        source = {"method": "paste", "started": self.started, "note": self.note}
        return ModelResponseSet(
            model_name=self.model_name,
            model_version=self.model_version,
            responses=[ResponseItem(id=rid, response=answer) for rid, answer in answers if answer is not None],
            source_path=str(self.path),
            # The same place where answers from other tools say what they are.
            inference_config={"import": {key: value for key, value in source.items() if value}},
        )

    def fingerprint(self, dataset: Dataset, scoring: Mapping[str, Any]) -> str:
        """A checksum of everything a run made from this file would hold."""
        answers = self.response_set(dataset)
        content = {
            "tasks": dataset.checksum,
            "model": [answers.model_name, answers.model_version],
            "answers": [item.to_dict() for item in answers.responses],
            "import": answers.inference_config,
            "scoring": scoring,
        }
        return _digest(json.dumps(content, sort_keys=True, ensure_ascii=True))


def place_of(tasks: str | Path, answers: str | Path) -> str:
    """A checksum of where the tasks are, seen from the folder with the answers.

    So a test stays the same when the folder around both is moved or renamed. It is a checksum
    because the path can hold a person's name.
    """
    target, start = os.path.realpath(tasks), os.path.realpath(Path(answers).parent)
    try:
        target = os.path.relpath(target, start)
    except ValueError:  # another drive on Windows
        pass
    return _digest(os.path.normcase(target).replace("\\", "/"))


def choose_file(
    root: Path, folder: str, name: str, records: Sequence[DatasetRecord], place: str
) -> tuple[Path, AnswerFile | None, bool]:
    """Find the answer file of a model for this test, below ``root``.

    Returns its path, a file for the same tasks in another place whose answers can be taken over,
    and whether another test already uses the plain folder name. Every test has its own folder
    (``my_tasks``, ``my_tasks_2``), so that no test can replace the answers of another one.
    """
    copy, new, taken = None, None, False
    for number in count(1):
        beside = root / (folder if number == 1 else f"{folder}_{number}")
        path = beside / name
        fits = {}
        for found in sorted(beside.glob("*.json")):
            try:
                fits[found.name] = AnswerFile.load(found).fit(records, place)
            except (OSError, ValueError, OpenBenchError):
                continue
        mine = fits.get(name)
        if mine == "same":
            return path, None, taken
        if mine == "copy" and copy is None:
            copy = AnswerFile.load(path)
        # A file of this model that can't be read is this test's, unless the others say it isn't.
        if mine is None and new is None and ("same" in fits.values() or not fits):
            new = path
            if path.exists():
                return path, None, taken
        if not beside.exists():
            break
        taken = taken or (number == 1 and new is None)
    assert new is not None
    return new, copy, taken


def files_beside(
    file: AnswerFile, records: Sequence[DatasetRecord], place: str
) -> tuple[list[AnswerFile], list[Path]]:
    """The answer files of other models for this test, and those that can't be read.

    A file that someone else put there is passed over. A damaged one must not stop this model.
    """
    found, damaged = [], []
    for path in sorted(file.path.parent.glob("*.json")):
        if path.name == file.path.name:
            continue
        try:
            other = AnswerFile.load(path)
        except (OSError, ValueError, OpenBenchError):
            if _may_be_ours(path):
                damaged.append(path)
            continue
        if other.fit(records, place) != "other":
            found.append(other)
    return found, damaged


def _may_be_ours(path: Path) -> bool:
    """Whether a file that can't be read could be an answer file: it is no JSON, or it says so."""
    try:
        payload = read_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return isinstance(payload, dict) and "paste" in payload


def in_reading_order(records: Sequence[DatasetRecord]) -> list[DatasetRecord]:
    """Sort tasks from a folder the way people number them: q2 before q10."""
    return sorted(records, key=lambda r: [(not part.isdigit(), int(part) if part.isdigit() else 0, part)
                                          for part in re.findall(r"[0-9]+|[^0-9]+", r.id)])


# ---------------------------------------------------------------------------
# The conversation
# ---------------------------------------------------------------------------


class PasteSession:
    """Shows tasks and reads answers. Every answer is saved as soon as it is complete.

    ``read`` returns the next input without its line break and raises ``EOFError`` when there is
    none. A terminal can hand over several pasted lines at once. ``write`` shows a line.
    """

    def __init__(
        self,
        file: AnswerFile,
        records: Sequence[DatasetRecord],
        *,
        read: Callable[[], str],
        write: Callable[[str], None],
        others: Sequence[AnswerFile] = (),
        end_line: str = END_LINE,
        tasks: str = "TASKS",
    ) -> None:
        self.file = file
        self.records = list(records)
        self.others = list(others)
        self.end_line = end_line
        self.tasks = tasks  # where they are, for the command that reads several answers at once
        self._read = read
        self._write = write
        self._lines: deque[str] = deque()

    def ask_all(self, redo: Collection[str] = ()) -> bool:
        """Ask for every task that is open, and for those in ``redo``. False if the user stops."""
        number = {record.id: n for n, record in enumerate(self.records)}
        queue = deque(r for r in self.records if r.id in redo or not self.file.is_done(r))
        while queue:
            record = queue[0]
            action, answer = self._ask(record, number[record.id])
            if action == STOP:
                return False
            if action == BACK:
                if number[record.id] == 0:
                    self._write("This is the first task.")
                else:
                    queue.appendleft(self.records[number[record.id] - 1])
                continue
            if action != KEEP:
                self.file.set(record, answer)
                self._confirm(record, answer, number[record.id])
            queue.popleft()
            if action != KEEP:
                again = f"type {BACK} now, or " if queue else ""
                self._write(f"Not right? You can {again}use {command_line(['--redo', record.id])} later.")
        return True

    def ask_note(self) -> None:
        """Ask once for a remark about the whole set. An empty line means no remark."""
        if self.file.note is not None:
            return
        self._write("")
        self._write(
            "Optional: what did this take from your subscription? For example \"about 10% of my weekly "
            "limit\". It is shown with the result as your own words. Press Enter to leave it out."
        )
        try:
            note = self._line().strip()
        except EOFError:
            note = ""
        self.file.note = note
        self.file.save()

    # -- one task --------------------------------------------------------------------------

    def _ask(self, record: DatasetRecord, index: int) -> tuple[str, str | None]:
        """Show one task until there is an answer to keep or a command to follow."""
        saved = self.file.answer(record)
        self._show(record, index, saved)
        while True:
            command, answer = self._read_answer(can_keep=saved is not None)
            if command in (BACK, STOP, KEEP):
                return command, None
            if answer is None:
                return SKIP, None
            answer = self._without_glued_end(answer)
            if answer is None or not all(self._yes(question) for question in self._doubts(record, answer)):
                self._write(f"Not saved. Paste the answer to \"{on_one_line(record.id)}\" again.")
                continue
            return "", answer

    def _show(self, record: DatasetRecord, index: int, saved: str | None) -> None:
        name = self.file.model_name
        self._write("")
        self._write(_RULE)
        self._write(f"Task {index + 1} of {len(self.records)}: {on_one_line(record.id)}    (answers of {_visible(name)})")
        self._write(_RULE)
        self._write(_visible(record.prompt))
        self._write("-" * len(_RULE))
        if saved is not None:
            self._write(f"Saved so far: {self._describe(saved)}")
            self._write(f"Paste a new answer to replace it, or type {KEEP} to leave it as it is.")
        else:
            self._write(f"Paste the answer of {_visible(name)} to this task.")
        self._write(f"Then press Enter, and type {self.end_line} on a line of its own.")
        self._write(f"Or type {SKIP} (no answer), {BACK} (the task before this one) or {STOP} (go on another time).")

    def _line(self) -> str:
        if not self._lines:
            text = self._read().replace("\r\n", "\n").replace("\r", "\n")
            # Half a character can arrive from a broken paste, and couldn't be saved.
            self._lines.extend(text.encode("utf-8", "replace").decode("utf-8").split("\n"))
        return self._lines.popleft()

    def _read_answer(self, *, can_keep: bool) -> tuple[str, str | None]:
        """Return ``(command, None)``, ``("", answer)``, or ``("", None)`` for an empty answer."""
        commands = (SKIP, BACK, STOP, *((KEEP,) if can_keep else ()))
        lines: list[str] = []
        while True:
            line = self._line()
            word = line.strip()
            if self._is_end(word):
                break
            # Commands count only before the answer starts: after that, a line is part of it.
            if not any(lines) and word.lower() in commands:
                return word.lower(), None
            if self._ends_with_end(word):
                self._write(f"(To finish the answer, type {self.end_line} on a line of its own.)")
            lines.append(line if word else "")
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()
        return "", "\n".join(lines) or None

    def _is_end(self, word: str) -> bool:
        """``/END`` ends an answer too: a phone or a habit writes capitals."""
        return word.lower() == self.end_line.lower()

    def _ends_with_end(self, text: str) -> bool:
        return self._is_end(text[-len(self.end_line):])

    def _without_glued_end(self, answer: str) -> str | None:
        """Take off an end line that was typed right behind the last word, if the user says so."""
        if not self._ends_with_end(answer):
            return answer
        last = _short(answer.rsplit("\n", 1)[-1][-40:])
        if self._yes(f"The answer ends with \"{last}\". Take {self.end_line} off the end?"):
            return answer[: -len(self.end_line)].rstrip() or None
        return answer

    def _doubts(self, record: DatasetRecord, answer: str) -> list[str]:
        """Questions about an answer that looks like it belongs somewhere else."""
        text, prompt = _plain(answer), _plain(record.prompt)
        doubts = []
        several = list(dict.fromkeys(part.name for part in split_at_tasks(answer, {r.id for r in self.records}).parts))
        if len(several) > 1:
            command = command_line(["openbench", "import-answers", "FILE", "--format", "text", "--tasks", self.tasks,
                                    "--model-name", self.file.model_name])
            doubts.append(
                f"This has lines for {len(several)} tasks, from \"Task {on_one_line(several[0])}\" to \"Task "
                f"{on_one_line(several[-1])}\". To load them all at once, type n and then {STOP}, save the text in a file and use:\n"
                f"  {command}\nKeep all of it as the answer to \"{on_one_line(record.id)}\" alone?"
            )
        if text == prompt:
            doubts.append("This is the task itself, not an answer. Keep it anyway?")
        elif len(prompt) >= _SAME_TEXT_CHARS and text.startswith(prompt):
            doubts.append("This starts with the task itself. Keep it anyway?")
        if len(text) < _SAME_TEXT_CHARS:
            return doubts
        mine = self._same_text(self.file, text, but_not=record.id)
        if mine is not None:
            doubts.append(f"You already pasted this text for the task \"{on_one_line(mine)}\". Keep it for \"{on_one_line(record.id)}\" too?")
        for other in self.others:
            same = self._same_text(other, text)
            if same is not None:
                doubts.append(
                    f"This is the text you pasted as the answer of {_visible(other.model_name)} to \"{on_one_line(same)}\". "
                    f"Is it really from {_visible(self.file.model_name)}?"
                )
        return doubts

    @staticmethod
    def _same_text(file: AnswerFile, text: str, but_not: str | None = None) -> str | None:
        return next(
            (rid for rid, (answer, _) in file.entries.items()
             if rid != but_not and answer is not None and _plain(answer) == text),
            None,
        )

    def _yes(self, question: str) -> bool:
        while True:
            self._write(f"{question} Type y or n.")
            reply = self._line().strip().lower()
            if reply in ("y", "yes"):
                return True
            if reply in ("n", "no"):
                return False

    def _confirm(self, record: DatasetRecord, answer: str | None, index: int) -> None:
        place = f"\"{on_one_line(record.id)}\" ({index + 1} of {len(self.records)})"
        if answer is None:
            self._write(f"Skipped {place}. It will count as having no answer.")
        else:
            self._write(f"Saved for {place}: {self._describe(answer)}")

    @staticmethod
    def _describe(answer: str) -> str:
        lines = [line for line in answer.split("\n") if line]
        text = f"{_count(len(answer.split(chr(10))), 'line')}, {_count(len(answer), 'character')}"
        if len(lines) == 1:
            return f"{text}: \"{_short(lines[0])}\""
        return f"{text}, from \"{_short(lines[0])}\" to \"{_short(lines[-1])}\""


def prompts_differ(file: AnswerFile, records: Sequence[DatasetRecord]) -> list[str]:
    """IDs of tasks that were answered before their prompt changed."""
    return [r.id for r in records if r.id in file.entries and not file.is_done(r)]
