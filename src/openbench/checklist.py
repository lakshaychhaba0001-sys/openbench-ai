"""Checklists: what a good answer must do, and how marks add up to "solved" (v0.6.0).

A task can carry a checklist in ``metadata.checklist`` instead of (or beside) a sample answer.
This module holds the format and the rules that turn one decision per point into marks and a
result. It decides nothing about an answer itself: a judge or a person says whether each point
was found, and :func:`score_checklist` does the same arithmetic for both.

The module uses only the standard library and imports nothing from OpenBench. The format is
described in ``docs/checklists.md``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MAX_POINTS = 50
MAX_TEXT_CHARS = 1_000
MAX_MARKS = 100
DEFAULT_PASS_MARK = 0.7

_FIELDS = ("id", "text", "marks", "must_pass", "avoid", "quote")
_FLAGS = ("must_pass", "avoid", "quote")
_POINT_ID = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_TOLERANCE = 1e-9


@dataclass(frozen=True)
class ChecklistPoint:
    """One thing a good answer does, or (with ``avoid``) must not do."""

    id: str
    text: str
    marks: int = 1
    must_pass: bool = False
    avoid: bool = False
    quote: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return all six fields, including the ones left at their defaults."""
        return {name: getattr(self, name) for name in _FIELDS}


class ChecklistError(ValueError):
    """A checklist that breaks the format.

    ``point`` is the point's ID, or its position such as ``"#3"`` when it has no usable ID, or
    ``None`` when the problem is with the list as a whole. ``problem`` says what is wrong.
    """

    def __init__(self, problem: str, point: str | None = None) -> None:
        self.problem = problem
        self.point = point
        if point is None:
            where = ""
        elif point.startswith("#"):
            where = f"point {point}: "
        else:
            where = f"point '{point}': "
        super().__init__(f"{where}{problem}")


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _parse_point(raw: Any, position: int) -> ChecklistPoint:
    label = f"#{position}"
    if not isinstance(raw, Mapping):
        raise ChecklistError(f"must be an object with 'id' and 'text', got {type(raw).__name__}", label)

    if "id" not in raw:
        raise ChecklistError("'id' is missing", label)
    point_id = raw["id"]
    if not isinstance(point_id, str) or not _POINT_ID.fullmatch(point_id):
        raise ChecklistError(
            "'id' must be 1 to 64 letters, digits, dots, hyphens or underscores, "
            f"got {_shown(point_id)}",
            label,
        )
    label = point_id

    unknown = sorted(str(key) for key in raw if key not in _FIELDS)
    if unknown:
        raise ChecklistError(
            f"unknown field(s) {_shown(', '.join(unknown))}; allowed: {', '.join(_FIELDS)}", label
        )

    if "text" not in raw:
        raise ChecklistError("'text' is missing", label)
    text = raw["text"]
    if not isinstance(text, str) or not text.strip():
        raise ChecklistError("'text' must be a non-empty string", label)
    if len(text) > MAX_TEXT_CHARS:
        raise ChecklistError(f"'text' has {len(text)} characters; the limit is {MAX_TEXT_CHARS}", label)

    flags = {"must_pass": False, "avoid": False, "quote": True}
    for name in _FLAGS:
        if name in raw:
            if not isinstance(raw[name], bool):
                raise ChecklistError(f"'{name}' must be true or false, got {_shown(raw[name])}", label)
            flags[name] = raw[name]

    marks = raw.get("marks", 0 if flags["must_pass"] else 1)
    if isinstance(marks, bool) or not isinstance(marks, int) or not 0 <= marks <= MAX_MARKS:
        raise ChecklistError(
            f"'marks' must be a whole number from 0 to {MAX_MARKS}, got {_shown(marks)}", label
        )
    if marks == 0 and not flags["must_pass"]:
        raise ChecklistError("'marks' can be 0 only on a must_pass point", label)
    return ChecklistPoint(id=point_id, text=text, marks=marks, **flags)


def parse_checklist(raw: Any) -> tuple[ChecklistPoint, ...]:
    """Check a ``metadata.checklist`` value and return its points in order.

    Raises :class:`ChecklistError` naming the first point that breaks the format.
    """
    if not isinstance(raw, (list, tuple)):
        raise ChecklistError(f"must be a list of points, got {type(raw).__name__}")
    if not raw:
        raise ChecklistError("must have at least one point")
    if len(raw) > MAX_POINTS:
        raise ChecklistError(f"has {len(raw)} points; the limit is {MAX_POINTS}")
    points: list[ChecklistPoint] = []
    first_seen: dict[str, int] = {}
    for position, item in enumerate(raw, start=1):
        point = _parse_point(item, position)
        if point.id in first_seen:
            raise ChecklistError(
                f"'id' is used twice, by points #{first_seen[point.id]} and #{position}", point.id
            )
        first_seen[point.id] = position
        points.append(point)
    if marks_available(points) == 0:
        raise ChecklistError("at least one point must carry marks")
    return tuple(points)


def marks_available(points: Sequence[ChecklistPoint]) -> int:
    """Return the sum of the marks of all points."""
    return sum(point.marks for point in points)


def score_checklist(
    points: Sequence[ChecklistPoint],
    found: Mapping[str, bool | None],
    *,
    pass_mark: float = DEFAULT_PASS_MARK,
) -> dict[str, Any]:
    """Turn one decision per point into marks and a result.

    ``found`` maps a point's ID to whether the answer does what the point's text says. ``None``,
    or an ID that isn't there, means that the point has no decision. A point is *kept* when it was
    found or, for an ``avoid`` point, when it was not.

    - The answer is solved when every must-pass point is kept and the marks earned reach
      ``pass_mark`` of the marks available.
    - A point with no decision is unscored, never zero. If the result is the same whether the
      unscored points are kept or not, it stands. Otherwise ``solved`` is ``None``.
    - ``marks_share`` is ``None`` when any point that carries marks is unscored. ``marks_earned``
      then counts only the points known to be kept.

    Every entry in ``points`` of the result has a ``quote`` and a ``reason``. They belong to
    whoever made the decision, so ``quote`` is always ``None`` here, and ``reason`` is ``"ok"``
    for a decided point and ``None`` for an unscored one. The caller fills in the rest.
    """
    if isinstance(pass_mark, bool) or not isinstance(pass_mark, (int, float)) or not 0 <= pass_mark <= 1:
        raise ValueError(f"pass_mark must be a number from 0 to 1, got {_shown(pass_mark)}")
    available = marks_available(points)
    if available <= 0:
        raise ValueError("a checklist needs at least one point that carries marks")
    known = {point.id for point in points}
    unknown = sorted(str(point_id) for point_id in found if point_id not in known)
    if unknown:
        raise ValueError(f"decisions for points that are not in the checklist: {', '.join(unknown)}")

    rows: list[dict[str, Any]] = []
    broken: list[str] = []
    unscored: list[str] = []
    earned = 0
    undecided_marks = 0
    undecided_must_pass = False
    for point in points:
        decision = found.get(point.id)
        if decision is not None and not isinstance(decision, bool):
            raise ValueError(f"the decision for point '{point.id}' must be true, false or null, got {_shown(decision)}")
        kept = None if decision is None else decision != point.avoid
        if kept is None:
            unscored.append(point.id)
            undecided_marks += point.marks
            undecided_must_pass = undecided_must_pass or point.must_pass
        elif kept:
            earned += point.marks
        elif point.must_pass:
            broken.append(point.id)
        rows.append(
            {
                "id": point.id,
                "text": point.text,
                "marks": point.marks,
                "must_pass": point.must_pass,
                "avoid": point.avoid,
                "found": decision,
                "kept": kept,
                "quote": None,
                "reason": None if decision is None else "ok",
            }
        )

    needed = pass_mark * available - _TOLERANCE
    solved_at_best = not broken and earned + undecided_marks >= needed
    solved_at_worst = not broken and not undecided_must_pass and earned >= needed
    return {
        "judged": True,
        "solved": solved_at_best if solved_at_best == solved_at_worst else None,
        "marks_share": None if undecided_marks else earned / available,
        "marks_earned": earned,
        "marks_available": available,
        "pass_mark": pass_mark,
        "must_pass_broken": broken,
        "unscored_points": unscored,
        "points": rows,
    }
