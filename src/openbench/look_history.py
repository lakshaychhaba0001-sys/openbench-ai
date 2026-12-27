"""What was known about two models before a test with early looks starts (v0.6.0).

The error rate of such a test (:mod:`openbench.looks`) is that of results nobody has seen. If the
models have answered the same questions before, somebody may know who leads there, and can start a new
test until it says so. A model at temperature 0 mostly gives the same answers again. So a new test
says how often that was the case (:func:`earlier_answers`). It never refuses one.

Two kinds of earlier answers are found, by the questions and not by the task IDs, which repeat in other files:

* **Tests with early looks** that got an answer. They are read from the test's own file and also from
  its runs, so deleting one of the two hides nothing.
* **Usual runs** of both models, from ``pick``, ``run`` or a suite. The same answers again count once,
  for example a copy that another judge marked.

A test in which nearly all questions are new stays a first test (:data:`FEW_KNOWN`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from openbench.exceptions import OpenBenchError
from openbench.reuse import _NOT_AN_ANSWER_SETTING

if TYPE_CHECKING:
    from openbench.experiments import ExperimentManager, ExperimentRecord

#: Up to this share of known questions, and always one, a test counts as a first one. A wrong winner then came up in
#: at most 6% of simulated tests, even when somebody had picked known questions that all speak for the same model.
FEW_KNOWN = 0.01


@dataclass(frozen=True)
class EarlierAnswers:
    """How often two models had answered questions of a new test before."""

    #: Tests with early looks.
    tests: int = 0
    #: Usual comparisons: how often both models have answered in other runs.
    comparisons: int = 0

    def __bool__(self) -> bool:
        return bool(self.tests or self.comparisons)


def _sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def question_of(prompt: str) -> str:
    """A checksum of a task's question."""
    return _sha256(prompt)


def model_key(provider: str, name: str, version: str, settings: Mapping[str, Any]) -> str:
    """The same for every run of a model with the same settings. A variant's name changes no answer."""
    kept = {k: v for k, v in settings.items() if k not in _NOT_AN_ANSWER_SETTING}
    return _sha256([provider, name, version, kept])


def pair_key(models: Sequence[str]) -> str:
    """The same for two models in either order. Takes two :func:`model_key` values."""
    return _sha256(sorted(models))


def earlier_answers(
    manager: ExperimentManager,
    *,
    models: tuple[str, str],
    questions: Collection[str],
    tests: Mapping[str, Collection[str]],
) -> EarlierAnswers:
    """Find what both models have answered before.

    ``models`` are two :func:`model_key` values and ``questions`` the :func:`question_of` every task of
    the new test. ``tests`` holds the questions of each test with looks that has a file of its own, by its ID.
    Tests that only their runs still know are added here.
    """
    wanted = set(questions)
    looked = {test_id: set(asked) & wanted for test_id, asked in tests.items()}
    pair = pair_key(models)
    arms: dict[str, list[ExperimentRecord]] = {}
    for record in manager.list_runs():
        block = record.lineage.get("looks")
        if isinstance(block, Mapping):
            test_id = str(block.get("test_id"))
            if block.get("models") == pair and test_id not in tests:
                known = {question for question, _ in _answers(manager, [record])} & wanted
                looked[test_id] = looked.get(test_id, set()) | known
        elif record.completed_items:
            arms.setdefault(record.repeat_group_id or record.run_id, []).append(record)

    answered: list[set[str]] = [set(), set()]
    given: list[list[set[tuple[str, str]]]] = [[], []]
    for members in arms.values():
        first = members[0]
        key = model_key(first.model_provider, first.model_name, first.model_version, first.generation_configuration)
        if key not in models:
            continue
        known = {pair for pair in _answers(manager, members) if pair[0] in wanted}
        if known:
            which = models.index(key)
            answered[which] |= {question for question, _ in known}
            given[which].append(known)
    both = answered[0] & answered[1]
    if len(both.union(*looked.values())) <= max(1, FEW_KNOWN * len(wanted)):
        return EarlierAnswers()
    return EarlierAnswers(sum(map(bool, looked.values())), min(map(_times, given)) if both else 0)


def _times(given: Sequence[set[tuple[str, str]]]) -> int:
    """How many of these runs gave an answer that no larger one gave: the same answers to a part of the tasks are no new try."""
    seen: set[tuple[str, str]] = set()
    times = 0
    for answers in sorted(given, key=len, reverse=True):
        times += not answers <= seen
        seen |= answers
    return times


def _answers(manager: ExperimentManager, members: Sequence[ExperimentRecord]) -> list[tuple[str, str]]:
    """The question and the answer of every task that a stored run or repeat group has an answer for."""
    given = []
    for member in members:
        try:
            items = manager.load_evaluation(member.run_id).individual_results
        except (OpenBenchError, OSError, KeyError, ValueError):
            continue
        given += [(question_of(i.prompt), str(i.model_response)) for i in items if i.model_response is not None]
    return given
