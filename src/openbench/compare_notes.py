"""Whether scores that stand side by side were marked in the same way (v0.6.0).

``runs compare``, ``compare`` and ``history compare`` show any results next to each other. A score can
differ because the metric or the tasks changed in between, and not the model. ``analyze``, ``rank`` and
``verdict`` refuse such results. These commands still show them, and say so in every format.

Each sentence begins with :data:`UNFAIR`, or with :data:`MAYBE_UNFAIR` where the stored results can't
settle it. So a report can tell them from its other warnings, also when it is made from a saved JSON file.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from openbench.itemscores import metric_version_of
from openbench.judging import (
    JUDGE_METRICS,
    comparable_options,
    judge_rooms,
    room_note,
    usual_room_before,
)

if TYPE_CHECKING:
    from openbench.evaluator import EvaluationResult
    from openbench.history import HistoryEntry

#: How a sentence begins when something is known to differ.
UNFAIR = "Not a fair comparison: "
#: How it begins when something may differ, but the results don't say.
MAYBE_UNFAIR = "This may not be a fair comparison: "
#: Stands next to the highest scores when there is a sentence with :data:`UNFAIR`.
HIGHEST_NOTE = (
    "Some of these scores don't compare fairly, so the highest one may not be from the best model. "
    "The warnings at the top say why."
)
#: The same when every sentence begins with :data:`MAYBE_UNFAIR`.
MAYBE_HIGHEST_NOTE = "Some of these scores may not compare fairly. The warnings at the top say what isn't known."
#: The CSV column, there only when there is such a sentence.
CSV_COLUMN = "comparison_notes"

_WAS = "{was}"
_SHOWN = 5  # tasks named in a sentence


def unfair_notes(warnings: Iterable[str]) -> list[str]:
    """The sentences of a comparison that say its scores don't compare fairly, or may not."""
    return [w for w in warnings if w.startswith((UNFAIR, MAYBE_UNFAIR))]


def highest_note(warnings: Iterable[str]) -> str:
    """What to say next to the highest scores; empty if nothing keeps them from a fair comparison."""
    notes = unfair_notes(warnings)
    if not notes:
        return ""
    return HIGHEST_NOTE if any(note.startswith(UNFAIR) for note in notes) else MAYBE_HIGHEST_NOTE


def _and(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _said_of(metrics: Sequence[str], what: str) -> str:
    return f"{_and(metrics)} {what.replace(_WAS, 'was' if len(metrics) == 1 else 'were', 1)}"


def _groups(values: Sequence[Any], labels: Sequence[str]) -> list[tuple[Any, str]]:
    """Each different value with the runs that have it, in the order of the runs."""
    found: list[tuple[Any, list[str]]] = []
    for value, label in zip(values, labels, strict=True):
        own = next((names for known, names in found if known == value), None)
        if own is None:
            found.append((value, [label]))
        else:
            own.append(label)
    return [(value, _and(names)) for value, names in found]


def _version_notes(versions: Sequence[Mapping[str, str | None]], labels: Sequence[str]) -> list[str]:
    """``versions`` holds, for each run, the version of every metric that it has a score for."""
    same_split: dict[tuple[bool, str], list[str]] = {}
    for metric in dict.fromkeys(m for own in versions for m in own):
        having = [(own[metric], label) for own, label in zip(versions, labels, strict=True) if metric in own]
        groups = _groups([v for v, _ in having], [label for _, label in having])
        if len(groups) < 2:
            continue
        split = "; ".join(f"{'no version noted' if v is None else f'version {v}'} for {who}" for v, who in groups)
        # A version that isn't noted can be the same one.
        sure = len([v for v, _ in groups if v is not None]) > 1
        what = f"{_WAS if sure else 'may have been'} marked by different versions of the metric ({split})"
        same_split.setdefault((sure, what), []).append(metric)
    return [
        f"{UNFAIR if sure else MAYBE_UNFAIR}{_said_of(metrics, what)}. "
        f"A difference {'can' if sure else 'could then'} come from the marking and not from the model."
        for (sure, what), metrics in same_split.items()
    ]


def _setting_notes(
    configs: Sequence[Mapping[str, Any]], metrics: Sequence[Iterable[str]], labels: Sequence[str]
) -> list[str]:
    """Judge or metric options, and the clean-up of answers, that differ. Only their names are shown."""
    notes: dict[str, list[str]] = {}
    for metric in dict.fromkeys(m for own in metrics for m in own):
        having = [
            (dict(comparable_options((config.get("metric_options") or {}).get(metric)) or {}), label)
            for config, own, label in zip(configs, metrics, labels, strict=True) if metric in own
        ]
        for options, _ in having:
            options.pop("api_key_env", None)  # where the key is, not how an answer is marked
        names = sorted({
            key for options, _ in having for other, _ in having for key in options
            if key not in other or other[key] != options[key]
        })
        if names:
            who = "; ".join(who for _, who in _groups([options for options, _ in having], [label for _, label in having]))
            notes.setdefault(f"{_WAS} marked with different settings ({_and(names)}). Alike are: {who}.", []).append(metric)
    said = [f"{UNFAIR}{_said_of(found, what)}" for what, found in notes.items()]
    cleaned = [config.get("normalization") for config in configs]
    if len([c for c in cleaned if c is not None]) == len(cleaned) and len(groups := _groups(cleaned, labels)) > 1:
        said.append(
            f"{UNFAIR}the answers were cleaned up in different ways before they were marked (normalization). "
            f"Alike are: {'; '.join(who for _, who in groups)}."
        )
    return said


def _room_notes(
    configs: Sequence[Mapping[str, Any]], rooms: Sequence[Mapping[str, int]], metrics: Sequence[Iterable[str]], labels: Sequence[str]
) -> list[str]:
    """Judges that had more room for one result than for another. Where it was set by hand, :func:`_setting_notes` says so."""
    found: dict[tuple[tuple[int, ...], tuple[str, ...]], list[str]] = {}
    for metric in dict.fromkeys(m for own in metrics for m in own):
        having = [
            (room[metric], label, ((config.get("metric_options") or {}).get(metric) or {}).get("max_tokens"))
            for config, room, own, label in zip(configs, rooms, metrics, labels, strict=True) if metric in own and metric in room
        ]
        if len({by_hand for _, _, by_hand in having}) == 1:
            found.setdefault((tuple(r for r, _, _ in having), tuple(who for _, who, _ in having)), []).append(metric)
    notes = [room_note(own, who, names) for (own, who), names in found.items()]
    return [f"{MAYBE_UNFAIR}{note}" for note in notes if note]


def _task_notes(results: Sequence[EvaluationResult], hashes: Sequence[Mapping[str, str] | None], labels: Sequence[str]) -> list[str]:
    """Different states of the tasks. Different dataset names have a warning of their own."""
    if len({str(r.dataset_summary.get("name", "unknown")) for r in results}) > 1:
        return []
    known = [h for h in hashes if h]
    exact = len(known) == len(results)
    checksums = [r.dataset_summary.get("checksum") for r in results]
    if not exact:
        if None not in checksums and len(set(checksums)) == 1:
            return []
        # A result file without its run: the question and the expected answer are all there is to compare.
        known = [{i.id: repr((i.prompt, i.expected_answer)) for i in r.individual_results} for r in results]
    in_all = [task for task in known[0] if all(task in own for own in known)]
    in_some = {task for own in known for task in own}
    changed = sorted(t for t in in_some if len({own[t] for own in known if t in own}) > 1)
    notes = []
    if changed:
        more = f" and {len(changed) - _SHOWN} more" if len(changed) > _SHOWN else ""
        has, isnt = ("task", "isn't") if len(changed) == 1 else ("tasks", "aren't")
        what = "" if exact else " (the question or the expected answer)"
        note = (
            f"{UNFAIR}{len(changed)} {has} {isnt} the same in every run{what}, because the task file was changed "
            f"in between: {', '.join(changed[:_SHOWN])}{more}."
        )
        if len(results) > 2:
            states = _groups([[own.get(t) for t in changed] for own in known], labels)
            note += f" Alike are: {'; '.join(who for _, who in states)}."
        notes.append(note)
    # Different counts have a warning of their own.
    if len({len(own) for own in known}) == 1 and len(in_all) < len(known[0]):
        notes.append(
            f"{UNFAIR}the runs weren't given the same tasks. Only {len(in_all)} of {len(known[0])} are in all of them."
        )
    if not notes and not exact and None not in checksums and len({len(own) for own in known}) == 1:
        notes.append(
            f"{MAYBE_UNFAIR}the task file wasn't the same (its checksum differs). The questions and the expected answers "
            "are, so something else in it was changed, such as a checklist or the order. Another order alone is still fair."
        )
    return notes


def result_notes(
    results: Sequence[EvaluationResult],
    labels: Sequence[str],
    task_hashes: Sequence[Mapping[str, str] | None] | None = None,
) -> list[str]:
    """What keeps these results from a fair comparison, one sentence each; empty if nothing does.

    ``task_hashes`` holds each run's ``record_content_sha256`` by task, where there is a stored run.
    """
    versions = [{m: metric_version_of(r, m) for m in r.aggregate_results} for r in results]
    return [
        *_version_notes(versions, labels),
        *_setting_notes([r.config or {} for r in results], versions, labels),
        *_room_notes([r.config or {} for r in results], [judge_rooms(r.metrics_used) for r in results], versions, labels),
        *_task_notes(results, task_hashes or [None] * len(results), labels),
        *_try_notes(results, labels),
    ]


def _try_notes(results: Sequence[EvaluationResult], labels: Sequence[str]) -> list[str]:
    from openbench.evaluator import halves_before_note, more_tries_note

    found = []
    for i, (result, label) in enumerate(zip(results, labels, strict=True)):
        for about in (more_tries_note, halves_before_note):
            note = next((n for j, other in enumerate(results) if j != i and (n := about([result], [other]))), None)
            if note:
                found.append(f"{MAYBE_UNFAIR}{label}: {note}")
    return found


def _rooms_of(entry: HistoryEntry) -> dict[str, int]:
    options = entry.metric_configuration.get("metric_options") or {}
    return entry.judge_max_tokens or {
        name: (options.get(name) or {}).get("max_tokens") or usual_room_before(name)
        for name in entry.result_summary if name in JUDGE_METRICS
    }


def history_notes(baseline: HistoryEntry, latest: HistoryEntry) -> list[str]:
    """The same for two entries of the history, which holds no tasks and no answers."""
    entries, labels = (baseline, latest), ("the baseline", "the latest")
    shared = [m for m in baseline.result_summary if m in latest.result_summary]
    notes: list[str] = []
    if all(e.metric_versions for e in entries):
        notes += _version_notes([{m: (e.metric_versions or {}).get(m) for m in shared} for e in entries], labels)
    elif shared and baseline.openbench_version != latest.openbench_version:
        notes.append(
            f"{MAYBE_UNFAIR}the baseline was marked by OpenBench {baseline.openbench_version} and the latest by "
            f"{latest.openbench_version}, and the history doesn't say whether the versions of the metrics were the same. "
            "If they weren't, a change can come from the marking and not from the model."
        )
    configs = [e.metric_configuration for e in entries]
    notes += _setting_notes(configs, [shared, shared], labels)
    notes += _room_notes(configs, [_rooms_of(e) for e in entries], [shared, shared], labels)
    known = "unknown" not in (baseline.dataset_checksum, latest.dataset_checksum)
    if known and baseline.dataset_checksum == latest.dataset_checksum:
        return notes  # the same tasks, also from a file with another name
    if baseline.dataset_name != latest.dataset_name:
        notes.append(f"{UNFAIR}the two are from different datasets, {baseline.dataset_name} and {latest.dataset_name}.")
    elif baseline.total_items != latest.total_items:
        notes.append(
            f"{UNFAIR}the baseline has {baseline.total_items} tasks of {baseline.dataset_name} and the latest "
            f"{latest.total_items}."
        )
    elif known:
        notes.append(
            f"{MAYBE_UNFAIR}the tasks of {baseline.dataset_name} weren't the same or came in another order (the checksum "
            "differs). Another order alone is still fair."
        )
    return notes
