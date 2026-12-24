"""Results that ``analyze`` and ``rank`` leave out, and what they could change (v0.6.0).

A model can lack a result for an item: the request failed, or a judge gave no mark. Both commands
compare the other items only. That is fair when results are missing by chance. When they are missing
where a model did badly, the wrong model can come out ahead. So a difference that was found is tested
once more with every missing result counted against it, and a warning says so if it doesn't hold.

No number of the report depends on this. ``openbench verdict`` holds such a result back instead, see
:func:`openbench.verdict.pair_counts`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from openbench.itemscores import ABSENT, INVALID, MISSING, VALID, ItemObservation

#: The code of the warning, in the ``warnings`` of a comparison or a ranking.
MISSING_COULD_CHANGE = "missing_results_could_change_this"

_UNKNOWN = (-math.inf, math.inf)


@dataclass(frozen=True)
class ItemRange:
    """The lowest and the highest score that an item can have for one model."""

    low: float
    high: float
    #: Some or all of the repetitions have no usable result.
    gap: bool
    #: None has one, so the item is left out.
    empty: bool


def item_range(seen: ItemObservation | None, *, limits: tuple[float, float], broken: float | None, policy: str) -> ItemRange:
    """The range of an item's mean. ``broken`` is the score of an empty or broken reply, if that is known."""
    if seen is None:
        return ItemRange(*limits, gap=True, empty=True)
    low, high, gaps, valid = [], [], 0, 0
    for value, status in zip(seen.values, seen.statuses, strict=True):
        if status == ABSENT:
            continue
        if status == VALID and value is not None:
            low.append(value)
            high.append(value)
            valid += 1
            continue
        if policy != "complete_case" and status in (MISSING, INVALID):  # the user chose to count them as 0
            low.append(0.0)
            high.append(0.0)
            valid += 1
            continue
        gaps += 1
        known = broken if status == INVALID else None
        low.append(limits[0] if known is None else known)
        high.append(limits[1] if known is None else known)
    return ItemRange(math.fsum(low) / len(low), math.fsum(high) / len(high), gap=gaps > 0, empty=valid == 0)


@dataclass(frozen=True)
class PairGaps:
    """Two models and the items they were both asked, with the range of each score."""

    a: str
    b: str
    ids: tuple[str, ...]
    range_a: tuple[ItemRange, ...]
    range_b: tuple[ItemRange, ...]
    #: Items that were left out although both models have a result, because a third model has none.
    left_out_for_others: int = 0

    @property
    def any(self) -> bool:
        return self.left_out_for_others > 0 or any(x.gap or y.gap for x, y in zip(self.range_a, self.range_b, strict=True))

    def against(self, winner: str) -> tuple[list[float], list[float]]:
        """The scores of ``a`` and ``b`` with every gap filled against ``winner``."""
        if winner == self.a:
            return [x.low for x in self.range_a], [y.high for y in self.range_b]
        return [x.high for x in self.range_a], [y.low for y in self.range_b]


def pair_gaps(
    a: str,
    b: str,
    seen: Mapping[str, Mapping[str, ItemObservation]],
    items: Sequence[str],
    *,
    score_kind: str,
    higher_is_better: bool,
    policy: str = "complete_case",
    never_answered: Collection[str] = (),
    left_out: Collection[str] = (),
) -> PairGaps:
    """``seen`` holds the results by model and item. ``left_out`` names items left out for any model."""
    # Every metric of these two kinds scores between 0 and 1.
    limits = (0.0, 1.0) if score_kind in ("binary", "bounded_continuous") else _UNKNOWN
    broken = 0.0 if higher_is_better and limits != _UNKNOWN else None
    ids = [i for i in items if i not in never_answered]
    ranges = {
        m: tuple(item_range(seen[m].get(i), limits=limits, broken=broken, policy=policy) for i in ids) for m in (a, b)
    }
    others = sum(
        i in left_out and not x.empty and not y.empty for i, x, y in zip(ids, ranges[a], ranges[b], strict=True)
    )
    return PairGaps(a, b, tuple(ids), ranges[a], ranges[b], others)


def worst_p(
    gaps: PairGaps, winner: str, test: Callable[[list[float], list[float], tuple[str, ...]], float | None]
) -> tuple[float, bool]:
    """The p-value with every gap against ``winner``, and whether the other one is then ahead.

    ``test`` gets the scores of ``a`` and ``b`` and the items. The p-value only grows when the winner
    does worse on an item or the other one better, so this case stands for all of them.
    """
    of_a, of_b = gaps.against(winner)
    lead = math.fsum(of_a) - math.fsum(of_b) if winner == gaps.a else math.fsum(of_b) - math.fsum(of_a)
    if not math.isfinite(lead) or lead < 0:
        return 1.0, True
    if lead == 0:
        return 1.0, False
    p = test(of_a, of_b, gaps.ids)
    return (1.0 if p is None else p), False


def warning(
    gaps: PairGaps,
    *,
    winner: str | None,
    turns: bool,
    names: Mapping[str, str],
    score_kind: str,
    higher_is_better: bool,
    verdict_can: bool,
    name_pair: bool = False,
) -> dict[str, Any]:
    """Say what was left out and what it could change. ``winner`` is ``None`` for "equivalent"."""
    a, b = names[gaps.a], names[gaps.b]
    total = len(gaps.ids)
    pairs = list(zip(gaps.range_a, gaps.range_b, strict=True))
    left_out = sum(x.empty or y.empty for x, y in pairs)
    partly = sum((x.gap or y.gap) and not (x.empty or y.empty) for x, y in pairs)
    lacking = [n for n, own in ((gaps.a, gaps.range_a), (gaps.b, gaps.range_b)) if any(r.gap for r in own)]
    who = " or ".join(names[n] for n in lacking)
    parts = []
    if left_out:
        parts.append(f"{left_out} of {total} items are left out, because {who} has no result for them.")
        if partly:
            parts.append(f"For {partly} more, only some repetitions have one.")
    elif partly:
        parts.append(f"For {partly} of {total} items, {who} has a result for only some repetitions.")
    if gaps.left_out_for_others:
        also = "more" if left_out else f"of {total}"
        parts.append(f"{gaps.left_out_for_others} {also} items are left out, because another model has no result for them.")
    if winner is None:
        parts.append("Depending on those, the two may not be equivalent.")
    else:
        # Which way the gaps would have to fall, if they are all with one of the two.
        if len(lacking) == 1 and not gaps.left_out_for_others:
            own = lacking[0] == winner
            if score_kind == "binary" and higher_is_better:
                condition = f"If those are the ones it got {'wrong' if own else 'right'}"
            else:
                condition = f"If its scores there are {'low' if own else 'high'}"
        else:
            condition = "Depending on those"
        parts.append(f"{condition}, the result can turn around." if turns
                     else f"{condition}, the difference could be no more than chance.")
    if verdict_can:
        parts.append("`openbench verdict` takes that into account.")
    text = " ".join(parts)
    entry = {"code": MISSING_COULD_CHANGE, "message": f"{a} and {b}: {text}" if name_pair else text}
    return {**entry, "models": [gaps.a, gaps.b]} if name_pair else entry


def names_with_ids(arms: Sequence[Any]) -> dict[str, str]:
    """Each model by its name, with the run it is from: ``model-b (run_12ab)``."""
    return {arm.arm_id: arm.label if arm.label == arm.arm_id else f"{arm.label} ({arm.arm_id})" for arm in arms}
