"""Planned early looks at two models' paired yes-or-no results (v0.6.0).

A test of ``N`` tasks may be looked at 3, 4 or 5 times, at points fixed before it starts, and
stops as soon as a look settles it. Testing again at the full error level after adding tasks
would give luck several chances. Here all looks together share one ``alpha``:

* **Better.** Given how many tasks the models disagreed on by each look, every disagreement of
  two equal models is a fair coin flip. The chance of having stopped by look ``j`` is computed
  exactly from that walk (integer arithmetic) and kept within ``alpha * j / K``. Error that an
  early look can't use is carried to the next one.
* **Tied.** The exact tie test (:func:`~openbench.stats.equivalence.tost_paired_binary_exact`)
  at levels that add up to ``alpha``: nine tenths for the last look, the rest shared by the
  earlier ones. A look at which no result could be a tie is not tested for one, and its share
  goes to the last look. The levels depend only on the plan, so the total holds by the union
  bound.

So a wrong "better" (models that are equal) and a wrong "tied" (a true difference at least as
large as the gap) each come up at most ``alpha`` of the time, over all looks together.

Assumptions: tasks are independent and come in random order, both models have a result for
every counted task, and the number of tasks, the looks and the gap are fixed before the first
result is seen. See ``docs/statistical_methodology.md``, section 24, for the calibration, the
limit that was missed with 2 looks, and what early looks cost.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from openbench.stats._validation import require_int
from openbench.stats.equivalence import (
    BINARY_EXACT_MAX_N,
    binary_exact_p_lower,
    binary_exact_p_upper,
)

#: Numbers of looks and tasks for which the procedure was calibrated. Others are refused.
MIN_LOOKS, MAX_LOOKS = 3, 5
MIN_TASKS, MAX_TASKS = 40, BINARY_EXACT_MAX_N
#: Largest error level. Smaller ones are for sharing 5% over several pairs of models.
MAX_ALPHA = 0.05
#: Share of ``alpha`` that the tie test keeps for the last look.
LAST_LOOK_TIE_SHARE = Fraction(9, 10)

BETTER = "better"
TIED = "tied"
CONTINUE = "continue"
NOT_SETTLED = "not_settled"


def _exact(value: float) -> Fraction:
    """The decimal number that was written, so 0.05 is exactly 1/20."""
    return Fraction(repr(float(value)))


@dataclass(frozen=True)
class LookPlan:
    """When a test is looked at, and how much error each look may use.

    ``points`` are the numbers of finished tasks at each look. ``better_levels`` are
    cumulative and ``tie_levels`` are per look; a tie level of 0 means that no result at that
    look could be a tie, so it is not tested for one.
    """

    tasks: int
    looks: int
    gap: float
    alpha: float
    points: tuple[int, ...]
    better_levels: tuple[float, ...]
    tie_levels: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tasks": self.tasks,
            "looks": self.looks,
            "gap": self.gap,
            "alpha": self.alpha,
            "points": list(self.points),
            "better_levels": list(self.better_levels),
            "tie_levels": list(self.tie_levels),
        }


@dataclass(frozen=True)
class LookResult:
    """What the looks so far support.

    ``outcome`` is ``"better"``, ``"tied"``, ``"continue"`` (go on to ``next_point`` tasks) or
    ``"not_settled"`` (the last look settled nothing). ``winner`` is ``"a"`` or ``"b"`` when
    the outcome is ``"better"``. ``steps`` has one entry per look up to the decision.
    """

    outcome: str
    winner: str | None
    look: int
    tasks_used: int
    next_point: int | None
    steps: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "winner": self.winner,
            "look": self.look,
            "tasks_used": self.tasks_used,
            "next_point": self.next_point,
            "steps": [dict(step) for step in self.steps],
        }


def plan_looks(tasks: int, looks: int, *, gap: float, alpha: float = 0.05) -> LookPlan:
    """Fix the looks before the test starts.

    ``tasks`` is the full size of the test (40 to 500), ``looks`` is 3, 4 or 5, and ``gap`` is
    the largest difference in solved rate that still counts as a tie. To compare several
    models, divide ``alpha`` by the number of pairs.
    """
    require_int("tasks", tasks)
    require_int("looks", looks)
    if not MIN_LOOKS <= looks <= MAX_LOOKS:
        raise ValueError(
            f"looks must be 3, 4 or 5, not {looks}. With 2 looks, stopping early saved too few "
            "tasks in small tests, and more than 5 looks were not studied."
        )
    if tasks < MIN_TASKS:
        raise ValueError(
            f"early looks need a test of at least {MIN_TASKS} tasks, not {tasks}. "
            "Run a smaller test in full and look at it once."
        )
    if tasks > MAX_TASKS:
        raise ValueError(
            f"early looks work for at most {MAX_TASKS} tasks, not {tasks}: "
            "a tie can't be tested exactly above that."
        )
    for name, value, top in (("gap", gap, 1.0), ("alpha", alpha, None)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number")
        if top is not None and not 0.0 < value < top:
            raise ValueError(f"{name} must lie in (0, {top:g})")
    if not 0.0 < alpha <= MAX_ALPHA:
        raise ValueError(f"alpha must be above 0 and at most {MAX_ALPHA:g}")

    points = tuple(-(-j * tasks // looks) for j in range(1, looks + 1))
    total = _exact(alpha)
    early = total * (1 - LAST_LOOK_TIE_SHARE) / (looks - 1)
    # The smallest p-value of the tie test is at least (1 - gap)^n, the chance that n tasks
    # show no disagreement when the true difference equals the gap.
    miss = 1 - _exact(gap)
    tie = [early if miss**n <= early else Fraction(0) for n in points[:-1]]
    tie.append(total - sum(tie, Fraction(0)))
    return LookPlan(
        tasks=tasks,
        looks=looks,
        gap=float(gap),
        alpha=float(alpha),
        points=points,
        better_levels=tuple(float(total * j / looks) for j in range(1, looks + 1)),
        tie_levels=tuple(float(level) for level in tie),
    )


def _stopping_differences(
    disagreements: Sequence[int], alpha: Fraction, looks: int
) -> tuple[list[int | None], Fraction]:
    """Smallest lead that stops at each look, and the exact error used so far.

    ``disagreements`` holds the cumulative number of tasks that only one model solved. A lead
    is ``abs(only_b - only_a)``. ``None`` means that no lead can stop at that look.
    ``ways[i]`` counts the flip sequences with ``i`` wins for B that have not stopped yet, and
    ``used`` counts those that have, out of ``2 ** total``.
    """
    ways, used, before = [1], 0, 0
    lines: list[int | None] = []
    for look, total in enumerate(disagreements, start=1):
        for _ in range(total - before):
            ways = [a + b for a, b in zip([0, *ways], [*ways, 0], strict=True)]
        used <<= total - before
        before = total
        allowed = alpha * look / looks * (1 << total)
        line, tail, stopped = None, 0, 0
        for losses in range((total + 1) // 2):
            tail += ways[losses] + ways[total - losses]
            if used + tail > allowed:
                break
            line, stopped = total - 2 * losses, tail
        used += stopped
        if line is not None:
            ways = [0 if abs(2 * i - total) >= line else w for i, w in enumerate(ways)]
        lines.append(line)
    return lines, Fraction(used, 1 << before)


def _is_tie(b: int, c: int, n: int, gap: float, level: float) -> bool:
    """Whether the exact tie test passes at ``level`` (a level of 0 is not tested)."""
    if level <= 0.0:
        return False
    tests = [(binary_exact_p_upper, gap), (binary_exact_p_lower, -gap)]
    if b < c:
        tests.reverse()  # the side that is harder to pass first
    for test, bound in tests:
        result = test(b, c, n, bound, decision_alpha=level)
        if result.p_value > level:
            return False
    return True


def check_looks(plan: LookPlan, counts: Sequence[tuple[int, int]]) -> LookResult:
    """Apply the plan to the looks so far.

    ``counts`` has one ``(b, c)`` per look, over **all** tasks finished by then: ``b`` tasks
    that only B solved and ``c`` that only A solved. Pass every look so far, not only the
    newest: the stopping line depends on the earlier ones. At each look "tied" is tested first
    and then "better", as in the verdict. The first look that settles the test decides, and
    results passed for later looks don't change it.
    """
    if not isinstance(plan, LookPlan):
        raise TypeError("plan must come from plan_looks")
    if not 1 <= len(counts) <= plan.looks:
        raise ValueError(f"counts must hold 1 to {plan.looks} looks, not {len(counts)}")
    last_b = last_c = last_n = 0
    for look, (point, (b, c)) in enumerate(zip(plan.points, counts, strict=False), start=1):
        require_int(f"b at look {look}", b, minimum=0)
        require_int(f"c at look {look}", c, minimum=0)
        if b < last_b or c < last_c:
            raise ValueError(f"counts are cumulative, but they go down at look {look}")
        if b - last_b + c - last_c > point - last_n:
            raise ValueError(
                f"look {look} adds {b - last_b + c - last_c} disagreements, but only "
                f"{point - last_n} tasks ran since the look before"
            )
        last_b, last_c, last_n = b, c, point

    lines, _ = _stopping_differences([b + c for b, c in counts], _exact(plan.alpha), plan.looks)
    steps: list[dict[str, Any]] = []
    outcome, winner = CONTINUE, None
    for point, (b, c), line, level in zip(plan.points, counts, lines, plan.tie_levels, strict=False):
        if _is_tie(b, c, point, plan.gap, level):
            outcome = TIED
        elif line is not None and abs(b - c) >= line:
            outcome, winner = BETTER, "b" if b > c else "a"
        steps.append(
            {
                "tasks": point,
                "only_b": b,
                "only_a": c,
                "lead_needed": line,
                "tie_level": level,
                "result": outcome,
            }
        )
        if outcome != CONTINUE:
            break
    look = len(steps)
    if outcome == CONTINUE and look == plan.looks:
        outcome = NOT_SETTLED
        steps[-1]["result"] = NOT_SETTLED
    return LookResult(
        outcome=outcome,
        winner=winner,
        look=look,
        tasks_used=plan.points[look - 1],
        next_point=plan.points[look] if outcome == CONTINUE else None,
        steps=tuple(steps),
    )
