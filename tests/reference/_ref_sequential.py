"""Independent NumPy / SciPy check of planned early looks (openbench.stats.sequential).

Everything here is exact up to floating point: it lists the paths of disagreements or the
tables of results instead of simulating. It shares no code with the production module.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom, multinomial

ALPHA = 0.05


def look_points(tasks: int, looks: int) -> list[int]:
    return [int(np.ceil(j * tasks / looks - 1e-9)) for j in range(1, looks + 1)]


def next_line(alive: np.ndarray, room: float) -> int | None:
    """Smallest lead whose two tails hold at most ``room`` of the walk that is still alive."""
    total = len(alive) - 1
    lead = np.abs(2 * np.arange(total + 1) - total)
    best = None
    for candidate in range(total, 0, -2):
        if alive[lead >= candidate].sum() > room + 1e-15:
            break
        best = candidate
    return best


def stopping_lines(path: tuple[int, ...], looks: int, alpha: float = ALPHA) -> tuple[list[int | None], float]:
    alive, before, used, lines = np.ones(1), 0, 0.0, []
    for j, total in enumerate(path, start=1):
        alive = np.convolve(alive, binom.pmf(np.arange(total - before + 1), total - before, 0.5))
        line = next_line(alive, alpha * j / looks - used)
        lines.append(line)
        if line is not None:
            hit = np.abs(2 * np.arange(total + 1) - total) >= line
            used += alive[hit].sum()
            alive = np.where(hit, 0.0, alive)
        before = total
    return lines, float(used)


def one_look_power(tasks: int, only_b: float, only_a: float, alpha: float = ALPHA) -> float:
    """Chance that the plain exact paired test on all tasks finds B better."""
    m = np.arange(tasks + 1)
    share, psi = only_b / (only_b + only_a), only_b + only_a
    # Largest number of losses for which twice the lower tail is within alpha.
    worst = binom.ppf(alpha / 2, m, 0.5)
    worst = np.where(2 * binom.cdf(worst, m, 0.5) <= alpha, worst, worst - 1)
    return float((binom.pmf(m, tasks, psi) * binom.cdf(worst, m, 1 - share)).sum())


def clearly_better_gap(tasks: int, only_a: float, power: float = 0.9) -> float:
    """The true difference that one look at all tasks finds with the given power."""
    return brentq(lambda q: one_look_power(tasks, q, only_a) - power, only_a + 1e-9, 1 - only_a) - only_a


def better_by_paths(tasks: int, looks: int, only_b: float, only_a: float) -> dict[str, float]:
    """Chance to find B, to call A better, and the share of tasks saved, over all paths."""
    points = look_points(tasks, looks)
    steps = [b - a for a, b in zip([0, *points], points, strict=False)]
    psi, share = only_b + only_a, only_b / (only_b + only_a)
    counts = [binom.pmf(np.arange(s + 1), s, psi) for s in steps]
    flips = {q: [binom.pmf(np.arange(d + 1), d, q) for d in range(max(steps) + 1)] for q in (0.5, share)}
    found, wrong, stopped = 0.0, 0.0, np.zeros(looks)

    def visit(j: int, before: int, used: float, null: np.ndarray, real: np.ndarray, weight: float) -> None:
        nonlocal found, wrong
        for d in range(steps[j] + 1):
            w = weight * counts[j][d]
            if w < 1e-13:
                continue
            total = before + d
            null_now, real_now = np.convolve(null, flips[0.5][d]), np.convolve(real, flips[share][d])
            line = next_line(null_now, ALPHA * (j + 1) / looks - used)
            wins = 2 * np.arange(total + 1) - total
            hit = np.abs(wins) >= (line if line is not None else total + 1)
            found += w * real_now[hit & (wins > 0)].sum()
            wrong += w * real_now[hit & (wins < 0)].sum()
            stopped[j] += w * real_now[hit].sum()
            if j + 1 < looks:
                visit(j + 1, total, used + null_now[hit].sum(),
                      np.where(hit, 0.0, null_now), np.where(hit, 0.0, real_now), w)

    visit(0, 0, 0.0, np.ones(1), np.ones(1), 1.0)
    going = 1 - np.concatenate([[0.0], np.cumsum(stopped)[:-1]])
    return {"found": found, "wrong_way": wrong, "saving": 1 - float((going * steps).sum()) / tasks}


def step_table(n: int, only_b: float, only_a: float) -> np.ndarray:
    """P(b, c) after n tasks."""
    b, c = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    ok = b + c <= n
    x = np.stack([np.where(ok, b, 0), np.where(ok, c, 0), np.where(ok, n - b - c, n)], axis=-1)
    return np.where(ok, multinomial.pmf(x, n, [only_b, only_a, 1 - only_b - only_a]), 0.0)


def tied_over_looks(points: tuple[int, ...], regions: list[np.ndarray], only_b: float, only_a: float) -> float:
    """Chance that some look lands in its tie region."""
    going, before, hit = np.ones((1, 1)), 0, 0.0
    for n, region in zip(points, regions, strict=True):
        step = step_table(n - before, only_b, only_a)
        new = np.zeros((n + 1, n + 1))
        for (i, j), p in np.ndenumerate(going):
            if p > 0:
                new[i : i + step.shape[0], j : j + step.shape[1]] += p * step
        hit += new[region].sum()
        going, before = np.where(region, 0.0, new), n
    return hit
