"""The verdict as a report that anyone can read, in Markdown, JSON and HTML (v0.6.0).

:func:`verdict_report` reads stored runs and adds to the verdict of :mod:`openbench.verdict` what
someone needs to act on it: cost and time, the tasks on which the models differed, how the judge
was checked, warnings and provenance. :func:`render_verdict` writes the result.

* The JSON is the source of truth. It has every field of the verdict, plus ``runs``, ``spend``,
  ``differences``, ``judges``, ``review`` and ``provenance``.
* Markdown and HTML are made from one list of blocks, so they always say the same.
* Every sentence about which model did better comes from ``verdict.describe`` or, for corrected
  rates, from the judge check. This module writes none.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from itertools import combinations, zip_longest
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbench.exceptions import ConfigurationError
from openbench.itemscores import INVALID, collect_item_scores
from openbench.judge_check import FEW_TASKS
from openbench.people_verdict import (
    load_people,
    marked_by_people,
    people_sentences,
    people_warnings,
)
from openbench.performance import format_cost_amount
from openbench.provenance import arm_inputs, provenance_block
from openbench.spend import NOT_MEASURED, arm_spend
from openbench.stats import BINARY_EXACT_MAX_N
from openbench.verdict import CostView, _names, _points, decide, describe, outcomes_from_arms

if TYPE_CHECKING:
    from openbench.experiments import ExperimentManager
    from openbench.paired import ComparisonArm

FORMATS = ("markdown", "json", "html")
#: How many tasks "Where the models differed" shows.
SHOWN_TASKS = 10
JUDGE_NOT_CHECKED = "This judge hasn't been checked against people."

#: A longer question is shown by its start and its end, where the actual question often is.
_PROMPT_LENGTH = 180
_PROMPT_START = 60
_RESULT_WORDS = {"better": "better", "tied": "tied", "not_settled": "not settled"}
_REVIEW_BLOCKS = ("judge_check", "corrected_rates")
#: Warnings of a review report that are about the fine print. All others stand in the judge section.
_FINE_PRINT = {"few_differences", "no_difference_seen", "outside_0_to_1", "few_resamples", "no_judge", "mock_provider"}
#: From this many tasks on, a point that a model failed again and again is named.
_OFTEN = 3


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------


def verdict_report(
    arms: Sequence[ComparisonArm],
    manager: ExperimentManager | None,
    *,
    gap: float,
    metric: str = "checklist_solved",
    alpha: float = 0.05,
    resamples: int = 10_000,
    analysis_seed: int = 0,
    review: str | Path | None = None,
    people: str | Path | None = None,
) -> dict[str, Any]:
    """Return the verdict on stored runs with everything the report shows.

    ``manager`` reads the cost and time of the runs. ``review`` is the JSON report of people's
    marks on these runs. Costs and times cover the compared tasks only, so that every model is
    priced for the same work. A model whose cost is only partly known has no say in which tied
    model costs less.

    ``people`` is the JSON report of people's marks too, but here their marks alone decide, and
    a judge's marks aren't used. It can't be combined with ``review``.
    """
    by_hand: dict[str, Any] | None = None
    if people is not None:
        if review is not None:
            raise ConfigurationError(
                "Use either people's marks alone (--people) or the judge's marks, checked by people (--review)."
            )
        if metric != "checklist_solved":
            raise ConfigurationError(f"--people takes the place of a metric, so it can't be combined with '{metric}'.")
        by_hand = load_people(people, [a.arm_id for a in arms])
        by_hand["judges_not_used"] = _judges(arms, metric)
        arms = marked_by_people(arms, by_hand)
    outcomes, details = outcomes_from_arms(arms, metric)
    arms = sorted(arms, key=lambda a: a.arm_id)
    judges = _judges(arms, metric)
    # Read first: a wrong file is told before the tests, which can take a while.
    checked = _load_review(review, metric, [a.arm_id for a in arms], judges) if review is not None else None
    tasks = sorted(set.intersection(*({t for t, v in o.items() if v is not None} for o in outcomes.values())))
    spend = {a.arm_id: arm_spend(a, manager, metric=metric, task_ids=set(tasks) or None) for a in arms}
    costs: dict[str, CostView] = {
        arm_id: (row["cost_per_task"], row["currency"])
        for arm_id, row in spend.items()
        if row["cost_note"] is None and row["cost_per_task"] is not None and row["currency"]
    }
    payload = decide(
        outcomes, gap=gap, alpha=alpha, costs=costs, resamples=resamples,
        analysis_seed=analysis_seed, details=details,
    )
    if checked:
        checked["in_doubt"] = _in_doubt(checked["corrected_rates"], payload)
    order = [m["arm_id"] for m in payload["models"]]
    by_id = {a.arm_id: a for a in arms}
    parameters = {
        "metric": metric, "gap": payload["gap"], "alpha": payload["alpha"], "resamples": resamples,
        "review_sha256": checked["sha256"] if checked else None,
        **({"people_sha256": by_hand["sha256"]} if by_hand else {}),
    }
    if by_hand:
        # Said below in the words that fit people's marks.
        payload["warnings"] = [w for w in payload["warnings"] if w["code"] != "tasks_left_out"] + people_warnings(
            by_hand, tied=payload["outcome"] == "tied"
        )
    payload["warnings"] += _spend_warnings(payload, spend) + _mismatch(checked, payload)
    payload["sentences"] = describe(payload)  # a warning can say why no cost decides a tie
    notes = _user_notes(arms)
    return {
        **payload,
        **({"user_notes": notes} if notes else {}),
        **({"people": by_hand} if by_hand else {}),
        "runs": [
            {**by_id[a].summary(), "tasks_with_result": sum(v is not None for v in outcomes[a].values())}
            for a in order
        ],
        "spend": [spend[a] for a in order],
        "differences": _differences([by_id[a] for a in order], outcomes, tasks, metric, by_hand is not None),
        "judges": judges,
        "review": checked,
        "provenance": provenance_block(
            parameters=parameters, inputs=arm_inputs(arms), analysis_seed=analysis_seed
        ),
    }


def _warning(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _user_notes(arms: Sequence[ComparisonArm]) -> dict[str, str]:
    """What the user wrote about answers they pasted in, by run or group ID."""
    found = {}
    for arm in arms:
        sources = [ev.inference_config.get("import") for ev in arm.evaluations]
        given = [source.get("note") for source in sources if isinstance(source, dict)]
        texts = [text for text in dict.fromkeys(given) if isinstance(text, str) and text.strip()]
        if texts:
            found[arm.arm_id] = "; ".join(texts)
    return found


def _spend_warnings(
    payload: Mapping[str, Any], spend: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, str]]:
    """Say why a cost that the table shows wasn't used."""
    names = _names(payload)
    partly = [names[a] for a in names if spend[a]["cost_note"] and spend[a]["cost_per_task"] is not None]
    never = [names[a] for a in names if spend[a]["cost_note"] == NOT_MEASURED]
    if payload["outcome"] != "tied":
        return []
    out = []
    if partly:
        out.append(_warning(
            "cost_partly_known",
            f"The cost of {', '.join(partly)} is only partly known, because some answers have no price or no "
            "token counts. So it isn't used to say which model costs less.",
        ))
    if never:
        out.append(_warning(
            "cost_not_measured",
            f"The cost of {', '.join(never)} wasn't measured, because OpenBench didn't request the answers. So "
            "cost can't decide between the tied models.",
        ))
    return out


def _judges(arms: Sequence[ComparisonArm], metric: str) -> list[str]:
    """Names of the AI judges behind this metric. Empty when the metric uses none."""
    found: set[str] = set()
    for arm in arms:
        for evaluation in arm.evaluations:
            for entry in evaluation.metrics_used:
                judge = entry.get("judge") if isinstance(entry, dict) and entry.get("name") == metric else None
                if isinstance(judge, dict):
                    found.add(f"{judge.get('provider', 'unknown')}/{judge.get('model_name', 'unknown')}")
    return sorted(found)


def _differences(
    arms: Sequence[ComparisonArm],
    outcomes: Mapping[str, Mapping[str, float | None]],
    tasks: Sequence[str],
    metric: str,
    by_hand: bool = False,
) -> dict[str, Any]:
    """Tasks that some models solved and others didn't, a few from each kind of difference."""
    kinds: dict[tuple[bool, ...], list[str]] = {}
    for task in tasks:
        kind = tuple(bool(outcomes[a.arm_id][task]) for a in arms)
        if len(set(kind)) > 1:
            kinds.setdefault(kind, []).append(task)
    # One task from each kind in turn, so that no direction fills the table on its own.
    turns = zip_longest(*(kinds[k] for k in sorted(kinds, reverse=True)))
    shown = sorted([t for turn in turns for t in turn if t is not None][:SHOWN_TASKS])
    seen = {a.arm_id: collect_item_scores(a.evaluations, metric) for a in arms}
    prompts = {i.id: " ".join(i.prompt.split()) for i in arms[0].evaluations[0].individual_results}
    shared = os.path.commonprefix(list(prompts.values())) if len(prompts) > 1 else ""
    rows = []
    for task in shown:
        results = {}
        for arm in arms:
            statuses, values = seen[arm.arm_id][task].statuses, seen[arm.arm_id][task].values
            if by_hand:  # people's result is for the task as a whole, not for each repetition
                statuses, values = statuses[:1], values[:1]
            solved = bool(outcomes[arm.arm_id][task])
            results[arm.arm_id] = {
                "solved": solved,
                "solved_repetitions": sum(v == 1.0 for v in values),
                "repetitions": sum(v is not None or s == INVALID for v, s in zip(values, statuses, strict=True)),
                "unusable_reply": INVALID in statuses,
                **(_failed_points(arm, task, metric) if not solved else {"missed": [], "did_but_must_not": []}),
            }
        rows.append({
            "task_id": task, "category": seen[arms[0].arm_id][task].category,
            "prompt": _excerpt(prompts.get(task, ""), shared), "results": results,
        })
    return {
        "tasks": sum(map(len, kinds.values())),
        "kinds": [
            {"solved_by": [a.arm_id for a, yes in zip(arms, kind, strict=True) if yes], "tasks": len(kinds[kind])}
            for kind in sorted(kinds, reverse=True)
        ],
        "often_failed": [row for a in arms if (row := _often_failed(a, outcomes[a.arm_id], tasks, metric))],
        "shown": rows,
    }


def _often_failed(
    arm: ComparisonArm, outcomes: Mapping[str, float | None], tasks: Sequence[str], metric: str
) -> dict[str, Any] | None:
    """The checklist points behind more than half of the tasks that a model didn't solve, if any."""
    unsolved = [task for task in tasks if not outcomes[task]]
    failed = [_failed_points(arm, task, metric) for task in unsolved]
    missed = Counter(text for points in failed for text in set(points["missed"]))
    did = Counter(text for points in failed for text in set(points["did_but_must_not"]))
    most = max([*missed.values(), *did.values()], default=0)
    if most < _OFTEN or 2 * most <= len(unsolved):
        return None
    return {
        "arm_id": arm.arm_id, "tasks": most, "not_solved": len(unsolved),
        "missed": sorted(text for text, count in missed.items() if count == most),
        "did_but_must_not": sorted(text for text, count in did.items() if count == most),
    }


def _excerpt(prompt: str, shared: str) -> str:
    """A question short enough for a table, without the instructions that every task starts with."""
    if len(prompt) <= _PROMPT_LENGTH:
        return prompt
    skip = shared.rfind(" ") + 1  # whole words only
    rest = prompt[skip:]
    before = "... " if skip else ""
    if len(rest) <= _PROMPT_LENGTH:
        return before + rest
    start = rest[:_PROMPT_START].rsplit(" ", 1)[0]
    end = rest[-(_PROMPT_LENGTH - _PROMPT_START):].split(" ", 1)[-1]
    return f"{before}{start} ... {end}"


def _failed_points(arm: ComparisonArm, task: str, metric: str) -> dict[str, list[str]]:
    """The checklist points behind the first answer that wasn't solved."""
    for evaluation in arm.evaluations:
        for item in evaluation.individual_results:
            result = item.metrics.get(metric) if item.id == task else None
            points = result.details.get("points") if result is not None and result.score == 0.0 else None
            if isinstance(points, list):
                failed = [p for p in points if isinstance(p, dict) and p.get("kept") is False]
                return {
                    "missed": [str(p.get("text")) for p in failed if not p.get("avoid")],
                    "did_but_must_not": [str(p.get("text")) for p in failed if p.get("avoid")],
                }
    return {"missed": [], "did_but_must_not": []}


def _load_review(
    path: str | Path, metric: str, arm_ids: Sequence[str], judges: Collection[str]
) -> dict[str, Any]:
    """Read people's marks from a review report and check that they belong to these runs."""
    if not judges:
        raise ConfigurationError(
            f"--review shows how people checked an AI judge, but '{metric}' was scored without one."
        )
    target = Path(path)
    raw = target.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise ConfigurationError(f"{target} isn't a JSON file: {exc}") from exc
    # The two results may stand alone, or side by side in one report.
    places = [data, *data.values()] if isinstance(data, dict) else []
    found = {
        name: next((p for p in places if isinstance(p, dict) and p.get("analysis") == name), None)
        for name in _REVIEW_BLOCKS
    }
    check, corrected = found["judge_check"], found["corrected_rates"]
    if check is None and corrected is None:
        raise ConfigurationError(f"{target} isn't a review report: it holds no check of the judge.")
    here = set(arm_ids)
    try:
        there = {m["arm_id"] for m in corrected["models"]} if corrected else set((check or {})["by_model"])
        if there != here:
            raise ConfigurationError(
                f"{target} is about other runs ({', '.join(sorted(there))}). "
                f"Make a review report for {', '.join(arm_ids)}."
            )
        # ``openbench review report`` lists the warnings of both results and some of its own.
        whole = data if data.get("analysis") == "checklist_review" else None
        warnings = [
            _warning(str(w["code"]), str(w["message"]))
            for block in ([whole] if whole else [check, corrected]) if block for w in block["warnings"]
        ]
        review = {
            "path": str(target), "sha256": hashlib.sha256(raw).hexdigest(),
            "judge_check": check, "corrected_rates": corrected, "warnings": warnings,
        }
        # Everything the report prints is read once here, so that a damaged file fails now.
        trial = {"judges": judges, "metric": metric, "review": {**review, "in_doubt": True}}
        names = {arm_id: arm_id for arm_id in arm_ids}
        _judge_blocks(trial, names)
        _judge_details(trial, names)
        if corrected is not None:
            for a, b in combinations(sorted(here), 2):
                _in_doubt(corrected, {"pairs": [{"a": a, "b": b, "result": ""}]})
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ConfigurationError(f"{target} is a damaged review report ({type(exc).__name__}: {exc}).") from exc
    return review


def _in_doubt(corrected: Mapping[str, Any] | None, payload: Mapping[str, Any]) -> bool:
    """Whether people's marks no longer support what the verdict says about some pair.

    That is so when they put another model ahead, when a "better" could be chance after the
    correction, or when a pair that isn't "better" shows a lead that chance doesn't explain. With
    very few marked tasks nobody can say, and the judge section warns about that instead.
    """
    if not corrected or corrected["tasks_marked"] < FEW_TASKS:
        return False
    after = {(q["a"], q["b"]): q for q in corrected["pairs"]}
    for pair in payload["pairs"]:
        row = after[pair["a"], pair["b"]]
        if row["order_changed"]:
            return True
        if row["interval"] is not None:
            low, high = row["interval"]
            if (low > 0 or high < 0) != (pair["result"] == "better"):
                return True
    return False


def _mismatch(review: Mapping[str, Any] | None, payload: Mapping[str, Any]) -> list[dict[str, str]]:
    """Warn when the review started from other judge results than this verdict."""
    corrected = (review or {}).get("corrected_rates")
    if not corrected:
        return []
    names = _names(payload)
    rates = {m["arm_id"]: m["judge_rate"] for m in corrected["models"]}
    for model in payload["models"]:
        here, there = model["solved_rate"], rates[model["arm_id"]]
        if here is not None and there is not None and abs(here - there) > 1e-9:
            return [_warning(
                "review_from_other_results",
                f"The review report starts from a solved rate of {_percent(there)} for {names[model['arm_id']]}, "
                f"and this verdict from {_percent(here)}. It may count other tasks or repetitions, so read the "
                "corrected rates with care.",
            )]
    return []


# ---------------------------------------------------------------------------
# The blocks: one list for Markdown and HTML
# ---------------------------------------------------------------------------

#: ("title" | "heading" | "subheading" | "banner" | "text", text), ("verdict", first sentence, more
#: sentences ...), ("list", items), ("table", headers, rows, indexes of the numeric columns) or
#: ("details", heading, blocks), which a web page shows closed.
Block = tuple[Any, ...]


def _percent(rate: float | None) -> str:
    return "n/a" if rate is None else f"{100 * rate:.1f}".removesuffix(".0") + "%"


def _signed_points(value: float) -> str:
    return f"{100 * value:+.1f}".removesuffix(".0") if round(100 * value, 1) else "0"


def _money(amount: float | None, currency: str | None) -> str:
    """An amount with three significant digits, or two decimals from 1 upwards."""
    if amount is None:
        return "n/a"
    text = f"{amount:.2f}" if amount >= 1 or amount == 0 else format_cost_amount(float(f"{amount:.3g}"))
    if amount and float(text) == 0:
        text = f"{amount:.12f}".rstrip("0")
    return f"{text} {currency}".strip() if currency else text


def _seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f} s"


def _count(number: int, one: str, many: str | None = None) -> str:
    return f"{number:,} {one if number == 1 else many or one + 's'}"


def _shown_names(p: Mapping[str, Any]) -> dict[str, str]:
    mock = {r["arm_id"] for r in p["runs"] if r["is_mock_provider"]}
    return {a: f"{name} (mock)" if a in mock else name for a, name in _names(p).items()}


def _with_names(texts: Sequence[str], names: Mapping[str, str]) -> list[str]:
    """Put a model's name where another module wrote its run ID."""
    ids = re.compile(r"(?<![\w-])(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")(?![\w-])")
    return [ids.sub(lambda match: names[match[1]], text) for text in texts]


def _warning_lines(warnings: Sequence[Mapping[str, str]], names: Mapping[str, str]) -> list[str]:
    """Warnings as text. The notice about mock runs already stands at the top of the page."""
    return _with_names([w["message"] for w in warnings if w["code"] != "mock_provider"], names)


def _blocks(p: Mapping[str, Any]) -> list[Block]:
    names = _shown_names(p)
    out: list[Block] = [("title", "Model verdict")]
    mock = [r["arm_id"] for r in p["runs"] if r["is_mock_provider"]]
    if mock:
        out.append(("banner", f"Test data: {', '.join(names[a] for a in mock)} used the mock provider, which "
                              "is not a real model. This result says nothing about real models."))
    if p["review"] and p["review"]["in_doubt"]:
        out.append(("banner", "People checked the judge, and their marks put this result in doubt. Read "
                              "\"How the judge was checked\" before you rely on it."))
    out.append(("verdict", *describe(p)))
    scored = "marked by people with the checklist" if p.get("people") else f"scored by {p['metric']}"
    out.append(("text", f"{_count(p['tasks_compared'], 'task')} compared, {scored}. "
                        f"The gap that matters was set to {_points(p['gap'])}."))
    if p.get("suite"):  # added by openbench.suite
        when = p["suite"]["started_at"][:16].replace("T", " ")
        out.append(("text", f"Test: the suite {p['suite']['name']}, last run on {when} UTC."))
    out += _model_blocks(p, names)
    out += _more_blocks(p)
    out += _difference_blocks(p, names)
    out += _judge_blocks(p, names)
    warnings = _warning_lines(p["warnings"], names)
    if warnings:
        out += [("heading", "Warnings"), ("list", warnings)]
    out.append(("details", "Details for checking", [
        *_test_blocks(p, names), *_judge_details(p, names), *_provenance_blocks(p),
    ]))
    return out


def _model_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    runs = {r["arm_id"]: r for r in p["runs"]}
    out: list[Block] = [("heading", "The models")]
    if not p["pairs"]:
        out.append(("table", ["Model", "Run", "Tasks with a result"],
                    [[names[a], a, runs[a]["tasks_with_result"]] for a in names], {2}))
        return out + _left_out_blocks(p, names)
    marks = any(m["marks_share"] is not None for m in p["models"])
    spend = {s["arm_id"]: s for s in p["spend"]}
    rows = []
    for m in p["models"]:
        s = spend[m["arm_id"]]
        per_solved = _money(s["cost_per_solved"], s["currency"])
        if s["cost_per_solved_note"] == "none solved" and s["cost_per_task"] is not None:
            per_solved = "none solved"
        # Prices could still fill an "n/a". Nothing can fill these, so they say so.
        measured = s["cost_note"] != NOT_MEASURED
        rows.append([
            names[m["arm_id"]],
            f"{m['solved']} of {m['tasks']} ({_percent(m['solved_rate'])})",
            *([_percent(m["marks_share"])] if marks else []),
            _money(s["cost_per_task"], s["currency"]) if measured else NOT_MEASURED,
            per_solved if measured else NOT_MEASURED,
            _seconds(s["median_seconds"]) if measured or s["timed_answers"] else NOT_MEASURED,
        ])
    headers = ["Model", "Solved", *(["Marks"] if marks else []), "Cost per task", "Cost per solved task", "Typical time"]
    out.append(("table", headers, rows, set(range(1, len(headers)))))
    return out + _left_out_blocks(p, names) + _spend_notes(p, names)


def _left_out_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    items = []
    for a, c in p["left_out"].items():
        why = [_count(c["no_result"], "task") + " without a result"] if c["no_result"] else []
        if c["request_failed"]:
            why.append(_count(c["request_failed"], "task") + " with a failed request")
        items.append(f"Left out for {names[a]}: {' and '.join(why)}.")
    return [("list", items)] if items else []


def _spend_notes(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    """What someone would get wrong when reading the cost and time columns alone."""
    notes = []
    if any(r["repetitions"] > 1 for r in p["runs"]):
        notes.append("Tasks were run more than once. Cost and time count every repetition as one answer.")
    for s in p["spend"]:
        name = names[s["arm_id"]]
        if s["cost_note"] == NOT_MEASURED:
            what = "Cost" if s["timed_answers"] else "Cost and time"
            notes.append(f"{what} of {name}: not measured, because OpenBench didn't request these answers.")
        elif s["cost_note"]:
            notes.append(f"Cost of {name}: {s['cost_note']}.")
        elif "estimated" in s["token_source"]:
            notes.append(f"Cost of {name}: rough, because its token counts were estimated, not reported.")
        if s["cached_answers"] and not s["timed_answers"]:
            notes.append(f"Time of {name}: not known, because every answer came from the cache.")
        if s["arm_id"] in p.get("user_notes", {}):
            notes.append(f"Note on {name}, written by the person who added its answers and not checked: "
                         f"\"{p['user_notes'][s['arm_id']]}\"")
    judge = [f"{_money(s['judge_cost'], s['judge_currency'])} for all answers of {names[s['arm_id']]}"
             for s in p["spend"] if s["judge_cost"] is not None]
    if judge:
        notes.append(f"The judge cost {', '.join(judge)}. That comes on top of the costs above.")
    notes.append("Costs come from the prices you gave, not from an invoice. Typical time is the median per answer.")
    return [("list", notes)]


def _more_blocks(p: Mapping[str, Any]) -> list[Block]:
    more = p["more_tasks"]
    # One more task means that the plan is already met; the verdict says so in its own words.
    if not more or more["about"] <= 1:
        return []
    aim, chance = {
        "tie": ("confirming a tie between models that do equally well",
                "Such a test then gives an answer about 4 times out of 5."),
        "difference": ("finding a difference as large as the gap",
                       "If the real difference is that large, such a test then finds it about 4 times out of 5."),
    }[more["for"]]
    limit = ["A tie can only be confirmed with up to "
             f"{BINARY_EXACT_MAX_N} tasks, so with this gap it is out of reach. A wider gap needs fewer tasks."]
    return [
        ("heading", "What more tasks would settle"),
        ("list", [
            f"Tasks so far: {p['tasks_compared']:,}. More tasks needed: roughly {more['about']:,}.",
            f"What needs that many: {aim}, with a gap of {_points(p['gap'])}.",
            f"This assumes that the models keep disagreeing on about {_percent(more['assumes_disagreement'])} of "
            f"tasks. {chance}",
            "Add them in one go. Testing again after every few tasks finds a better model by luck too often.",
            *(limit if any(w["code"] == "tie_out_of_reach" for w in p["warnings"]) else []),
        ]),
    ]


def _difference_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    if not p["pairs"]:
        return []
    d = p["differences"]
    out: list[Block] = [("heading", "Where the models differed")]
    if not d["tasks"]:
        return [*out, ("text", "Nowhere: on every compared task, either all models or none solved it.")]
    out.append(("text", f"Some models solved {_count(d['tasks'], 'task')} that others didn't."
                        + (f" {len(d['shown'])} of them are shown, taken in turn from each group below."
                           if len(d["shown"]) < d["tasks"] else "")))
    out.append(("list", [
        f"Solved only by {' and '.join(names[a] for a in kind['solved_by'])}: {_count(kind['tasks'], 'task')}"
        for kind in d["kinds"]
    ]))
    for row in d["often_failed"]:
        what = [f"{label}: {'; '.join(row[key])}" for key, label in (
            ("missed", "most often missed"), ("did_but_must_not", "most often did what it must not")) if row[key]]
        out.append(("text", f"{names[row['arm_id']]} {'. It '.join(what)} "
                            f"({row['tasks']} of the {_count(row['not_solved'], 'task')} it didn't solve)."))
    ids = [m["arm_id"] for m in p["models"]]
    out.append(("table", ["Task", "Question", *(names[a] for a in ids)],
                [[r["task_id"], r["prompt"], *(_answer(r["results"][a]) for a in ids)] for r in d["shown"]], set()))
    return out


def _answer(result: Mapping[str, Any]) -> str:
    text = "solved" if result["solved"] else "not solved"
    if result["repetitions"] > 1:
        text += f" ({result['solved_repetitions']} of {result['repetitions']} times)"
    if result["solved"]:
        return text
    if result["missed"]:
        text += f". Missed: {'; '.join(result['missed'])}"
    if result["did_but_must_not"]:
        text += f". Did what it must not: {'; '.join(result['did_but_must_not'])}"
    if result["unusable_reply"] and not result["missed"] and not result["did_but_must_not"]:
        text += ". The reply was empty or unusable"
    return text


def _judge_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    if p.get("people"):
        text = [*people_sentences(p["people"])]
        unused: list[str] = p["people"]["judges_not_used"]
        if unused:
            text.append(f"The marks of the judge ({', '.join(unused)}) weren't used.")
        return [("heading", "How the answers were marked"), ("text", " ".join(text))]
    out: list[Block] = [("heading", "How the judge was checked")]
    if not p["judges"]:
        return [*out, ("text", f"No AI judge was used. {p['metric']} scores answers with a fixed rule.")]
    judge = f"Judge: {', '.join(p['judges'])}."
    if p["review"] is None:
        return [*out, ("text", f"{judge} {JUDGE_NOT_CHECKED}")]
    check, corrected = p["review"]["judge_check"], p["review"]["corrected_rates"]
    # How often the judge agreed with a person, then how often two people agreed, if two marked.
    agreement = check["sentences"][: 1 if check["person_with_person"]["agreement"] is None else 2] if check else []
    out.append(("text", " ".join([judge, *_with_names(agreement, names)])))
    if corrected:
        out.append(("text", f"People marked {corrected['tasks_marked']} of {_count(corrected['tasks'], 'task')}. "
                            "Their marks correct the judge's solved rates:"))
        out.append(("table", ["Model", "Solved, by the judge", "Solved, corrected",
                              f"{100 * corrected['confidence_level']:g}% interval"],
                    _corrected_rows(corrected, names), {1, 2, 3}))
        if p["review"]["in_doubt"]:
            # The first sentences repeat the table, one for each model. The others compare the models.
            out.append(("text", " ".join(_with_names(corrected["sentences"][len(corrected["models"]):], names))))
        elif corrected["unavailable_reason"]:
            out.append(("text", " ".join(corrected["sentences"])))
    else:
        out.append(("text", "This review report holds no corrected rates."))
    warnings = _warning_lines([w for w in p["review"]["warnings"] if w["code"] not in _FINE_PRINT], names)
    return [*out, ("list", warnings)] if warnings else out


def _review_lines(block: Mapping[str, Any]) -> list[str]:
    """What a judge check or a correction says, in its own words."""
    return [*map(str, block["sentences"]), str(block["note"])]


def _judge_details(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    """Everything the check says, for someone who wants to follow it."""
    if not p["review"]:
        return []
    blocks = [p["review"][name] for name in _REVIEW_BLOCKS if p["review"][name]]
    lines = [line for block in blocks for line in _review_lines(block)]
    fine_print = [w for w in p["review"]["warnings"] if w["code"] in _FINE_PRINT]
    return [("subheading", "The judge check"),
            ("list", [*_with_names(lines, names), *_warning_lines(fine_print, names)])]


def _corrected_rows(corrected: Mapping[str, Any], names: Mapping[str, str]) -> list[list[str]]:
    rates = {m["arm_id"]: m for m in corrected["models"]}

    def interval(row: Mapping[str, Any]) -> str:
        if row["interval"] is None:
            return "n/a"
        text = " to ".join(_percent(v) for v in row["interval"])
        return "too few marked tasks" if corrected["tasks_marked"] < FEW_TASKS else text

    return [
        [names[a], _percent(rates[a]["judge_rate"]), _percent(rates[a]["corrected_rate"]), interval(rates[a])]
        for a in names
    ]


def _test_blocks(p: Mapping[str, Any], names: Mapping[str, str]) -> list[Block]:
    if not p["pairs"]:
        return []

    def p_value(value: float | None) -> str:
        return "not tested" if value is None else "below 0.0001" if value < 1e-4 else f"{value:.3g}"

    return [
        ("subheading", "The tests"),
        ("table",
         ["A", "B", "Only A solved", "Only B solved", "B minus A, in points",
          "95% interval (approximate, not used for the result)", "p, difference", "p, tie", "Result"],
         [[names[q["a"]], names[q["b"]], q["only_a"], q["only_b"], _signed_points(q["difference"]),
           " to ".join(_signed_points(v) for v in q["interval"]), p_value(q["p_difference"]), p_value(q["p_tie"]),
           _RESULT_WORDS[q["result"]]] for q in p["pairs"]],
         {2, 3, 4, 5, 6, 7}),
        ("text", f"Difference: exact paired (McNemar) test. Tie: exact equivalence test with the gap of "
                 f"{_points(p['gap'])}. Both are Holm-adjusted for the number of pairs and count at or below "
                 f"{p['alpha']:g}. The interval is for one pair alone, so it can point another way than the result."),
    ]


def _provenance_blocks(p: Mapping[str, Any]) -> list[Block]:
    prov = p["provenance"]
    fields = [
        ("OpenBench version", "openbench_version"), ("Python", "python_version"), ("Platform", "platform"),
        ("Generated at", "generated_at"), ("Analysis seed", "analysis_seed"),
        ("Parameters SHA-256", "parameters_sha256"), ("Provider calls", "provider_calls"),
    ]
    files = [[i["arm_id"], f["path"], f["sha256"]] for i in prov["inputs"] for f in i["files"]]
    if p["review"]:
        files.append(["review", p["review"]["path"], p["review"]["sha256"]])
    if p.get("people"):
        files.append(["people's marks", p["people"]["path"], p["people"]["sha256"]])
    return [
        ("subheading", "Where the numbers come from"),
        ("table", ["Field", "Value"], [[label, prov.get(key)] for label, key in fields], set()),
        ("table", ["Run", "File", "SHA-256"], files, set()),
        ("text", prov["integrity_disclaimer"]),
    ]


# ---------------------------------------------------------------------------
# The writers
# ---------------------------------------------------------------------------

_MD_SPECIAL = re.compile(r"([\\`*\[\]<])")
_MD_LINE_START = re.compile(r"^([#>+=~-])")


def _md_cell(value: Any) -> str:
    """Text from a payload as plain Markdown text: no markup, links or HTML, on one line."""
    return _MD_SPECIAL.sub(r"\\\1", " ".join(("n/a" if value is None else str(value)).split()))


def _md(value: Any) -> str:
    """The same for the start of a line, where a few more characters are markup."""
    return _MD_LINE_START.sub(r"\\\1", _md_cell(value))


def _markdown_parts(blocks: Sequence[Block]) -> list[str]:
    from openbench.reporting_v040 import _table

    parts = []
    for kind, content, *rest in blocks:
        if kind == "table":
            parts.append("\n".join(_table([_md_cell(h) for h in content], [[_md_cell(c) for c in row] for row in rest[0]])))
        elif kind == "list":
            parts.append("\n".join(f"- {_md(item)}" for item in content))
        elif kind == "details":
            parts += [f"## {_md(content)}", *_markdown_parts(rest[0])]
        elif kind == "verdict":
            parts.append(" ".join([f"**{_md_cell(content)}**", *map(_md_cell, rest)]))
        else:
            before, after = {
                "title": ("# ", ""), "heading": ("## ", ""), "subheading": ("### ", ""), "banner": ("> **", "**"),
            }.get(kind, ("", ""))
            parts.append(f"{before}{_md(content)}{after}")
    return parts


def _html_parts(blocks: Sequence[Block]) -> list[str]:
    from openbench.html_report import _table, esc

    parts = []
    for kind, content, *rest in blocks:
        if kind == "table":
            parts.append(_table(content, rest[0], numeric=rest[1]))
        elif kind == "list":
            parts.append("<ul>" + "".join(f"<li>{esc(item)}</li>" for item in content) + "</ul>")
        elif kind == "details":
            inside = "".join(_html_parts(rest[0]))
            parts.append(f'<details><summary style="font-size:18px;font-weight:600;margin:32px 0 8px;cursor:pointer">'
                         f"{esc(content)}</summary>{inside}</details>")
        elif kind == "verdict":
            text = " ".join([f"<strong>{esc(content)}</strong>", *map(esc, rest)])
            parts.append(f'<p style="font-size:19px">{text}</p>')
        else:
            before, after = {
                "title": ("<h1>", "</h1>"), "heading": ("<h2>", "</h2>"),
                "subheading": ("<h3>", "</h3>"), "banner": ('<p class="banner">', "</p>"),
            }.get(kind, ("<p>", "</p>"))
            parts.append(f"{before}{esc(content)}{after}")
    return parts


def render_verdict(payload: Mapping[str, Any], fmt_name: str) -> str:
    """Write the result of :func:`verdict_report` as ``markdown``, ``json`` or ``html``.

    Values that look like keys or passwords are removed first, in every format.
    """
    from openbench.html_report import _page
    from openbench.reporting_v040 import REPORT_DOC_MARKDOWN, to_json
    from openbench.security import redact_sensitive_data

    if fmt_name not in FORMATS:
        raise ConfigurationError(f"Unsupported format '{fmt_name}'")
    clean = redact_sensitive_data(dict(payload))
    if fmt_name == "json":
        return to_json(clean)
    blocks = _blocks(clean)
    if fmt_name == "html":
        return _page("Model verdict", "".join(_html_parts(blocks)))
    return "\n\n".join([*_markdown_parts(blocks), REPORT_DOC_MARKDOWN]) + "\n"
