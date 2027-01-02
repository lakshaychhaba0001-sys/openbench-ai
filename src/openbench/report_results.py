"""A folder of web pages with what someone's own stored runs showed (v0.6.0, issue #93).

:func:`results_report` puts stored runs into one table per dataset and metric and ranks each table
with :func:`openbench.ranking.rank_arms`. :func:`render_results` writes the pages and
:func:`write_pages` stores them.

* A table never shows one bare order. Every model has a range of places, and the sentence above the
  table says that some models did better than others only where the tests separate **every** pair.
* The pages say what these runs showed on these tasks, never which model is best in general.
* They are made to be shared: no prompts, answers, system prompts or file paths are on them. They
  have no scripts and load nothing from anywhere. Building them calls no model and sends nothing.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shlex
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from openbench.exceptions import ConfigurationError
from openbench.filewrite import is_link, write_text
from openbench.gaps import MISSING_COULD_CHANGE
from openbench.itemscores import (
    INVALID,
    MISSING,
    collect_item_scores,
    metric_higher_is_better,
    metric_score_kind,
    metric_version_of,
    unsolved_score_of,
)
from openbench.paired import _generation_view, check_compatibility, unusable_answers
from openbench.provenance import provenance_block
from openbench.ranking import rank_arms
from openbench.report_verdict import _count, _judges, _percent, _warning_lines
from openbench.security import redact_sensitive_data, validate_safe_output_path
from openbench.stats.bootstrap import bootstrap_mean_ci
from openbench.verdict import CLOSING_SENTENCE, _join, _names

if TYPE_CHECKING:
    from openbench.paired import ComparisonArm

CONFIDENCE_LEVEL = 0.95
#: Settings that a model page shows. A system prompt or an endpoint can be private, so neither is here.
SETTINGS = ("temperature", "top_p", "max_tokens", "seed")
#: Marks the files that :func:`write_pages` may replace or remove.
MARKER = "<!-- openbench results page -->"

_FEW_TASKS = 30
#: Up to this many models are named in a sentence.
_NAMED = 4
#: Lets a checksum or a long command break on a narrow screen.
_WRAP = "overflow-wrap:anywhere"
#: The defaults of ``openbench rank``. The command under a table names only what differs from them.
_DEFAULTS: dict[str, Any] = {"alpha": 0.05, "resamples": 10_000, "seed": 0}
_LEFT_OUT = ("request_failed", "empty_or_unusable", "no_score")


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------


def results_report(
    arms: Sequence[ComparisonArm],
    *,
    metrics: Sequence[str] | None = None,
    alpha: float = 0.05,
    resamples: int = 10_000,
    analysis_seed: int = 0,
) -> dict[str, Any]:
    """Return everything the pages show, as plain data.

    Runs share a table when they answered the same tasks of the same dataset and were scored in the
    same way. Without ``metrics``, every metric that a run was scored with gets a table.
    """
    arms = sorted(arms, key=lambda a: a.arm_id)
    if not arms:
        raise ConfigurationError("A results page needs at least one stored run")
    if not 0.0 < alpha < 0.5:
        raise ConfigurationError("alpha must be a number above 0 and below 0.5")
    _check_runs_used_once(arms)
    if not any(has_scores(a) for a in arms):
        raise ConfigurationError("These runs have no scores, so there is nothing to show yet.")
    computed = {a.arm_id: _computed(a) for a in arms}
    every = list(dict.fromkeys(m for a in arms for m in computed[a.arm_id]))
    unknown = [m for m in metrics or () if m not in every]
    if unknown:
        raise ConfigurationError(
            f"No run was scored with {', '.join(unknown)}. These runs have: {', '.join(every) or 'no metric'}."
        )
    chosen = list(dict.fromkeys(metrics)) if metrics else every

    by_dataset: dict[tuple[str, ...], list[ComparisonArm]] = {}
    for arm in arms:
        by_dataset.setdefault(_dataset_key(arm), []).append(arm)
    datasets = []
    for members in sorted(by_dataset.values(), key=lambda m: (*_dataset_key(m[0], names=True), m[0].arm_id)):
        tables = [
            _table_data(table, metric, apart, alpha=alpha, resamples=resamples, analysis_seed=analysis_seed)
            for metric in chosen
            for table, apart in _tables([a for a in members if metric in computed[a.arm_id]], metric)
        ]
        if tables:
            datasets.append({**_dataset(members[0]), "tables": tables})
    shown = {r["arm_id"] for d in datasets for t in d["tables"] for r in t["rows"]}
    parameters = {
        "metrics": chosen, "alpha": alpha, "confidence_level": CONFIDENCE_LEVEL, "resamples": resamples,
    }
    return {
        "schema_version": "0.6.0",
        "analysis": "results_page",
        "runs": [_run(a) for a in arms],
        "runs_without_a_table": [a.arm_id for a in arms if a.arm_id not in shown],
        "datasets": datasets,
        "parameters": parameters,
        "provenance": provenance_block(
            parameters=parameters,
            inputs=[{"arm_id": a.arm_id, "input_sha256": list(a.input_sha256)} for a in arms],
            analysis_seed=analysis_seed,
        ),
    }


def has_scores(arm: ComparisonArm) -> bool:
    """Whether a metric or a judge scored any answer. Marks that people gave aren't stored in a run."""
    return any(item.metrics for ev in arm.evaluations for item in ev.individual_results)


def _check_runs_used_once(arms: Sequence[ComparisonArm]) -> None:
    """A run that is also part of a repeat group would stand against itself."""
    owner: dict[str, str] = {}
    for arm in arms:
        for run_id in {str(r.get("run_id")) for r in arm.run_records} or {arm.arm_id}:
            if run_id in owner:
                raise ConfigurationError(f"{run_id} is part of both {owner[run_id]} and {arm.arm_id}. Name only one of them.")
            owner[run_id] = arm.arm_id


def _computed(arm: ComparisonArm) -> list[str]:
    """Metrics that every repetition was scored with, in the order of the run."""
    first, *others = arm.evaluations
    return [m for m in first.aggregate_results if all(m in ev.aggregate_results for ev in others)]


def _dataset(arm: ComparisonArm) -> dict[str, Any]:
    ev = arm.evaluations[0]
    return {
        "name": str(ev.dataset_summary.get("name")),
        "version": ev.dataset_summary.get("version"),
        "sha256": ev.dataset_summary.get("checksum"),
        "tasks": len({i.id for e in arm.evaluations for i in e.individual_results}),
    }


def _dataset_key(arm: ComparisonArm, *, names: bool = False) -> tuple[str, ...]:
    """What has to be the same for runs to share a table: the content, and which tasks were run."""
    data = _dataset(arm)
    tasks = sorted({i.id for ev in arm.evaluations for i in ev.individual_results})
    content = data["sha256"] or f"{data['name']}|{data['version']}"
    key = (str(content), hashlib.sha256(json.dumps(tasks).encode("utf-8")).hexdigest())
    return (data["name"], str(data["version"]), *key) if names else key


def same_tasks(arms: Sequence[ComparisonArm]) -> bool:
    """Whether all runs answered the same tasks of the same dataset."""
    return len({_dataset_key(a) for a in arms}) == 1


def _tables(arms: Sequence[ComparisonArm], metric: str) -> list[tuple[list[ComparisonArm], list[str]]]:
    """Split runs that were scored in different ways, and say why each table stands alone."""
    tables: list[tuple[list[ComparisonArm], list[str]]] = []
    for arm in arms:
        reasons: list[str] = []
        for members, _ in tables:
            hard = [e["message"] for m in members for e in check_compatibility(m, arm, [metric], []).hard]
            if not hard:
                members.append(arm)
                break
            reasons += hard
        else:
            tables.append(([arm], list(dict.fromkeys(reasons))))
    return tables


def _table_data(
    arms: Sequence[ComparisonArm], metric: str, apart: list[str], *, alpha: float, resamples: int, analysis_seed: int
) -> dict[str, Any]:
    seen = {a.arm_id: collect_item_scores(a.evaluations, metric) for a in arms}
    unsolved = unsolved_score_of(metric)
    scores = {
        a: {t: s for t, o in by_task.items() if (s := o.score(unsolved)) is not None} for a, by_task in seen.items()
    }
    compared = set.intersection(*(set(s) for s in scores.values()))
    higher = metric_higher_is_better(metric)
    table: dict[str, Any] = {
        "metric": metric,
        "metric_version": metric_version_of(arms[0].evaluations[0], metric),
        "score_kind": metric_score_kind(metric),
        "higher_is_better": higher,
        "judges": _judges(arms, metric),
        "scored_differently_because": apart,
        "tasks_compared": len(compared) if len(arms) > 1 else None,
        "compared": len(arms) > 1 and len(compared) > 1,
        "groups": [],
        "warnings": [],
        "missing_results": [],
        "command": None,
    }
    left_out = {a: _left_out(by_task.values(), unsolved) for a, by_task in seen.items()}
    # Refused, empty and broken answers, with the reasons that the provider gave (v0.6.1).
    not_solved = {a.arm_id: [text for _, text in unusable_answers(a, counts=unsolved is not None)] for a in arms}
    if not table["compared"]:
        rows = []
        for arm_id, by_task in scores.items():
            interval = None
            if by_task:
                interval = bootstrap_mean_ci(
                    [by_task[t] for t in sorted(by_task)], confidence_level=CONFIDENCE_LEVEL, resamples=resamples,
                    analysis_seed=analysis_seed, metric=f"rank_mean|{metric}", arm_a=arm_id,
                )
            rows.append({
                "arm_id": arm_id,
                "score": math.fsum(by_task.values()) / len(by_task) if by_task else None,
                "interval": None if interval is None or interval.lower is None else [interval.lower, interval.upper],
                "tasks_scored": len(by_task), "places": None, "did_better_than": [], "not_settled_against": [],
                "left_out": left_out[arm_id], "not_solved": not_solved[arm_id],
            })
        return {**table, "rows": rows}

    ranking = rank_arms(
        arms, metric, alpha=alpha, confidence_level=CONFIDENCE_LEVEL, resamples=resamples, analysis_seed=analysis_seed,
    )
    # The ranking puts the highest score first. If lower is better, everything is read from the other end.
    beaten, beaten_by = "significantly_better_than", "significantly_worse_than"
    models = ranking["models"]
    if not higher:
        beaten, beaten_by, models = beaten_by, beaten, models[::-1]
    everyone = [m["model"] for m in models]
    better = {m["model"]: set(m[beaten]) for m in models}
    rows: list[dict[str, Any]] = [
        {
            "arm_id": m["model"],
            "score": m["mean"],
            "interval": [m["mean_confidence_interval"]["lower"], m["mean_confidence_interval"]["upper"]],
            "tasks_scored": ranking["items"],
            "places": [1 + len(m[beaten_by]), len(models) - len(m[beaten])],
            "did_better_than": [a for a in everyone if a in better[m["model"]]],
            "not_settled_against": [
                a for a in everyone if a != m["model"] and a not in better[m["model"]] and m["model"] not in better[a]
            ],
            "left_out": left_out[m["model"]],
            "not_solved": not_solved[m["model"]],
        }
        for m in models
    ]
    command = ["openbench", "rank", "--runs", *(a.arm_id for a in arms), "--metric", metric]
    for option, value in (("alpha", alpha), ("resamples", resamples), ("seed", analysis_seed)):
        if value != _DEFAULTS[option]:
            command += [f"--{option}", str(value)]
    warnings = {
        (w["code"], w["message"]): None for pair in ranking["compatibility"] for w in pair["warnings"]
        if w["code"] not in ("answers_empty", "answers_broken")  # each row has them
    }
    return {
        **table,
        "rows": rows,
        "groups": _groups(everyone, better),
        "warnings": [{"code": code, "message": message} for code, message in warnings],
        "missing_results": [w for w in ranking["warnings"] if w["code"] == MISSING_COULD_CHANGE],
        "command": shlex.join(command),
    }


def _groups(order: Sequence[str], better: Mapping[str, set[str]]) -> list[list[str]]:
    """Split the order only where every model before the split did better than every model after it."""
    groups: list[list[str]] = [[]]
    for i, arm_id in enumerate(order):
        if i and all(set(order[i:]) <= better[a] for a in order[:i]):
            groups.append([])
        groups[-1].append(arm_id)
    return groups


def _left_out(observations: Iterable[Any], unsolved: float | None) -> dict[str, int]:
    """Why tasks of one run have no score."""
    counts = dict.fromkeys(_LEFT_OUT, 0)
    for seen in observations:
        if seen.score(unsolved) is None:
            why = 0 if MISSING in seen.statuses else 1 if INVALID in seen.statuses else 2
            counts[_LEFT_OUT[why]] += 1
    return counts


def _run(arm: ComparisonArm) -> dict[str, Any]:
    identity = arm.model_identity
    view, evaluation = _generation_view(arm), arm.evaluations[0]
    records = arm.run_records or [{} for _ in arm.evaluations]
    return {
        "arm_id": arm.arm_id,
        "label": arm.label,
        **identity,
        "page": _page_name(identity),
        "is_mock_provider": arm.is_mock,
        "dataset": _dataset(arm),
        "settings": {k: view.get(k) for k in SETTINGS},
        **({"left_out": sorted(left_out)} if (left_out := (evaluation.inference_config or {}).get("left_out")) else {}),
        "has_system_prompt": bool((evaluation.inference_config or {}).get("system_prompt")),
        "metrics": {m: metric_version_of(evaluation, m) for m in _computed(arm)},
        "members": [
            {
                "run_id": r.get("run_id") or arm.arm_id,
                "status": r.get("status"),
                "started_at": r.get("started_at") or ev.evaluation_timestamp,
                "openbench_version": ev.project_version,
                "evaluation_sha256": digest,
            }
            for r, ev, digest in zip(records, arm.evaluations, arm.input_sha256, strict=True)
        ],
    }


def _page_name(identity: Mapping[str, Any]) -> str:
    """A file name that is safe everywhere, and different for every model."""
    name = str(redact_sensitive_data(str(identity["model_name"])))
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower())[:40].strip("-") or "model"
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return f"models/{slug}-{digest[:8]}.html"


# ---------------------------------------------------------------------------
# The pages
# ---------------------------------------------------------------------------


def render_results(report: Mapping[str, Any]) -> dict[str, str]:
    """Write the result of :func:`results_report` as ``{file name: HTML}``, with ``index.html`` first.

    Values that look like keys or passwords are removed first.
    """
    p = redact_sensitive_data(dict(report))
    tables = [(d, t) for d in p["datasets"] for t in d["tables"]]
    runs = {r["arm_id"]: r for r in p["runs"]}
    pages = {"index.html": _index(p, tables, runs)}
    for page in dict.fromkeys(r["page"] for r in p["runs"]):
        pages[page] = _model_page([r for r in p["runs"] if r["page"] == page], tables)
    return pages


def _esc(value: Any) -> str:
    from openbench.html_report import esc

    return esc(value)


def _link(target: str, text: Any) -> str:
    # The shared page style has no color for links, and the browser's own blue is hard to read on a dark page.
    return f'<a style="color:var(--accent)" href="{_esc(target)}">{_esc(text)}</a>'


def _anchor(arm_id: str) -> str:
    return quote(arm_id, safe="")


def _grid(headers: Sequence[str], rows: Sequence[Sequence[str]], numeric: set[int]) -> str:
    """Like ``html_report._table``, for cells that already are HTML, such as links."""
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    open_tag = {True: '<td class="num">', False: "<td>"}
    body = "".join(
        "<tr>" + "".join(f"{open_tag[i in numeric]}{c}</td>" for i, c in enumerate(row)) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _list(items: Sequence[str]) -> str:
    return "<ul>" + "".join(f"<li>{_esc(i)}</li>" for i in items) + "</ul>" if items else ""


def _document(title: str, body: str) -> str:
    from openbench.html_report import _page

    return _page(title, f"{MARKER}{body}")


def _shown(rows: Sequence[Mapping[str, Any]], runs: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Names for one table. Two runs of one model are told apart by their run ID."""
    names = _names({"models": [{"arm_id": r["arm_id"], "label": str(runs[r["arm_id"]]["label"])} for r in rows]})
    return {a: f"{n} (mock)" if runs[a]["is_mock_provider"] else n for a, n in names.items()}


def _score_format(table: Mapping[str, Any]) -> Callable[[float | None], str]:
    """Percent for scores that run from 0 to 1, and the plain number for a metric that doesn't say."""
    if table["score_kind"] in ("binary", "bounded_continuous"):
        return _percent
    return lambda value: "not measured" if value is None else f"{value:.4g}"


def _interval(table: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    if row["interval"] is None or row["interval"][0] is None:
        return "not known"
    low, high = row["interval"]
    return "not known: all tasks scored alike" if low == high else " to ".join(map(_score_format(table), (low, high)))


def _ordinal(number: int) -> str:
    ending = "th" if number % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{ending}"


def _places(row: Mapping[str, Any]) -> str:
    low, high = row["places"]
    if low == high:
        return _ordinal(low)
    return f"{_ordinal(low)} {'or' if high == low + 1 else 'to'} {_ordinal(high)}"


def _mock_banner(names: Sequence[str]) -> str:
    if not names:
        return ""
    return (f'<p class="banner">Test data: {_esc(_join(names))} used the mock provider, which is not a real model. '
            "These scores say nothing about real models.</p>")


def _missing(warnings: Iterable[Mapping[str, Any]], about: str = "") -> str:
    """What the tasks that are left out could change, in the words of ``openbench rank``."""
    texts = [re.sub("`([^`]+)`", r"<code>\1</code>", _esc(f"{about}{w['message']}")) for w in warnings]
    return "".join(f'<p class="banner">{text}</p>' for text in texts)


def _index(
    p: Mapping[str, Any], tables: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    runs: Mapping[str, Mapping[str, Any]],
) -> str:
    dates = sorted(str(m["started_at"])[:10] for r in p["runs"] for m in r["members"] if m["started_at"])
    when = "" if not dates else f" on {dates[0]}" if dates[0] == dates[-1] else f" from {dates[0]} to {dates[-1]}"
    models = len({r["page"] for r in p["runs"] if r["arm_id"] not in p["runs_without_a_table"]})
    out = [
        "<h1>What these runs showed</h1>",
        _mock_banner(sorted({str(r["label"]) for r in p["runs"] if r["is_mock_provider"]})),
        f"<p>Scores of {_count(models, 'model')} on {_count(len(p['datasets']), 'dataset')}, "
        f"run{_esc(when)}. {_esc(CLOSING_SENTENCE)} So this page doesn't say which model is best in general.</p>",
    ]
    number = 0
    for d in p["datasets"]:
        out.append(f"<h2>{_esc(d['name'])}</h2>")
        out.append(f'<p class="meta" style="{_WRAP}">{_count(d["tasks"], "task")} · version {_esc(d["version"])} · '
                   f'SHA-256 <code>{_esc(d["sha256"])}</code></p>')
        for t in d["tables"]:
            number += 1
            out.append(_metric_section(t, number, runs, p["parameters"]["alpha"]))
    if p["runs_without_a_table"]:
        out.append(_list([f"{a} has none of the metrics shown here." for a in p["runs_without_a_table"]]))
    if any(t["compared"] for _, t in tables):
        out.append("<h2>How to read the tables</h2>" + _list([
            "Possible place: where a model may stand once luck is taken into account. \"1st to 3rd\" means that "
            "these runs can't tell whether it comes first, second or third.",
            "Not settled yet against: the models it couldn't be told apart from. That doesn't make them equal. "
            "Often there are too few tasks to tell.",
            "95% interval: how far the score could move with other tasks like these. Whether two models differ is "
            "tested task by task, so overlapping intervals don't settle it.",
            "Each table is tested on its own. The more tables there are, the likelier it is that one shows a "
            "difference by luck.",
        ]))
    out.append("<h2>Models and runs</h2>" + _grid(
        ["Model", "Provider", "Version", "Run", "Dataset", "Date"],
        [[_link(r["page"], str(r["label"]) + (" (mock)" if r["is_mock_provider"] else "")),
          _esc(r["model_provider"]), _esc(r["model_version"]),
          _link(f"{r['page']}#{_anchor(r['arm_id'])}", r["arm_id"]), _esc(r["dataset"]["name"]),
          _esc(str(r["members"][0]["started_at"])[:10])] for r in p["runs"]], set(),
    ))
    out.append(_provenance(p["provenance"]))
    return _document("What these runs showed", "".join(out))


def _provenance(prov: Mapping[str, Any]) -> str:
    from openbench.html_report import _provenance as fields

    return fields(dict(prov)) + f"<p>{_esc(prov['integrity_disclaimer'])}</p>"


def _metric_section(t: Mapping[str, Any], number: int, runs: Mapping[str, Mapping[str, Any]], alpha: float) -> str:
    names = _shown(t["rows"], runs)
    score = _score_format(t)

    def cells(row: Mapping[str, Any]) -> list[str]:
        """Model, score and run. The score leads to the run behind it."""
        run = f"{runs[row['arm_id']]['page']}#{_anchor(row['arm_id'])}"
        return [_link(runs[row["arm_id"]]["page"], names[row["arm_id"]]), _link(run, score(row["score"])),
                _esc(_interval(t, row)), _link(run, row["arm_id"])]

    out = [f'<h3 id="table-{number}">{_esc(t["metric"])}</h3>']
    if t["compared"]:
        first, *more = _result(t, names)
        out.append("<p>" + " ".join([f"<strong>{_esc(first)}</strong>", *map(_esc, more)]) + "</p>")
        out.append(_missing(t["missing_results"]))
        rows = []
        for row in t["rows"]:
            model, value, interval, run = cells(row)
            others = row["not_settled_against"]
            against = "all others" if len(others) == len(t["rows"]) - 1 > 1 else ", ".join(names[a] for a in others)
            rows.append([model, _places(row), value, interval, _esc(against or "none"), run])
        headers = ["Model", "Possible place", "Score", "95% interval", "Not settled yet against", "Run"]
        out.append(_grid(headers, rows, {2, 3}))
    else:
        rows = []
        for row in t["rows"]:
            model, value, interval, run = cells(row)
            rows.append([model, value, interval, _esc(row["tasks_scored"]), run])
        out.append(_grid(["Model", "Score", "95% interval", "Tasks with a score", "Run"], rows, {1, 2, 3}))
    out.append(_list(_notes(t, names, alpha)))
    if t["command"]:
        out.append(f'<p class="meta" style="{_WRAP}">The same numbers in a terminal: <code>{_esc(t["command"])}</code></p>')
    return "".join(out)


def _some(arm_ids: Sequence[str], names: Mapping[str, str], many: str) -> str:
    return _join([names[a] for a in arm_ids]) if len(arm_ids) <= _NAMED else many


def _result(t: Mapping[str, Any], names: Mapping[str, str]) -> list[str]:
    """What the tests support, in sentences like those of the verdict."""
    groups, better = t["groups"], {row["arm_id"]: row["did_better_than"] for row in t["rows"]}
    if len(groups) == 1 and not any(better.values()):
        return ["Not settled yet: these runs don't show that any of these models did better than another."]
    out = []
    for i, group in enumerate(groups):
        after = [a for later in groups[i + 1:] for a in later]
        these = _some(group, names, f"The {'first' if i == 0 else 'next'} {len(group)} models in the table")
        if after:
            luck = ", by more than luck would explain" if i == 0 else ""
            out.append(f"{these} did better than {_some(after, names, 'every model below')}{luck}.")
        if len(group) > 1:
            how = "only partly settled" if any(set(better[a]) & set(group) for a in group) else "not settled yet"
            order = _some(group, names, "these models" if after else f"the last {len(group)} models")
            out.append(f"The order of {order} is {how}.")
    return out


def _notes(t: Mapping[str, Any], names: Mapping[str, str], alpha: float) -> list[str]:
    notes = []
    if not t["higher_is_better"]:
        notes.append("Lower is better for this metric.")
    if t["compared"]:
        n = t["tasks_compared"]
        few = " That is few, so expect wide ranges." if n < _FEW_TASKS else ""
        notes.append(f"{_count(n, 'task')} compared: those with a score for every model here.{few}")
        notes.append(f"Differences: paired tests, Holm-adjusted for {_count(len(names) * (len(names) - 1) // 2, 'pair')}, "
                     f"counted at or below {alpha:g}.")
    elif len(names) > 1:
        notes.append("Not compared: these runs share fewer than two tasks with a score.")
    else:
        notes.append("Not compared: no other run here answered the same tasks and was scored in the same way.")
    for row in t["rows"]:
        notes += [f"{names[row['arm_id']]}: {text}" for text in row["not_solved"]]
        why = [
            _count(row["left_out"][key], "task") + text
            for key, text in zip(_LEFT_OUT, (" with a failed request", " with an empty or unusable reply",
                                             " that the metric couldn't score"), strict=True)
            if row["left_out"][key]
        ]
        if why:
            effect = "No model's score counts them." if t["compared"] else "The score doesn't count them."
            notes.append(f"Left out because of {names[row['arm_id']]}: {_join(why)}. {effect}")
    if t["judges"]:
        notes.append(f"Scored by an AI judge: {', '.join(t['judges'])}. This page doesn't show whether people checked it.")
    notes += [f"In a table of its own: {why}" for why in t["scored_differently_because"]]
    return notes + _warning_lines(t["warnings"], names)


def _model_page(
    own: Sequence[Mapping[str, Any]], tables: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]
) -> str:
    from openbench.html_report import _table

    name = str(own[0]["label"])
    ids = {r["arm_id"] for r in own}
    out = [
        f"<p>{_link('../index.html', 'All results')}</p>",
        f"<h1>{_esc(name)}</h1>",
        f'<p class="meta">Provider {_esc(own[0]["model_provider"])} · version {_esc(own[0]["model_version"])}</p>',
        _mock_banner([name] if any(r["is_mock_provider"] for r in own) else []),
        f"<p>What these runs of {_esc(name)} showed. {_esc(CLOSING_SENTENCE)}</p>",
        "<h2>Scores</h2>",
    ]
    rows = [
        [
            _link(f"../index.html#table-{number}", f"{d['name']}: {t['metric']}"),
            _link(f"#{_anchor(row['arm_id'])}", _score_format(t)(row["score"])),
            _esc(_interval(t, row)),
            _esc(f"{_places(row)} of {len(t['rows'])}" if row["places"] else "not compared"),
            _esc(t["tasks_compared"] if t["compared"] else row["tasks_scored"]),
            _link(f"#{_anchor(row['arm_id'])}", row["arm_id"]),
        ]
        for number, (d, t) in enumerate(tables, start=1) for row in t["rows"] if row["arm_id"] in ids
    ]
    if not rows:
        out.append("<p>None yet: these runs have no score for the metrics on this page.</p>")
    else:
        out.append(_grid(["Dataset and metric", "Score", "95% interval", "Possible place", "Tasks", "Run"], rows, {1, 2, 4}))
        for d, t in tables:
            about = [w for w in t["missing_results"] if ids & set(w["models"])]
            out.append(_missing(about, f"{d['name']}, {t['metric']}: "))
    for r in own:
        out.append(f'<h2 id="{_esc(_anchor(r["arm_id"]))}">Run {_esc(r["arm_id"])}</h2>')
        settings = [f"{k} {v}" for k, v in r["settings"].items() if v is not None]
        settings += [f"no {name}, because the model takes none" for name in r.get("left_out", ())]
        if r["has_system_prompt"]:
            settings.append("a system prompt (its text isn't shown here)")
        out.append(_table(["Field", "Value"], [
            ["Dataset", r["dataset"]["name"]],
            ["Dataset version", r["dataset"]["version"]],
            ["Dataset SHA-256", r["dataset"]["sha256"]],
            ["Tasks", r["dataset"]["tasks"]],
            ["Settings", ", ".join(settings) or "none recorded"],
            ["Metrics", ", ".join(f"{m} {v}" if v else m for m, v in r["metrics"].items())],
        ]))
        out.append(_table(
            ["Run", "Status", "Started", "OpenBench version", "SHA-256 of evaluation.json"],
            [[m["run_id"], m["status"], m["started_at"], m["openbench_version"], m["evaluation_sha256"]]
             for m in r["members"]],
        ))
    out.append('<p class="meta">For everything stored about a run: <code>openbench runs show RUN_ID</code></p>')
    return _document(f"{name}: what these runs showed", "".join(out))


# ---------------------------------------------------------------------------
# The folder
# ---------------------------------------------------------------------------


def _is_ours(path: Path) -> bool:
    try:
        return MARKER in path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False


_ELSEWHERE = "Choose another folder for the pages, or name the place itself."


def write_pages(pages: Mapping[str, str], folder: str | Path) -> Path:
    """Store the pages in ``folder`` and return the path of ``index.html``.

    Pages from an earlier build are replaced, and those of models that are gone are removed. Any
    other file stays as it is; if one is in the way, nothing is written.
    """
    root = validate_safe_output_path(folder)
    for place in (root, root / "models", *(root / name for name in pages)):
        if is_link(place):
            raise ConfigurationError(f"{place} is a link to another place, so nothing is written there. {_ELSEWHERE}")
    for place in (root, root / "models"):
        if place.exists() and not place.is_dir():
            raise ConfigurationError(f"{place} is a file, and a folder is needed there. Choose another folder for the pages.")
    targets = {root / name: text for name, text in pages.items()}
    for path in targets:
        if path.exists() and not _is_ours(path):
            raise ConfigurationError(f"{path} wasn't made by this command, so it isn't replaced. Choose another folder.")
    old = [p for p in sorted((root / "models").glob("*.html")) if p not in targets and _is_ours(p)]
    for path, text in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text(path, text, newline="\n")
    for path in old:
        path.unlink()
    return root / "index.html"
