#!/usr/bin/env python3
"""Run the big-task trial and print pass or fail for each line of its test (v0.6.0, experiment).

Can testing 2 sections of a report predict the cost, time and marks of all 10? This script finds
out as ``docs/estimating_a_big_task.md`` says it must be done. Two models write every section of
every report in ``examples/estimate_trial/briefs``, and a judge model marks them. The script then
hides all but two sections of each report, estimates the rest, and compares with the truth. The
limits come from that page and aren't options.

Try it without a model, a key or any cost, on invented answers::

    python scripts/estimate_trial.py --invented pass --output trial_pass
    python scripts/estimate_trial.py --invented fail --output trial_fail

See what a real run would need. No request is made::

    python scripts/estimate_trial.py --dry-run

A real run costs money. It needs prices for all three models and ``--max-cost``::

    python scripts/estimate_trial.py --model-a openai_compatible=MODEL-A \\
        --model-b openai_compatible=MODEL-B --judge openai_compatible=JUDGE \\
        --endpoint https://api.example.com/v1 --pricing-file prices.json --max-cost 20 \\
        --output trial

Every answer is saved as soon as it arrives. If a run stops, the same command carries on where it
stopped and never asks for a saved answer again. The report is ``report.md``, and the raw numbers are
in ``results.json``. The README beside the briefs says what ``--max-cost`` can't promise.

Exit codes: 0 the trial is complete, whatever it found; 1 it isn't complete; 2 wrong options.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from openbench.adapters.base import BaseModelAdapter, GenerationConfig, create_provider  # noqa: E402
from openbench.adapters.mock import MockModelProvider  # noqa: E402
from openbench.cache import ResponseCache  # noqa: E402
from openbench.checklist import ChecklistError, parse_checklist  # noqa: E402
from openbench.dataset import Dataset, DatasetRecord  # noqa: E402
from openbench.estimate import (  # noqa: E402
    HARD,
    JOINING_NOT_MEASURED,
    KINDS,
    FinishedJob,
    Measured,
    Part,
    choose_parts,
    conformal_rank,
    predict_whole,
    replay_finished_job,
)
from openbench.evaluator import Evaluator, ModelResponseSet, ResponseItem  # noqa: E402
from openbench.exceptions import OpenBenchError  # noqa: E402
from openbench.execution import ExecutionConfig, ExecutionEngine, RetryPolicy  # noqa: E402
from openbench.metrics.checklist_judge import ChecklistMetric  # noqa: E402
from openbench.performance import (  # noqa: E402
    PricingConfig,
    estimate_local_tokens,
    load_pricing_file,
)
from openbench.reporting import escape_markdown_cell  # noqa: E402
from openbench.security import (  # noqa: E402
    redact_sensitive_data,
    resolve_env_credential,
    sanitize_error_message,
    validate_safe_output_path,
)

BRIEFS = ROOT / "examples" / "estimate_trial" / "briefs"
SECTIONS = 10
#: The page fixes 12 jobs. More make the test surer, fewer would make it weaker.
JOBS_ON_THE_PAGE = 12
#: So small that ``choose_parts`` takes one typical and one hard section and no more.
SHARE = 1e-6
#: Providers that run on your own machine, so ``--max-cost`` isn't asked for.
FREE_PROVIDERS = {"mock", "ollama", "huggingface_transformers"}
STOP_AFTER_FAILURES = 5
#: Only for the expected size of a judge's reply in ``--dry-run``: a number, YES, a short quote.
JUDGE_TOKENS_PER_POINT = 30

PASS, FAIL, OPEN = "pass", "fail", "can't tell"
#: The table of docs/estimating_a_big_task.md, word for word. A test compares the two.
LINES = {
    "Cost: the range is narrow enough to use":
        "for each model, at least 6 of its 12 ranges have a top at most 1.6 times their bottom",
    "Cost: better than guessing":
        'for each model, a smaller typical error than "average cost per section times 10", '
        "which ignores size",
    "Cost: which model is dearer":
        "right in at least 5 in 6 of the jobs that count (10 of 12), leaving out jobs where the "
        "totals are within 10%; with fewer than 6 jobs left the answer is \"can't tell\"",
    "Time: the range is narrow enough to use":
        "for each model, at least 6 of its 12 ranges have a top at most 1.6 times their bottom",
    "Time: better than guessing":
        'for each model, a smaller typical error than "average time per section times 10", '
        "which ignores size",
    "Marks: who did better":
        "right in at least 8 in 10 of the jobs where the full marks differ by 10 points or more; "
        "with fewer than 6 such jobs the answer is \"can't tell\"",
}
WIDEST_RANGE = 1.6
WITHIN = 1.1
#: ``--dry-run`` says so when one model is expected to cost this many times as much as the other.
FAR_APART = 2.0
MARKS_GAP = 0.1
FEWEST_JOBS_THAT_COUNT = 6


class TrialError(OpenBenchError):
    """Something the person running the trial has to change (exit code 2)."""


class TrialStoppedError(OpenBenchError):
    """The trial could not be completed (exit code 1). The same command carries on."""


# --- the material -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    """One report: its sections as parts, and one task for each section."""

    id: str
    title: str
    parts: tuple[Part, ...]
    records: tuple[DatasetRecord, ...]


def section_prompt(brief: Mapping[str, Any], number: int) -> str:
    """The task for one section. It holds the facts and the plan of the whole report."""
    section = brief["sections"][number]
    return "\n".join([
        f"You are writing one section of a report for {brief['reader']}.",
        "",
        f"Report: {brief['title']}",
        "",
        "Facts. They are the only source for the report:",
        *(f"- {fact}" for fact in brief["facts"]),
        "",
        "Sections of the report:",
        *(f"{i}. {other['title']}" for i, other in enumerate(brief["sections"], start=1)),
        "",
        f"Write section {number + 1}, \"{section['title']}\", and nothing else.",
        f"What it must do: {section['task']}",
        f"Length: about {section['words']} words.",
        "Use plain paragraphs, without headings, lists or tables. Don't make up facts. If you need "
        "a number that isn't there, say so. Show the steps of any sum in a sentence.",
    ])


def _check(condition: bool, path: Path, problem: str) -> None:
    if not condition:
        raise TrialError(f"{path.name}: {problem}")


def _texts(source: Mapping[str, Any], fields: Sequence[str], path: Path, where: str) -> None:
    for field in fields:
        value = source.get(field)
        _check(isinstance(value, str) and bool(value.strip()), path, f"{where}'{field}' must be a text")


def load_job(path: Path) -> Job:
    """Read one brief and check it."""
    try:
        brief = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrialError(f"{path.name}: can't be read: {exc}") from None
    _check(isinstance(brief, dict), path, "must be a JSON object")
    _texts(brief, ("id", "title", "reader"), path, "")
    _check(re.fullmatch(r"[A-Za-z0-9_-]+", brief["id"]) is not None, path,
           "'id' may hold letters, digits, _ and - only")
    facts, sections = brief.get("facts"), brief.get("sections")
    _check(isinstance(facts, list) and bool(facts) and all(isinstance(f, str) for f in facts), path,
           "'facts' must be a list of texts")
    _check(isinstance(sections, list) and len(sections) == SECTIONS, path,
           f"must have exactly {SECTIONS} sections")
    parts, records = [], []
    for number, section in enumerate(sections):
        where = f"section {number + 1}: "
        _check(isinstance(section, dict), path, f"{where}must be an object")
        _texts(section, ("id", "title", "task"), path, where)
        try:
            words = section.get("words")
            _check(isinstance(words, int), path, f"{where}'words' must be a whole number")
            part = Part(section["id"], words, section.get("kind"))
            parse_checklist(section.get("checklist"))
        except (ChecklistError, ValueError) as exc:
            raise TrialError(f"{path.name}: {where}{exc}") from None
        parts.append(part)
        records.append(DatasetRecord(
            f"{brief['id']}.{part.id}", "report_section", "", "", {"checklist": section["checklist"], "kind": part.kind}
        ))
    _check(len({part.id for part in parts}) == len(parts), path, "two sections have the same 'id'")
    for kind in KINDS:
        _check(any(part.kind == kind for part in parts), path, f"has no {kind} section")
    records = [replace(record, prompt=section_prompt(brief, i)) for i, record in enumerate(records)]
    return Job(brief["id"], brief["title"], tuple(parts), tuple(records))


def load_jobs(folder: Path) -> list[Job]:
    """Read every brief in ``folder``, in the order of the file names."""
    jobs = [load_job(path) for path in sorted(folder.glob("*.json"))]
    if len(jobs) < JOBS_ON_THE_PAGE:
        raise TrialError(
            f"{folder} has {len(jobs)} brief(s). The test needs at least {JOBS_ON_THE_PAGE}, as "
            "docs/estimating_a_big_task.md says."
        )
    if len({job.id for job in jobs}) != len(jobs):
        raise TrialError("Two briefs have the same 'id'")
    return jobs


def material_sha256(jobs: Sequence[Job]) -> str:
    """Identify what is asked, how it is marked and how it is estimated."""
    material = [
        [job.id, [[part.id, part.size, part.kind] for part in job.parts],
         [[record.prompt, record.metadata] for record in job.records]]
        for job in jobs
    ]
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf-8")).hexdigest()


def dataset_of(jobs: Sequence[Job]) -> Dataset:
    return Dataset(name="big-task-trial", version=material_sha256(jobs)[:12],
                   records=[record for job in jobs for record in job.records], source_path="briefs")


# --- the analysis, which reads only numbers ---------------------------------------------------


@dataclass(frozen=True)
class Replay:
    """One model's report: estimated from two sections, and what it really came to."""

    job: FinishedJob
    #: ``predict_whole`` for the two tested sections, with the other jobs as the record.
    estimate: Mapping[str, Any]
    #: "Average per section times 10", which ignores size.
    guess: Mapping[str, float]
    tested: tuple[str, ...]


def replay_model(
    jobs: Sequence[Job], measured: Mapping[str, Sequence[Measured]], pricing: PricingConfig
) -> list[Replay]:
    """Hide all but two sections of every job and estimate it. ``measured`` is by job ID."""
    finished, seen, chosen = [], [], []
    for job in jobs:
        tested = choose_parts(job.parts, SHARE).parts
        if sorted(part.kind for part in tested) != sorted(KINDS):  # can't happen with SHARE
            raise RuntimeError(f"{job.id}: one typical and one hard section must be tested")
        chosen.append(tuple(part.id for part in tested))
        rows = measured[job.id]
        seen.append([row for row in rows if row.part_id in chosen[-1]])
        finished.append(replay_finished_job(job.id, job.parts, rows, chosen[-1], pricing))
    replays = []
    for i, job in enumerate(jobs):
        estimate = predict_whole(job.parts, seen[i], pricing, finished[:i] + finished[i + 1:])
        average = {
            "cost": sum(
                predict_whole([Part(row.part_id, 1)], [row], pricing)["cost"]["amount"] for row in seen[i]
            ) / len(seen[i]),
            "seconds": sum(row.seconds for row in seen[i]) / len(seen[i]),
        }
        guess = {name: len(job.parts) * value for name, value in average.items()}
        replays.append(Replay(finished[i], estimate, guess, chosen[i]))
    return replays


def times_off(guess: float, truth: float) -> float:
    if guess == truth:
        return 1.0
    return max(guess / truth, truth / guess) if guess > 0 and truth > 0 else math.inf


def narrow(entry: Mapping[str, Any]) -> bool:
    ends = entry["range"]
    return ends is not None and ends["high"] <= WIDEST_RANGE * ends["low"]


def inside(replay: Replay, name: str) -> bool:
    ends = replay.estimate[name]["range"]
    # 1e-9 only absorbs rounding, when the job sits exactly on the end of its range.
    return ends is not None and (
        ends["low"] * (1 - 1e-9) <= getattr(replay.job, f"actual_{name}") <= ends["high"] * (1 + 1e-9)
    )


def often_enough(calls: Sequence[bool], right: int, of: int) -> str:
    if len(calls) < FEWEST_JOBS_THAT_COUNT:
        return OPEN
    return PASS if sum(calls) * of >= right * len(calls) else FAIL


def spread(rows: Sequence[Mapping[str, Any]], field: str) -> float | None:
    """How much ``field`` per word varies between sections, as a share: 0.1 is about 10%.

    Sections are compared with those of the same kind in the same report, because an estimate only
    carries over from one to the other. This is the standard deviation of the logarithm of the
    amount per word, pooled over the groups. It isn't a line of the test. It explains a result.
    """
    groups: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if row[field] > 0:
            groups.setdefault((row["job"], row["kind"]), []).append(math.log(row[field] / row["words_asked"]))
    squares = freedom = 0.0
    for values in groups.values():
        middle = math.fsum(values) / len(values)
        squares += math.fsum((value - middle) ** 2 for value in values)
        freedom += len(values) - 1
    return math.sqrt(squares / freedom) if freedom else None


def _overall(results: Sequence[str]) -> str:
    return FAIL if FAIL in results else OPEN if OPEN in results else PASS


def read_lines(replays: Mapping[str, Sequence[Replay]]) -> dict[str, Any]:
    """Apply every line of the test. ``replays`` holds two models with the same jobs."""
    (name_a, model_a), (name_b, model_b) = replays.items()
    count = len(model_a)
    lines: dict[str, dict[str, str]] = {}

    def add(line: str, result: str, found: str) -> None:
        # The page's words are for 12 jobs. With more, only the counts in them change.
        needed = LINES[line].replace("at least 6 of its 12", f"at least {-(-count // 2)} of its {count}")
        needed = needed.replace("(10 of 12)", f"({-(-5 * count // 6)} of {count})")
        lines[line] = {"needed": needed, "found": found, "result": result}

    code_check = {}
    for label, field in (("Cost", "cost"), ("Time", "seconds")):
        narrow_counts, errors, code_check[field] = {}, {}, {}
        for model, rows in replays.items():
            narrow_counts[model] = sum(narrow(row.estimate[field]) for row in rows)
            truth = [getattr(row.job, f"actual_{field}") for row in rows]
            errors[model] = tuple(
                median(times_off(guess, true) for guess, true in zip(guesses, truth, strict=True))
                for guesses in (
                    [getattr(row.job, f"predicted_{field}") for row in rows],
                    [row.guess[field] for row in rows],
                )
            )
            code_check[field][model] = sum(inside(row, field) for row in rows)
        add(f"{label}: the range is narrow enough to use",
            PASS if all(2 * number >= count for number in narrow_counts.values()) else FAIL,
            "; ".join(f"{model}: {number} of {count}" for model, number in narrow_counts.items()))
        add(f"{label}: better than guessing",
            PASS if all(ours < blind for ours, blind in errors.values()) else FAIL,
            "; ".join(f"{model}: {ours:.3f} times off, against {blind:.3f} for the guess"
                      for model, (ours, blind) in errors.items()))
        if field == "cost":
            calls, dearer = [], []
            for a, b in zip(model_a, model_b, strict=True):
                low, high = sorted((a.job.actual_cost, b.job.actual_cost))
                if high > WITHIN * low:
                    dearer.append(name_a if a.job.actual_cost == high else name_b)
                    calls.append((a.job.predicted_cost - b.job.predicted_cost)
                                 * (a.job.actual_cost - b.job.actual_cost) > 0)
            add("Cost: which model is dearer", often_enough(calls, 5, 6),
                f"right in {sum(calls)} of {len(calls)} jobs that count")
    calls, unknown = [], 0
    for a, b in zip(model_a, model_b, strict=True):
        marks = [row.job.actual_marks_share for row in (a, b)]
        marks += [row.job.predicted_marks_share for row in (a, b)]
        if None in marks:
            unknown += 1
        elif round(abs(marks[0] - marks[1]), 9) >= MARKS_GAP:
            calls.append((marks[2] - marks[3]) * (marks[0] - marks[1]) > 0)
    add("Marks: who did better", often_enough(calls, 8, 10),
        f"right in {sum(calls)} of {len(calls)} jobs that count"
        + (f"; {unknown} left out, because some points couldn't be marked" if unknown else ""))

    summary = {
        label.lower(): _overall([row["result"] for name, row in lines.items() if name.startswith(label)])
        for label in ("Cost", "Time", "Marks")
    }
    return {
        "models": [name_a, name_b], "jobs": count, "lines": lines, "summary": summary,
        "conclusion": conclusion(summary),
        "always_dearer": dearer[0] if len(set(dearer)) == 1 else None,
        "check_of_the_code": {"inside_their_range": code_check, "expected": conformal_rank(count - 1)},
    }


def conclusion(summary: Mapping[str, str]) -> str:
    """What follows from the test, as the page fixed it."""
    if summary["cost"] == FAIL:
        return "Cost failed, so the feature is dropped."
    parts = []
    for name, title in (("cost", "Cost"), ("time", "Time"), ("marks", "Marks")):
        if summary[name] == PASS:
            parts.append(f"{title} passed.")
        elif summary[name] == FAIL:
            parts.append(f"{title} failed: it can't be predicted this way.")
        else:
            parts.append(f"{title}: can't tell. That is not a pass, and the line stays open.")
    return " ".join(parts)


# --- running the models -----------------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    """A model of the trial (or the judge) with its prices."""

    role: str
    adapter: BaseModelAdapter
    pricing: PricingConfig

    @property
    def name(self) -> str:
        return f"{self.adapter.provider_name}/{self.adapter.model_name}"


@dataclass(frozen=True)
class Saved:
    """What ``answers.jsonl`` holds. It has a line for every request, also for those that failed."""

    #: By role and then by task.
    answers: dict[str, dict[str, ResponseItem]]
    #: The role and the task of each request without a usable answer. It may still be billed.
    failed: list[tuple[str, str]]


def read_answers(path: Path) -> Saved:
    """Read every saved request."""
    saved = Saved({}, [])
    if not path.exists():
        return saved
    text = path.read_text(encoding="utf-8")
    whole, _, torn = text.rpartition("\n")
    if torn:  # the last line was cut off when the program stopped
        path.write_text(whole + "\n" if whole else "", encoding="utf-8", newline="\n")
    for number, line in enumerate(whole.split("\n") if whole else [], start=1):
        try:
            row = json.loads(line)
            if row["answer"] is None:
                saved.failed.append((row["role"], row["id"]))
                continue
            item = ResponseItem(row["id"], row["answer"], 1000.0 * row["seconds"], row["tokens"])
            saved.answers.setdefault(row["role"], {})[item.id] = item
        except (ValueError, KeyError, TypeError) as exc:
            raise TrialStoppedError(f"{path.name}, line {number} can't be read: {exc!r}") from None
    return saved


def usable_tokens(item: ResponseItem) -> bool:
    usage = item.token_usage or {}
    return all(isinstance(usage.get(name), int) for name in ("prompt_tokens", "completion_tokens"))


def saving_every_request(model: Model, path: Path) -> BaseModelAdapter:
    """A copy of the model's adapter that writes a line for each request as soon as it ends.

    A failed or timed-out request is saved too, because the provider may bill it. This is done here
    and not in the engine's callback, which only hears of a section once, after its last attempt.
    """
    adapter = copy.copy(model.adapter)
    lock = threading.Lock()

    def save(record: DatasetRecord, **result: Any) -> None:
        with lock, path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps({"role": model.role, "id": record.id, **result}, ensure_ascii=False) + "\n")

    def generate_one(record: DatasetRecord) -> ResponseItem:
        start = time.perf_counter()
        try:
            item = model.adapter.generate_one(record)
        except BaseException as exc:  # also Ctrl+C: the request was sent
            save(record, answer=None, problem=sanitize_error_message(str(exc)) or type(exc).__name__)
            raise
        if not usable_tokens(item):
            save(record, answer=None, problem="no token counts")
            return item
        milliseconds = item.latency_ms
        if milliseconds is None:
            milliseconds = round((time.perf_counter() - start) * 1000.0, 3)
        save(record, answer=item.response, seconds=milliseconds / 1000.0, tokens=item.token_usage)
        return item

    adapter.generate_one = generate_one  # type: ignore[method-assign]
    return adapter


def check_length(model: Model, answers: Mapping[str, ResponseItem]) -> None:
    """Stop when an answer is longer than allowed: then no cost can be worked out beforehand."""
    limit = model.adapter.generation_config.max_tokens
    for item in answers.values():
        used = (item.token_usage or {})["completion_tokens"]
        if used > limit:
            raise TrialStoppedError(
                f"{model.name} used {used:,} output tokens for {item.id}, and --max-tokens is {limit:,}. This "
                "provider doesn't keep to the limit, so what the trial costs can't be limited either. Some "
                "providers don't count thinking. Choose another model or provider."
            )


def write_sections(
    model: Model, dataset: Dataset, saved: Mapping[str, ResponseItem], path: Path, config: ExecutionConfig
) -> dict[str, ResponseItem]:
    """Get every answer that isn't saved yet."""
    check_length(model, saved)
    stop = threading.Event()
    problems: list[str] = []
    failures = 0
    todo = sum(record.id not in saved for record in dataset.records)
    if todo:
        print(f"{model.name}: writing {todo} section(s)", file=sys.stderr)

    def look(item: ResponseItem | None, telemetry: Any) -> None:
        nonlocal failures
        if item is None:
            failures += 1
            problems.append(f"{telemetry.record_id}: {telemetry.error_message}")
            if failures >= STOP_AFTER_FAILURES:
                stop.set()
        elif not usable_tokens(item):
            problems.append(f"{item.id}: the provider doesn't say how many tokens it used, so there is no cost")
            stop.set()
        elif (item.token_usage or {})["completion_tokens"] > model.adapter.generation_config.max_tokens:
            stop.set()  # check_length says why

    # No response cache: a cached answer has a time of 0, and time is measured here.
    engine = ExecutionEngine(saving_every_request(model, path), config, ResponseCache(enabled=False))
    try:
        engine.execute_dataset(dataset, dict(saved), stop, look)
    except RuntimeError:
        if not stop.is_set():  # the engine raises this for the requests it had to cancel
            raise
    answers = read_answers(path).answers.get(model.role, {})
    check_length(model, answers)
    missing = [record.id for record in dataset.records if record.id not in answers]
    if missing:
        raise TrialStoppedError(
            f"{model.name}: {len(missing)} of {len(dataset.records)} sections have no answer. "
            + (f"First problem: {problems[0]}. " if problems else "")
            + "The answers so far are saved. Run the same command again to carry on."
        )
    return answers


def mark_sections(
    judge: Model, model: Model, dataset: Dataset, answers: Mapping[str, ResponseItem],
    folder: Path, config: ExecutionConfig,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Have the judge mark every answer. A section with an unmarked point has no marks share."""
    metric = ChecklistMetric(
        judge=judge.adapter, cache_dir=str(folder / "judge_cache"), concurrency=config.concurrency,
        timeout_seconds=config.timeout_seconds, max_requests_per_minute=config.max_requests_per_minute,
        prompt_cost_per_1k_tokens=judge.pricing.prompt_cost_per_1k_tokens,
        completion_cost_per_1k_tokens=judge.pricing.completion_cost_per_1k_tokens,
        currency=judge.pricing.currency,
    )
    result = Evaluator(metrics=[metric]).evaluate(dataset, ModelResponseSet(
        model_name=model.adapter.model_name, model_version=model.adapter.model_version,
        model_provider=model.adapter.provider_name, responses=[answers[r.id] for r in dataset.records],
    ))
    shares: dict[str, float | None] = {record.id: None for record in dataset.records}
    for item in result.individual_results:
        if "checklist" in item.metrics:
            shares[item.id] = item.metrics["checklist"].score
    stats = metric.checklist_judge.stats
    kept = ("judge_calls", "judge_failed_calls", "judge_prompt_tokens", "judge_completion_tokens",
            "unscored_points_by_reason")
    return shares, {name: stats[name] for name in kept if name in stats}


def run_trial(
    jobs: Sequence[Job], models: Sequence[Model], judge: Model, folder: Path, config: ExecutionConfig,
    check_limit: Callable[[Saved], None],
) -> dict[str, Any]:
    """Run whatever isn't done yet, apply the test and return everything that was measured.

    ``check_limit`` is called before each model and before the judge, with everything used so far.
    """
    dataset = dataset_of(jobs)
    path = folder / "answers.jsonl"
    # Both models write first. The judge only starts when there is something to compare.
    answers = {}
    for model in models:
        saved = read_answers(path)
        check_limit(saved)
        answers[model.role] = write_sections(model, dataset, saved.answers.get(model.role, {}), path, config)
    check_limit(read_answers(path))
    rows: list[dict[str, Any]] = []
    replays: dict[str, list[Replay]] = {}
    marking, cut_off = {}, {}
    for model in models:
        shares, marking[model.name] = mark_sections(
            judge, model, dataset, answers[model.role], folder, config
        )
        measured: dict[str, list[Measured]] = {}
        cut_off[model.name] = 0
        for job in jobs:
            for part, record in zip(job.parts, job.records, strict=True):
                item = answers[model.role][record.id]
                usage = item.token_usage or {}
                row = Measured(part.id, usage["prompt_tokens"], usage["completion_tokens"],
                               item.latency_ms / 1000.0, shares[record.id])
                measured.setdefault(job.id, []).append(row)
                cut_off[model.name] += row.output_tokens >= model.adapter.generation_config.max_tokens
                rows.append({
                    "model": model.name, "job": job.id, "section": part.id, "words_asked": part.size,
                    "kind": part.kind, "input_tokens": row.input_tokens, "output_tokens": row.output_tokens,
                    "seconds": row.seconds, "marks_share": row.marks_share,
                })
        replays[model.name] = replay_model(jobs, measured, model.pricing)
    outcome = read_lines(replays)
    return {
        "schema_version": "0.6.0", "analysis": "big_task_trial", "experimental": True,
        "invented_answers": any(model.adapter.is_mock for model in (*models, judge)),
        "material_sha256": material_sha256(jobs), "judge": judge.name,
        "prices": {model.name: model.pricing.to_dict() for model in (*models, judge)},
        "test": outcome, "warnings": warnings_for(outcome, marking, cut_off, judge, models),
        "marking": marking, "answers_cut_off": cut_off,
        "varies_per_word": {
            model.name: {field: spread([row for row in rows if row["model"] == model.name], field)
                         for field in ("output_tokens", "seconds")}
            for model in models
        },
        "reports": [
            {"model": name, "job": replay.job.job_id, "tested_sections": list(replay.tested),
             "share_tested": replay.job.share_tested,
             **{field: {"actual": getattr(replay.job, f"actual_{field}"),
                        "estimated": replay.estimate[field]["amount"],
                        "range": replay.estimate[field]["range"],
                        **({"guess_without_size": replay.guess[field]} if field in replay.guess else {})}
                for field in ("cost", "seconds", "marks_share")}}
            for name, results in replays.items() for replay in results
        ],
        "sections": rows,
    }


def warnings_for(
    outcome: Mapping[str, Any], marking: Mapping[str, Mapping[str, Any]], cut_off: Mapping[str, int],
    judge: Model, models: Sequence[Model],
) -> list[str]:
    found = []
    for model, number in cut_off.items():
        if number:
            found.append(
                f"{number} answer(s) of {model} reached --max-tokens and may be cut off. Their cost, "
                "time and marks aren't those of finished sections, which can make the estimates look "
                "better than they are."
            )
    for model, stats in marking.items():
        points = sum(stats.get("unscored_points_by_reason", {}).values())
        if points:
            reasons = ", ".join(f"{name} {n}" for name, n in stats["unscored_points_by_reason"].items())
            found.append(f"{points} point(s) of {model} couldn't be marked ({reasons}). A report with "
                         "such a point has no full marks and is left out of the marks line."
                         + (" Run the same command again to repeat the failed calls."
                            if stats.get("judge_failed_calls") else ""))
    if judge.name in {model.name for model in models}:
        found.append("The judge is also one of the two models, so it may favour its own answers.")
    check = outcome["check_of_the_code"]
    for field, counts in check["inside_their_range"].items():
        for model, number in counts.items():
            if number < check["expected"]:
                found.append(f"Only {number} true totals of {model} ({field}) are inside their range. It "
                             f"must be at least {check['expected']}, so there is a mistake in the code.")
    return found


# --- the report -------------------------------------------------------------------------------


def _percent(share: float | None) -> str:
    return "an unknown amount" if share is None else f"{100 * share:.0f}%"


def render(results: Mapping[str, Any]) -> str:
    """The report in Markdown. It is also what the script prints."""
    test = results["test"]
    out = ["# Big-task trial", ""]
    if results["invented_answers"]:
        out += ["**Invented answers.** No model was asked. This shows that the script works and says "
                "nothing about real models.", ""]
    out += [f"**{test['conclusion']}**", "",
            f"{test['jobs']} reports of {SECTIONS} sections, written in full by {test['models'][0]} and "
            f"{test['models'][1]}, and marked by {results['judge']}. Two sections of each report were used "
            "for the estimate.", "",
            "| Line | Pass | Found | Result |", "| --- | --- | --- | --- |"]
    out += [f"| {name} | {row['needed']} | {escape_markdown_cell(row['found'])} | **{row['result']}** |"
            for name, row in test["lines"].items()]
    check = test["check_of_the_code"]
    out += ["", f"A check of the code, not a line of the test: {check['expected']} of {test['jobs']} true "
            "totals must be inside their own range, however good or bad the estimates are."]
    out += [f"- {label}: " + ", ".join(f"{model} {n}" for model, n in check["inside_their_range"][field].items())
            for label, field in (("Cost", "cost"), ("Time", "seconds"))]
    out += ["", "How much sections of the same kind in the same report vary, for each word asked. The more they "
            "vary, the less two of them can say about the rest:"]
    out += [f"- {model}: output tokens by about {_percent(by['output_tokens'])}, time by about "
            f"{_percent(by['seconds'])}" for model, by in results["varies_per_word"].items()]
    if test["always_dearer"]:
        out += ["", f"{test['always_dearer']} was dearer in every report that counts. Poor estimates can get that "
                "right too, so look at the other cost lines first."]
    if results["warnings"]:
        out += ["", "## Warnings", ""] + [f"- {warning}" for warning in results["warnings"]]
    out += ["", "## Each report", "",
            "| Report | Model | Cost, true | Cost, estimated | Seconds, true | Seconds, estimated | "
            "Marks, true | Marks, estimated |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in results["reports"]:
        cells = [row["job"], escape_markdown_cell(row["model"])]
        for field, show in (("cost", "{:.4f}"), ("seconds", "{:.0f}"), ("marks_share", "{:.0%}")):
            for value in (row[field]["actual"], row[field]["estimated"]):
                cells.append("not known" if value is None else show.format(value))
        out.append("| " + " | ".join(cells) + " |")
    currency = next(iter(results["prices"].values()))["currency"]
    out += ["", f"Costs are in {currency}, from the prices you gave. They don't include the judge. Time is the "
            f"sum over the sections. {JOINING_NOT_MEASURED}", ""]
    return "\n".join(out)


# --- what a run needs -------------------------------------------------------------------------


@dataclass(frozen=True)
class Need:
    """Requests and tokens, as expected and at most."""

    requests: int
    input_tokens: int
    expected_output: int
    most_output: int
    #: Input at most, when answers are as long as allowed (only the judge's differs).
    most_input: int

    def cost(self, pricing: PricingConfig, *, most: bool) -> float:
        tokens = (self.most_input, self.most_output) if most else (self.input_tokens, self.expected_output)
        return (tokens[0] * pricing.prompt_cost_per_1k_tokens
                + tokens[1] * pricing.completion_cost_per_1k_tokens) / 1000.0


def needs(jobs: Sequence[Job], max_tokens: int, judge_max_tokens: int) -> tuple[Need, Need]:
    """What one model needs, and what the judge needs for one model's answers."""
    records = [record for job in jobs for record in job.records]
    lengths = [estimate_local_tokens("word " * int(part.size)) for job in jobs for part in job.parts]
    stand_in = MockModelProvider(generation_config=GenerationConfig(max_tokens=judge_max_tokens))
    plan = ChecklistMetric(judge=stand_in).plan_judge_calls(records, max_response_tokens=0)
    if plan is None:  # can't happen: only a second metric with the same judge has no plan
        raise RuntimeError("the judge has no plan")
    points = sum(len(record.checklist) for record in records)
    prompts = sum(estimate_local_tokens(record.prompt) for record in records)
    return (
        Need(len(records), prompts, sum(lengths), len(records) * max_tokens, prompts),
        Need(plan.calls, plan.prompt_tokens + sum(lengths), points * JUDGE_TOKENS_PER_POINT,
             plan.completion_tokens, plan.prompt_tokens + len(records) * max_tokens),
    )


def print_dry_run(jobs: Sequence[Job], model: Need, judge: Need, models: Sequence[Model]) -> None:
    print(f"Dry run: {len(jobs)} reports, {model.requests} sections. No request was made.")
    print(f"Each of the 2 models: {model.requests} requests, about {model.input_tokens:,} input tokens and "
          f"{model.expected_output:,} output tokens (at most {model.most_output:,})")
    print(f"The judge: {2 * judge.requests} requests, about {2 * judge.input_tokens:,} input tokens and "
          f"{2 * judge.expected_output:,} output tokens (at most {2 * judge.most_output:,})")
    if models:
        expected, most = trial_cost(model, judge, models, most=False), trial_cost(model, judge, models, most=True)
        print(f"Cost: about {expected:.2f} {models[0].pricing.currency}, at most {most:.2f}")
        one, other = (model.cost(each.pricing, most=False) for each in models[:2])
        print(f"The answers of {models[0].name}: about {one:.2f}. Those of {models[1].name}: about {other:.2f}")
        if max(one, other) >= FAR_APART * min(one, other):
            print("One of the two costs at least twice as much. Poor estimates can then also tell which model is "
                  "dearer, so two models with closer prices make a better test.")
    else:
        print("Cost: give --model-a, --model-b, --judge and --pricing-file to see it")
    print("Tokens are estimated from words, at 1.3 a word. Models that think before they answer use more. "
          "Requests that are tried again aren't counted.")


def trial_cost(model: Need, judge: Need, models: Sequence[Model], *, most: bool) -> float:
    a, b, marker = models
    return (model.cost(a.pricing, most=most) + model.cost(b.pricing, most=most)
            + 2 * judge.cost(marker.pricing, most=most))


def most_left(jobs: Sequence[Job], models: Sequence[Model], judge: Need, saved: Saved) -> float:
    """The most the whole trial can cost.

    Saved answers count as they were, and everything else at the most it can cost. That includes
    requests that failed, because a provider may bill an answer that came too late.
    """
    records = {record.id: record for job in jobs for record in job.records}
    total = 2 * judge.cost(models[2].pricing, most=True)
    for model in models[:2]:
        prices, limit = model.pricing, model.adapter.generation_config.max_tokens

        def cost(tokens_in: int, tokens_out: int, prices: PricingConfig = prices) -> float:
            return (tokens_in * prices.prompt_cost_per_1k_tokens
                    + tokens_out * prices.completion_cost_per_1k_tokens) / 1000.0

        most = {name: cost(estimate_local_tokens(record.prompt), limit) for name, record in records.items()}
        total += sum(most[name] for role, name in saved.failed if role == model.role)
        done = saved.answers.get(model.role, {})
        for name in records:
            if name not in done:
                total += most[name]
                continue
            usage = done[name].token_usage or {}
            total += cost(usage["prompt_tokens"], usage["completion_tokens"])
            # The judge's part above assumes that it reads an answer as long as allowed.
            total -= (limit - usage["completion_tokens"]) * models[2].pricing.prompt_cost_per_1k_tokens / 1000.0
    return total


# --- invented answers, to try the script ------------------------------------------------------


def _draw(*parts: Any) -> float:
    """A number from 0 to 1 that depends only on ``parts``."""
    return random.Random("|".join(["big-task-trial-v1", *map(str, parts)])).random()


class InventedModel(MockModelProvider):
    """Makes up answers, token counts and times. Not a language model.

    In the world ``pass``, tokens and time follow the length asked for, and each model has its own
    level of marks in each report. In ``fail``, they have nothing to do with the section.
    """

    def __init__(self, world: str, second: bool) -> None:
        super().__init__(model_name=f"invented-{'b' if second else 'a'}",
                         generation_config=GenerationConfig(max_tokens=4096), simulated_latency_ms=0.0)
        self.world = world
        self.second = second

    def generate_one(self, record: DatasetRecord) -> ResponseItem:
        job = record.id.split(".")[0]
        words = int(re.search(r"Length: about (\d+) words", record.prompt).group(1))  # type: ignore[union-attr]
        own = (self.world, self.model_name, record.id)
        if self.world == "pass":
            hard = 1.4 if record.metadata.get("kind") == HARD else 1.0
            per_word = 1.3 * (1.5 if self.second else 1.0) * (0.85 + 0.3 * _draw("rate", self.model_name, job))
            tokens = words * per_word * hard * (0.93 + 0.14 * _draw("length", *own))
            level = 0.45 + 0.55 * _draw("level", self.model_name, job)
        else:
            tokens = 200 + 1200 * _draw("length", *own)
            tokens *= 2.5 if _draw("long", *own) < 0.1 else 1.0
            level = 1.0 if _draw("level", *own) < 0.6 else 0.0
        output = round(tokens)
        # A point is done when the marks so far are still short of this section's level.
        earned = passed = 0
        lines = []
        for number, point in enumerate(record.checklist, start=1):
            passed += point.marks
            kept = earned + point.marks / 2 <= level * passed
            earned += point.marks if kept else 0
            if kept != point.avoid:
                lines.append(f"This invented section does point {number}.")
        return ResponseItem(
            id=record.id, response=" ".join(lines) or "This invented section does none of the points.",
            latency_ms=1000.0 + 1000.0 * output / 50.0 * (0.95 + 0.1 * _draw("speed", *own)),
            token_usage={"prompt_tokens": estimate_local_tokens(record.prompt), "completion_tokens": output,
                         "total_tokens": estimate_local_tokens(record.prompt) + output},
        )


class InventedJudge(MockModelProvider):
    """Finds the sentences that :class:`InventedModel` wrote. Not a language model."""

    def __init__(self) -> None:
        super().__init__(model_name="invented-judge", generation_config=GenerationConfig(max_tokens=1024),
                         simulated_latency_ms=0.0)

    def generate_one(self, record: DatasetRecord) -> ResponseItem:
        points = re.findall(r"^(\d+)\. ", record.prompt.rpartition("\nPoints:\n")[2], re.MULTILINE)
        lines = []
        for number in points:
            quote = f"This invented section does point {number}."
            lines.append(f"{number} | YES | {quote}" if quote in record.prompt else f"{number} | NO |")
        return ResponseItem(id=record.id, response="\n".join(lines), latency_ms=1.0,
                            token_usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})


def invented_models(world: str) -> list[Model]:
    prices = PricingConfig(prompt_cost_per_1k_tokens=0.002, completion_cost_per_1k_tokens=0.01)
    return [Model("a", InventedModel(world, False), prices), Model("b", InventedModel(world, True), prices),
            Model("judge", InventedJudge(), prices)]


# --- the command ------------------------------------------------------------------------------


def _positive(kind: type) -> Any:
    def read(text: str) -> Any:
        value = kind(text)
        if not (math.isfinite(value) and value > 0):
            raise argparse.ArgumentTypeError("must be above 0")
        return value
    return read


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").partition("\n\n")[0],
        epilog="Exit codes: 0 the trial is complete, whatever it found; 1 it isn't complete; 2 wrong options.",
    )
    parser.add_argument("--invented", choices=(PASS, FAIL),
                        help="use invented answers that pass or fail the test: no model, no key, no cost")
    parser.add_argument("--dry-run", action="store_true", help="show requests, tokens and cost, and stop")
    for role, what in (("model-a", "first model"), ("model-b", "second model"), ("judge", "judge model")):
        parser.add_argument(f"--{role}", metavar="PROVIDER=NAME", help=f"the {what}")
        parser.add_argument(f"--endpoint-{role.removeprefix('model-')}", metavar="URL",
                            help=f"address of the {what}, if it isn't --endpoint")
        parser.add_argument(f"--api-key-env-{role.removeprefix('model-')}", metavar="NAME",
                            help=f"variable with the key of the {what}, if it isn't --api-key-env")
    parser.add_argument("--endpoint", metavar="URL", help="address used for all three models")
    parser.add_argument("--api-key-env", metavar="NAME",
                        help="name of the environment variable that holds the key, never the key itself")
    parser.add_argument("--pricing-file", type=Path, metavar="FILE",
                        help="JSON prices of all three models, in the format of `openbench run --pricing-file`")
    parser.add_argument("--max-cost", type=_positive(float), metavar="AMOUNT",
                        help="don't start if the whole trial could cost more; required for a paid provider")
    parser.add_argument("--max-tokens", type=_positive(int), default=4096,
                        help="longest answer for one section, thinking included (default: %(default)s)")
    parser.add_argument("--judge-max-tokens", type=_positive(int), default=1024,
                        help="longest reply of the judge, thinking included (default: %(default)s)")
    parser.add_argument("--timeout", type=_positive(float), default=300.0,
                        help="seconds to wait for one request (default: %(default)s)")
    parser.add_argument("--concurrency", type=_positive(int), default=1,
                        help="requests at the same time; more than 1 can change the measured times (default: 1)")
    parser.add_argument("--max-requests-per-minute", type=_positive(float), help="limit for each model")
    parser.add_argument("--briefs", type=Path, default=BRIEFS, metavar="DIR",
                        help="folder with the briefs, 12 or more (default: examples/estimate_trial/briefs)")
    parser.add_argument("--output", type=Path, metavar="DIR", help="folder for the answers and the report")
    return parser


def build_models(args: argparse.Namespace) -> list[Model]:
    """Create the two models and the judge from the options."""
    if args.pricing_file is None:
        raise TrialError("--pricing-file is needed: the trial is about cost")
    models = []
    for role, given, limit in (("a", args.model_a, args.max_tokens), ("b", args.model_b, args.max_tokens),
                               ("judge", args.judge, args.judge_max_tokens)):
        provider, _, name = given.partition("=")
        if not provider.strip() or not name.strip():
            raise TrialError(f"Write {given!r} as PROVIDER=NAME, for example openai_compatible=my-model")
        options: dict[str, Any] = {
            "model_name": name, "timeout_seconds": args.timeout,
            "generation_config": GenerationConfig(temperature=0.0, max_tokens=limit),
        }
        endpoint = getattr(args, f"endpoint_{role}") or args.endpoint
        key = getattr(args, f"api_key_env_{role}") or args.api_key_env
        if endpoint:
            options["endpoint"] = endpoint
        if key:
            if not resolve_env_credential(key) and not args.dry_run:
                raise TrialError(f"The environment variable {key} isn't set")
            options["api_key_env"] = key
        models.append(Model(role, create_provider(provider, **options), load_pricing_file(args.pricing_file, name.strip())))
    if models[0].name == models[1].name:
        raise TrialError("--model-a and --model-b are the same model")
    for model in models[:2]:
        if not model.pricing.prompt_cost_per_1k_tokens + model.pricing.completion_cost_per_1k_tokens:
            raise TrialError(f"{model.name} has prices of 0, so its cost can't be tested. For a model on your own "
                             "machine, use what it costs you or what a host asks for it.")
    if len({model.pricing.currency for model in models}) > 1:
        raise TrialError("The prices of the three models must be in one currency")
    return models


def settings_of(args: argparse.Namespace, jobs: Sequence[Job], models: Sequence[Model]) -> dict[str, Any]:
    """Everything that changes the answers, their marks or their times. Prices don't."""
    settings: dict[str, Any] = {
        "material_sha256": material_sha256(jobs), "concurrency": args.concurrency, "invented": args.invented,
    }
    for model in models:
        about = model.adapter.reproducibility_metadata()
        about.pop("timeout_seconds", None)
        settings[model.role] = about
    return json.loads(json.dumps(redact_sensitive_data(settings)))


def open_folder(folder: Path, settings: Mapping[str, Any]) -> None:
    """Make the output folder, or check that it holds this same trial."""
    validate_safe_output_path(folder)
    path = folder / "settings.json"
    if path.exists():
        try:
            earlier = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            raise TrialError(f"{path} can't be read") from None
        if earlier != settings:
            changed = sorted(name for name in {*earlier, *settings} if earlier.get(name) != settings.get(name))
            raise TrialError(f"{folder} holds a trial with other settings ({', '.join(changed)}). Choose another "
                             "--output, so that the two aren't mixed.")
    elif folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise TrialError(f"{folder} isn't empty and holds no trial. Choose another --output.")
    folder.mkdir(parents=True, exist_ok=True)
    write_text(path, json.dumps(settings, indent=2, sort_keys=True) + "\n")


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def run(args: argparse.Namespace) -> int:
    jobs = load_jobs(args.briefs)
    named = [args.model_a, args.model_b, args.judge]
    if args.invented and any(named):
        raise TrialError("--invented uses no model. Leave out --model-a, --model-b and --judge.")
    if args.invented:
        models = invented_models(args.invented)
    elif all(named):
        models = build_models(args)
    elif args.dry_run and not any(named):
        models = []
    else:
        raise TrialError("Give --model-a, --model-b and --judge, or try --invented pass")
    model_need, judge_need = needs(jobs, args.max_tokens, args.judge_max_tokens)
    if args.dry_run:
        print_dry_run(jobs, model_need, judge_need, models)
        return 0
    if args.output is None:
        raise TrialError("--output is needed")
    paid = [model.name for model in models if model.adapter.provider_name not in FREE_PROVIDERS]
    if paid and args.max_cost is None:
        raise TrialError(f"--max-cost is needed, because {paid[0]} can cost money. Look at --dry-run first.")
    settings = settings_of(args, jobs, models)

    def over_the_limit(saved: Saved) -> str | None:
        if args.max_cost is None:
            return None
        ceiling = most_left(jobs, models, judge_need, saved)
        if ceiling <= args.max_cost:
            return None
        failed = f" {len(saved.failed)} failed request(s) are in it, because they may be billed." if saved.failed else ""
        return (f"The trial could cost up to {ceiling:.2f} {models[0].pricing.currency}, which is more than "
                f"--max-cost {args.max_cost:g}. This counts every missing answer at --max-tokens.{failed}")

    def check_limit(saved: Saved) -> None:
        if problem := over_the_limit(saved):
            raise TrialStoppedError(f"{problem} The answers so far are saved. To carry on, use a higher --max-cost.")

    if problem := over_the_limit(read_answers(args.output / "answers.jsonl")):
        raise TrialError(f"{problem} No request was made now. --dry-run shows what to expect.")
    open_folder(args.output, settings)
    config = ExecutionConfig(timeout_seconds=args.timeout, concurrency=args.concurrency,
                             max_requests_per_minute=args.max_requests_per_minute,
                             # An answer that came too late may be billed, and would be late again.
                             retry_policy=RetryPolicy(retry_on_timeouts=False))
    results = run_trial(jobs, models[:2], models[2], args.output, config, check_limit)
    report = render(results)
    write_text(args.output / "results.json", json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    write_text(args.output / "report.md", report)
    print(report)
    print(f"Saved in {args.output}: report.md, results.json and answers.jsonl", file=sys.stderr)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except TrialError as exc:
        print(f"Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return 2
    except TrialStoppedError as exc:
        print(f"Not complete: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return 1
    except (OpenBenchError, OSError) as exc:
        print(f"Error: {sanitize_error_message(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
