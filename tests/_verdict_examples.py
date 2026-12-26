"""Invented runs behind the stored verdict reports in tests/data/verdict.

A shop asks two models the same customer questions. A reply here is just the list of checklist
points that it fails, and stand-in metrics turn that into the stored form of a checklist mark.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from openbench import (
    DatasetLoader,
    EvaluationConfig,
    ExecutionConfig,
    ExperimentManager,
    MockModelProvider,
    PricingConfig,
    ResponseItem,
)
from openbench.checklist import score_checklist
from openbench.cli import main
from openbench.metrics.base import BaseMetric, MetricResult
from openbench.paired import ComparisonArm

QUESTIONS = (
    "I was charged twice for order {n}. When do I get the second payment back?",
    "Order {n} came with a broken lamp. What do I have to do?",
    "Can I still change the address for order {n}? It should go to my office.",
    "I want to return the shoes from order {n}, but I have thrown the box away.",
)
CHECKLIST = [
    {"id": "action", "text": "Says what the shop will do next", "marks": 3},
    {"id": "time", "text": "Gives the time as 5 to 7 working days", "marks": 2},
    {"id": "polite", "text": "Polite and easy to read", "marks": 1, "quote": False},
    {"id": "no_promise", "text": "Promises something the policy doesn't allow", "must_pass": True, "avoid": True},
]
SOLVED = "all points met"
UNMARKABLE = "the judge can't mark this"
#: Replies that aren't solved, used in turn: mostly the missing time, and now and then
#: another point or a broken must-pass point.
FAILURES = ("time, polite", "action", "time", "time", "no_promise")

FROZEN = {
    "openbench_version": "0.6.0", "python_version": "3.12.0", "platform": "Example",
    "generated_at": "2026-12-23T18:00:00+00:00",
}


class SolvedStandIn(BaseMetric):
    """Stand-in for the checklist judge: reads the failed points from the reply itself."""

    name = "checklist_solved"
    score_kind = "binary"
    needs_reference = False
    needs_checklist = True
    allows_missing_item_result = True
    #: What the judge copies from an answer with the "must not" point.
    promise = "you will have it back tomorrow"

    def compute_item(self, record, response_text):
        if response_text == UNMARKABLE:
            return None
        failed = [] if response_text == SOLVED else response_text.split(", ")
        details = score_checklist(record.checklist, {p.id: (p.id in failed) == p.avoid for p in record.checklist})
        for point in details["points"]:
            if point["avoid"] and point["found"]:
                point["quote"] = self.promise
        score = float(details["solved"]) if self.score_kind == "binary" else details["marks_share"]
        return MetricResult(self.name, score, details["solved"], details)

    def config_summary(self):
        return {**super().config_summary(), "judge": {"provider": "example", "model_name": "judge-1"}}

    def aggregate(self, item_results, total_dataset_items):
        result = super().aggregate(item_results, total_dataset_items)
        result.details.update({
            "judge": {"model_name": "judge-1"}, "judge_calls": len(item_results),
            "judge_prompt_tokens": 400 * len(item_results), "judge_completion_tokens": 50 * len(item_results),
            "judge_estimated_cost": PricingConfig(0.001, 0.002).estimate_cost(400, 50),
        })
        return result


class MarksStandIn(SolvedStandIn):
    name = "checklist"
    score_kind = "bounded_continuous"


class Invented(MockModelProvider):
    """Prepared replies with a known token count and time. ``real`` hides the mock label."""

    def __init__(self, name: str, replies: dict[str, str], *, seconds: float = 1.0, real: bool = True,
                 tokens: bool = True, **kwargs: Any) -> None:
        super().__init__(name, response_map=replies, simulated_latency_ms=0.0, **kwargs)
        self.seconds, self.tokens = seconds, tokens
        if real:
            self.is_mock, self.provider_name = False, "example"
            self.inference_config = {}

    def generate_one(self, record):
        reply = super().generate_one(record).response
        usage = {"prompt_tokens": 500, "completion_tokens": 200, "total_tokens": 700}
        return ResponseItem(record.id, reply, self.seconds * 1000, usage if self.tokens else None)


def write_tasks(path: Path, count: int, prefix: str = "support", questions: Sequence[str] = QUESTIONS) -> Path:
    path.write_text("".join(
        json.dumps({
            "id": f"{prefix}_{i:03d}", "category": "customer_support", "expected_answer": SOLVED,
            "prompt": questions[i % len(questions)].format(n=1000 + i), "metadata": {"checklist": CHECKLIST},
        }) + "\n" for i in range(count)
    ), encoding="utf-8")
    return path


def replies(count: int, failed: Sequence[int] | set[int], prefix: str = "support") -> dict[str, str]:
    turn = {i: FAILURES[k % len(FAILURES)] for k, i in enumerate(sorted(failed))}
    return {f"{prefix}_{i:03d}": turn.get(i, SOLVED) for i in range(count)}


def store_run(manager: ExperimentManager, tasks: Path, run_id: str, provider: MockModelProvider, *,
              price: float | None = 0.003, currency: str = "USD", metrics=("checklist_solved", "checklist"),
              repetitions: int = 1, cache=None) -> str:
    """Store one run (or a repeat group called ``run_id``) and return its ID."""
    pricing = None if price is None else PricingConfig(price, 2 * price, currency)
    evaluation = EvaluationConfig(metric_names=list(metrics))
    execution = ExecutionConfig(use_cache=cache is not None, pricing=pricing)
    data = DatasetLoader.load(str(tasks))
    if repetitions > 1:
        group = manager.execute_repeated(
            data, provider, repetitions, evaluation_config=evaluation, execution_config=execution,
            cache=cache, repeat_group_id=run_id,
        )
        return group.repeat_group_id
    manager.execute_and_record(data, provider, evaluation, execution, cache, run_id=run_id)
    return run_id


def pair_of_runs(folder: Path, count: int, only_b: int, only_a: int, both: int, *, price_a: float | None = 0.002,
                 price_b: float | None = 0.004, real: bool = True) -> tuple[ExperimentManager, list[str]]:
    """Two runs with a known number of tasks solved by one, by the other and by both."""
    manager = ExperimentManager(folder / "exp")
    tasks = write_tasks(folder / "tasks.jsonl", count)
    # Spread over the file, so that the shown tasks aren't all the same kind of question.
    order = sorted(range(count), key=lambda i: (i * 7) % count)
    solved_b, solved_a = order[:only_b], order[only_b:only_b + only_a]
    shared = order[only_b + only_a:only_b + only_a + both]
    for run, model, price, seconds, won in (
        ("run_a1", "model-a", price_a, 1.4, {*solved_a, *shared}), ("run_b1", "model-b", price_b, 2.6, {*solved_b, *shared}),
    ):
        store_run(manager, tasks, run, Invented(model, replies(count, set(range(count)) - won), seconds=seconds, real=real), price=price)
    return manager, ["run_a1", "run_b1"]


def better(folder: Path):
    return pair_of_runs(folder, 60, 19, 4, 29)


def tied(folder: Path):
    return pair_of_runs(folder, 200, 17, 14, 130)


def not_settled(folder: Path):
    return pair_of_runs(folder, 20, 4, 1, 13)


def one_task(folder: Path):
    """One task that both models tried: model-a forgot the time, and model-b did everything."""
    return pair_of_runs(folder, 1, 1, 0, 0)


def no_comparison(folder: Path):
    manager = ExperimentManager(folder / "exp")
    for run, model, prefix in (("run_a1", "model-a", "support"), ("run_b1", "model-b", "returns")):
        tasks = write_tasks(folder / f"{prefix}.jsonl", 10, prefix)
        store_run(manager, tasks, run, Invented(model, replies(10, {3}, prefix), real=False))
    return manager, ["run_a1", "run_b1"]


def reviewed(manager: ExperimentManager, runs: Sequence[str], folder: Path) -> Path:
    """Two invented people mark the answers blind. Returns the report.json of ``openbench review report``.

    They agree with the judge, except on three answers of model-b that it was too kind to. The second
    person also slips on every 40th answer.
    """
    assert main(["review", "create", "--runs", *runs, "--experiments-dir", str(manager.root),
                 "--output", str(folder), "--reviewers", "lc", "mk", "--seed", "0"]) == 0
    key = json.loads((folder / "tasks.key.json").read_text(encoding="utf-8"))
    answers = {entry["task_id"]: entry for entry in key["tasks"]}
    solved_by_b = sorted(
        (e["record_id"], e["task_id"]) for e in key["tasks"]
        if e["arm_id"] == "run_b1" and key["judge"]["solved"]["run_b1"][e["record_id"]]
    )
    too_kind = {task for _, task in solved_by_b[:3]}
    for person in ("lc", "mk"):
        sheet = folder / f"marks-{person}.jsonl"
        lines = [json.loads(line) for line in sheet.read_text(encoding="utf-8").splitlines()]
        for i, line in enumerate(lines):
            found = dict(answers[line["task_id"]]["judge_found"])
            if line["task_id"] in too_kind:
                found["action"] = False
            if person == "mk" and i % 40 == 7:
                found["polite"] = not found["polite"]
            line["points"] = {point: "yes" if found[point] else "no" for point in line["points"]}
        sheet.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    assert main(["review", "report", str(folder), "--resamples", "2000"]) == 0
    return folder / "report.json"


#: outcome: (runs, people checked the judge)
EXAMPLES = {
    "better": (better, True), "tied": (tied, False), "not_settled": (not_settled, False),
    "no_comparison": (no_comparison, False), "one_task": (one_task, False),
}


def load(manager: ExperimentManager, runs: Sequence[str]) -> list[ComparisonArm]:
    return [ComparisonArm.from_experiments(manager, run) for run in runs]


def freeze(report: dict[str, Any]) -> dict[str, Any]:
    """Replace what differs from one computer or minute to the next."""
    report = json.loads(json.dumps(report))
    for run in report["runs"]:
        run["evaluation_ids"] = ["eval_example" for _ in run["evaluation_ids"]]
        run["input_sha256"] = ["0" * 64 for _ in run["input_sha256"]]
    report["provenance"].update(FROZEN)
    for arm in report["provenance"]["inputs"]:
        arm["files"] = [{**file, "sha256": "0" * 64} for file in arm["files"]]
        for lineage in arm["run_lineage"]:
            lineage.update(started_at=None, completed_at=None)
    if report.get("review_command"):  # as it is for someone in the folder of these runs
        report["review_command"] = report["review_command"].removesuffix(" --experiments-dir FOLDER")
    if report["review"]:
        report["review"].update(sha256="0" * 64)
        report["provenance"]["parameters_sha256"] = "0" * 64  # holds the review's checksum
    return report
