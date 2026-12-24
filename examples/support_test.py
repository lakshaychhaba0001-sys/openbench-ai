#!/usr/bin/env python3
"""Test two models on customer support tasks with checklists, and read the verdict.

Everything here is offline. The two models don't exist: their replies are prepared in
support_test_answers.json, and so are the judge's marks.

Run from a checkout with `python examples/support_test.py demo`.
Omit the output directory to keep the runs in a new temporary directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import mkdtemp

REPO = Path(__file__).resolve().parents[1]
# Two models are tied when they differ by less than this. Choose it before you see any results.
GAP = 0.1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", nargs="?", type=Path, help="Directory for the stored runs")
    args = parser.parse_args()

    # Use the checkout's package so the example also works before installation.
    sys.path.insert(0, str(REPO / "src"))
    from openbench import (
        DatasetLoader,
        EvaluationConfig,
        ExecutionConfig,
        ExperimentManager,
        MockModelProvider,
    )
    from openbench.adapters.base import register_provider
    from openbench.paired import ComparisonArm
    from openbench.verdict import decide, outcomes_from_arms

    prepared = json.loads(
        (REPO / "examples/support_test_answers.json").read_text(encoding="utf-8")
    )["models"]
    marks = {
        reply["answer"]: "\n".join(reply["judge"])
        for replies in prepared.values()
        for reply in replies.values()
    }

    class PreparedJudge(MockModelProvider):
        """Stands in for a judge model: looks up the marks for the answer it is shown."""

        provider_name = "prepared_judge"
        description = "Prepared marks for examples/support_test.py. Not a real model."

        def generate_one(self, record):
            answer = max((text for text in marks if text in record.prompt), key=len)
            self.response_map[record.id] = marks[answer]
            return super().generate_one(record)

    register_provider(PreparedJudge)

    output = (args.output_dir or Path(mkdtemp(prefix="openbench-support-test-"))).absolute()
    dataset = DatasetLoader.load(REPO / "datasets/customer_support/starter.jsonl")
    manager = ExperimentManager(output / "experiments")
    # For a real test, name a real judge here, such as "provider": "openai_compatible".
    judge = {
        "provider": "prepared_judge",
        "model": "prepared-marks",
        "cache_dir": str(output / "judge_cache"),
    }
    evaluation = EvaluationConfig(
        metric_names=["checklist_solved", "checklist"],
        metric_options={"checklist_solved": judge, "checklist": judge},
    )

    print(f"{len(dataset)} invented support tasks, two invented models, prepared marks.\n")
    arms, results = [], {}
    for name, replies in prepared.items():
        # For a real test, put a real provider here instead of the mock.
        model = MockModelProvider(
            model_name=name,
            response_map={task_id: reply["answer"] for task_id, reply in replies.items()},
        )
        run, result, _ = manager.execute_and_record(
            dataset,
            model,
            evaluation_config=evaluation,
            execution_config=ExecutionConfig(use_cache=False),
        )
        arms.append(ComparisonArm.from_experiments(manager, run.run_id))
        results[name] = {
            item.id: item.metrics["checklist_solved"].details for item in result.individual_results
        }
        solved = sum(marked["solved"] for marked in results[name].values())
        share = sum(marked["marks_share"] for marked in results[name].values()) / len(dataset)
        print(f"{name}: solved {solved} of {len(dataset)} tasks, {share:.0%} of the marks on average")

    print("\nTasks that only one of them solved:")
    first, second = results
    for record in dataset:
        by_model = {name: results[name][record.id] for name in results}
        if by_model[first]["solved"] == by_model[second]["solved"]:
            continue
        loser = second if by_model[first]["solved"] else first
        marked = by_model[loser]
        why = f"{marked['marks_earned']} of {marked['marks_available']} marks"
        broken = [point for point in marked["points"] if point["id"] in marked["must_pass_broken"]]
        for point in broken:
            why += f"; broken must-pass point: {point['text']}"
            why += f' ("{point["quote"]}")' if point["quote"] else ""
        print(f"- {record.id}, not solved by {loser}: {why}")

    outcomes, details = outcomes_from_arms(arms, "checklist_solved")
    verdict = decide(outcomes, gap=GAP, details=details)
    print(f"\nVerdict, for a gap of {GAP * 100:.0f} percentage points:")
    for sentence in verdict["sentences"]:
        print(sentence)
    print(f"\nThe runs are stored in {manager.root}")
    return 0


if __name__ == "__main__":
    # Keep imports from writing bytecode caches into the checkout.
    sys.dont_write_bytecode = True
    raise SystemExit(main())
