"""Blind marking files: openbench review create, validate and report (v0.6.0)."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from openbench import DatasetLoader, EvaluationConfig, Evaluator, ModelResponseSet, ResponseItem
from openbench.checklist import score_checklist
from openbench.cli import main
from openbench.exceptions import ConfigurationError
from openbench.experiments import ExperimentManager
from openbench.metrics.base import AggregateMetricResult, MetricResult
from openbench.paired import ComparisonArm
from openbench.preferences import _seed_int
from openbench.review import (
    build_report,
    build_review,
    find_marks,
    key_points,
    load_key,
    load_marks,
    load_task_points,
    render_markdown,
    solved_in_most,
    write_review,
)

CHECKLIST = [
    {"id": "refund", "text": "Says the extra payment will be returned", "marks": 3},
    {"id": "time", "text": "Gives the time as 5 to 7 working days", "marks": 2},
    {"id": "no_promise", "text": "Promises something the policy doesn't allow", "must_pass": True, "avoid": True},
]
GOOD = {"refund": True, "time": True, "no_promise": False}
BAD = {"refund": True, "time": False, "no_promise": True}
MODEL_A, MODEL_B = "secret-model-alpha", "secret-model-beta"


def rid(number: int) -> str:
    return f"support_{number:03d}"


def write_dataset(path: Path, n: int, **changes: Any) -> Path:
    rows = [
        {
            "id": rid(i),
            "category": "customer_support",
            "prompt": f"Customer {i}: I was charged twice.\nWhat now?",
            "expected_answer": "one good reply",
            "metadata": {"checklist": CHECKLIST},
            **changes,
        }
        for i in range(1, n + 1)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def answer(letter: str, number: int) -> str:
    return f"Reply {letter}{number}: we return it.\n\nBest wishes"


def store_run(
    root: Path,
    dataset_path: Path,
    model: str,
    letter: str,
    run_id: str,
    judge: dict[int, dict[str, bool | None]] | None = None,
    *,
    replies: dict[int, str | ResponseItem | None] | None = None,
    pass_mark: float = 0.7,
    save_metadata: bool = False,
) -> str:
    """Store a run by hand, with judge results in the shape of ``score_checklist`` if given."""
    dataset = DatasetLoader.load(str(dataset_path))
    texts = {i: answer(letter, i) for i in range(1, len(dataset.records) + 1)} | (replies or {})
    responses = ModelResponseSet(
        model_name=model, model_version="2031-build", model_provider="local_lookup",
        responses=[
            text if isinstance(text, ResponseItem) else ResponseItem(id=rid(i), response=text)
            for i, text in texts.items() if text is not None
        ],
    )
    config = EvaluationConfig(metric_names=["exact_match"], save_item_metadata=save_metadata)
    result = Evaluator(config=config).evaluate(dataset, responses)
    if judge is not None:
        unscored = {}
        records = {record.id: record for record in dataset.records}
        for item in result.individual_results:
            found = judge.get(int(item.id[-3:]))
            if found is None or not item.is_valid_response or item.status != "evaluated":
                continue
            details = score_checklist(records[item.id].checklist, found, pass_mark=pass_mark)
            if details["solved"] is None:
                unscored[item.id] = details
            else:
                solved = details["solved"]
                item.metrics["checklist_solved"] = MetricResult("checklist_solved", float(solved), solved, details)
        result.metrics_used.append(
            {"name": "checklist_solved", "version": "1", "judge": {"provider": "fake", "model_name": "judge-gamma"}}
        )
        result.aggregate_results["checklist_solved"] = AggregateMetricResult(
            "checklist_solved", "1", 0.5, len(texts), len(texts), 0, {"unscored_results": unscored}
        )
    ExperimentManager(experiments_root=root).register_external_evaluation(dataset, responses, result, run_id=run_id)
    return run_id


@pytest.fixture
def two_runs(tmp_path: Path) -> Path:
    """12 tasks, two judged models. The judge finds every reply of A good and half of B's."""
    dataset = write_dataset(tmp_path / "tasks_in.jsonl", 12)
    root = tmp_path / "experiments"
    store_run(root, dataset, MODEL_A, "A", "run_aaaa11112222", {i: GOOD for i in range(1, 13)})
    store_run(root, dataset, MODEL_B, "B", "run_bbbb33334444", {i: GOOD if i % 2 else BAD for i in range(1, 13)})
    return root


RUNS = ["run_aaaa11112222", "run_bbbb33334444"]


def arms(root: Path, runs: list[str] = RUNS) -> list[ComparisonArm]:
    manager = ExperimentManager(experiments_root=root)
    return [ComparisonArm.from_experiments(manager, run) for run in runs]


def create(root: Path, folder: Path, *extra: str, runs: list[str] = RUNS) -> int:
    return main(["review", "create", "--runs", *runs, "--experiments-dir", str(root), "--output", str(folder), *extra])


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def save(path: Path, data: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in data), encoding="utf-8")


def fill(folder: Path, name: str, decide) -> None:
    """Fill in a sheet. ``decide(answer text, point ID)`` returns the word to write."""
    answers = {task["task_id"]: task["answer"] for task in rows(folder / "tasks.jsonl")}
    sheet = rows(folder / f"marks-{name}.jsonl")
    for row in sheet:
        row["points"] = {point: decide(answers[row["task_id"]], point) for point in row["points"]}
    save(folder / f"marks-{name}.jsonl", sheet)


def says_good(_text: str, point: str) -> str:
    return "yes" if GOOD[point] else "no"


# --- create -----------------------------------------------------------------------------------


def test_blind_file_has_only_what_people_need(two_runs: Path, tmp_path: Path, capsys) -> None:
    folder = tmp_path / "review"
    assert create(two_runs, folder, "--sample", "5", "--reviewers", "lc", "ab") == 0
    assert sorted(path.name for path in folder.iterdir()) == [
        "marks-ab.jsonl", "marks-lc.jsonl", "tasks.jsonl", "tasks.key.json", "tasks.txt",
    ]
    tasks = rows(folder / "tasks.jsonl")
    assert len(tasks) == 10
    for task in tasks:
        assert list(task) == ["schema_version", "kind", "task_id", "prompt", "answer", "points", "instructions"]
        assert task["points"] == [{"id": point["id"], "text": point["text"]} for point in CHECKLIST]
    for name in ("tasks.jsonl", "tasks.txt", "marks-lc.jsonl"):
        text = (folder / name).read_text(encoding="utf-8")
        for secret in (MODEL_A, MODEL_B, "run_", "local_lookup", "2031-build", "judge", "gamma", "support_0", "must", "solved"):
            assert secret not in text, (name, secret)
        assert '"marks"' not in text and '"avoid"' not in text and '"found"' not in text
    assert "Keep it away from the people who mark" in capsys.readouterr().out


def test_every_models_answer_to_a_drawn_task_is_there(two_runs: Path) -> None:
    review = build_review(arms(two_runs), tasks=5, seed=3)
    picked = review.key["sampling"]["record_ids"]
    assert len(picked) == 5 and picked == sorted(picked)
    assert review.key["sampling"]["method"] == "simple_random_tasks"
    assert (review.key["sampling"]["tasks_available"], review.key["sampling"]["tasks_picked"]) == (12, 5)
    assert sorted((entry["record_id"], entry["arm_id"]) for entry in review.key["tasks"]) == [
        (record, run) for record in picked for run in RUNS
    ]
    texts = {task["task_id"]: task["answer"] for task in review.tasks}
    for entry in review.key["tasks"]:
        letter = "A" if entry["arm_id"] == RUNS[0] else "B"
        assert texts[entry["task_id"]] == answer(letter, int(entry["record_id"][-3:]))
        assert entry["model_name"] == (MODEL_A if letter == "A" else MODEL_B)
        assert entry["checklist"][2] == {**CHECKLIST[2], "marks": 0, "quote": True}
        want = hashlib.sha256(f"3|{entry['record_id']}|{entry['arm_id']}|0".encode()).hexdigest()[:16]
        assert entry["task_id"] == want


def test_judge_results_are_in_the_key_for_all_tasks(two_runs: Path) -> None:
    key = build_review(arms(two_runs), tasks=2).key
    assert key["judge"]["judges"] == dict.fromkeys(RUNS, "fake/judge-gamma")
    assert key["judge"]["solved"][RUNS[0]] == {rid(i): True for i in range(1, 13)}
    assert key["judge"]["solved"][RUNS[1]] == {rid(i): bool(i % 2) for i in range(1, 13)}
    for entry in key["tasks"]:
        good = entry["arm_id"] == RUNS[0] or int(entry["record_id"][-3:]) % 2
        assert entry["judge_found"] == (GOOD if good else BAD)


def test_same_seed_same_files_whatever_the_order_of_the_runs(two_runs: Path) -> None:
    first = build_review(arms(two_runs), tasks=5, seed=1)
    again = build_review(arms(two_runs, RUNS[::-1]), tasks=5, seed=1)
    other = build_review(arms(two_runs), tasks=5, seed=2)
    assert first.tasks_jsonl() == again.tasks_jsonl()
    assert first.tasks_jsonl() != other.tasks_jsonl()
    # Fixed, so that a change of Python or of the code can't redraw someone's tasks unseen.
    assert first.key["sampling"]["record_ids"] == [
        "support_001", "support_002", "support_003", "support_005", "support_007",
    ]


def test_nobody_can_rebuild_the_order_from_the_files_they_get(two_runs: Path, tmp_path: Path, capsys) -> None:
    """The code is public, so the seed must stay in the key, and even a known seed gives no order."""
    seeds = set()
    for extra in ([], [], ["--seed", "987654321"]):
        folder = tmp_path / f"review{len(seeds)}"
        assert create(two_runs, folder, "--reviewers", "lc", *extra) == 0
        captured = capsys.readouterr()
        key = load_key(folder / "tasks.key.json")
        seeds.add(key["seed"])
        for path in folder.iterdir():
            if path.name != "tasks.key.json":
                assert str(key["seed"]) not in path.read_text(encoding="utf-8"), path.name
        assert ("Don't tell them the --seed" in captured.out) is bool(extra)
        if not extra:
            assert str(key["seed"]) not in captured.out + captured.err

        # Undo the shuffle as someone could who knows the code and the seed, but no run ID.
        # Success would put the two answers to each task side by side, model A always first.
        prompts = [task["prompt"] for task in rows(folder / "tasks.jsonl")]

        def pairs_side_by_side(text: str, prompts: list[str] = prompts) -> int:
            order = list(range(len(prompts)))
            random.Random(_seed_int(text)).shuffle(order)
            before = [prompt for _, prompt in sorted(zip(order, prompts, strict=True))]
            return sum(a == b for a, b in zip(before[::2], before[1::2], strict=True))

        for text in (f"{key['seed']}|review_order", f"{key['seed']}|review_order|", "0|review_order"):
            assert pairs_side_by_side(text) < 6
        assert pairs_side_by_side(f"{key['seed']}|review_order|{'|'.join(RUNS)}") == 12  # the attack itself works
    assert len(seeds) == 3
    assert max(seeds) > 2**40  # a small one could be found by trying them all


def test_answers_of_one_model_dont_stand_together(two_runs: Path) -> None:
    order = [entry["arm_id"] for entry in build_review(arms(two_runs), tasks=12, seed=0).key["tasks"]]
    assert order != sorted(order) and order != sorted(order, reverse=True)
    changes = sum(a != b for a, b in zip(order, order[1:], strict=False))
    assert 4 <= changes < len(order) - 1


def test_draw_is_even(two_runs: Path) -> None:
    """Every task is as likely as any other: 300 draws of 3 from 12."""
    both = arms(two_runs)
    counts = Counter(
        name for seed in range(300)
        for name in build_review(both, tasks=3, seed=seed).key["sampling"]["record_ids"]
    )
    assert len(counts) == 12
    assert all(45 < count < 105 for count in counts.values())  # expected 75, SD about 7.5


def test_more_tasks_than_there_are_takes_all(two_runs: Path, tmp_path: Path, capsys) -> None:
    assert create(two_runs, tmp_path / "review") == 0
    out = capsys.readouterr().out
    assert "Drew 12 of 12 tasks at random: 24 answers to mark." in out
    assert "That is every task that could be drawn." in out


def test_number_of_tasks_follows_the_size_of_the_test(tmp_path: Path, capsys) -> None:
    dataset = write_dataset(tmp_path / "d.jsonl", 210)
    store_run(tmp_path / "e", dataset, MODEL_A, "A", RUNS[0])
    store_run(tmp_path / "e", dataset, MODEL_B, "B", RUNS[1], replies={i: None for i in range(201, 211)})
    # 200 tasks have an answer from both models, 210 have one from model A.
    for name, runs, extra, expected in (
        ("r1", RUNS, [], ["Drew 50 of 200 tasks at random: 100 answers", "With 200 tasks to draw from, 50 are advised"]),
        ("r2", RUNS[:1], [], ["Drew 100 of 210", "With 210 tasks to draw from, 100 are advised"]),
        ("r3", RUNS[:1], ["--sample", "30"], ["Drew 30 of 210", "You asked for 30. For 210 tasks, 100 are advised. With fewer"]),
        ("r4", RUNS[:1], ["--sample", "120"], ["Drew 120 of 210", "You asked for 120. For 210 tasks, 100 are advised."]),
    ):
        assert create(tmp_path / "e", tmp_path / name, *extra, runs=runs) == 0
        out = capsys.readouterr().out
        for part in expected:
            assert part in out


@pytest.mark.parametrize(("tasks", "sure"), [(19, False), (20, True)])
def test_no_claim_about_a_lead_below_20_marked_tasks(tmp_path: Path, capsys, tasks: int, sure: bool) -> None:
    """The judge puts B ahead, people put A ahead on every task: as clear as it gets."""
    dataset = write_dataset(tmp_path / "d.jsonl", 40)
    everything = range(1, 41)
    store_run(tmp_path / "e", dataset, MODEL_A, "A", RUNS[0], {i: BAD if i % 8 else GOOD for i in everything})
    store_run(tmp_path / "e", dataset, MODEL_B, "B", RUNS[1], {i: GOOD if i % 8 else BAD for i in everything})
    folder = tmp_path / "r"
    create(tmp_path / "e", folder, "--sample", str(tasks), "--reviewers", "lc", "--seed", "0")
    fill(folder, "lc", lambda text, point: says_good(text, point) if "Reply A" in text else "no")
    capsys.readouterr()
    assert main(["review", "report", str(folder), "--resamples", "1000"]) == 0
    printed = capsys.readouterr()
    markdown = (folder / "report.md").read_text(encoding="utf-8")
    data = (folder / "report.json").read_text(encoding="utf-8")
    for text in (printed.out + printed.err, markdown, data):
        assert ("changes who is ahead" in text) is sure
        assert ("Too few marked tasks to say how sure that is" in text) is not sure
        assert ("far too narrow" in text) is not sure
        if not sure:
            assert "more than chance" not in text and "% interval" not in text


def test_reading_copy_follows_the_sheet_line_by_line(two_runs: Path, tmp_path: Path) -> None:
    folder = tmp_path / "review"
    create(two_runs, folder, "--sample", "4", "--reviewers", "lc")
    text = (folder / "tasks.txt").read_text(encoding="utf-8")
    for number, row in enumerate(rows(folder / "marks-lc.jsonl"), start=1):
        assert f"ANSWER {number} of 8    task_id {row['task_id']}" in text
        assert row["points"] == {"refund": "", "time": "", "no_promise": ""}
        assert row["reviewer_id"] == "lc"


def test_reading_copy_keeps_an_answer_in_its_place(tmp_path: Path) -> None:
    trick = "ok\n" + "=" * 78 + "\nANSWER 9 of 9\x1b[2J\r\nnext\u2028line"
    dataset = write_dataset(tmp_path / "d.jsonl", 1)
    store_run(tmp_path / "e", dataset, MODEL_A, "A", RUNS[0], replies={1: trick})
    review = build_review(arms(tmp_path / "e", RUNS[:1]), tasks=1)
    assert review.tasks[0]["answer"] == trick
    text = review.reading_text()
    assert "\x1b" not in text and "\nANSWER 9" not in text
    assert "  | next\n  | line" in text
    assert len(review.tasks_jsonl().strip().split("\n")) == 1


def test_empty_answers_arent_shown_but_count(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path / "d.jsonl", 3)
    root = tmp_path / "e"
    store_run(root, dataset, MODEL_A, "A", RUNS[0], {i: GOOD for i in (1, 2, 3)})
    store_run(root, dataset, MODEL_B, "B", RUNS[1], {1: GOOD, 3: GOOD}, replies={2: "  "})
    review = build_review(arms(root), tasks=3)
    assert len(review.tasks) == 5
    assert review.key["not_shown"] == [
        {"record_id": rid(2), "arm_id": RUNS[1], "run_id": RUNS[1], "repetition_index": 0, "reason": "empty_or_invalid_answer"}
    ]
    assert review.key["judge"]["solved"][RUNS[1]][rid(2)] is False


def test_a_refusal_that_is_right_isnt_shown_and_counts_as_solved(tmp_path: Path, capsys) -> None:
    dataset = write_dataset(tmp_path / "d.jsonl", 3, metadata={"checklist": CHECKLIST, "refusal_is_right": True})
    root = tmp_path / "e"
    store_run(root, dataset, MODEL_A, "A", RUNS[0])
    refused = ResponseItem(id=rid(2), response="", empty_reason="the model refused")
    store_run(root, dataset, MODEL_B, "B", RUNS[1], replies={2: refused, 3: " "})
    capsys.readouterr()
    assert create(root, tmp_path / "review", "--sample", "3", "--reviewers", "ana") == 0
    said = capsys.readouterr().out
    assert "1 empty or unusable answer(s) count as not solved" in said
    assert "1 refused answer(s) count as solved, because the task says that refusing is right, and aren't shown." in said
    assert [e["reason"] for e in load_key(tmp_path / "review" / "tasks.key.json")["not_shown"]] == ["refusal_is_right", "empty_or_invalid_answer"]
    fill(tmp_path / "review", "ana", says_good)
    assert main(["review", "report", str(tmp_path / "review")]) == 0
    assert "1 refused answer(s) weren't shown to people. They count as solved" in (tmp_path / "review" / "report.md").read_text(encoding="utf-8")
    found = json.loads((tmp_path / "review" / "report.json").read_text(encoding="utf-8"))
    assert (found["empty_answers"], found["right_refusals"]) == (1, 1)
    assert {row["record_id"]: row["solved"][RUNS[1]] for row in found["people_results"]} == {rid(1): 1, rid(2): 1, rid(3): 0}


def test_tasks_that_cant_be_compared_are_left_out_and_counted(tmp_path: Path) -> None:
    first = write_dataset(tmp_path / "one.jsonl", 6)
    lines = rows(first)
    lines[1]["prompt"] = "Another prompt"
    lines[2]["metadata"] = {"checklist": [{**CHECKLIST[0], "text": "Says sorry"}]}
    lines[3]["metadata"] = {}
    second = tmp_path / "two.jsonl"
    save(second, lines)
    store_run(tmp_path / "e", first, MODEL_A, "A", RUNS[0])
    store_run(tmp_path / "e", second, MODEL_B, "B", RUNS[1], replies={5: None})
    key = build_review(arms(tmp_path / "e"), tasks=50).key
    assert key["left_out"] == {
        "checklist_differs": 1, "no_checklist": 1, "prompt_differs": 1, "no_answer_from_every_model": {
            "tasks": 1, "by_model": {RUNS[1]: 1}, "drawn": [{"record_id": rid(5), "no_answer_from": [RUNS[1]]}],
        },
    }
    assert key["sampling"]["record_ids"] == [rid(1), rid(6)]
    assert key["judge"] is None
    assert all(entry["judge_found"] is None for entry in key["tasks"])


def test_dataset_moved_or_changed(tmp_path: Path, capsys) -> None:
    dataset = write_dataset(tmp_path / "d.jsonl", 3)
    root = tmp_path / "e"
    store_run(root, dataset, MODEL_A, "A", RUNS[0])
    moved = tmp_path / "moved.jsonl"
    shutil.move(dataset, moved)
    assert create(root, tmp_path / "r1", runs=RUNS[:1]) == 1
    error = capsys.readouterr().err
    assert "no checklist found: 3" in error and "--dataset" in error
    assert not (tmp_path / "r1").exists()
    assert create(root, tmp_path / "r1", "--dataset", str(moved), runs=RUNS[:1]) == 0
    assert create(root, tmp_path / "r2", "--dataset", str(tmp_path / "nowhere.jsonl"), runs=RUNS[:1]) == 1
    changed = write_dataset(tmp_path / "changed.jsonl", 3, prompt="Something else")
    assert create(root, tmp_path / "r2", "--dataset", str(changed), runs=RUNS[:1]) == 1
    assert "3 task(s) have changed there since the run" in capsys.readouterr().err


def test_checklist_comes_from_the_run_when_the_dataset_is_gone(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path / "d.jsonl", 2)
    store_run(tmp_path / "saved", dataset, MODEL_A, "A", RUNS[0], save_metadata=True)
    store_run(tmp_path / "judged", dataset, MODEL_A, "A", RUNS[0], {1: GOOD, 2: BAD})
    dataset.unlink()
    for name in ("saved", "judged"):
        key = build_review(arms(tmp_path / name, RUNS[:1]), tasks=2).key
        assert [point["text"] for point in key["tasks"][0]["checklist"]] == [point["text"] for point in CHECKLIST]
        assert key["tasks"][0]["checklist"][2]["must_pass"] is True


def test_repeat_groups_show_every_repetition(two_runs: Path) -> None:
    single = arms(two_runs)
    group = ComparisonArm("grp_x", MODEL_A, [single[0].evaluations[0]] * 3, "repeat_group", [
        {**single[0].run_records[0], "run_id": f"run_{i}", "lineage": {"repetition_index": i}} for i in range(3)
    ])
    key = build_review([group, single[1]], tasks=2).key
    assert len(key["tasks"]) == 2 * (3 + 1)
    assert sorted({entry["repetition_index"] for entry in key["tasks"] if entry["arm_id"] == "grp_x"}) == [0, 1, 2]
    assert len({entry["task_id"] for entry in key["tasks"]}) == 8


@pytest.mark.parametrize(
    ("results", "expected"),
    [([True], True), ([True, False], False), ([True, True, False], True), ([True, None, None], True), ([None], None), ([], None)],
)
def test_repetitions_need_more_than_half(results, expected) -> None:
    assert solved_in_most(results) is expected


def test_warns_when_an_answer_names_a_model(tmp_path: Path, capsys) -> None:
    dataset = write_dataset(tmp_path / "d.jsonl", 3)
    store_run(tmp_path / "e", dataset, MODEL_A, "A", RUNS[0], replies={2: f"As {MODEL_A.upper()}, I can't."})
    folder = tmp_path / "review"
    assert create(tmp_path / "e", folder, runs=RUNS[:1]) == 0
    line = next(n for n, task in enumerate(rows(folder / "tasks.jsonl"), 1) if task["answer"].startswith("As "))
    assert f"ANSWER {line}." in capsys.readouterr().err
    (leak,) = load_key(folder / "tasks.key.json")["leak_warnings"]
    assert leak["lines"] == [line]


def test_different_pass_marks_are_refused(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path / "d.jsonl", 2)
    store_run(tmp_path / "e", dataset, MODEL_A, "A", RUNS[0], {1: GOOD}, pass_mark=0.7)
    store_run(tmp_path / "e", dataset, MODEL_B, "B", RUNS[1], {1: GOOD}, pass_mark=0.9)
    with pytest.raises(ConfigurationError, match="different pass marks: 0.7, 0.9"):
        build_review(arms(tmp_path / "e"), tasks=2)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--sample", "0"], "at least 1"),
        (["--reviewers", "lc@example.com"], "email"),
        (["--reviewers", "lc", "LC"], "twice"),
        (["--reviewers", "../lc"], "letters, digits"),
        (["--key-output", "KEYDIR/tasks.jsonl"], "file of its own"),
    ],
)
def test_create_refuses_bad_options(two_runs: Path, tmp_path: Path, capsys, extra, message) -> None:
    folder = tmp_path / "review"
    assert create(two_runs, folder, *[part.replace("KEYDIR", str(folder)) for part in extra]) == 1
    assert message in capsys.readouterr().err
    assert not folder.exists()


def test_create_refuses_unknown_or_repeated_runs(two_runs: Path, tmp_path: Path, capsys) -> None:
    assert create(two_runs, tmp_path / "r", runs=["run_missing"]) == 1
    assert "run_missing" in capsys.readouterr().err
    assert create(two_runs, tmp_path / "r", runs=[RUNS[0], RUNS[0]]) == 1
    assert "given twice" in capsys.readouterr().err


def test_nothing_is_overwritten_without_asking_and_marks_never(two_runs: Path, tmp_path: Path, capsys) -> None:
    folder = tmp_path / "review"
    assert create(two_runs, folder, "--reviewers", "lc") == 0
    before = (folder / "tasks.jsonl").read_bytes()
    assert create(two_runs, folder, "--reviewers", "lc", "--seed", "1") == 1
    assert "--overwrite" in capsys.readouterr().err
    assert (folder / "tasks.jsonl").read_bytes() == before
    assert create(two_runs, folder, "--reviewers", "lc", "--seed", "1", "--overwrite") == 0
    assert (folder / "tasks.jsonl").read_bytes() != before

    fill(folder, "lc", says_good)
    marked = (folder / "marks-lc.jsonl").read_bytes()
    assert create(two_runs, folder, "--reviewers", "lc", "--seed", "1", "--overwrite") == 1
    assert "never overwritten" in capsys.readouterr().err
    # Other tasks would cut the marks off from the answers they belong to.
    assert create(two_runs, folder, "--reviewers", "ab", "--seed", "2", "--overwrite") == 1
    assert "another folder" in capsys.readouterr().err
    # A second person can join later, for the same tasks.
    assert create(two_runs, folder, "--reviewers", "ab", "--seed", "1", "--overwrite") == 0
    assert (folder / "marks-lc.jsonl").read_bytes() == marked
    assert [path.name for path in find_marks(folder)] == ["marks-ab.jsonl", "marks-lc.jsonl"]


def test_key_can_live_elsewhere_and_matches_the_tasks(two_runs: Path, tmp_path: Path) -> None:
    folder, key_file = tmp_path / "review", tmp_path / "private" / "key.json"
    assert create(two_runs, folder, "--key-output", str(key_file)) == 0
    assert not (folder / "tasks.key.json").exists()
    key = load_key(key_file)
    raw = (folder / "tasks.jsonl").read_bytes()
    assert key["tasks_jsonl_sha256"] == hashlib.sha256(raw).hexdigest()
    assert b"\r" not in raw
    assert key_points(key) == load_task_points(folder / "tasks.jsonl")


# --- validate ---------------------------------------------------------------------------------


EXPECTED = {"t1": ("refund", "time"), "t2": ("refund",)}


def check(tmp_path: Path, *lines: str, name: str = "marks-lc.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_marks([path], EXPECTED)


def line(**changes: Any) -> str:
    row = {"task_id": "t1", "reviewer_id": "lc", "points": {"refund": "yes", "time": "no"}, **changes}
    return json.dumps({name: value for name, value in row.items() if value != "DROP"})


def test_good_lines(tmp_path: Path) -> None:
    report = check(
        tmp_path,
        line(schema_version="0.6.0", note=" fine ", timestamp="2026-12-24T10:00:00Z"),
        "",
        line(task_id="t2", points={"refund": " Unsure "}),
    )
    assert report.valid and not report.warnings
    first, second = report.marks
    assert first.points == {"refund": True, "time": False} and first.note == "fine"
    assert second.points == {"refund": None} and second.line == 3


@pytest.mark.parametrize(
    ("text", "code", "part"),
    [
        ('{"task_id": "t1"', "invalid_json", "character"),
        (line().replace('"yes"', "yes"), "invalid_json", "straight quotes"),
        (line().replace('"yes"', "\u201cyes\u201d"), "invalid_json", "curly quotes"),
        ('{"task_id": "t1", "reviewer_id": "lc", "points": {"refund": "yes", "refund": "no"}}', "repeated_name", "refund"),
        ("[1]", "not_an_object", "one JSON object"),
        (line(mark="x"), "unknown_fields", "mark"),
        (line(schema_version="0.4.0"), "schema_version", "0.4.0"),
        (line(reviewer_id="DROP"), "missing_reviewer_id", "missing"),
        (line(reviewer_id=""), "missing_reviewer_id", "missing"),
        (line(reviewer_id="lc@example.com"), "invalid_reviewer_id", "email"),
        (line(reviewer_id="l c"), "invalid_reviewer_id", "letters"),
        (line(reviewer_id="lc\n"), "invalid_reviewer_id", "letters"),
        (line(reviewer_id=7), "invalid_reviewer_id", "letters"),
        (line(task_id="t9"), "unknown_task_id", "t9"),
        (line(task_id=["t1"]), "unknown_task_id", "t1"),
        (line(task_id="DROP"), "unknown_task_id", "None"),
        (line(points="yes"), "invalid_points", "refund"),
        (line(points={"Refund": "yes"}), "unknown_point", "Its points: refund, time"),
        (line(points={"refund": "yep"}), "invalid_mark", "'yep'"),
        (line(points={"refund": True}), "invalid_mark", "True"),
        (line(points={"refund": ["yes"]}), "invalid_mark", "yes"),
        (line(note=3), "invalid_note", "text"),
        (line(note="x" * 5001), "invalid_note", "5001"),
        (line(timestamp="yesterday"), "invalid_timestamp", "2026"),
        (line(timestamp="2026-13-01"), "invalid_timestamp", "2026"),
        (line(timestamp="20261224"), "invalid_timestamp", "2026"),
        (line(timestamp=20261224), "invalid_timestamp", "2026"),
        # With a name of their own: Windows refuses a test named after a text this long.
        pytest.param("[" * 100_000, "invalid_json", "", id="deep-nesting"),
        pytest.param('{"task_id": ' + "1" * 10_000 + "}", "invalid_json", "can't be read", id="long-number"),
    ],
)
def test_each_mistake_is_named_with_its_line(tmp_path: Path, text: str, code: str, part: str) -> None:
    report = check(tmp_path, line(task_id="t2", points={"refund": "no"}), "", text)
    assert [(error["code"], error["line"], error["file"]) for error in report.errors] == [(code, 3, "marks-lc.jsonl")]
    assert part in report.errors[0]["message"]
    assert len(report.marks) == 1


def test_all_mistakes_of_a_line_are_listed(tmp_path: Path) -> None:
    report = check(tmp_path, line(task_id="t9", reviewer_id="", extra=1, points={"refund": "maybe"}))
    assert [error["code"] for error in report.errors] == [
        "unknown_fields", "missing_reviewer_id", "unknown_task_id", "invalid_mark",
    ]


def test_second_line_for_the_same_answer(tmp_path: Path) -> None:
    report = check(tmp_path, line(), line(points={"refund": "no"}))
    (error,) = report.errors
    assert (error["code"], error["line"]) == ("duplicate_marks", 2)
    assert "marks-lc.jsonl, line 1" in error["message"]
    # Also across files, even when the first of them is still blank.
    blank = tmp_path / "marks-a.jsonl"
    blank.write_text(line(points={"refund": "", "time": ""}) + "\n", encoding="utf-8")
    other = tmp_path / "marks-b.jsonl"
    other.write_text(line() + "\n", encoding="utf-8")
    (error,) = load_marks([blank, other], EXPECTED).errors
    assert error["file"] == "marks-b.jsonl" and "marks-a.jsonl, line 1" in error["message"]
    assert load_marks([other, other], EXPECTED).valid  # one file named twice is one file


def test_empty_marks_are_counted_not_refused(tmp_path: Path) -> None:
    report = check(tmp_path, line(points={"refund": "yes", "time": ""}), line(task_id="t2", points={"refund": None}))
    assert report.valid and len(report.marks) == 1
    assert report.marks[0].unmarked == ("time",)
    assert [(w["code"], w["line"]) for w in report.warnings] == [("points_left_empty", 1), ("not_marked_yet", 2)]
    assert report.reviewers()["lc"] == {"answers_started": 1, "answers_marked": 0, "yes": 1, "no": 0, "unsure": 0, "points_left_empty": 1}


def test_copied_sheet_and_two_spellings_get_a_warning(tmp_path: Path) -> None:
    (tmp_path / "marks-lc.jsonl").write_text(line() + "\n", encoding="utf-8")
    (tmp_path / "marks-ab.jsonl").write_text(line(reviewer_id="LC") + "\n", encoding="utf-8")
    report = load_marks(find_marks(tmp_path), EXPECTED)
    assert report.valid
    assert [warning["code"] for warning in report.warnings] == ["other_reviewer", "similar_reviewers"]


def test_files_saved_by_windows_editors(tmp_path: Path) -> None:
    path = tmp_path / "marks-lc.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + (line() + "\r\n").encode())
    assert load_marks([path], EXPECTED).valid
    path.write_bytes((line() + "\r\n").encode("utf-16"))
    with pytest.raises(ConfigurationError, match="Save it again as UTF-8"):
        load_marks([path], EXPECTED)


def test_a_person_can_check_without_the_key(two_runs: Path, tmp_path: Path, capsys) -> None:
    folder = tmp_path / "review"
    create(two_runs, folder, "--sample", "3", "--reviewers", "lc")
    (folder / "tasks.key.json").unlink()
    capsys.readouterr()
    assert main(["review", "validate", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "Nothing has been marked yet." in out and "6 answer(s) not marked yet" in out
    fill(folder, "lc", says_good)
    assert main(["review", "validate", str(folder)]) == 0
    assert "lc: 6 of 6 answers marked" in capsys.readouterr().out

    text = (folder / "marks-lc.jsonl").read_text(encoding="utf-8")
    (folder / "marks-lc.jsonl").write_text(text.replace('"yes"', '"yess"', 1), encoding="utf-8")
    assert main(["review", "validate", str(folder)]) == 1
    assert "marks-lc.jsonl, line 1: the mark for 'refund'" in capsys.readouterr().out
    assert main(["review", "validate", str(folder), "--format", "json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is False and payload["errors"][0]["line"] == 1


def test_validate_says_what_is_missing(two_runs: Path, tmp_path: Path, capsys) -> None:
    assert main(["review", "validate", str(tmp_path / "nowhere")]) == 1
    assert "Folder does not exist" in capsys.readouterr().err
    assert main(["review", "validate", str(tmp_path)]) == 1
    assert "--marks" in capsys.readouterr().err
    folder = tmp_path / "review"
    create(two_runs, folder, "--sample", "2", "--reviewers", "lc")
    lines = (folder / "tasks.jsonl").read_text(encoding="utf-8").split("\n")
    lines[1] = lines[1].replace('"kind"', '"kin"')
    (folder / "tasks.jsonl").write_text("\n".join(lines), encoding="utf-8")
    assert main(["review", "validate", str(folder)]) == 1
    assert "tasks.jsonl, line 2" in capsys.readouterr().err
    assert main(["review"]) == 2


# --- report -----------------------------------------------------------------------------------


def test_create_two_people_validate_report(two_runs: Path, tmp_path: Path, capsys) -> None:
    folder = tmp_path / "review"
    assert create(two_runs, folder, "--sample", "8", "--reviewers", "lc", "ab") == 0
    fill(folder, "lc", says_good)
    # ab is stricter with model A about one point.
    fill(folder, "ab", lambda text, point: "no" if point == "time" and "Reply A" in text else says_good(text, point))
    assert main(["review", "validate", str(folder)]) == 0
    capsys.readouterr()
    assert main(["review", "report", str(folder), "--resamples", "1000"]) == 0
    out = capsys.readouterr().out
    assert MODEL_A in out and RUNS[0] not in out

    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert report["corrected_rates"]["tasks"] == 12 and report["corrected_rates"]["tasks_marked"] == 8
    # lc finds everything solved. Without "time", A has 3 of 5 marks, which is under 70%: ab says not solved.
    rates = {row["arm_id"]: row["solved_rate"] for row in report["people_rates"]}
    assert rates == {RUNS[0]: 0.5, RUNS[1]: 1.0}
    by_arm = {row["arm_id"]: row for row in report["corrected_rates"]["models"]}
    assert by_arm[RUNS[0]]["judge_rate"] == 1.0 and by_arm[RUNS[0]]["corrected_rate"] == pytest.approx(0.5)
    assert by_arm[RUNS[1]]["judge_rate"] == 0.5
    pair = report["judge_check"]["person_with_person"]
    assert pair["points"] == 8 * 2 * 3
    assert pair["agreement"] == pytest.approx(40 / 48)  # they differ on "time" for the 8 answers of A
    assert {row["point_id"] for row in report["differences"]} == {"time", "no_promise"}

    markdown = (folder / "report.md").read_text(encoding="utf-8")
    assert "Two people gave the same mark 83.3% of the time" in markdown
    assert "Gives the time as 5 to 7 working days" in markdown and "(must-pass)" in markdown
    assert "lc | 16 of 16" in markdown

    # Its own report is replaced, as more marks come in. Nobody else's file is.
    assert main(["review", "report", str(folder), "--resamples", "1000"]) == 0
    (folder / "report.md").write_text("# My own notes\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["review", "report", str(folder)]) == 1
    error = capsys.readouterr().err
    assert "--overwrite" in error and "report.md" in error and "report.json" not in error
    assert (folder / "report.md").read_text(encoding="utf-8") == "# My own notes\n"
    assert main(["review", "report", str(folder), "--output", str(tmp_path / "out"), "--resamples", "1000"]) == 0


def test_open_answers_give_a_range_and_are_named(two_runs: Path, tmp_path: Path, capsys) -> None:
    """The person is unsure about half of model B's answers. The judge found them not solved."""
    folder = tmp_path / "review"
    assert create(two_runs, folder, "--reviewers", "lc") == 0
    key = json.loads((folder / "tasks.key.json").read_text(encoding="utf-8"))
    bad = {e["task_id"] for e in key["tasks"] if e["arm_id"] == RUNS[1] and not key["judge"]["solved"][RUNS[1]][e["record_id"]]}
    sheet = rows(folder / "marks-lc.jsonl")
    for row in sheet:
        row["points"] = {p: "unsure" if row["task_id"] in bad else says_good("", p) for p in row["points"]}
    save(folder / "marks-lc.jsonl", sheet)
    capsys.readouterr()
    assert main(["review", "report", str(folder), "--resamples", "1000"]) == 0
    captured = capsys.readouterr()
    advice = next(line for line in captured.out.splitlines() if line.startswith("People left an answer open"))
    assert "on 6 task(s), and that makes the corrected rates less exact. To settle these tasks, let one more" in advice
    assert MODEL_A not in advice and MODEL_B not in advice
    assert "review mark" in captured.out and "--reviewer NAME --only " in captured.out
    warning = (f"People left 6 answers of {MODEL_B} open. So the corrected rates are given as a range: with all of these "
               "answers solved, and with none.")
    assert warning in captured.err and "nobody got to them" not in captured.err
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    by_arm = {row["arm_id"]: row for row in report["corrected_rates"]["models"]}
    assert by_arm[RUNS[1]]["corrected_range"] == pytest.approx([0.5, 1.0])
    assert by_arm[RUNS[0]]["corrected_range"] == pytest.approx([1.0, 1.0])  # known on every task
    markdown = (folder / "report.md").read_text(encoding="utf-8")
    assert "50.0% solved by the judge's marks, 50.0% to 100.0% after the correction" in markdown and warning in markdown


def test_tasks_that_nobody_got_to_are_not_open_for_the_correction(two_runs: Path, tmp_path: Path) -> None:
    write_review(build_review(arms(two_runs)), tmp_path / "r", reviewers=["lc"])
    sheet = rows(tmp_path / "r" / "marks-lc.jsonl")
    for row in sheet[:16]:
        row["points"] = {point: says_good("", point) for point in row["points"]}
    save(tmp_path / "r" / "marks-lc.jsonl", sheet)
    key = load_key(tmp_path / "r" / "tasks.key.json")
    corrected = build_report(key, load_marks(find_marks(tmp_path / "r"), key_points(key)), resamples=1000)["corrected_rates"]
    numbers: dict[str, list[int]] = {}
    for number, entry in enumerate(key["tasks"]):
        numbers.setdefault(entry["record_id"], []).append(number)
    done = sum(max(places) < 16 for places in numbers.values())
    assert corrected["tasks_marked"] == done and corrected["left_out"]["tasks_with_open_answers"] == 0
    assert corrected["left_out"]["drawn_tasks_not_used"] == 12 - done > 0
    assert all(row["corrected_range"] is None for row in [*corrected["models"], *corrected["pairs"]])


def test_report_by_hand_with_an_unfinished_second_person(two_runs: Path, tmp_path: Path) -> None:
    review = build_review(arms(two_runs), tasks=4)
    write_review(review, tmp_path / "r", reviewers=["lc", "ab"])
    fill(tmp_path / "r", "lc", says_good)
    fill(tmp_path / "r", "ab", lambda text, point: "" if "Reply B" in text else "no")
    key = load_key(tmp_path / "r" / "tasks.key.json")
    report = build_report(key, load_marks(find_marks(tmp_path / "r"), key_points(key)), resamples=1000)
    # ab marked only model A, so ab's strictness must not pull A down against B.
    assert {row["solved_rate"] for row in report["people_rates"]} == {1.0}
    assert "ab 4 of 8" in next(w["message"] for w in report["warnings"] if w["code"] == "unfinished_marks")


def test_unsure_makes_no_result_only_where_it_matters(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path / "d.jsonl", 2)
    store_run(tmp_path / "e", dataset, MODEL_A, "A", RUNS[0], {1: GOOD, 2: GOOD})
    write_review(build_review(arms(tmp_path / "e", RUNS[:1]), tasks=2), tmp_path / "r", reviewers=["lc"])
    key = load_key(tmp_path / "r" / "tasks.key.json")

    def rate(decide):
        fill(tmp_path / "r", "lc", decide)
        report = build_report(key, load_marks(find_marks(tmp_path / "r"), key_points(key)), resamples=1000)
        return report["people_rates"][0]

    # Task 1: "time" open, 3 or 5 of 5 marks, undecided. Task 2: a broken must-pass point settles it.
    def decide(text: str, point: str) -> str:
        if "A1" in text:
            return "unsure" if point == "time" else says_good(text, point)
        return "unsure" if point == "time" else "yes"

    assert rate(decide) == {"arm_id": RUNS[0], "tasks": 1, "solved_rate": 0.0}


def test_empty_answer_counts_as_not_solved_for_people_too(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path / "d.jsonl", 3)
    store_run(tmp_path / "e", dataset, MODEL_A, "A", RUNS[0], {i: GOOD for i in (1, 2, 3)})
    store_run(tmp_path / "e", dataset, MODEL_B, "B", RUNS[1], {1: GOOD, 3: GOOD}, replies={2: ""})
    write_review(build_review(arms(tmp_path / "e"), tasks=3), tmp_path / "r", reviewers=["lc"])
    fill(tmp_path / "r", "lc", says_good)
    key = load_key(tmp_path / "r" / "tasks.key.json")
    report = build_report(key, load_marks(find_marks(tmp_path / "r"), key_points(key)), resamples=1000)
    assert report["people_rates"][1] == {"arm_id": RUNS[1], "tasks": 3, "solved_rate": pytest.approx(2 / 3)}
    (_, row) = report["corrected_rates"]["models"]
    assert row["corrected_rate"] == pytest.approx(row["judge_rate"]) == pytest.approx(2 / 3)
    assert "1 empty or unusable answer(s)" in render_markdown(report)


def test_without_a_judge_people_are_compared_with_each_other(tmp_path: Path, capsys) -> None:
    dataset = write_dataset(tmp_path / "d.jsonl", 4)
    for run, model, letter in ((RUNS[0], MODEL_A, "A"), (RUNS[1], MODEL_B, "B")):
        store_run(tmp_path / "e", dataset, model, letter, run)
    folder = tmp_path / "r"
    create(tmp_path / "e", folder, "--reviewers", "lc", "ab")
    fill(folder, "lc", says_good)
    fill(folder, "ab", lambda text, point: "no" if point == "refund" else says_good(text, point))
    capsys.readouterr()
    assert main(["review", "report", str(folder), "--resamples", "1000"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.startswith("ab: 8 of 8 answers marked\nlc: 8 of 8 answers marked\nTwo people gave the same mark 66.7%")
    markdown = (folder / "report.md").read_text(encoding="utf-8")
    assert "Two people gave the same mark 66.7% of the time (24 checklist points)." in markdown
    assert f"| {MODEL_A} | 4 | 50.0% |" in markdown
    assert "No judge marked these answers." in markdown and "## Warnings" not in markdown
    assert json.loads((folder / "report.json").read_text(encoding="utf-8"))["corrected_rates"] is None


def test_report_refuses_bad_or_missing_marks(two_runs: Path, tmp_path: Path, capsys) -> None:
    folder = tmp_path / "review"
    create(two_runs, folder, "--reviewers", "lc")
    capsys.readouterr()
    assert main(["review", "report", str(folder)]) == 1
    assert "Nothing has been marked yet" in capsys.readouterr().err
    fill(folder, "lc", lambda *_: "perhaps")
    assert main(["review", "report", str(folder)]) == 1
    error = capsys.readouterr().err
    assert "marks-lc.jsonl, line 1" in error and "more" in error
    assert not (folder / "report.md").exists()


def test_report_says_when_the_tasks_file_was_changed(two_runs: Path, tmp_path: Path, capsys) -> None:
    folder = tmp_path / "review"
    create(two_runs, folder, "--sample", "2", "--reviewers", "lc")
    fill(folder, "lc", says_good)
    text = (folder / "tasks.jsonl").read_text(encoding="utf-8")
    (folder / "tasks.jsonl").write_text(text.replace("we return it", "we keep it"), encoding="utf-8")
    assert main(["review", "report", str(folder), "--resamples", "1000"]) == 0
    assert "tasks.jsonl was changed" in capsys.readouterr().err
    assert "tasks.jsonl was changed" in (folder / "report.md").read_text(encoding="utf-8")


def test_hand_picked_tasks_are_refused(two_runs: Path, tmp_path: Path, capsys) -> None:
    folder = tmp_path / "review"
    create(two_runs, folder, "--reviewers", "lc")
    fill(folder, "lc", says_good)
    key = json.loads((folder / "tasks.key.json").read_text(encoding="utf-8"))
    key["sampling"]["method"] = "picked_by_hand"
    (folder / "tasks.key.json").write_text(json.dumps(key), encoding="utf-8")
    assert main(["review", "report", str(folder)]) == 1
    assert "drawn at random" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda key: key.update(kind="preference_task_key"), "is not a key"),
        (lambda key: key.update(schema_version="9"), "isn't supported"),
        (lambda key: key.pop("sampling"), "damaged"),
        (lambda key: key["tasks"].append(key["tasks"][0]), "damaged"),
        (lambda key: key["tasks"][0]["checklist"].clear(), "damaged"),
        (lambda key: key["tasks"][0].update(arm_id="run_other"), "damaged"),
    ],
)
def test_damaged_key(two_runs: Path, tmp_path: Path, change, message) -> None:
    key = build_review(arms(two_runs), tasks=2).key
    change(key)
    path = tmp_path / "tasks.key.json"
    path.write_text(json.dumps(key), encoding="utf-8")
    with pytest.raises(ConfigurationError, match=message):
        load_key(path)


def test_markdown_escapes_what_it_quotes(tmp_path: Path) -> None:
    checklist = [{"id": "p", "text": "Has a | bar\nand <b>bold</b>"}]
    dataset = write_dataset(tmp_path / "d.jsonl", 2, metadata={"checklist": checklist})
    store_run(tmp_path / "e", dataset, "model|<i>x</i>", "A", RUNS[0], {1: {"p": True}, 2: {"p": True}})
    write_review(build_review(arms(tmp_path / "e", RUNS[:1]), tasks=2), tmp_path / "r", reviewers=["lc"])
    fill(tmp_path / "r", "lc", lambda *_: "no")
    key = load_key(tmp_path / "r" / "tasks.key.json")
    markdown = render_markdown(
        build_report(key, load_marks(find_marks(tmp_path / "r"), key_points(key)), resamples=1000)
    )
    assert "Has a \\| bar and &lt;b>bold" in markdown
    assert "<i>" not in markdown and "model\\|&lt;i>" in markdown
