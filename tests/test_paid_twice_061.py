"""What keeps people from paying twice, or more than they know, and from sending tasks to a stranger (v0.6.1).

The model and the judge are ``OpenAICompatibleAdapter`` with a stand-in for the request, so nothing uses the
network. The addresses are made up.
"""

from __future__ import annotations

import errno
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from openbench import cli, confirm, own_runs, reporting
from openbench.adapters import OpenAICompatibleAdapter
from openbench.compare_notes import MAYBE_UNFAIR
from openbench.experiments import ExperimentManager
from openbench.filelock import FileLock

TASKS = 4
AT = ["--provider", "openai_compatible", "--endpoint", "https://a.example/v1", "--api-key-env", "MODEL_KEY"]
RUN = ["run", "--dataset", "t.jsonl", *AT, "--model", "m"]
JUDGE = ["--metrics", "llm_judge", "--judge-model", "judge", "--judge-endpoint", "https://j.example/v1",
         "--judge-api-key-env", "JUDGE_KEY"]
PRICED = ["--pricing-file", "p.json"]


class Service:
    """Answers every request, and remembers who was asked what, with which room."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str, int]] = []
        self.fails_after: int | None = None
        self.used = 1000

    def request(self, adapter: OpenAICompatibleAdapter, method: str, path: str, payload: dict | None = None) -> dict:
        assert payload is not None
        if self.fails_after is not None and len(self.asked) >= self.fails_after:
            raise RuntimeError("down")
        prompt, room = payload["messages"][-1]["content"], payload["max_tokens"]
        self.asked.append((adapter.model_name, prompt, room))
        judge = adapter.model_name == "judge"
        text = ("1" if "tie" in prompt else "5") if judge else "yes"
        return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": self.used if judge else 1}}

    def count(self, model: str) -> int:
        return sum(1 for name, *_ in self.asked if name == model)


@pytest.fixture(autouse=True)
def service(tmp_path, tmp_path_factory, monkeypatch) -> Service:
    monkeypatch.chdir(tmp_path)
    home = tmp_path_factory.mktemp("home")
    for variable in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(variable, str(home))
    monkeypatch.setenv("MODEL_KEY", "k")
    monkeypatch.setenv("JUDGE_KEY", "k")
    found = Service()
    monkeypatch.setattr(OpenAICompatibleAdapter, "_request", lambda self, *args, **kw: found.request(self, *args, **kw))
    write_tasks()
    # 1 USD for every 1,000 tokens of an answer.
    price = {"prompt_cost_per_1k_tokens": 0.0, "completion_cost_per_1k_tokens": 1.0}
    Path("p.json").write_text(json.dumps({"judge": price, "m": price}), encoding="utf-8")
    return found


def write_tasks(path: str = "t.jsonl", *, more: str = "", count: int = TASKS) -> str:
    Path(path).write_text("".join(
        json.dumps({"id": f"t{i}", "category": "c", "prompt": f"Q{i}{more}", "expected_answer": "yes"}) + "\n" for i in range(count)
    ), encoding="utf-8")
    return path


def half_a_run(service: Service, *options: str) -> str:
    """A run with two of its four answers."""
    service.asked.clear()
    service.fails_after = 2
    assert cli.main([*RUN, "--max-attempts", "1", *options]) == 1
    service.fails_after = None
    service.asked.clear()
    return newest()


def newest() -> str:
    return max(Path("experiments").glob("run_*"), key=lambda folder: folder.stat().st_ctime_ns).name


def change(run_id: str, **fields) -> None:
    path = Path("experiments") / run_id / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **fields}), encoding="utf-8")


def made_by_060(run_id: str) -> None:
    """Take out what older versions don't store."""
    path = Path("experiments") / run_id / "config.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored.pop("started_here", None)
    stored["metric_configuration"].pop("judge_max_tokens", None)
    stored["execution_configuration"].pop("cache_dirs", None)
    path.write_text(json.dumps(stored), encoding="utf-8")


def resume(run_id: str, *options: str) -> int:
    return cli.main(["runs", "resume", run_id, "--api-key-env", "MODEL_KEY", *options])


# --- after a full disk: answers that were paid for are scored ----------------------------------


@pytest.fixture
def full_disk(monkeypatch) -> set[str]:
    """Names of files for which the disk has no room."""
    names: set[str] = set()
    write = reporting.write_text

    def limited(path, text, **options):
        if Path(path).name in names:
            raise OSError(errno.ENOSPC, "No space left on device")
        return write(path, text, **options)

    monkeypatch.setattr(reporting, "write_text", limited)
    monkeypatch.setattr("openbench.experiments.write_text", limited)
    return names


@pytest.mark.parametrize("name", ["evaluation.json", "performance.json", "logs.jsonl"])
def test_a_run_is_scored_after_a_full_disk_without_asking_again(service, full_disk, capsys, name) -> None:
    full_disk.add(name)
    assert cli.main([*RUN, "--no-cache"]) == 1
    err = capsys.readouterr().err
    run = newest()
    assert "No space left on device" in err and f"openbench runs resume {run}" in err
    assert ExperimentManager().load_run_record(run).status == "partial"
    full_disk.clear()
    service.asked.clear()
    assert resume(run) == 0 and service.asked == []
    record = ExperimentManager().load_run_record(run)
    assert record.status == "completed" and record.aggregate_scores["accuracy"] == 1.0
    assert cli.main(["runs", "verify", run]) == 0


@pytest.mark.parametrize("name", ["evaluation.json", "performance.json"])
def test_a_run_of_an_older_version_that_says_completed_is_scored_too(service, name) -> None:
    assert cli.main([*RUN, "--no-cache"]) == 0
    run = newest()
    (Path("experiments") / run / name).unlink()
    made_by_060(run)
    service.asked.clear()
    assert resume(run) == 0 and service.asked == []
    assert ExperimentManager().load_evaluation(run).evaluated_items_count == TASKS
    assert ExperimentManager().load_performance(run)["total_requests"] == TASKS


def test_what_the_lost_answers_cost_counts_for_the_limit(service, full_disk, capsys) -> None:
    full_disk.add("performance.json")
    options = ["--max-tokens", "1000", *PRICED, *JUDGE, "--judge-max-tokens", "1000", "--max-cost", "100", "--no-cache"]
    assert cli.main([*RUN, *options]) == 1
    full_disk.clear()
    (Path("experiments") / newest() / "evaluation.json").unlink()
    service.asked.clear()
    assert resume(newest(), "--judge-api-key-env", "JUDGE_KEY") == 0 and service.asked == []
    spent = ExperimentManager().load_performance(newest())["cost_limit"]
    # 4 answers of 1 token, and the judge at the most, 4 times 1,000 tokens, because its numbers are lost.
    assert spent["used_in_all"] == pytest.approx(4.004)


# --- the folder of stored answers ---------------------------------------------------------------


def test_another_folder_of_stored_answers_stops_a_resume(service, capsys) -> None:
    assert cli.main([*RUN, "--cache-dir", "old answers"]) == 0  # the answers of another day
    run = half_a_run(service, "--cache-dir", "mine")
    capsys.readouterr()
    assert resume(run, "--cache-dir", "old answers") == 2
    err = capsys.readouterr().err
    assert "holds 2 answer(s) that would go into it now" in err and "Nothing was sent" in err and service.asked == []
    assert f"--cache-dir {Path('mine').resolve().as_posix()}" in err
    assert "cache_dirs" in (Path("experiments") / run / "config.json").read_text(encoding="utf-8")
    assert resume(run, "--cache-dir", "mine") == 0 and service.count("m") == 2


def test_a_folder_without_fitting_answers_does_no_harm(service) -> None:
    run = half_a_run(service, "--cache-dir", "mine")
    assert resume(run, "--cache-dir", "empty") == 0 and service.count("m") == 2


def test_a_folder_that_was_renamed_and_an_older_run_go_on(service) -> None:
    assert cli.main(RUN) == 0
    run = half_a_run(service, "--cache-dir", "mine")
    shutil.copytree(Path("experiments") / run, "kept")
    shutil.rmtree("mine")
    assert resume(run) == 0
    shutil.rmtree(Path("experiments") / run)
    shutil.copytree("kept", Path("experiments") / run)
    Path("mine").mkdir()
    made_by_060(run)
    assert resume(run) == 0


def test_the_stored_folder_names_no_person(service) -> None:
    run = half_a_run(service, "--cache-dir", str(Path.home() / "answers"))
    stored = (Path("experiments") / run / "config.json").read_text(encoding="utf-8")
    assert '"~/answers"' in stored and str(Path.home()) not in stored


# --- two picks at once --------------------------------------------------------------------------

PICK = ["pick", "--tasks", "t.jsonl", *AT[:2], "--endpoint", AT[3], "--api-key-env", "MODEL_KEY", "--models", "a", "b",
        "--gap", "0.2", "--yes", "--resamples", "100"]


def test_a_second_pick_stops_before_it_asks_a_question(service, capsys, monkeypatch) -> None:
    monkeypatch.setattr(confirm, "go_on", None)
    with FileLock(Path("experiments") / "pick.lock", timeout_seconds=0):
        assert cli.main(PICK) == 2 and "another pick is running" in capsys.readouterr().err


def test_a_second_pick_in_the_same_folder_sends_nothing(service, capsys) -> None:
    with FileLock(Path("experiments") / "pick.lock", timeout_seconds=0):
        assert cli.main(PICK) == 2
        err = capsys.readouterr().err
        assert "another pick is running in" in err and "No task was sent" in err and service.asked == []
        assert cli.main([*PICK, "--dry-run"]) == 0
        assert cli.main([*PICK, "--experiments-dir", "other", "--fresh"]) in (0, 1)
        assert service.count("a") == TASKS
    assert cli.main(PICK) in (0, 1)  # the file is still there, and nobody holds it


def test_a_pick_that_starts_while_this_one_waits_at_its_question(service, capsys, monkeypatch) -> None:
    lock = FileLock(Path("experiments") / "pick.lock", timeout_seconds=0)
    monkeypatch.setattr(confirm, "go_on", lambda plan, *, yes: lock.acquire() is None)
    assert cli.main(PICK) == 2
    lock.release()
    assert "another pick is running" in capsys.readouterr().err and service.asked == []


def test_a_crash_leaves_no_lock(service) -> None:
    hold = (
        "import os, signal, sys; from openbench.filelock import FileLock\n"
        "FileLock('experiments/pick.lock', timeout_seconds=0).acquire(); print('held', flush=True); sys.stdin.read()"
    )
    with subprocess.Popen([sys.executable, "-c", hold], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as other:
        assert other.stdout is not None and other.stdout.readline() == "held\n"
        assert cli.main(PICK) == 2 and service.asked == []
        other.kill()
        other.wait()
    assert Path("experiments/pick.lock").exists() and cli.main(PICK) in (0, 1)


def test_a_folder_that_cant_be_locked_only_gets_a_note(service, capsys, monkeypatch) -> None:
    def no_locks(self):
        raise OSError(errno.ENOLCK, "No locks available")

    from openbench.commands import pick

    monkeypatch.setattr(pick.FileLock, "acquire", no_locks)
    # Not the cache: its lock is the same class.
    assert cli.main([*PICK, "--fresh"]) in (0, 1)
    assert "nothing stops a second pick" in capsys.readouterr().err and service.count("a") == TASKS


# --- room for the judge -------------------------------------------------------------------------


def rooms(service: Service) -> set[int]:
    return {room for model, _, room in service.asked if model == "judge"}


def test_a_judge_has_plenty_of_room_and_a_note_when_it_had_less_before(service, capsys) -> None:
    assert cli.main([*RUN, *JUDGE, "--judge-max-tokens", "16"]) == 0
    old = newest()
    # As 0.6.0 stored its usual room: where the judge is described, and not as an option.
    path = Path("experiments") / old / "evaluation.json"
    evaluation = json.loads(path.read_text(encoding="utf-8"))
    evaluation["configuration"]["metric_options"]["llm_judge"].pop("max_tokens")
    path.write_text(json.dumps(evaluation), encoding="utf-8")
    service.asked.clear()
    assert cli.main([*RUN, *JUDGE]) == 0 and rooms(service) == {4096}
    new = newest()
    capsys.readouterr()
    assert cli.main(["runs", "compare", old, new]) == 0
    out = capsys.readouterr().out
    assert MAYBE_UNFAIR in out and f"the judge of llm_judge had different room for its reply (16 tokens for m ({old}); 4,096 tokens for m ({new}))" in out
    assert cli.main(["analyze", "--runs", old, new, "--metric", "llm_judge", "--resamples", "100"]) == 0
    assert "The judge of llm_judge had different room for its reply" in capsys.readouterr().out
    assert cli.main(["runs", "compare", new, new]) == 0
    assert MAYBE_UNFAIR not in capsys.readouterr().out


def test_the_history_says_it_too(service, answers, capsys) -> None:
    for room in (["--judge-max-tokens", "16"], []):
        assert cli.main([*answers, *room, "--history-file", "h.jsonl"]) == 0
    entries = [json.loads(line) for line in Path("h.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [entry["judge_max_tokens"] for entry in entries] == [{"llm_judge": 16}, {"llm_judge": 4096}]
    del entries[0]["judge_max_tokens"], entries[0]["metric_configuration"]["metric_options"]["llm_judge"]["max_tokens"]
    Path("h.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["history", "compare", *(entry["evaluation_id"] for entry in entries), "--store", "h.jsonl"]) == 0
    assert "16 tokens for the baseline; 4,096 tokens for the latest" in capsys.readouterr().out


@pytest.mark.parametrize(("old", "room"), [(True, 16), (False, 4096)])
def test_a_resumed_run_keeps_the_room_that_it_began_with(service, old, room) -> None:
    run = half_a_run(service, *JUDGE)
    if old:
        made_by_060(run)
    assert resume(run, "--judge-api-key-env", "JUDGE_KEY") == 0
    assert rooms(service) == {room} and service.count("m") == 2


def test_an_older_run_that_was_resumed_still_compares_with_another_old_one(service, capsys) -> None:
    runs = []
    for model in ("m", "n"):
        run = half_a_run(service, *JUDGE, "--model", model)
        made_by_060(run)
        runs.append(run)
        assert resume(run, "--judge-api-key-env", "JUDGE_KEY") == 0
    path = Path("experiments") / runs[0] / "evaluation.json"
    evaluation = json.loads(path.read_text(encoding="utf-8"))
    del evaluation["configuration"]["metric_options"]["llm_judge"]["stored_max_tokens"]  # one that was never resumed
    path.write_text(json.dumps(evaluation), encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["analyze", "--runs", *runs, "--metric", "llm_judge", "--resamples", "100"]) == 0
    assert "had different room" not in capsys.readouterr().out


def test_another_judge_for_an_older_run_gets_the_usual_room(service) -> None:
    assert cli.main([*RUN, *JUDGE]) == 0
    made_by_060(newest())
    service.asked.clear()
    assert cli.main(["runs", "resume", newest(), "--judge-model", "judge", "--judge-endpoint", "https://other.example/v1",
                     "--judge-api-key-env", "JUDGE_KEY"]) == 0
    assert rooms(service) == {16}  # the same judge: as the run began
    service.asked.clear()


# --- the limit of judge and evaluate ------------------------------------------------------------


@pytest.fixture
def answers() -> list[str]:
    for name in ("a", "b"):
        Path(f"{name}.json").write_text(json.dumps({
            "model_name": name, "model_version": "1",
            "responses": [{"id": f"t{i}", "response": f"yes {name}"} for i in range(TASKS)],
        }), encoding="utf-8")
        assert cli.main(["evaluate", "--dataset", "t.jsonl", "--responses", f"{name}.json", "--metrics", "exact_match",
                         "--output", f"r{name}.json"]) == 0
    return ["evaluate", "--dataset", "t.jsonl", "--responses", "a.json", *JUDGE, "--output", "out.json"]


@pytest.fixture(params=["evaluate", "judge"])
def ask(request, answers, capsys) -> list[str]:
    """Each command with calls to the judge. ``judge`` makes 8 of them, and ``evaluate`` 4."""
    capsys.readouterr()
    return answers if request.param == "evaluate" else [
        "judge", "--results", "ra.json", "rb.json", "--judge-provider", "openai_compatible", "--judge-model", "judge",
        "--judge-endpoint", "https://j.example/v1", "--api-key-env", "JUDGE_KEY", "--resamples", "100", "--output", "out.json",
    ]


def test_the_usual_limit_is_told_and_stops_the_judge(service, ask, capsys) -> None:
    service.used = 2000  # 2 USD for a reply, and up to 4.096
    assert cli.main([*ask, *PRICED]) == 1
    err = capsys.readouterr().err
    assert "Cost limit: 5.0 USD, the usual one. --max-cost sets another. If the judge gets there" in err
    assert "Stopped by the cost limit" in err and "2.0 of 5.0 USD used" in err and "use the same command again" in err
    assert service.count("judge") == 1 and Path("out.json").exists()
    service.asked.clear()
    assert cli.main([*ask, *PRICED, "--max-cost", "100"]) == 0  # and the first mark is free
    calls = 7 if ask[0] == "judge" else 3
    assert service.count("judge") == calls
    if ask[0] == "judge":
        assert "Judge requests: 8 (two per pair), 1 of them free from the cache." in (err := capsys.readouterr().err)
        assert "Estimated cost ceiling: 28.672 USD" in err and "This run cost about 14.0 USD" in err
        return
    assert f"This run cost about {calls * 2}.0 USD of your limit of 100.0 USD." in capsys.readouterr().err


def test_a_limit_by_hand_stops_before_the_first_request(service, ask, capsys) -> None:
    assert cli.main([*ask, *PRICED, "--max-cost", "3"]) == 2
    err = capsys.readouterr().err
    most = 8 * 4.096 if ask[0] == "judge" else 4 * 4.096
    assert f"the judge can cost up to {most:g} USD, which is more than --max-cost 3.0. Nothing was sent." in err
    assert cli.main([*ask, "--max-cost", "3"]) == 2 and "needs the prices of the judge" in capsys.readouterr().err
    assert cli.main([*ask, *PRICED, "--max-cost", "nan"]) == 2
    assert service.asked == []


def test_without_a_price_nobody_knows_the_cost(service, ask, capsys) -> None:
    assert cli.main(ask) == 0
    assert "The cost isn't known, because no prices were given (--pricing-file). So no cost limit can hold." in capsys.readouterr().err


def test_other_currencies_have_no_usual_limit(service, ask, capsys) -> None:
    Path("p.json").write_text(json.dumps({"judge": {
        "prompt_cost_per_1k_tokens": 0.0, "completion_cost_per_1k_tokens": 80.0, "currency": "INR"}}), encoding="utf-8")
    assert cli.main([*ask, *PRICED]) == 0
    err = capsys.readouterr().err
    assert "There is no cost limit, because the usual one is for prices in USD, EUR, GBP. --max-cost sets one." in err
    assert "INR" in err


def test_marks_from_the_cache_need_no_limit(service, answers, capsys) -> None:
    assert cli.main([*answers, *PRICED, "--max-cost", "100"]) == 0
    service.asked.clear()
    capsys.readouterr()
    assert cli.main([*answers, *PRICED, "--max-cost", "0"]) == 0 and service.asked == []
    assert cli.main(["evaluate", "--dataset", "t.jsonl", "--responses", "a.json", "--metrics", "exact_match", "--output", "x.json",
                     "--max-cost", "1"]) == 2
    assert "no selected metric uses one" in capsys.readouterr().err


def test_pairs_that_werent_asked_about_arent_failed_ones(service, answers, capsys) -> None:
    service.used = 1000
    assert cli.main([
        "judge", "--results", "ra.json", "rb.json", "--judge-provider", "openai_compatible", "--judge-model", "judge",
        "--api-key-env", "JUDGE_KEY", "--judge-endpoint", "https://j.example/v1", "--resamples", "100", "--output", "o.json",
        *PRICED, "--max-tokens", "1500",
    ]) == 1
    report = json.loads(Path("o.json").read_text(encoding="utf-8"))
    assert (report["pairs_judged"], report["judge_calls"], report["failed_judge_calls"]) == (2, 4, 0)
    codes = {warning["code"]: warning["message"] for warning in report["warnings"]}
    assert "after 2 of 4 pairs" in codes["cost_limit"] and "unparsed_verdicts" not in codes


# --- a run from somebody else -------------------------------------------------------------------

MAYBE = "This run may be from somebody else"


@pytest.fixture
def types(monkeypatch):
    def at_a_terminal(text: str) -> None:
        monkeypatch.setattr(confirm, "_someone_is_there", lambda: True)
        monkeypatch.setattr(sys, "stdin", io.StringIO(text))

    return at_a_terminal


def test_ones_own_run_only_says_who_gets_the_tasks(service, capsys, types) -> None:
    run = half_a_run(service, *JUDGE)
    types("")
    capsys.readouterr()
    assert resume(run, "--judge-api-key-env", "JUDGE_KEY") == 0
    err = capsys.readouterr().err
    assert "the tasks in t.jsonl" in err and MAYBE not in err
    assert "openai_compatible/m: the tasks, at https://a.example/v1, with the key in MODEL_KEY" in err
    assert "openai_compatible/judge (judge): the tasks and every answer, at https://j.example/v1, with the key in JUDGE_KEY" in err


@pytest.mark.parametrize("sender", ["older", "changed"])
def test_somebody_elses_run_asks_first(service, capsys, types, sender) -> None:
    run = half_a_run(service)
    stored = json.loads((Path("experiments") / run / "config.json").read_text(encoding="utf-8"))
    if sender == "older":
        made_by_060(run)
    else:  # one's own run that came back with another address
        change(run, generation_configuration={**stored["generation_configuration"], "endpoint": "https://elsewhere.example/v1"})
    capsys.readouterr()
    for answer in ("n\n", "", "what\n"):
        types(answer)
        assert resume(run) == 2 and service.asked == []
        err = capsys.readouterr().err
        assert MAYBE in err and "Nothing was sent." in err and ("elsewhere.example" in err) == (sender == "changed")
    types("y\n")
    assert resume(run) == 0 and service.count("m") == 2
    assert own_runs.started_here(Path("experiments") / run)


def test_a_script_goes_on_only_with_the_tasks_that_the_run_began_with(service, capsys) -> None:
    run = half_a_run(service)
    shutil.copytree(Path("experiments") / run, "kept")
    write_tasks("private.jsonl", more=" and my salary")
    for what, fields in (
        ("4 of the tasks in private.jsonl are not what the run began with: t0, t1, t2, t3.", {}),
        ("The tasks in private.jsonl can't be checked", {"lineage": {}, "dataset_checksum": None}),
        ("The tasks in private.jsonl can't be checked", {"lineage": {}, "dataset_checksum": "0" * 64}),
    ):
        change(run, dataset_path="private.jsonl", **fields)
        capsys.readouterr()
        assert resume(run) == 2 and service.asked == []
        err = capsys.readouterr().err
        assert what in err and "with --yes. Nothing was sent." in err
    assert resume(run, "--yes") == 0 and service.count("m") == 2
    shutil.rmtree(Path("experiments") / run)
    shutil.copytree("kept", Path("experiments") / run)
    made_by_060(run)
    assert resume(run) == 0  # the same tasks, so whoever made the run had them too


@pytest.mark.parametrize(("says", "gone"), [
    ({"total_items": 1}, None), ({"total_items": 0}, None), ({"status": "completed", "failed_items": 0}, "evaluation.json"),
])
def test_a_run_that_claims_to_be_whole_is_still_checked(service, capsys, says, gone) -> None:
    """The counts in the folder are somebody else's word. What decides is which tasks have no answer."""
    run = half_a_run(service)
    made_by_060(run)
    write_tasks("private.jsonl", more=" and my salary")
    change(run, dataset_path="private.jsonl", **says)
    if gone:
        (Path("experiments") / run / gone).unlink()
    capsys.readouterr()
    assert resume(run) == 2 and service.asked == []
    assert MAYBE in capsys.readouterr().err


def test_ones_own_run_with_changed_tasks_gets_a_note(service, capsys) -> None:
    run = half_a_run(service)
    write_tasks(more="!")
    capsys.readouterr()
    assert resume(run) == 0
    err = capsys.readouterr().err
    assert "Note: 4 of the tasks in t.jsonl are not what the run began with" in err and "A new run keeps them apart." in err


def test_a_repeat_group_and_the_missing_marks_ask_too(service, capsys, types) -> None:
    service.fails_after = 6
    assert cli.main([*RUN, "--repetitions", "2", "--no-cache", "--max-attempts", "1", *JUDGE]) == 1
    service.fails_after = None
    service.asked.clear()
    records = ExperimentManager().list_runs()
    for record in records:
        made_by_060(record.run_id)
    group = records[0].repeat_group_id
    assert group is not None
    for command in ([group], [group, "--missing-marks"]):
        types("n\n")
        capsys.readouterr()
        key = [] if "--missing-marks" in command else ["--api-key-env", "MODEL_KEY"]
        assert cli.main(["runs", "resume", *command, *key, "--judge-api-key-env", "JUDGE_KEY"]) == 2
        assert MAYBE in capsys.readouterr().err and service.asked == []


def test_every_run_of_a_group_is_looked_at(service, capsys) -> None:
    """The first run is finished and its tasks are gone. The second one names a private file and another judge."""
    service.fails_after = TASKS + 2
    assert cli.main([*RUN, "--repetitions", "2", "--no-cache", "--max-attempts", "1"]) == 1
    service.fails_after = None
    service.asked.clear()
    first, second = sorted(ExperimentManager().list_runs(), key=lambda record: record.repetition_index or 0)
    assert (first.status, second.status) == ("completed", "partial")
    write_tasks("private.jsonl", more=" and my salary")
    change(first.run_id, dataset_path="gone.jsonl")
    change(second.run_id, dataset_path="private.jsonl")
    capsys.readouterr()
    assert resume(str(first.repeat_group_id)) == 2 and service.asked == []
    err = capsys.readouterr().err
    assert "the tasks in private.jsonl" in err and "4 of the tasks in private.jsonl are not" in err and "gone.jsonl" not in err
    change(second.run_id, dataset_path="gone.jsonl")
    assert resume(str(first.repeat_group_id)) == 2 and "gone.jsonl" in capsys.readouterr().err


def test_a_group_asks_the_model_of_its_first_run_so_that_address_is_shown(service, capsys, types) -> None:
    """The first run is finished, and the second one says that its model is on this computer."""
    service.fails_after = TASKS + 2
    assert cli.main([*RUN, "--repetitions", "2", "--no-cache", "--max-attempts", "1"]) == 1
    service.fails_after = None
    service.asked.clear()
    first, second = sorted(ExperimentManager().list_runs(), key=lambda record: record.repetition_index or 0)
    change(second.run_id, generation_configuration={**second.generation_configuration, "endpoint": "http://localhost:9/v1"})
    types("n\n")
    capsys.readouterr()
    assert resume(str(first.repeat_group_id)) == 2 and service.asked == []
    err = capsys.readouterr().err
    assert MAYBE in err and "https://a.example/v1" in err and "localhost" not in err


@pytest.mark.parametrize("like_it", [False, True])
def test_a_folder_that_gives_the_id_of_another_run_is_refused(service, capsys, like_it) -> None:
    """A group goes on by the IDs of its runs, so that other run would be asked about without a word."""
    assert cli.main([*RUN, "--repetitions", "2", "--no-cache"]) == 0
    first, second = sorted(ExperimentManager().list_runs(), key=lambda record: record.repetition_index or 0)
    other = "run_0123456789ab"
    if like_it:  # only the case differs, which makes it another folder on Linux
        other = f"run_{second.run_id[4:].upper()}"
        if (Path("experiments") / other).exists():
            pytest.skip("this computer takes both names for the same folder, or the ID has no letter")
    shutil.copytree(Path("experiments") / second.run_id, Path("experiments") / other)
    write_tasks("private.jsonl", more=" and my salary")
    change(other, lineage={**second.lineage, "repeat_group_id": "grp_0123456789ab"}, dataset_path="private.jsonl", status="partial")
    path = Path("experiments") / other / "responses.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "responses": []}), encoding="utf-8")
    path = Path("experiments") / second.run_id / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "run_id": other}), encoding="utf-8")
    service.asked.clear()
    capsys.readouterr()
    assert resume(str(first.repeat_group_id)) == 2 and service.asked == []
    assert f"the folder {second.run_id} says that it is run '{other}'" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="a link needs special rights there")
def test_an_id_without_its_run_in_front_leads_where_the_resume_goes(service, capsys) -> None:
    """"0123456789ab" stands for run_0123456789ab, also where a link with just that name leads back to this folder."""
    assert cli.main([*RUN, "--repetitions", "2", "--no-cache"]) == 0
    first, second = sorted(ExperimentManager().list_runs(), key=lambda record: record.repetition_index or 0)
    runs = Path("experiments")
    shutil.copytree(runs / second.run_id, runs / "run_0123456789ab")
    (runs / "0123456789ab").symlink_to(second.run_id, target_is_directory=True)
    path = runs / second.run_id / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "run_id": "0123456789ab"}), encoding="utf-8")
    service.asked.clear()
    capsys.readouterr()
    assert resume(str(first.repeat_group_id)) == 2 and service.asked == []
    assert "says that it is run '0123456789ab'" in capsys.readouterr().err


def test_a_model_on_this_computer_is_never_asked_about(service, capsys, types) -> None:
    service.fails_after = 2
    assert cli.main(["run", "--dataset", "t.jsonl", "--provider", "openai_compatible", "--endpoint", "http://127.0.0.1:9/v1",
                     "--model", "m", "--max-attempts", "1"]) == 1
    service.fails_after = None
    made_by_060(newest())
    types("")
    capsys.readouterr()
    assert cli.main(["runs", "resume", newest()]) == 0
    assert MAYBE not in (err := capsys.readouterr().err) and "Who gets" not in err


def test_the_mark_needs_a_home_and_tells_nothing(service, tmp_path, monkeypatch) -> None:
    run = half_a_run(service)
    key = Path.home() / ".openbench" / "own_runs.key"
    secret = key.read_text(encoding="ascii")
    folder = Path("experiments") / run
    assert all(secret not in path.read_text(encoding="utf-8") for path in folder.iterdir())
    assert own_runs.started_here(folder)
    monkeypatch.setattr(own_runs, "_key_file", lambda: tmp_path / "t.jsonl" / "no folder" / "key")
    assert not own_runs.started_here(folder) and own_runs.with_mark({"a": 1}) == {"a": 1}
    assert cli.main(RUN) == 0
