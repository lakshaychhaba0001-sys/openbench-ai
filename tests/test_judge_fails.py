"""A judge that fails doesn't cost the answers, and isn't asked in vain (offline).

A small server on this computer stands in for the models and the judge, and counts what it is asked.
Every answer is a new one, so no mark can come from the judge's cache by chance.
"""

from __future__ import annotations

import json
import shlex
import threading
from collections import Counter
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from openbench.adapters.base import BaseModelAdapter
from openbench.cache import ResponseCache
from openbench.cli import main
from openbench.dataset import Dataset, DatasetRecord
from openbench.evaluator import ResponseItem
from openbench.exceptions import OpenBenchError
from openbench.execution import ExecutionConfig, ExecutionEngine, RetryPolicy
from openbench.experiments import ExperimentManager
from openbench.pick import run_pick
from openbench.spend_guard import SpendGuard
from openbench.suite import open_suite, plan_suite

TASKS = 20
UNREADABLE, GOOD = "I think this is fine.", "1 | YES | right answer"
BROKEN = "judge is broken"


class Service:
    """``judge`` is the judge's reply, or a function of the task's number. ``None`` means an error."""

    def __init__(self) -> None:
        self.judge = UNREADABLE
        self.asked: Counter[str] = Counter()
        self.answers = 0
        self.lock = threading.Lock()
        self.endpoint = ""

    def count(self) -> dict[str, int]:
        """The requests since the last look, by model."""
        found, self.asked = dict(self.asked), Counter()
        return found


@pytest.fixture
def service(monkeypatch, tmp_path) -> Iterator[Service]:
    state = Service()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._send(200, {"data": []})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][-1]["content"]
            with state.lock:
                state.asked[body["model"]] += 1
                state.answers += 1
                text: str | None = f"right answer {state.answers}"
            if body["model"] == "judge":
                number = int(prompt.partition("Task ")[2][:2])
                text = state.judge(number) if callable(state.judge) else state.judge
            if text is None:
                self._send(500, {"error": {"message": BROKEN}})
                return
            self._send(200, {
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            })

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    tasks()
    yield state
    server.shutdown()
    server.server_close()


def tasks(count: int = TASKS) -> None:
    Path("tasks.jsonl").write_text("".join(
        json.dumps({"id": f"t{i:02}", "category": "math", "prompt": f"Task {i:02}", "expected_answer": "right",
                    "metadata": {"checklist": [{"id": "p1", "text": "It is right", "marks": 1}]}}) + "\n"
        for i in range(count)), encoding="utf-8")


def write_suite(service: Service, **more) -> None:
    def at(model: str) -> dict:
        return {"provider": "openai_compatible", "model": model, "endpoint": service.endpoint}

    Path("suite.json").write_text(json.dumps({
        "suite_version": 1, "name": "bot", "tasks": "tasks.jsonl", "gap": 0.4,
        "models": [{"id": name, **at(name)} for name in ("alpha", "beta")],
        "judge": at("judge"), "metrics": ["checklist_solved"], **more,
    }), encoding="utf-8")


def pick(service: Service, *words: str) -> int:
    return main([
        "pick", "--tasks", "tasks.jsonl", "--models", "openai_compatible=alpha", "openai_compatible=beta", "--endpoint",
        service.endpoint, "--judge-model", "openai_compatible=judge", "--judge-endpoint", service.endpoint, "--gap", "0.4",
        "--resamples", "200", "--yes", *words,
    ])


def run(service: Service, *words: str, metric: str = "checklist_solved") -> int:
    return main([
        "run", "--provider", "openai_compatible", "--model", "alpha", "--endpoint", service.endpoint, "--dataset",
        "tasks.jsonl", "--metrics", metric, "--judge-model", "openai_compatible=judge", "--judge-endpoint",
        service.endpoint, *words,
    ])


def write_prices() -> None:
    price = {"prompt_cost_per_1k_tokens": 0.01, "completion_cost_per_1k_tokens": 0.01}
    Path("prices.json").write_text(json.dumps(dict.fromkeys(("alpha", "beta", "judge"), price)), encoding="utf-8")


def printed_command(text: str) -> list[str]:
    [line] = [line for line in text.splitlines() if "openbench runs resume" in line]
    return shlex.split(line[line.index("openbench runs resume"):])[1:]


# --- a suite -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("reply", "why"), [
    pytest.param(UNREADABLE, "none of its first 8 replies could be read", id="unreadable"),
    pytest.param(None, "its first 8 requests failed. 12 of 20 calls weren't made. First error: ", id="error"),
])
def test_a_suite_goes_on_without_paying_the_model_twice(service, capsys, reply, why) -> None:
    write_suite(service)
    service.judge = reply
    assert main(["suite", "run", "suite.json", "--yes"]) == 1
    asked = 8 if reply else 8 * 3  # a request that fails is tried 3 times
    assert service.count() == {"alpha": TASKS, "judge": asked}
    err = capsys.readouterr().err
    assert f"the judge wasn't asked any further, because {why}" in err and (reply or BROKEN in err)
    assert "Not complete: alpha (20 of 20 answered, 0 marked), beta (0 of 20 answered)" in err
    [stored] = ExperimentManager("experiments").list_runs()
    assert (stored.status, stored.completed_items) == ("partial", TASKS)

    assert main(["suite", "run", "suite.json", "--yes"]) == 1
    assert service.count() == {"judge": asked}  # the judge is asked again, and the model isn't

    service.judge = GOOD
    assert main(["suite", "run", "suite.json", "--yes"]) == 0
    assert service.count() == {"beta": TASKS, "judge": 2 * TASKS}
    assert "are tied on these tasks" in capsys.readouterr().out


def test_restart_asks_the_judge_again_too(service) -> None:
    write_suite(service)
    assert main(["suite", "run", "suite.json", "--yes"]) == 1
    kept = Path(".openbench_judge_cache/cache_entries.jsonl")
    assert not kept.exists() or not kept.read_text(encoding="utf-8")
    service.count()
    assert main(["suite", "run", "suite.json", "--yes", "--restart"]) == 1
    assert service.count() == {"alpha": TASKS, "judge": 8}


def test_a_suite_with_repetitions_stops_after_the_first_one(service) -> None:
    write_suite(service, repetitions=3)
    assert main(["suite", "run", "suite.json", "--yes"]) == 1
    assert service.count() == {"alpha": TASKS, "judge": 8}
    service.judge = GOOD
    assert main(["suite", "run", "suite.json", "--yes"]) == 0
    assert service.count() == {"alpha": 2 * TASKS, "beta": 3 * TASKS, "judge": 6 * TASKS}


def commands_in(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip().startswith("openbench runs resume")]


def test_a_suite_prints_the_commands_for_a_few_missing_marks(service, capsys) -> None:
    write_suite(service, baseline="alpha")
    service.judge = lambda number: UNREADABLE if number < 8 else GOOD
    place = ["--experiments-dir", "my runs"]
    # Still 0: in a build, `suite check` comes next and decides whether these marks matter.
    assert main(["suite", "run", "suite.json", "--yes", *place]) == 0
    err = capsys.readouterr().err
    assert "To ask the judge again, only for the missing marks (16):" in err
    commands = commands_in(err)
    assert len(commands) == 2 and all("--missing-marks" in line for line in commands)
    assert main(["suite", "check", "suite.json", *place]) == 2
    capsys.readouterr()
    main(["suite", "report", "suite.json", *place])
    assert commands_in(capsys.readouterr().out) == commands  # as on the page

    service.count()
    service.judge = GOOD
    assert [main(shlex.split(line)[1:]) for line in commands] == [0, 0]
    assert service.count() == {"judge": 16}
    capsys.readouterr()
    assert main(["suite", "report", "suite.json", *place]) == 0
    assert not commands_in(capsys.readouterr().out)


def test_a_suite_with_every_mark_says_nothing_about_them(service, capsys) -> None:
    write_suite(service)
    service.judge = GOOD
    assert main(["suite", "run", "suite.json", "--yes"]) == 0
    assert "ask the judge again" not in capsys.readouterr().err


def test_a_suite_that_goes_on_still_names_marks_from_before_the_stop(service, capsys) -> None:
    write_suite(service)
    replies = iter([*[GOOD] * (TASKS - 1), UNREADABLE])  # one of alpha's, and then none of beta's
    service.judge = lambda number: next(replies, UNREADABLE)
    assert main(["suite", "run", "suite.json", "--yes"]) == 1
    [command] = commands_in(capsys.readouterr().err)  # beta's marks come with the same `suite run`
    service.judge = GOOD
    assert main(["suite", "run", "suite.json", "--yes"]) == 0
    err = capsys.readouterr().err
    assert "only for the missing mark (1):" in err and commands_in(err) == [command]


# --- pick --------------------------------------------------------------------------------------


def test_pick_goes_on_with_the_same_command(service, capsys) -> None:
    assert pick(service) == 1
    assert service.count() == {"alpha": TASKS, "judge": 8}
    err = capsys.readouterr().err
    assert "Not complete: openai_compatible/alpha (20 of 20 answered, 0 marked)" in err
    assert "asks only for those that are missing. It asks the judge again too." in err and "runs resume" not in err
    service.judge = GOOD
    assert pick(service) == 0
    assert service.count() == {"beta": TASKS, "judge": 2 * TASKS}


@pytest.mark.parametrize(("words", "paid"), [
    pytest.param(["--fresh"], 0, id="fresh"),
    pytest.param(["--repetitions", "2"], TASKS, id="repetitions"),  # the second one wasn't asked yet
])
def test_pick_names_the_command_when_the_cache_has_no_answers(service, capsys, words, paid) -> None:
    folder = "my runs"
    assert pick(service, *words, "--experiments-dir", folder) == 1
    assert service.count() == {"alpha": TASKS, "judge": 8}
    err = capsys.readouterr().err
    assert "To go on without paying for these answers again, use this once the judge works:" in err
    assert f"Then use the same command{' without --fresh' if '--fresh' in words else ''}." in err
    service.judge = GOOD
    assert main(printed_command(err)) == 0
    assert service.count().get("alpha", 0) == paid
    assert pick(service, *(w for w in words if w != "--fresh"), "--experiments-dir", folder) == 0
    assert "alpha" not in service.count()


def test_pick_prints_the_command_for_a_few_missing_marks(service, capsys) -> None:
    service.judge = lambda number: UNREADABLE if number == 3 else GOOD
    assert pick(service) == 0  # an answer without a mark is no reason to fail, as before
    out, err = capsys.readouterr()
    assert "To ask the judge again, only for the missing marks (2):" in err
    commands = [line for line in err.splitlines() if line.startswith("  openbench runs resume")]
    assert len(commands) == 2 and all(line.endswith("--missing-marks") for line in commands)
    service.count()
    service.judge = GOOD
    assert [main(shlex.split(line)[1:]) for line in commands] == [0, 0]
    assert service.count() == {"judge": 2}


def test_the_command_for_missing_marks_is_whole(service, capsys, monkeypatch) -> None:
    """The folder and the judge's variable are filled in, and both can hold a space."""
    service.judge = lambda number: UNREADABLE if number == 3 else GOOD
    folder = str(Path("my runs").absolute())
    # Of a judge on this computer, the variable isn't needed. So let it look as if it were.
    from openbench import missing_marks

    whole = missing_marks.resume_command
    monkeypatch.setattr(
        missing_marks, "resume_command", lambda *args, **more: f"{whole(*args, **more)} --judge-api-key-env NAME"
    )
    pick(service, "--experiments-dir", folder, "--judge-api-key-env", "MY KEY")
    line = next(line for line in capsys.readouterr().err.splitlines() if line.startswith("  openbench runs resume"))
    words = shlex.split(line)
    assert words[words.index("--experiments-dir") + 1] == folder
    assert words[words.index("--judge-api-key-env") + 1] == "MY KEY"


def test_a_limit_that_is_reached_first_doesnt_hide_the_error(service) -> None:
    """With few tasks every call is made, so failed ones can use up the limit."""
    tasks(12)
    write_prices()
    write_suite(service, pricing_file="prices.json", max_tokens=10)
    suite = json.loads(Path("suite.json").read_text(encoding="utf-8"))
    suite["judge"]["max_tokens"] = 1024
    Path("suite.json").write_text(json.dumps(suite), encoding="utf-8")
    service.judge = None
    plan = plan_suite(open_suite("suite.json"))
    # Lower than what the plan allows, as if other models had used most of it.
    guard = SpendGuard(0.05, "USD")
    result = run_pick(plan, ExperimentManager("experiments"), spend_guard=guard)
    assert result.problems[0].startswith("Stopped by the cost limit")
    assert "the judge failed on all" in result.problems[1] and BROKEN in result.problems[1]
    assert (result.runs[0].answered, result.runs[0].unmarked) == (12, 12)
    assert service.count()["alpha"] == 12


def test_paid_then_names_no_mark_from_the_cache(service, capsys, monkeypatch) -> None:
    write_prices()
    service.judge = GOOD
    prices = ["--pricing-file", "prices.json", "--max-tokens", "10"]
    assert pick(service, *prices) == 0
    capsys.readouterr()
    assert pick(service, *prices) == 0
    assert "paid then: 0.022 USD and 0.022 USD for the judge" in capsys.readouterr().err
    # The same answers in new runs, whose marks all come from the judge's cache.
    assert pick(service, *prices, "--experiments-dir", "other") == 0
    capsys.readouterr()
    assert pick(service, *prices, "--experiments-dir", "other") == 0
    err = capsys.readouterr().err
    assert "paid then: 0.022 USD\n" in err and "for the judge" not in err


# --- a plain run -------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["checklist_solved", "llm_judge"])
def test_a_run_keeps_its_answers_and_names_the_command(service, capsys, metric) -> None:
    assert run(service, metric=metric) == 1
    assert service.count() == {"alpha": TASKS, "judge": 8}
    out, err = capsys.readouterr()
    assert f"'{metric}': no marks" in out and "20 answered but not scored" in err
    service.judge = GOOD if metric == "checklist_solved" else "4"
    assert main(printed_command(err)) == 0
    assert service.count() == {"judge": TASKS}
    [stored] = ExperimentManager("experiments").list_runs()
    assert stored.status == "completed"
    details = ExperimentManager("experiments").load_evaluation(stored.run_id).aggregate_results[metric].details
    assert "judge_problem" not in details
    assert main(["runs", "verify", stored.run_id]) == 0


def test_a_run_with_repetitions_names_the_command_for_the_rest(service, capsys) -> None:
    assert run(service, "--repetitions", "2") == 1
    assert service.count() == {"alpha": TASKS, "judge": 8}
    command = printed_command(capsys.readouterr().err)
    assert "--missing-marks" not in command  # that would leave out the second repetition
    service.judge = GOOD
    assert main(command) == 0
    assert service.count() == {"alpha": TASKS, "judge": 2 * TASKS}


def test_answers_that_openbench_didnt_ask_for_still_end_in_an_error(service, capsys) -> None:
    """Nothing is lost there, so ``evaluate`` and ``import-answers`` store no result without marks."""
    Path("answers.json").write_text(json.dumps({
        "model_name": "alpha", "model_version": "1", "responses": [
            {"id": f"t{i:02}", "response": f"right answer {i}"} for i in range(TASKS)
        ],
    }), encoding="utf-8")
    judge = ["--judge-model", "openai_compatible=judge", "--judge-endpoint", service.endpoint]
    assert main(["evaluate", "--dataset", "tasks.jsonl", "--responses", "answers.json",
                 "--metrics", "checklist_solved", "--output", "result.json", *judge]) != 0
    assert not Path("result.json").exists()
    assert "No marks to report" in capsys.readouterr().err
    assert service.count() == {"judge": 8}


# --- the judge's cache and when it is given up --------------------------------------------------


def test_an_unreadable_reply_from_an_older_version_is_skipped(service, monkeypatch) -> None:
    """Every reply was stored before."""
    tasks(3)
    with monkeypatch.context() as before:
        before.setattr(ExecutionEngine, "__init__", _keeps_everything(ExecutionEngine.__init__))
        run(service)
    assert len(Path(".openbench_judge_cache/cache_entries.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    [stored] = ExperimentManager("experiments").list_runs()
    service.count()
    service.judge = GOOD
    assert main(["runs", "resume", stored.run_id]) == 0
    assert service.count() == {"judge": 3}


def _keeps_everything(init):
    def changed(self, *args, **options):
        options["is_usable"] = None
        init(self, *args, **options)

    return changed


def test_a_judge_that_reads_some_answers_is_asked_for_all(service) -> None:
    """The tasks that it can't mark stand side by side at the start, and are a third of all."""
    service.judge = lambda number: None if number < 7 else UNREADABLE if number == 7 else GOOD
    assert run(service) == 1
    assert service.count() == {"alpha": TASKS, "judge": TASKS + 2 * 7}  # failed requests are tried 3 times
    [stored] = ExperimentManager("experiments").list_runs()
    assert stored.status == "completed"  # its judge works, and left out 8 answers


class _Numbers(BaseModelAdapter):
    """Fails on the tasks in ``bad`` and answers the others."""

    provider_name = "numbers"

    def __init__(self, bad: set[int]) -> None:
        super().__init__("m")
        self.bad = bad
        self.seen: list[int] = []

    def generate_one(self, record: DatasetRecord) -> ResponseItem:
        self.seen.append(int(record.id))
        if int(record.id) in self.bad:
            raise ValueError("bad request")
        return ResponseItem(record.id, "yes", 1.0)


@pytest.mark.parametrize(("count", "bad", "options", "sent"), [
    pytest.param(40, range(40), {"give_up_after": 5}, 5, id="all-fail"),
    pytest.param(40, range(40), {}, 40, id="not-asked-to-give-up"),
    pytest.param(10, range(10), {"give_up_after": 5}, 10, id="too-few-to-give-up"),
    pytest.param(11, range(11), {"give_up_after": 5}, 5, id="just-enough"),
    pytest.param(40, range(40), {"give_up_after": 5, "known_usable": True}, 40, id="worked-before"),
    pytest.param(40, range(20), {"give_up_after": 5}, 40, id="first-half-fails"),
    pytest.param(40, range(0, 40, 2), {"give_up_after": 5}, 40, id="every-second-fails"),
])
def test_when_an_engine_gives_up(count, bad, options, sent) -> None:
    model = _Numbers(set(bad))
    records = [DatasetRecord(str(i), "math", f"q{i}", "a") for i in range(count)]
    config = ExecutionConfig(timeout_seconds=5, retry_policy=RetryPolicy(max_attempts=1))
    outcome = ExecutionEngine(model, config, ResponseCache(enabled=False), **options).execute_dataset(Dataset(name="d", version="1", records=records, source_path=""))
    assert len(model.seen) == len(set(model.seen)) == sent
    assert outcome.gave_up == (f"its first {sent} requests failed" if sent < count else None)
    assert [item.id for item in outcome.response_set.responses] == [str(i) for i in range(count) if i not in set(bad)]


def test_requests_at_the_same_time_count_together(service, capsys) -> None:
    judge = {"provider": "openai_compatible", "model": "judge", "endpoint": service.endpoint, "concurrency": 4}
    tasks(40)
    write_suite(service, judge=judge)
    assert main(["suite", "run", "suite.json", "--yes"]) == 1
    assert 8 + 3 <= service.count()["judge"] <= 8 + 3 + 3
    assert "none of its first 11 replies could be read" in capsys.readouterr().err


# --- a server that can't be reached --------------------------------------------------------------


@pytest.mark.parametrize("provider", ["openai_compatible", "ollama"])
def test_a_suite_points_to_its_file_and_not_to_an_option_it_doesnt_have(service, provider) -> None:
    here = "http://127.0.0.1:9"  # nothing listens there
    write_suite(service, models=[{"id": name, "provider": provider, "model": name, "endpoint": here} for name in ("alpha", "beta")])
    model = plan_suite(open_suite("suite.json")).models[0].model.provider
    with pytest.raises(OpenBenchError) as error:
        model.generate_one(DatasetRecord("t", "math", "1+1?", "2"))
    assert "the endpoint in the test file" in str(error.value) and "--" not in str(error.value)
