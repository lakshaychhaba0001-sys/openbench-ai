"""No full folder path in what is stored or exported (v0.6.0)."""

from __future__ import annotations

import json
import ntpath
import os
import shutil
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest

from openbench import places
from openbench.cli import main
from openbench.experiments import ExperimentManager, ExperimentRecord
from openbench.judging import comparable_options
from openbench.places import (
    file_name,
    from_stored,
    map_settings,
    shown_place,
    to_stored,
    without_folder,
)

ROOT = Path(__file__).resolve().parents[1]
PERSON = "janedoe"


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """A folder with a person's name in its path, and a home folder somewhere else."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    folder = tmp_path / PERSON / "work" / "tests"
    folder.mkdir(parents=True)
    shutil.copy(ROOT / "datasets/reasoning/sample.jsonl", folder / "tasks.jsonl")
    shutil.copy(ROOT / "examples/sample_responses.json", folder / "answers.json")
    return folder


def _run(desk: Path, model: str, *more: str) -> str:
    before = set(desk.glob("exp/run_*"))
    assert main(["run", "--dataset", str(desk / "tasks.jsonl"), "--provider", "mock", "--model", model,
                 "--experiments-dir", str(desk / "exp"), *more]) == 0
    (new,) = set(desk.glob("exp/run_*")) - before
    return new.name


def _record(exp: Path, run_id: str) -> ExperimentRecord:
    (record,) = [one for one in ExperimentManager(exp).list_runs() if one.run_id == run_id]
    return record


def _leaks(*places: Path) -> list[str]:
    files = [f for place in places for f in ([place] if place.is_file() else place.rglob("*")) if f.is_file()]
    assert files
    return [f"{f.name}: {line.strip()}" for f in files
            for line in f.read_text(encoding="utf-8").splitlines() if PERSON in line]


def test_file_name_cuts_only_full_paths():
    assert file_name("/home/jane/tasks.jsonl") == "tasks.jsonl"
    assert file_name("C:\\Users\\jane\\tasks.jsonl") == "tasks.jsonl"
    assert file_name("C:/Users/jane/tasks.jsonl") == "tasks.jsonl"
    assert file_name("\\home\\jane\\tasks.jsonl") == "tasks.jsonl", "from the top of a drive that isn't named"
    assert file_name(Path("/home/jane/tasks.jsonl")) == "tasks.jsonl"
    for same in ("tests/tasks.jsonl", "memory://ds", "plugin:numbers", "tasks.jsonl", "/", None, 3):
        assert file_name(same) == same


def test_without_folder_cuts_the_folder_from_every_text(tmp_path):
    folder = tmp_path / "a"
    value = {"path": str(folder / "x.md"), "all": [f"{folder / 'y.md'}: line 2", 3, None]}
    assert without_folder(value, folder) == {"path": "x.md", "all": ["y.md: line 2", 3, None]}
    assert without_folder(value, "a") == value


def test_a_stored_path_leads_back_to_the_same_file(tmp_path, monkeypatch):
    home = tmp_path / "homes" / PERSON
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    exp = tmp_path / "shared" / "exp"
    for path, stored in [
        (home / "a" / "t.jsonl", "~/a/t.jsonl"),
        (tmp_path / "shared" / "t.jsonl", "<experiments>/../t.jsonl"),
        (exp / "t.jsonl", "<experiments>/t.jsonl"),
    ]:
        assert to_stored(path.as_posix(), exp) == stored
        assert from_stored(stored, exp) == path.as_posix()
    for typed in ("tests/t.jsonl", "../t.jsonl", "memory://ds"):
        assert to_stored(typed, exp) == typed == from_stored(typed, exp)


def test_runs_in_the_home_folder_keep_the_name_of_the_person_out(tmp_path, monkeypatch):
    home = tmp_path / "homes" / PERSON
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    other = tmp_path / "homes" / "someone" / "t.jsonl"
    # The way from here to there would name nobody new, but it says no less than the path itself.
    assert to_stored(other.as_posix(), home / "exp") == other.as_posix()
    assert shown_place(str(home / "r" / "a.json")) == "~/r/a.json"
    assert shown_place(str(other)) == "t.jsonl"
    assert shown_place(str(tmp_path / "run_1" / "evaluation.json")) == "run_1/evaluation.json"


class WindowsPath(PureWindowsPath):
    """The path rules of Windows, on every computer."""

    @classmethod
    def home(cls):
        return cls("C:\\Users\\jane")


@pytest.fixture
def windows(monkeypatch):
    def abspath(path):
        return ntpath.normpath(ntpath.join("C:\\work\\repo", path))

    names = ("commonpath", "isabs", "join", "normpath", "relpath")
    path = SimpleNamespace(abspath=abspath, **{name: getattr(ntpath, name) for name in names})
    monkeypatch.setattr(places, "os", SimpleNamespace(path=path, sep="\\"))
    monkeypatch.setattr(places, "Path", WindowsPath)
    monkeypatch.setattr(places, "PurePath", PureWindowsPath)


@pytest.mark.parametrize(("path", "experiments", "stored", "full"), [
    ("C:/Users/jane/t/a.jsonl", "D:\\exp", "~/t/a.jsonl", "C:/Users/jane/t/a.jsonl"),
    ("\\Users\\jane\\t\\a.jsonl", "D:\\exp", "~/t/a.jsonl", "C:/Users/jane/t/a.jsonl"),
    ("/Users/jane/t/a.jsonl", "D:\\exp", "~/t/a.jsonl", "C:/Users/jane/t/a.jsonl"),
    ("D:/tests/a.jsonl", "D:\\tests\\exp", "<experiments>/../a.jsonl", "D:/tests/a.jsonl"),
    ("/work/a.jsonl", "exp", "<experiments>/../../a.jsonl", "C:/work/a.jsonl"),
    ("E:/x/a.jsonl", "D:\\exp", "E:/x/a.jsonl", "E:/x/a.jsonl"),
    ("t/a.jsonl", "exp", "t/a.jsonl", "t/a.jsonl"),
])
def test_a_stored_path_on_windows(windows, path, experiments, stored, full):
    assert to_stored(path, experiments) == stored
    assert from_stored(stored, experiments) == full


def test_reports_on_windows_hold_no_full_path(windows):
    for start in ("C:", ""):
        folder = PureWindowsPath(f"{start}\\work\\jane")
        texts = [f"{folder}\\x.md: line 2", f"{folder.as_posix()}/y.md"]
        assert without_folder(texts, folder) == ["x.md: line 2", "y.md"]
        assert shown_place(f"{start}\\Users\\jane\\r\\a.json") == "~/r/a.json"
        assert shown_place(f"{start}\\work\\run_1\\evaluation.json") == "run_1/evaluation.json"
        assert shown_place(f"{start}\\work\\a.json") == "a.json"


def test_map_settings_changes_paths_at_any_depth():
    config = {"filters": {"ids_file": "/x/ids.txt", "tags": ["/x"]}, "metric_options": {"judge": {"cache_dir": "/x/c", "n": 1}}}
    assert map_settings(config, file_name) == {
        "filters": {"ids_file": "ids.txt", "tags": ["/x"]}, "metric_options": {"judge": {"cache_dir": "c", "n": 1}},
    }
    assert config["filters"]["ids_file"] == "/x/ids.txt"


def test_a_run_folder_and_every_report_hold_no_full_path(desk, monkeypatch, tmp_path):
    a, b = _run(desk, "a"), _run(desk, "b")
    out, exp = tmp_path / "out", ["--experiments-dir", str(desk / "exp")]
    ids = desk / "ids.txt"
    ids.write_text("reasoning_001\nreasoning_002\n", encoding="utf-8")
    for fmt in ("json", "markdown", "csv", "html"):
        fmt_to = ["--format", fmt, "--output"]
        assert main(["analyze", "--runs", a, b, *exp, "--ids-file", str(ids), *fmt_to, str(out / f"an.{fmt}")]) == 0
        assert main(["rank", "--runs", a, b, *exp, "--metric", "accuracy", *fmt_to, str(out / f"rank.{fmt}")]) == 0
        assert main(["runs", "compare", a, b, *exp, *fmt_to, str(out / f"cmp.{fmt}")]) == 0
        assert main(["validate-dataset", str(desk / "tasks.jsonl"), "--quality-checks", *fmt_to, str(out / f"vd.{fmt}")]) == 0
        if fmt != "html":
            assert main(["audit-contamination", str(desk / "tasks.jsonl"), "--corpus", str(desk / "tasks.jsonl"),
                         *fmt_to, str(out / f"ac.{fmt}")]) in (0, 1)
        if fmt != "csv":
            assert main(["verdict", "--runs", a, b, *exp, "--gap", "0.1", "--metric", "accuracy",
                         *fmt_to, str(out / f"verdict.{fmt}")]) == 0
    assert main(["evaluate", "--dataset", str(desk / "tasks.jsonl"), "--responses", str(desk / "answers.json"),
                 "--ids-file", str(ids), "--history-file", str(out / "history.jsonl"), "--output", str(out / "ev")]) == 0
    assert _leaks(desk / "exp", out) == []


def test_a_suite_report_and_its_runs_hold_no_full_path(desk, monkeypatch):
    monkeypatch.chdir(desk)
    assert main(["init"]) == 0
    suite, exp = str(desk / "my_test.json"), ["--experiments-dir", str(desk / "exp")]
    payload = json.loads(Path(suite).read_text(encoding="utf-8"))
    assert main(["suite", "run", suite, *exp]) == 0
    for fmt in ("json", "markdown", "html"):
        assert main(["suite", "report", suite, *exp, "--format", fmt, "--output", str(desk / "out" / f"s.{fmt}")]) == 0
    report = json.loads((desk / "out" / "s.json").read_text(encoding="utf-8"))
    assert report["suite"]["file"] == "my_test.json"
    assert report["suite"]["name"] == payload["name"]
    assert _leaks(desk / "exp", desk / "out") == []


def test_a_cut_off_run_goes_on_from_another_folder(desk, monkeypatch, tmp_path):
    run_id = _run(desk, "a")
    folder = desk / "exp" / run_id
    stored = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    assert stored["run_dir"] == run_id
    assert stored["dataset_path"] == "<experiments>/../tasks.jsonl"
    stored["status"] = "interrupted"
    (folder / "config.json").write_text(json.dumps(stored), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert main(["runs", "resume", run_id, "--experiments-dir", os.path.relpath(desk / "exp")]) == 0
    record = _record(desk / "exp", run_id)
    assert record.status == "completed"
    assert record.dataset_path == (desk / "tasks.jsonl").as_posix()
    assert Path(record.run_dir) == folder
    assert _leaks(folder) == []


def test_a_run_folder_can_move_together_with_its_tasks(desk):
    run_id = _run(desk, "a")
    moved = desk.parent / "moved"
    desk.rename(moved)
    record = _record(moved / "exp", run_id)
    assert record.dataset_path == (moved / "tasks.jsonl").as_posix()
    assert Path(record.run_dir) == moved / "exp" / run_id


def test_a_run_of_an_older_version_opens_compares_and_resumes(desk, capsys):
    old, new = _run(desk, "a"), _run(desk, "b")
    config = desk / "exp" / old / "config.json"
    stored = json.loads(config.read_text(encoding="utf-8"))
    stored.update(run_dir=str(config.parent), dataset_path=str(desk / "tasks.jsonl"), status="interrupted")
    config.write_text(json.dumps(stored), encoding="utf-8")
    exp = ["--experiments-dir", str(desk / "exp")]
    assert main(["runs", "resume", old, *exp]) == 0
    for command in (["runs", "show", old], ["runs", "verify", old], ["runs", "compare", old, new], ["analyze", "--runs", old, new]):
        assert main([*command, *exp]) == 0, command
    assert "VALID" in capsys.readouterr().out


def test_the_folder_with_a_judges_answers_does_not_keep_runs_apart():
    assert comparable_options({"model": "m", "cache_dir": "/x/c"}) == comparable_options({"model": "m", "cache_dir": "c"})
    assert comparable_options({"model": "m", "cache_dir": "/x/c"}) != comparable_options({"model": "n", "cache_dir": "/x/c"})


def test_new_marks_for_a_stored_run_keep_full_paths_out(desk):
    run_id = _run(desk, "a")
    manager = ExperimentManager(desk / "exp")
    folder = desk / "exp" / run_id
    performance = json.loads((folder / "performance.json").read_text(encoding="utf-8"))
    manager.update_evaluation(
        _record(desk / "exp", run_id), manager.load_evaluation(run_id), performance, {"event": "marked_again"}
    )
    assert _leaks(folder) == []
    assert (folder / "logs.jsonl").read_text(encoding="utf-8").endswith('{"event": "marked_again"}\n')
    assert manager.verify_run(run_id).valid
