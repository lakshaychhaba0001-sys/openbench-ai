"""Files are written in one step, and never through a link (v0.6.0)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from openbench import filewrite
from openbench.cache import ResponseCache
from openbench.cli import main
from openbench.evaluator import ResponseItem
from openbench.exceptions import ConfigurationError, OpenBenchError
from openbench.filelock import FileLock
from openbench.filewrite import write_bytes, write_text
from openbench.marking import MarkSheet
from openbench.output_file import write_or_print
from openbench.paste import AnswerFile
from openbench.report_results import write_pages
from openbench.review import build_review, write_review
from test_review_files import MODEL_A, RUNS, arms, create, store_run, write_dataset

posix = pytest.mark.skipif(os.name == "nt", reason="permissions and devices of Linux and macOS")


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """A file that nobody may touch."""
    path = tmp_path / "outside.txt"
    path.write_text("mine", encoding="utf-8")
    return path


def link(path: Path, target: Path, *, folder: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.symlink_to(target, target_is_directory=folder)
    except OSError:
        pytest.skip("this system doesn't let us make links")
    return path


def left_over(folder: Path) -> list[str]:
    return [path.name for path in folder.rglob(".openbench-*")]


# --- the helper -------------------------------------------------------------------------------


def test_new_and_existing_files(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    write_text(path, "eins\n", newline="\n")
    assert path.read_bytes() == b"eins\n"
    write_text(str(path), "zw\u00f6lf\n", newline="")
    assert path.read_bytes() == "zw\u00f6lf\n".encode()
    write_text(path, "a\nb\n")
    assert path.read_bytes() == f"a{os.linesep}b{os.linesep}".encode()
    assert left_over(tmp_path) == []


def test_a_link_is_replaced_and_its_file_stays(tmp_path: Path, outside: Path) -> None:
    for target in (outside, tmp_path / "not there yet"):
        path = link(tmp_path / "report.md", target)
        write_text(path, "new")
        assert not path.is_symlink() and path.read_text(encoding="utf-8") == "new"
        path.unlink()
    assert outside.read_text(encoding="utf-8") == "mine"
    assert not (tmp_path / "not there yet").exists()


def test_a_folder_is_never_replaced(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    for path in (tmp_path / "real", link(tmp_path / "linked", tmp_path / "real", folder=True)):
        with pytest.raises(IsADirectoryError):
            write_text(path, "x")
        assert path.is_dir()


@posix
def test_permissions_stay_as_they_were(tmp_path: Path) -> None:
    before = os.umask(0o022)
    try:
        write_text(tmp_path / "new", "x")
        assert stat.S_IMODE((tmp_path / "new").stat().st_mode) == 0o644
        for mode in (0o600, 0o664, 0o755):
            path = tmp_path / f"{mode:o}"
            path.write_text("x", encoding="utf-8")
            path.chmod(mode)
            write_text(path, "y")
            assert stat.S_IMODE(path.stat().st_mode) == mode
    finally:
        os.umask(before)


@posix
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="the administrator may write everything")
def test_a_write_protected_file_stays_and_a_closed_folder_still_works(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.write_text("x", encoding="utf-8")
    locked.chmod(0o444)
    with pytest.raises(PermissionError):
        write_text(locked, "y")
    assert locked.read_text(encoding="utf-8") == "x"
    folder = tmp_path / "closed"
    folder.mkdir()
    (folder / "a").write_text("x", encoding="utf-8")
    folder.chmod(0o555)
    try:
        write_text(folder / "a", "y")
        with pytest.raises(PermissionError):
            write_text(folder / "b", "y")
        assert (folder / "a").read_text(encoding="utf-8") == "y"
    finally:
        folder.chmod(0o755)


@posix
def test_devices_are_written_to_and_never_replaced(tmp_path: Path) -> None:
    write_text("/dev/null", "x")
    assert not Path("/dev/null").is_file()
    folder = tmp_path / "devices"
    folder.symlink_to("/dev")
    for name in ("/dev/stdout", "/dev/stderr", "/dev/fd/1", "/dev/null", folder / "stdout", "/dev/shm/../stdout"):
        if os.path.lexists(name):
            assert filewrite._is_stream(Path(name)), name
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    assert filewrite._is_stream(pipe)
    mine = tmp_path / "out"
    mine.symlink_to("/dev/stdout")
    assert not filewrite._is_stream(mine), "a link that the user made is replaced as every other link"


@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="Linux only")
def test_a_normal_file_in_the_memory_folder_is_a_normal_file() -> None:
    path = Path("/dev/shm") / f"openbench-test-{os.getpid()}"
    try:
        write_text(path, "x")
        write_text(path, "y")
        assert path.read_text(encoding="utf-8") == "y"
        assert not filewrite._is_stream(path)
    finally:
        path.unlink(missing_ok=True)


@posix
@pytest.mark.parametrize("name", ["/dev/stdout", "/dev/fd/1", "/dev/stderr"])
def test_a_program_whose_output_goes_to_a_file(tmp_path: Path, name: str) -> None:
    if not os.path.lexists(name):
        pytest.skip(f"no {name} here")
    before = os.lstat(name) if name != "/dev/fd/1" else None
    # Checked first, so that a mistake can't put a file in the place of the computer's own link.
    assert filewrite._is_stream(Path(name))
    code = (
        "import sys; from openbench.filewrite import write_text\n"
        "out = sys.stderr if sys.argv[1].endswith('err') else sys.stdout\n"
        "print('before', file=out); write_text(sys.argv[1], 'the report\\n'); print('after', file=out)"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(filewrite.__file__).parents[1])}
    log = tmp_path / "report.md"
    log.write_text("from an earlier program\n", encoding="utf-8")
    with log.open("ab") as handle:
        subprocess.run([sys.executable, "-c", code, name], stdout=handle, stderr=handle, check=True, env=env)
    assert log.read_text(encoding="utf-8") == "from an earlier program\nbefore\nthe report\nafter\n"
    if before is not None:
        assert os.lstat(name).st_ino == before.st_ino


def test_a_file_in_use_is_tried_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """As on Windows, where a file that a program holds open can't be replaced."""
    path = tmp_path / "a"
    path.write_text("old", encoding="utf-8")
    real, calls = os.replace, []

    def busy(source, target):
        calls.append(target)
        if len(calls) < 3:
            raise PermissionError(13, "in use")
        real(source, target)

    monkeypatch.setattr(filewrite.os, "replace", busy)
    monkeypatch.setattr(filewrite.time, "sleep", lambda _s: None)
    monkeypatch.setattr(filewrite, "_WINDOWS", True)
    write_text(path, "new")
    assert len(calls) == 3 and path.read_text(encoding="utf-8") == "new"

    calls.clear()
    monkeypatch.setattr(filewrite.os, "replace", lambda *_: (_ for _ in ()).throw(PermissionError(13, "in use")))
    write_text(path, "newer")  # held for good: written where it is
    assert path.read_text(encoding="utf-8") == "newer"
    with pytest.raises(PermissionError):
        write_text(tmp_path / "b", "x")
    assert left_over(tmp_path) == []


def test_a_failed_write_leaves_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "a"
    path.write_text("old", encoding="utf-8")
    with pytest.raises(UnicodeEncodeError):
        write_text(path, "\ud800")

    def full(*_args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(filewrite.os, "replace", full)
    with pytest.raises(OSError, match="No space"):
        write_bytes(path, b"new")
    assert path.read_text(encoding="utf-8") == "old" and left_over(tmp_path) == []


def test_no_other_module_writes_files_its_own_way() -> None:
    """``open(..., "x")`` is fine: it never opens a link or a file that is there. Appending is for logs."""
    source = Path(filewrite.__file__).parent
    own_way = [
        f"{path.name}:{number}"
        for path in sorted(source.rglob("*.py")) if path.name != "filewrite.py"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if any(word in line for word in (".write_text(", ".write_bytes(", "os.replace(", 'open("w', "copyfile("))
    ]
    assert own_way == []


# --- folders from someone else ----------------------------------------------------------------


@pytest.fixture
def folder(tmp_path: Path, capsys) -> Path:
    store_run(tmp_path / "e", write_dataset(tmp_path / "t.jsonl", 2), MODEL_A, "A", RUNS[0])
    assert create(tmp_path / "e", tmp_path / "review", "--reviewers", "me", runs=RUNS[:1]) == 0
    capsys.readouterr()
    return tmp_path / "review"


def test_marks_and_pasted_answers_dont_follow_links(folder: Path, tmp_path: Path, outside: Path) -> None:
    link(folder / "marks-me.jsonl.tmp", outside)
    MarkSheet(folder, "me").set_mark(0, 0, "yes")
    answers = AnswerFile(tmp_path / "answers.json", "m", "1", "tasks")
    link(tmp_path / "answers.json.tmp", outside)
    answers.save()
    assert json.loads((tmp_path / "answers.json").read_text(encoding="utf-8"))["model_name"] == "m"
    assert outside.read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("name", ["report.md", "report.json"])
def test_review_report_refuses_a_link(folder: Path, tmp_path: Path, capsys, name: str) -> None:
    MarkSheet(folder, "me").set_mark(0, 0, "yes")
    link(folder / name, tmp_path / "elsewhere")
    assert main(["review", "report", str(folder), "--resamples", "1000", "--overwrite"]) == 1
    assert f"{name} is a link to another place" in capsys.readouterr().err
    assert not (tmp_path / "elsewhere").exists()


def test_review_create_refuses_a_link(folder: Path, tmp_path: Path) -> None:
    review = build_review(arms(tmp_path / "e", RUNS[:1]), tasks=2)
    link(tmp_path / "new" / "tasks.txt", tmp_path / "elsewhere")
    link(tmp_path / "linked", tmp_path / "new", folder=True)
    for place in (tmp_path / "new", tmp_path / "linked"):
        with pytest.raises(ConfigurationError, match="is a link to another place"):
            write_review(review, place, reviewers=["me"], overwrite=True)
    with pytest.raises(ConfigurationError, match="is a link to another place"):
        write_review(review, tmp_path / "r", reviewers=["me"], key_path=link(tmp_path / "key", tmp_path / "elsewhere"))
    assert not (tmp_path / "elsewhere").exists()


def test_pages_refuse_a_link(tmp_path: Path) -> None:
    pages = {"index.html": "x", "models/a.html": "y"}
    (tmp_path / "private").mkdir()
    link(tmp_path / "one" / "models", tmp_path / "private", folder=True)
    link(tmp_path / "two" / "index.html", tmp_path / "elsewhere")
    link(tmp_path / "three", tmp_path / "private", folder=True)
    for name in ("one", "two", "three"):
        with pytest.raises(ConfigurationError, match="is a link to another place"):
            write_pages(pages, tmp_path / name)
    assert list((tmp_path / "private").iterdir()) == [] and not (tmp_path / "elsewhere").exists()


def test_output_that_is_a_link(tmp_path: Path) -> None:
    write_or_print("page", str(link(tmp_path / "v.html", tmp_path / "elsewhere")), "openbench verdict", label="Verdict")
    assert not (tmp_path / "v.html").is_symlink() and not (tmp_path / "elsewhere").exists()


def test_the_cache_doesnt_follow_links(tmp_path: Path, outside: Path) -> None:
    def put(folder: Path) -> None:
        ResponseCache(folder).put("p", "m", "1", "d", "1", "r", "prompt", ResponseItem(id="r", response="text"))

    put(tmp_path / "real")
    file = next((tmp_path / "real").glob("*.jsonl")).name
    put(link(tmp_path / "linked", tmp_path / "real", folder=True))  # the folder may be a link: people choose it
    link(tmp_path / "bad" / file, outside)
    link(tmp_path / "worse" / file, tmp_path / "elsewhere")
    for name in ("bad", "worse"):
        with pytest.raises(OpenBenchError, match="is a link to another folder"):
            put(tmp_path / name)
    with pytest.raises(OpenBenchError, match="is a link"):
        FileLock(link(tmp_path / "x.lock", tmp_path / "elsewhere")).acquire()
    assert outside.read_text(encoding="utf-8") == "mine" and not (tmp_path / "elsewhere").exists()
