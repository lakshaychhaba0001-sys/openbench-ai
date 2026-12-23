"""``--output`` never destroys a file that the command didn't make."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from openbench.exceptions import ConfigurationError
from openbench.output_file import check_output, write_or_print

ME = "openbench verdict"
PAGES = {"page.md": "# Title\n\nText\n", "page.html": "<!doctype html>\n<html></html>", "page.json": '{\n  "a": 1\n}\n'}


def save(text: str, path: Path, made_by: str = ME, **options: object) -> None:
    write_or_print(text, str(path), made_by, label="Page", **options)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", PAGES)
def test_a_command_replaces_its_own_page_and_no_other(tmp_path: Path, name: str) -> None:
    target = tmp_path / "new" / name
    save(PAGES[name], target)
    save(PAGES[name].replace("1", "2"), target)
    before = target.read_bytes()
    with pytest.raises(ConfigurationError, match="'openbench pick' didn't make it.*add --overwrite"):
        save(PAGES[name], target, "openbench pick")
    assert target.read_bytes() == before
    save(PAGES[name], target, "openbench pick", overwrite=True)
    check_output(str(target), "openbench pick")


def test_a_saved_json_file_keeps_its_fields_and_a_page_its_text(tmp_path: Path) -> None:
    save(PAGES["page.json"], tmp_path / "page.json")
    assert json.loads((tmp_path / "page.json").read_text(encoding="utf-8")) == {"made_by": ME, "a": 1}
    save(PAGES["page.md"], tmp_path / "page.md")
    assert (tmp_path / "page.md").read_text(encoding="utf-8") == "# Title\n\nText\n<!-- Made by openbench verdict -->\n"


def test_windows_line_ends_dont_make_a_page_foreign(tmp_path: Path) -> None:
    for name, text in PAGES.items():
        save(text, tmp_path / name)
        (tmp_path / name).write_bytes((tmp_path / name).read_bytes().replace(b"\n", b"\r\n"))
        check_output(str(tmp_path / name), ME)


@pytest.mark.parametrize("content", [b"", b"mine", b"\xff\xfe\x00", b'{"made_by": "me"}', b"<!-- Made by openbench verdict -->\nmy notes"])
def test_any_other_file_stays(tmp_path: Path, content: bytes) -> None:
    target = tmp_path / "notes.md"
    target.write_bytes(content)
    with pytest.raises(ConfigurationError, match="already there"):
        save("# Title", target)
    assert target.read_bytes() == content
    save("# Title", target, overwrite=True)
    assert target.read_text(encoding="utf-8").startswith("# Title")


def test_what_the_command_reads_is_never_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    test_file, tasks = Path("support.json"), Path("tasks")
    test_file.write_text("{}", encoding="utf-8")
    (tasks / "one").mkdir(parents=True)
    task = tasks / "one" / "prompt.md"
    task.write_text("Do it.", encoding="utf-8")
    protected = [None, test_file, tasks]
    for target in (test_file, tmp_path / "tasks" / ".." / "support.json", task):
        for overwrite in (False, True):
            with pytest.raises(ConfigurationError, match="never replaced|isn't written there"):
                save("# Title", target, overwrite=overwrite, protected=protected)
    assert (test_file.read_text(encoding="utf-8"), task.read_text(encoding="utf-8")) == ("{}", "Do it.")
    # A new page may go there and be made again, but not where it would be read as a task.
    for _ in range(2):
        save("<!doctype html>", tasks / "verdict.html", protected=protected)
    (tasks / "mine.html").write_text("mine", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="mine.html is in tasks.*never replaced"):
        save("<!doctype html>", tasks / "mine.html", overwrite=True, protected=protected)
    with pytest.raises(ConfigurationError, match="isn't written there"):
        save("# Title", tasks / "new" / "verdict.md", protected=protected)


def test_a_protected_file_stays_even_if_the_command_made_it(tmp_path: Path) -> None:
    save("# Title", tmp_path / "page.md")
    with pytest.raises(ConfigurationError, match="never replaced"):
        save("# Other", tmp_path / "page.md", overwrite=True, protected=[tmp_path / "page.md"])


@pytest.mark.skipif(os.name == "nt", reason="links need special rights on Windows")
def test_a_link_to_a_protected_file_is_no_way_around(tmp_path: Path) -> None:
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "a.md").write_text("Do it.", encoding="utf-8")
    (tmp_path / "link.html").symlink_to(tmp_path / "tasks" / "a.md")
    with pytest.raises(ConfigurationError, match="never replaced"):
        save("# Title", tmp_path / "link.html", overwrite=True, protected=[tmp_path / "tasks"])


def test_a_place_that_cant_be_written_is_told_before_the_work(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="is a folder"):
        check_output(str(tmp_path), ME)
    with pytest.raises(ConfigurationError, match="file is a file, not a folder"):
        check_output(str(tmp_path / "file" / "a" / "page.md"), ME)
    check_output(str(tmp_path / "new" / "page.md"), ME)
    assert not (tmp_path / "new").exists()


def test_without_a_file_the_text_is_printed_as_it_is(capsys: pytest.CaptureFixture[str]) -> None:
    check_output(None, ME)
    write_or_print("# Title", None, ME, label="Page")
    assert capsys.readouterr().out == "# Title\n"
