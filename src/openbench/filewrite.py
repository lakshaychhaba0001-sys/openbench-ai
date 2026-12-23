"""One way to write files (v0.6.0).

:func:`write_text` and :func:`write_bytes` make a new file beside the target and then put it in the
target's place. So a file is there whole or not at all, and nothing is ever written through a link:
a link that has the target's name is replaced, and the file that it points to stays as it is. That
matters in folders that people send each other.
"""

from __future__ import annotations

import errno
import os
import secrets
import stat
import sys
import time
from pathlib import Path
from typing import IO

#: Another program, such as a virus scanner, can hold a file for a moment on Windows.
_TRIES = 5
_WINDOWS = os.name == "nt"


def is_link(path: Path) -> bool:
    """Whether this is a link or, on Windows, a junction to another folder."""
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


def write_text(path: str | Path, text: str, *, newline: str | None = None) -> None:
    """Write UTF-8 text. ``newline`` is as for :func:`open`: ``None`` gives the line ends of the system."""
    if newline is None:
        newline = os.linesep
    if newline not in ("", "\n"):
        text = text.replace("\n", newline)
    write_bytes(path, text.encode("utf-8"))


def write_bytes(path: str | Path, data: bytes) -> None:
    """Write a file in one step. An existing file keeps its permissions and its owner."""
    target = Path(path)
    if target.is_dir():
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(target))
    if _is_stream(target):
        with _open_stream(target) as handle:
            handle.write(data)
        return
    linked = is_link(target)
    before = target.stat() if target.exists() else None
    if before is not None and not linked and not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))
    temporary = target.with_name(f".openbench-{secrets.token_hex(8)}.tmp")
    try:
        # "x" never opens a file or a link that is there already.
        with temporary.open("xb") as handle:
            handle.write(data)
        if before is not None:
            _take_over(temporary, before)
        _replace(temporary, target)
    except PermissionError:
        # The folder allows no new files, the file belongs to someone else, or a program has it open.
        temporary.unlink(missing_ok=True)
        if before is None or linked:
            raise
        _write_in_place(target, data)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _is_stream(target: Path) -> bool:
    """Such as ``/dev/stdout`` or a named pipe that the user made: written to, and never replaced.

    ``/dev/stdout`` is a link of the system, also when the output goes to a file. With a normal file
    in its place, no other program on the computer could print anything.
    """
    if _WINDOWS and target.stem.upper() in ("CON", "NUL"):
        return True
    place = _place(target)
    try:
        mode = target.lstat().st_mode
    except OSError:
        return place.startswith(("/dev/fd/", "/proc/"))
    if place.startswith(("/dev/fd/", "/proc/")):
        return True
    if place.startswith("/dev/") and not place.startswith("/dev/shm/"):
        return not stat.S_ISREG(mode)
    return not (stat.S_ISREG(mode) or stat.S_ISLNK(mode))


def _place(target: Path) -> str:
    """Where the target itself is, with the links in the folders above it followed."""
    return f"{os.path.realpath(target.parent).rstrip('/')}/{target.name}"


def _open_stream(target: Path) -> IO[bytes]:
    """Open a stream. One that this program has open already goes on where the program is in it.

    Opened anew, the file behind ``> report.md`` would be written from its start, by the report and
    by the messages of the program, one over the other.
    """
    place = _place(target)
    folder, _, number = place.rpartition("/")
    if place in ("/dev/stdout", "/dev/stderr"):
        number = "1" if place == "/dev/stdout" else "2"
    elif folder not in ("/dev/fd", "/proc/self/fd", f"/proc/{os.getpid()}/fd") or not number.isdigit():
        return target.open("wb")
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.flush()
    return os.fdopen(os.dup(int(number)), "wb")


def _take_over(temporary: Path, before: os.stat_result) -> None:
    """Give the new file the permissions and the owner of the one that it replaces."""
    try:
        if hasattr(os, "chown"):
            now = temporary.stat()
            if (now.st_uid, now.st_gid) != (before.st_uid, before.st_gid):
                os.chown(temporary, before.st_uid, before.st_gid)
        temporary.chmod(stat.S_IMODE(before.st_mode))
    except OSError as exc:  # some shared drives know neither
        raise PermissionError(exc.errno, exc.strerror, str(temporary)) from exc


def _replace(temporary: Path, target: Path) -> None:
    for tried in range(1, _TRIES + 1):
        try:
            os.replace(temporary, target)
            return
        except PermissionError:
            if not _WINDOWS or tried == _TRIES:
                raise
            time.sleep(0.05 * tried)


def _write_in_place(target: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(target, flags), "wb") as handle:
        handle.write(data)
