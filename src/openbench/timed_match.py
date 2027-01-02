"""Matching a pattern from a task file with a time limit (v0.6.1).

Python's ``re`` can't be stopped while it works, and some patterns take longer than anyone can wait on
some texts: ``^(a+)+$`` needs hours for forty letters ``a`` and a ``!``. So the matching is done by a second
Python, which is ended when the time is up. One such process is started for the first pattern and then used
for all. It imports nothing but the standard library, and gives the same results as ``re`` does here.

What it runs is fixed. Patterns and answers reach it as plain text: a line with their lengths, and then the
characters, four bytes each, so that every text arrives as it is. It replies with one line.

Some patterns fill gigabytes within a second instead. So the second Python has a memory limit too, where the
system offers one. It also ends by itself soon after its time is up, in case this program was ended first.
"""

from __future__ import annotations

import atexit
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

#: Seconds to wait for the second Python to be ready. A busy computer can need some.
START_SECONDS = 60.0

_HELPER = """
import faulthandler, re, signal, sys
signal.signal(signal.SIGINT, signal.SIG_IGN)
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
except Exception:
    pass
source, sink = sys.stdin.buffer, sys.stdout.buffer
sink.write(b"ready\\n")
sink.flush()
for line in iter(source.readline, b""):
    flags, fullmatch, seconds, *sizes = map(int, line.split())
    pattern, text = (source.read(size).decode("utf-32-le", "surrogatepass") for size in sizes)
    faulthandler.dump_traceback_later(seconds, exit=True)
    try:
        compiled = re.compile(pattern, flags)
        found = (compiled.fullmatch if fullmatch else compiled.search)(text)
        answer = "%d %d" % found.span() if found else "none"
    except Exception:
        answer = "failed"
    faulthandler.cancel_dump_traceback_later()
    sink.write(answer.encode() + b"\\n")
    sink.flush()
"""


class PatternTimeoutError(Exception):
    """A pattern took longer than its limit on one text, or more memory than it may have."""


class _NoHelperError(Exception):
    """There is no second Python, or it stopped for a reason of its own."""


def _can_start() -> bool:
    """Whether ``sys.executable`` is a Python. In a program with Python built in, it is that program."""
    return not getattr(sys, "frozen", False) and Path(sys.executable or "").name.lower().startswith(("python", "pypy"))


class _Helper:
    def __init__(self) -> None:
        self.owner = os.getpid()
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", _HELPER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise _NoHelperError from exc
        try:  # one easy match, so that it is known to work before a pattern is blamed
            works = self._read(START_SECONDS) == b"ready\n" and self.ask(re.compile("b"), "ab", fullmatch=False, seconds=START_SECONDS) == (1, 2)
        except (PatternTimeoutError, _NoHelperError):
            works = False
        except BaseException:  # Ctrl+C
            self.close()
            raise
        if not works:
            self.close()
            raise _NoHelperError

    def _read(self, seconds: float) -> bytes:
        """The next line. The process is ended if there is none in time, which ends the waiting too."""
        assert self.process.stdout is not None
        late = threading.Event()

        def end() -> None:
            late.set()
            self.process.kill()

        timer = threading.Timer(seconds, end)
        timer.daemon = True
        timer.start()
        try:
            line = self.process.stdout.readline()
        finally:
            timer.cancel()
        if line.endswith(b"\n"):
            return line
        raise PatternTimeoutError if late.is_set() else _NoHelperError

    def ask(self, compiled: re.Pattern[str], text: str, *, fullmatch: bool, seconds: float) -> tuple[int, int] | None:
        assert self.process.stdin is not None
        words = [word.encode("utf-32-le", "surrogatepass") for word in (compiled.pattern, text)]
        head = f"{int(compiled.flags)} {int(fullmatch)} {int(seconds) + 5} {len(words[0])} {len(words[1])}\n".encode()
        try:
            self.process.stdin.write(b"".join([head, *words]))
            self.process.stdin.flush()
        except OSError as exc:
            raise _NoHelperError from exc
        answer = self._read(seconds).split()
        if answer == [b"none"]:
            return None
        if len(answer) != 2:
            raise _NoHelperError
        return int(answer[0]), int(answer[1])

    def close(self) -> None:
        self.process.kill()
        for pipe in (self.process.stdin, self.process.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass  # what was written last never arrived
        self.process.wait()


_lock = threading.Lock()
_helper: _Helper | None = None
#: No second Python can be started here, so later matches don't wait for one again.
_none_here = False


def _close() -> None:
    global _helper
    if _helper is not None and _helper.owner == os.getpid():
        _helper.close()
    _helper = None


atexit.register(_close)


def _forget() -> None:
    """A copy of this process must not write to the helper of the first one."""
    global _helper, _lock
    _helper, _lock = None, threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget)


def match_span(compiled: re.Pattern[str], text: str, *, fullmatch: bool, seconds: float) -> tuple[int, int] | None:
    """Where the pattern fits, or ``None``. Raises :class:`PatternTimeoutError` after ``seconds``.

    It is also raised when a new second Python ends on this match, because the same could then happen here.
    Only where none can be started, the match is done here, without a limit.
    """
    global _helper, _none_here
    with _lock:
        while _can_start() and not _none_here:
            fresh = _helper is None
            try:
                if _helper is None:
                    _helper = _Helper()
                return _helper.ask(compiled, text, fullmatch=fullmatch, seconds=seconds)
            except _NoHelperError as exc:  # once more if it ended after its last answer
                _none_here = _helper is None
                _close()
                if fresh and not _none_here:
                    raise PatternTimeoutError from exc
            except BaseException:  # the time is up, or Ctrl+C: no later question may get this answer
                _close()
                raise
    found = (compiled.fullmatch if fullmatch else compiled.search)(text)
    return found.span() if found else None
