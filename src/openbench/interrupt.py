"""Ctrl+C during a run: stop asking, keep what was paid for (v0.6.0).

Inside :func:`finish_on_ctrl_c`, the first Ctrl+C sends no more requests. Answers that are on their
way are waited for, because they are paid for, and the run is stored with what it has. It can be
finished later. A second Ctrl+C doesn't wait for them::

    with finish_on_ctrl_c() as stop:
        result = run_pick(plan, manager)
    if stop.requested:
        ...  # say what is stored, and how to go on

Everything that sends requests asks :func:`stop_requested` before each one. Without this block,
Ctrl+C raises ``KeyboardInterrupt`` as always.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from types import FrameType

#: Exit code of a command that was stopped with Ctrl+C, as shells expect it.
EXIT_CODE = 130


class StopRequest:
    """Whether Ctrl+C was pressed. Safe to read from any thread."""

    def __init__(self) -> None:
        self.event = threading.Event()

    @property
    def requested(self) -> bool:
        return self.event.is_set()


#: The block that is running now. A signal is for the whole program, so there is only one.
_active: StopRequest | None = None


#: Whether requests were left behind that a thread is still waiting for.
_left_open = False


def leave_open_requests() -> None:
    """Note that nobody waits for some requests any more, although their threads still do."""
    global _left_open
    _left_open = True


def end_program(code: int) -> None:
    """End a program whose work is done and written, if only requests that were left behind keep it.

    Python would wait for their threads first, up to their timeout. Does nothing otherwise.
    """
    if _left_open:
        for stream in (sys.stdout, sys.stderr):
            with suppress(OSError, ValueError):
                stream.flush()
        os._exit(code)


def active_event() -> threading.Event | None:
    """The event that Ctrl+C sets, or ``None`` outside of :func:`finish_on_ctrl_c`."""
    return _active.event if _active is not None else None


def stop_requested() -> bool:
    return _active is not None and _active.requested


@contextmanager
def finish_on_ctrl_c() -> Iterator[StopRequest]:
    """Turn the first Ctrl+C into a request to stop. See the module's description."""
    global _active
    if _active is not None:  # a command inside a command: the outer block decides
        yield _active
        return
    stop = StopRequest()

    def pressed(number: int, frame: FrameType | None) -> None:
        if stop.requested:
            raise KeyboardInterrupt
        stop.event.set()
        with suppress(RuntimeError, OSError):  # Ctrl+C can come in the middle of another print
            print("\nStopping. Waiting for answers that are on their way (Ctrl+C again: don't wait).",
                  file=sys.stderr, flush=True)

    # Only the main thread may do this, and a program that handles Ctrl+C itself keeps doing so.
    ours = (
        threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGINT) is signal.default_int_handler
    )
    if ours:
        signal.signal(signal.SIGINT, pressed)
    _active = stop
    try:
        yield stop
    finally:
        _active = None
        if ours:
            signal.signal(signal.SIGINT, signal.default_int_handler)
